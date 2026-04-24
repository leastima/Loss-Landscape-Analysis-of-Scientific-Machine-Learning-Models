#!/usr/bin/env python3
"""Run oracle-actionable diagnostics on the seed-aggregated Poisson sweep.

The oracle task asks whether a configuration has more room for improvement by
increasing the collocation budget or by reducing frequency-side difficulty.
Labels are computed from sweep reachability in log10(test_error) space.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_INPUT = Path(
    "fig2/dimension_transfer_v1/"
    "poisson_seed123_234_345_dimension_transfer_analysis_v0/"
    "poisson_dimension_config_table_v0.csv"
)
DEFAULT_OUTPUT_DIR = Path("fig2/dimension_transfer_v1/poisson_oracle_v1")

MIN_IMPROVEMENT_DEX = 0.25
AMBIGUITY_MARGIN_DEX = 0.10
LABEL_TO_INT = {"reduce_frequency": 0, "increase_colloc": 1}
INT_TO_LABEL = {0: "reduce_frequency", 1: "increase_colloc"}

FEATURE_SETS = {
    "raw_scales": ["dimension", "log_frequency_scale", "log_num_colloc"],
    "normalized_gap": ["dimension", "effective_resolution_gap"],
    "normalized_full": [
        "dimension",
        "log_frequency_scale",
        "effective_resolution_gap",
    ],
    "gap_only": ["effective_resolution_gap"],
}

STRUCTURED_FEATURES = ["effective_resolution_gap", "log_frequency_scale"]
STRUCTURED_GROUPS = [[0], [1]]

SVG_COLORS = {
    "increase_colloc": "#2c7fb8",
    "reduce_frequency": "#d95f02",
    "near_optimal": "#7f7f7f",
    "ambiguous": "#bdbdbd",
    "logistic": "#4c78a8",
    "tree_depth2": "#59a14f",
    "structured_rule": "#d62728",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--blocked-bands", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--min-improvement-dex", type=float, default=MIN_IMPROVEMENT_DEX)
    parser.add_argument("--ambiguity-margin-dex", type=float, default=AMBIGUITY_MARGIN_DEX)
    return parser.parse_args()


def finite_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def load_config_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            target = finite_float(raw.get("target_mean"))
            if target is None or target <= 0:
                continue
            dimension = int(float(raw["dimension"]))
            frequency = float(raw["frequency_scale"])
            num_colloc = int(float(raw["num_colloc"]))
            row = dict(raw)
            row.update(
                {
                    "dimension": dimension,
                    "frequency_scale": frequency,
                    "num_colloc": num_colloc,
                    "seed_count": int(float(raw.get("seed_count", 0))),
                    "target_mean": target,
                    "target_std": float(raw.get("target_std", 0.0) or 0.0),
                    "log_target_mean": math.log10(target),
                    "log_target_std": float(raw.get("log_target_std", 0.0) or 0.0),
                    "training_loss_mean": float(raw.get("training_loss_mean", "nan")),
                    "log_frequency_scale": math.log10(frequency),
                    "log_num_colloc": math.log10(num_colloc),
                    "effective_resolution_gap": math.log10(num_colloc)
                    - dimension * math.log10(frequency),
                }
            )
            rows.append(row)
    if not rows:
        raise SystemExit(f"No valid config rows found in {path}")
    return sorted(
        rows,
        key=lambda r: (r["dimension"], r["frequency_scale"], r["num_colloc"]),
    )


def compute_oracle_rows(
    rows: Sequence[Dict[str, Any]],
    *,
    min_improvement_dex: float,
    ambiguity_margin_dex: float,
) -> List[Dict[str, Any]]:
    by_dim_freq: Dict[Tuple[int, float], List[Dict[str, Any]]] = defaultdict(list)
    by_dim_colloc: Dict[Tuple[int, int], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_dim_freq[(row["dimension"], row["frequency_scale"])].append(row)
        by_dim_colloc[(row["dimension"], row["num_colloc"])].append(row)

    enriched: List[Dict[str, Any]] = []
    for row in rows:
        current_log_error = float(row["log_target_mean"])

        colloc_candidates = [
            cand
            for cand in by_dim_freq[(row["dimension"], row["frequency_scale"])]
            if cand["num_colloc"] > row["num_colloc"]
        ]
        colloc_errors = [float(cand["log_target_mean"]) for cand in colloc_candidates]
        best_colloc_log = min(colloc_errors, default=current_log_error)
        if best_colloc_log >= current_log_error:
            best_colloc_log = current_log_error
        rfi_colloc = current_log_error - best_colloc_log

        frequency_candidates = [
            cand
            for cand in by_dim_colloc[(row["dimension"], row["num_colloc"])]
            if cand["frequency_scale"] < row["frequency_scale"]
        ]
        frequency_errors = [float(cand["log_target_mean"]) for cand in frequency_candidates]
        best_frequency_log = min(frequency_errors, default=current_log_error)
        if best_frequency_log >= current_log_error:
            best_frequency_log = current_log_error
        rfi_frequency = current_log_error - best_frequency_log

        if max(rfi_colloc, rfi_frequency) < min_improvement_dex:
            label = "near_optimal"
            exclusion_reason = "max_rfi_below_min_improvement"
        elif abs(rfi_colloc - rfi_frequency) < ambiguity_margin_dex:
            label = "ambiguous"
            exclusion_reason = "rfi_difference_below_margin"
        elif rfi_colloc > rfi_frequency + ambiguity_margin_dex:
            label = "increase_colloc"
            exclusion_reason = ""
        else:
            label = "reduce_frequency"
            exclusion_reason = ""

        out = dict(row)
        out.update(
            {
                "current_log_error": current_log_error,
                "best_colloc_log_error": best_colloc_log,
                "best_frequency_log_error": best_frequency_log,
                "best_colloc_error": 10.0**best_colloc_log,
                "best_frequency_error": 10.0**best_frequency_log,
                "RFI_colloc": rfi_colloc,
                "RFI_frequency": rfi_frequency,
                "reachable_colloc_count": len(colloc_candidates),
                "reachable_frequency_count": len(frequency_candidates),
                "oracle_label": label,
                "binary_label": label if label in LABEL_TO_INT else "",
                "exclusion_reason": exclusion_reason,
                "min_improvement_dex": min_improvement_dex,
                "ambiguity_margin_dex": ambiguity_margin_dex,
            }
        )
        enriched.append(out)
    return enriched


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def binary_rows_and_labels(rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    filtered = [row for row in rows if row["oracle_label"] in LABEL_TO_INT]
    y = np.array([LABEL_TO_INT[row["oracle_label"]] for row in filtered], dtype=int)
    return filtered, y


def stratified_kfold_indices(labels: np.ndarray, n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    labels = np.asarray(labels, dtype=int)
    n_splits = max(2, min(n_splits, int(np.bincount(labels).min())))
    rng = np.random.default_rng(seed)
    by_class = {}
    for cls in sorted(set(labels.tolist())):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        by_class[cls] = idx

    fold_buckets: List[List[int]] = [[] for _ in range(n_splits)]
    for idx in by_class.values():
        for fold_idx, split in enumerate(np.array_split(idx, n_splits)):
            fold_buckets[fold_idx].extend(split.tolist())

    all_idx = np.arange(len(labels))
    folds = []
    for bucket in fold_buckets:
        test_idx = np.array(sorted(bucket), dtype=int)
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[test_idx] = False
        folds.append((all_idx[train_mask], test_idx))
    return folds


def valid_split(train_idx: np.ndarray, test_idx: np.ndarray, labels: np.ndarray) -> bool:
    return (
        len(train_idx) > 0
        and len(test_idx) > 0
        and len(set(labels[train_idx].tolist())) == 2
        and len(set(labels[test_idx].tolist())) == 2
    )


def unique_value_folds(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
    column: str,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
    values = sorted({rows[i][column] for i in range(len(rows))})
    all_idx = np.arange(len(rows))
    folds = []
    skipped = []
    for value in values:
        test_mask = np.array([row[column] == value for row in rows], dtype=bool)
        test_idx = all_idx[test_mask]
        train_idx = all_idx[~test_mask]
        if valid_split(train_idx, test_idx, labels):
            folds.append((train_idx, test_idx))
        else:
            skipped.append(
                {
                    "held_out": value,
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "train_class_counts": class_counts(labels[train_idx]),
                    "test_class_counts": class_counts(labels[test_idx]),
                    "reason": "insufficient_binary_class_coverage",
                }
            )
    return folds, skipped


def quantile_band_folds(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
    column: str,
    n_bands: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
    values = np.array([float(row[column]) for row in rows], dtype=float)
    unique = np.array(sorted(set(values.tolist())), dtype=float)
    bands = [band for band in np.array_split(unique, min(n_bands, len(unique))) if len(band) > 0]
    all_idx = np.arange(len(rows))
    folds = []
    skipped = []
    for band_idx, band in enumerate(bands):
        band_set = set(float(x) for x in band)
        test_mask = np.array([float(value) in band_set for value in values], dtype=bool)
        test_idx = all_idx[test_mask]
        train_idx = all_idx[~test_mask]
        if valid_split(train_idx, test_idx, labels):
            folds.append((train_idx, test_idx))
        else:
            skipped.append(
                {
                    "band_index": band_idx,
                    "min_value": float(min(band)),
                    "max_value": float(max(band)),
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "train_class_counts": class_counts(labels[train_idx]),
                    "test_class_counts": class_counts(labels[test_idx]),
                    "reason": "insufficient_binary_class_coverage",
                }
            )
    return folds, skipped


def dimension_transfer_folds(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
) -> Tuple[List[Tuple[str, List[Tuple[np.ndarray, np.ndarray]]]], List[Dict[str, Any]]]:
    specs = [
        ("train_1d_test_2d", {1}, {2}),
        ("train_1d_test_3d", {1}, {3}),
        ("train_2d_test_3d", {2}, {3}),
        ("train_1d2d_test_3d", {1, 2}, {3}),
    ]
    all_idx = np.arange(len(rows))
    valid = []
    skipped = []
    for name, train_dims, test_dims in specs:
        train_mask = np.array([row["dimension"] in train_dims for row in rows], dtype=bool)
        test_mask = np.array([row["dimension"] in test_dims for row in rows], dtype=bool)
        train_idx = all_idx[train_mask]
        test_idx = all_idx[test_mask]
        if valid_split(train_idx, test_idx, labels):
            valid.append((name, [(train_idx, test_idx)]))
        else:
            skipped.append(
                {
                    "split_detail": name,
                    "train_dimensions": sorted(train_dims),
                    "test_dimensions": sorted(test_dims),
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "train_class_counts": class_counts(labels[train_idx]),
                    "test_class_counts": class_counts(labels[test_idx]),
                    "reason": "insufficient_binary_class_coverage",
                }
            )
    return valid, skipped


def class_counts(labels: np.ndarray) -> Dict[str, int]:
    counts = Counter(int(x) for x in labels.tolist())
    return {INT_TO_LABEL[key]: int(counts.get(key, 0)) for key in [0, 1]}


def build_design_matrix(
    rows: Sequence[Dict[str, Any]],
    features: Sequence[str],
    mean: Optional[np.ndarray] = None,
    scale: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.array([[float(row[feature]) for feature in features] for row in rows], dtype=float)
    if mean is None:
        mean = x.mean(axis=0)
    if scale is None:
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1.0
    return (x - mean) / scale, mean, scale


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


@dataclass
class LogisticModel:
    weights: np.ndarray
    bias: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (sigmoid(x @ self.weights + self.bias) >= 0.5).astype(int)


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 3500,
    learning_rate: float = 0.05,
    l2: float = 1e-3,
) -> LogisticModel:
    weights = np.zeros(x.shape[1], dtype=float)
    bias = 0.0
    counts = np.bincount(y, minlength=2).astype(float)
    class_weights = np.zeros(2, dtype=float)
    present = counts > 0
    class_weights[present] = len(y) / (2.0 * counts[present])
    sample_weights = class_weights[y]
    y_float = y.astype(float)
    for _ in range(epochs):
        probs = sigmoid(x @ weights + bias)
        err = (probs - y_float) * sample_weights
        weights -= learning_rate * ((x.T @ err) / len(y) + l2 * weights)
        bias -= learning_rate * err.mean()
    return LogisticModel(weights=weights, bias=bias)


def gini(labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    p = float(labels.mean())
    return 2.0 * p * (1.0 - p)


@dataclass
class TreeNode:
    prediction: int
    feature_index: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None

    def predict_one(self, row: np.ndarray) -> int:
        if self.feature_index is None or self.threshold is None or self.left is None or self.right is None:
            return self.prediction
        if row[self.feature_index] <= self.threshold:
            return self.left.predict_one(row)
        return self.right.predict_one(row)


def majority(y: np.ndarray) -> int:
    return int(np.argmax(np.bincount(y, minlength=2)))


def best_split(
    x: np.ndarray,
    y: np.ndarray,
    feature_indices: Sequence[int],
    *,
    min_samples_leaf: int,
) -> Tuple[Optional[int], Optional[float], float]:
    parent = gini(y)
    best_feature = None
    best_threshold = None
    best_gain = 0.0
    for feature_idx in feature_indices:
        values = x[:, feature_idx]
        unique = np.unique(values)
        if len(unique) <= 1:
            continue
        thresholds = (unique[:-1] + unique[1:]) / 2.0
        for threshold in thresholds:
            left = values <= threshold
            right = ~left
            if left.sum() < min_samples_leaf or right.sum() < min_samples_leaf:
                continue
            impurity = left.mean() * gini(y[left]) + right.mean() * gini(y[right])
            gain = parent - impurity
            if gain > best_gain:
                best_feature = int(feature_idx)
                best_threshold = float(threshold)
                best_gain = float(gain)
    return best_feature, best_threshold, best_gain


def fit_tree(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int,
    min_samples_leaf: int = 6,
    feature_groups: Optional[Sequence[Sequence[int]]] = None,
    depth_index: int = 0,
) -> TreeNode:
    prediction = majority(y)
    if max_depth <= 0 or len(np.unique(y)) == 1 or len(y) < 2 * min_samples_leaf:
        return TreeNode(prediction=prediction)
    if feature_groups is None:
        feature_indices = list(range(x.shape[1]))
        next_feature_groups = None
    else:
        if depth_index >= len(feature_groups):
            return TreeNode(prediction=prediction)
        feature_indices = list(feature_groups[depth_index])
        next_feature_groups = feature_groups
    feature_idx, threshold, gain = best_split(
        x, y, feature_indices, min_samples_leaf=min_samples_leaf
    )
    if feature_idx is None or threshold is None or gain <= 1e-12:
        if feature_groups is not None:
            return fit_tree(
                x,
                y,
                max_depth=max_depth,
                min_samples_leaf=min_samples_leaf,
                feature_groups=feature_groups,
                depth_index=depth_index + 1,
            )
        return TreeNode(prediction=prediction)
    left = x[:, feature_idx] <= threshold
    right = ~left
    return TreeNode(
        prediction=prediction,
        feature_index=feature_idx,
        threshold=threshold,
        left=fit_tree(
            x[left],
            y[left],
            max_depth=max_depth - 1,
            min_samples_leaf=min_samples_leaf,
            feature_groups=next_feature_groups,
            depth_index=depth_index + 1,
        ),
        right=fit_tree(
            x[right],
            y[right],
            max_depth=max_depth - 1,
            min_samples_leaf=min_samples_leaf,
            feature_groups=next_feature_groups,
            depth_index=depth_index + 1,
        ),
    )


def predict_tree(node: TreeNode, x: np.ndarray) -> np.ndarray:
    return np.array([node.predict_one(row) for row in x], dtype=int)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((2, 2), dtype=int)
    for true, pred in zip(y_true, y_pred):
        cm[int(true), int(pred)] += 1
    return cm


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred)
    recalls = []
    for cls in [0, 1]:
        denom = cm[cls].sum()
        recalls.append(0.0 if denom == 0 else cm[cls, cls] / denom)
    return float(np.mean(recalls))


def per_class_metrics(cm: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for cls in [0, 1]:
        label = INT_TO_LABEL[cls]
        tp = cm[cls, cls]
        precision_denom = cm[:, cls].sum()
        recall_denom = cm[cls, :].sum()
        precision = 0.0 if precision_denom == 0 else tp / precision_denom
        recall = 0.0 if recall_denom == 0 else tp / recall_denom
        f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
        out[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(recall_denom),
        }
    return out


def fit_predict(
    train_rows: Sequence[Dict[str, Any]],
    test_rows: Sequence[Dict[str, Any]],
    y_train: np.ndarray,
    *,
    model_type: str,
    feature_set: str,
) -> np.ndarray:
    if model_type == "structured_rule":
        features = STRUCTURED_FEATURES
    else:
        features = FEATURE_SETS[feature_set]
    x_train, mean, scale = build_design_matrix(train_rows, features)
    x_test, _, _ = build_design_matrix(test_rows, features, mean=mean, scale=scale)
    if model_type == "logistic":
        return fit_logistic(x_train, y_train).predict(x_test)
    if model_type == "tree_depth2":
        return predict_tree(fit_tree(x_train, y_train, max_depth=2), x_test)
    if model_type == "structured_rule":
        return predict_tree(
            fit_tree(
                x_train,
                y_train,
                max_depth=2,
                feature_groups=STRUCTURED_GROUPS,
            ),
            x_test,
        )
    raise ValueError(f"Unknown model_type={model_type}")


def evaluate_folds(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    split: str,
    split_detail: str,
    model_type: str,
    feature_set: str,
) -> Optional[Dict[str, Any]]:
    if not folds:
        return None
    scores = []
    cm_total = np.zeros((2, 2), dtype=int)
    fold_summaries = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        if not valid_split(train_idx, test_idx, labels):
            continue
        train_rows = [rows[int(i)] for i in train_idx]
        test_rows = [rows[int(i)] for i in test_idx]
        y_train = labels[train_idx]
        y_test = labels[test_idx]
        pred = fit_predict(
            train_rows,
            test_rows,
            y_train,
            model_type=model_type,
            feature_set=feature_set,
        )
        cm = confusion_matrix(y_test, pred)
        cm_total += cm
        score = balanced_accuracy(y_test, pred)
        scores.append(score)
        fold_summaries.append(
            {
                "fold": fold_idx,
                "balanced_accuracy": float(score),
                "train_size": int(len(train_idx)),
                "test_size": int(len(test_idx)),
                "test_class_counts": class_counts(y_test),
            }
        )
    if not scores:
        return None
    return {
        "split": split,
        "split_detail": split_detail,
        "model_type": model_type,
        "feature_set": feature_set,
        "feature_columns": STRUCTURED_FEATURES
        if model_type == "structured_rule"
        else FEATURE_SETS[feature_set],
        "fold_count": len(scores),
        "balanced_accuracy_mean": float(np.mean(scores)),
        "balanced_accuracy_std": float(np.std(scores)),
        "balanced_accuracy_per_fold": [float(x) for x in scores],
        "confusion_matrix": cm_total.tolist(),
        "per_class_metrics": per_class_metrics(cm_total),
        "folds": fold_summaries,
    }


def model_feature_pairs() -> List[Tuple[str, str]]:
    pairs = []
    for feature_set in FEATURE_SETS:
        pairs.append(("logistic", feature_set))
        pairs.append(("tree_depth2", feature_set))
    pairs.append(("structured_rule", "structured_gap_then_frequency"))
    return pairs


def evaluate_all(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
    *,
    folds: int,
    blocked_bands: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []
    pairs = model_feature_pairs()

    split_specs: List[Tuple[str, str, List[Tuple[np.ndarray, np.ndarray]]]] = [
        ("random_stratified", f"{folds}_fold", stratified_kfold_indices(labels, folds, seed))
    ]

    frequency_folds, frequency_skipped = unique_value_folds(rows, labels, "frequency_scale")
    split_specs.append(("blocked_by_frequency_scale", "leave_one_frequency", frequency_folds))
    skipped.extend({"split": "blocked_by_frequency_scale", **item} for item in frequency_skipped)

    colloc_folds, colloc_skipped = quantile_band_folds(
        rows, labels, "log_num_colloc", blocked_bands
    )
    split_specs.append(("blocked_by_num_colloc", f"{blocked_bands}_bands", colloc_folds))
    skipped.extend({"split": "blocked_by_num_colloc", **item} for item in colloc_skipped)

    gap_folds, gap_skipped = quantile_band_folds(
        rows, labels, "effective_resolution_gap", blocked_bands
    )
    split_specs.append(("blocked_by_resolution_gap", f"{blocked_bands}_bands", gap_folds))
    skipped.extend({"split": "blocked_by_resolution_gap", **item} for item in gap_skipped)

    transfer_specs, transfer_skipped = dimension_transfer_folds(rows, labels)
    split_specs.extend(("dimension_transfer", name, transfer_folds) for name, transfer_folds in transfer_specs)
    skipped.extend({"split": "dimension_transfer", **item} for item in transfer_skipped)

    for split, detail, split_folds in split_specs:
        for model_type, feature_set in pairs:
            result = evaluate_folds(
                rows,
                labels,
                split_folds,
                split=split,
                split_detail=detail,
                model_type=model_type,
                feature_set=feature_set,
            )
            if result is not None:
                results.append(result)

    return results, skipped


def subset_train_indices(train_idx: np.ndarray, labels: np.ndarray, size: int, seed: int) -> np.ndarray:
    if size >= len(train_idx):
        return train_idx
    rng = np.random.default_rng(seed)
    train_labels = labels[train_idx]
    selected = []
    classes = sorted(set(train_labels.tolist()))
    per_class = {cls: max(1, size // len(classes)) for cls in classes}
    while sum(per_class.values()) < size:
        for cls in classes:
            if sum(per_class.values()) >= size:
                break
            per_class[cls] += 1
    for cls in classes:
        candidates = train_idx[train_labels == cls].copy()
        rng.shuffle(candidates)
        selected.extend(candidates[: min(len(candidates), per_class[cls])].tolist())
    if len(selected) > size:
        rng.shuffle(selected)
        selected = selected[:size]
    return np.array(sorted(selected), dtype=int)


def few_shot_curve(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
    *,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> List[Dict[str, Any]]:
    configs = [
        ("logistic", "raw_scales"),
        ("logistic", "normalized_full"),
        ("logistic", "gap_only"),
        ("structured_rule", "structured_gap_then_frequency"),
    ]
    sizes = [8, 16, 32, 64, 128, len(rows)]
    out = []
    for model_type, feature_set in configs:
        for size in sizes:
            scores = []
            cm_total = np.zeros((2, 2), dtype=int)
            for fold_idx, (train_idx, test_idx) in enumerate(folds):
                sub_train = subset_train_indices(train_idx, labels, size, seed + size * 31 + fold_idx)
                if not valid_split(sub_train, test_idx, labels):
                    continue
                pred = fit_predict(
                    [rows[int(i)] for i in sub_train],
                    [rows[int(i)] for i in test_idx],
                    labels[sub_train],
                    model_type=model_type,
                    feature_set=feature_set,
                )
                y_test = labels[test_idx]
                scores.append(balanced_accuracy(y_test, pred))
                cm_total += confusion_matrix(y_test, pred)
            if scores:
                out.append(
                    {
                        "model_type": model_type,
                        "feature_set": feature_set,
                        "sample_size": "full" if size >= len(rows) else int(size),
                        "effective_sample_size": int(min(size, len(rows))),
                        "balanced_accuracy_mean": float(np.mean(scores)),
                        "balanced_accuracy_std": float(np.std(scores)),
                        "confusion_matrix": cm_total.tolist(),
                    }
                )
    return out


def summarize_labels(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    counts = Counter(str(row["oracle_label"]) for row in rows)
    binary_rows = [row for row in rows if row["oracle_label"] in LABEL_TO_INT]
    return {
        "total_rows": len(rows),
        "label_counts": dict(sorted(counts.items())),
        "binary_rows": len(binary_rows),
        "excluded_rows": len(rows) - len(binary_rows),
        "binary_label_counts": dict(
            sorted(Counter(str(row["oracle_label"]) for row in binary_rows).items())
        ),
        "min_improvement_dex": MIN_IMPROVEMENT_DEX,
        "ambiguity_margin_dex": AMBIGUITY_MARGIN_DEX,
    }


def best_by(
    results: Sequence[Dict[str, Any]],
    *,
    split: str,
    split_detail: Optional[str] = None,
) -> Optional[Dict[str, Any]]:
    rows = [row for row in results if row["split"] == split]
    if split_detail is not None:
        rows = [row for row in rows if row["split_detail"] == split_detail]
    if not rows:
        return None
    return max(rows, key=lambda r: r["balanced_accuracy_mean"])


def result_by(
    results: Sequence[Dict[str, Any]],
    *,
    split: str,
    split_detail: str,
    model_type: str,
    feature_set: str,
) -> Optional[Dict[str, Any]]:
    for row in results:
        if (
            row["split"] == split
            and row["split_detail"] == split_detail
            and row["model_type"] == model_type
            and row["feature_set"] == feature_set
        ):
            return row
    return None


def generate_report(
    label_summary: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
    skipped: Sequence[Dict[str, Any]],
    few_shot: Sequence[Dict[str, Any]],
) -> str:
    lines = [
        "# Poisson Oracle Diagnostics V1",
        "",
        "## Data And Labels",
        f"- Total config rows: `{label_summary['total_rows']}`",
        f"- Binary actionable rows: `{label_summary['binary_rows']}`",
        f"- Excluded rows: `{label_summary['excluded_rows']}`",
        f"- Label counts: `{label_summary['label_counts']}`",
        "",
        "Oracle labels compare log-error room for improvement from increasing collocation versus reducing frequency.",
        "",
        "## Main Results",
    ]
    for split, detail in [
        ("random_stratified", "5_fold"),
        ("dimension_transfer", "train_1d_test_2d"),
        ("dimension_transfer", "train_1d_test_3d"),
        ("dimension_transfer", "train_2d_test_3d"),
        ("dimension_transfer", "train_1d2d_test_3d"),
        ("blocked_by_frequency_scale", "leave_one_frequency"),
        ("blocked_by_num_colloc", "4_bands"),
        ("blocked_by_resolution_gap", "4_bands"),
    ]:
        best = best_by(results, split=split, split_detail=detail)
        if best is None:
            lines.append(f"- `{split}/{detail}`: skipped or unavailable.")
            continue
        lines.append(
            f"- `{split}/{detail}`: best `{best['model_type']} + {best['feature_set']}` "
            f"balanced accuracy `{best['balanced_accuracy_mean']:.3f}` "
            f"(std `{best['balanced_accuracy_std']:.3f}`, folds `{best['fold_count']}`)."
        )

    random_best = best_by(results, split="random_stratified", split_detail="5_fold")
    transfer_best = best_by(results, split="dimension_transfer", split_detail="train_1d2d_test_3d")

    lines.extend(["", "## Interpretation"])
    if random_best:
        lines.append(
            f"- Within-grid oracle labels are predictable above random baseline; best random-CV balanced accuracy is `{random_best['balanced_accuracy_mean']:.3f}`."
        )
    if transfer_best:
        lines.append(
            f"- For the key `1D+2D -> 3D` transfer, the best balanced accuracy is `{transfer_best['balanced_accuracy_mean']:.3f}`."
        )
    structured = [
        row
        for row in results
        if row["model_type"] == "structured_rule" and row["split"] == "random_stratified"
    ]
    if structured:
        best_structured = max(structured, key=lambda r: r["balanced_accuracy_mean"])
        lines.append(
            f"- The structured rule baseline reaches random-CV balanced accuracy `{best_structured['balanced_accuracy_mean']:.3f}`."
        )

    lines.extend(["", "## Feature Snapshot"])
    snapshot_specs = [
        ("random_stratified", "5_fold", "logistic", "raw_scales"),
        ("random_stratified", "5_fold", "logistic", "normalized_full"),
        ("random_stratified", "5_fold", "structured_rule", "structured_gap_then_frequency"),
        ("dimension_transfer", "train_1d2d_test_3d", "logistic", "gap_only"),
        ("dimension_transfer", "train_1d2d_test_3d", "structured_rule", "structured_gap_then_frequency"),
    ]
    for split, detail, model, feature in snapshot_specs:
        row = result_by(
            results,
            split=split,
            split_detail=detail,
            model_type=model,
            feature_set=feature,
        )
        if row is not None:
            lines.append(
                f"- `{split}/{detail}` with `{model} + {feature}`: "
                f"balanced accuracy `{row['balanced_accuracy_mean']:.3f}`."
            )

    if skipped:
        lines.extend(
            [
                "",
                "## Skipped Splits",
                f"- Skipped split entries: `{len(skipped)}`. These are recorded in the JSON with class-coverage reasons.",
            ]
        )

    lines.extend(
        [
            "",
            "## Caveat",
            "- This V1 oracle task does not define `good / underfitting / overfitting` regimes.",
            "- It tests an actionable binary decision induced by the existing sweep: increase collocation budget vs reduce frequency-side difficulty.",
            "- The oracle label is generated from reachable grid directions, so high raw-scale performance is expected and should not be over-claimed as a universal theory.",
            "- The most useful interpretation is whether simpler normalized or structured descriptors retain signal under blocked and dimension-transfer splits.",
        ]
    )
    return "\n".join(lines) + "\n"


def write_case_studies(rows: Sequence[Dict[str, Any]], path: Path, n: int = 6) -> None:
    lines = ["# Poisson Oracle Case Studies V1", ""]
    for label in ["increase_colloc", "reduce_frequency"]:
        subset = [row for row in rows if row["oracle_label"] == label]
        subset = sorted(
            subset,
            key=lambda row: abs(float(row["RFI_colloc"]) - float(row["RFI_frequency"])),
            reverse=True,
        )[:n]
        lines.extend([f"## {label}", ""])
        for row in subset:
            lines.append(
                "- "
                f"dim={row['dimension']}, freq={row['frequency_scale']}, N={row['num_colloc']}, "
                f"log_error={row['current_log_error']:.3f}, "
                f"RFI_colloc={row['RFI_colloc']:.3f}, "
                f"RFI_frequency={row['RFI_frequency']:.3f}, "
                f"gap={row['effective_resolution_gap']:.3f}"
            )
        lines.append("")
    path.write_text("\n".join(lines), encoding="utf-8")


def svg_text(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_label_scatter(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    width, height = 840, 520
    ml, mr, mt, mb = 80, 30, 45, 70
    xs = np.array([float(row["effective_resolution_gap"]) for row in rows], dtype=float)
    ys = np.array([float(row["current_log_error"]) for row in rows], dtype=float)
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())

    def sx(x: float) -> float:
        return ml + (x - x_min) / (x_max - x_min) * (width - ml - mr)

    def sy(y: float) -> float:
        return height - mb - (y - y_min) / (y_max - y_min) * (height - mt - mb)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-family="Arial" font-size="18">Poisson oracle labels</text>',
        f'<line x1="{ml}" y1="{height-mb}" x2="{width-mr}" y2="{height-mb}" stroke="#222"/>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{height-mb}" stroke="#222"/>',
        f'<text x="{width/2}" y="{height-24}" text-anchor="middle" font-family="Arial" font-size="13">effective_resolution_gap</text>',
        f'<text x="24" y="{height/2}" transform="rotate(-90 24 {height/2})" text-anchor="middle" font-family="Arial" font-size="13">log10(test_error)</text>',
    ]
    for row in rows:
        label = str(row["oracle_label"])
        x = sx(float(row["effective_resolution_gap"]))
        y = sy(float(row["current_log_error"]))
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="4.5" fill="{SVG_COLORS.get(label, "#999")}" fill-opacity="0.78">'
            f'<title>{svg_text(label)} dim={row["dimension"]} freq={row["frequency_scale"]} N={row["num_colloc"]}</title></circle>'
        )
    legend_x, legend_y = width - 190, 60
    for i, label in enumerate(["increase_colloc", "reduce_frequency", "near_optimal", "ambiguous"]):
        y = legend_y + i * 22
        parts.append(f'<circle cx="{legend_x}" cy="{y}" r="6" fill="{SVG_COLORS[label]}"/>')
        parts.append(f'<text x="{legend_x+14}" y="{y+4}" font-family="Arial" font-size="12">{label}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def write_accuracy_svg(results: Sequence[Dict[str, Any]], path: Path) -> None:
    selected = []
    for split, detail in [
        ("random_stratified", "5_fold"),
        ("blocked_by_frequency_scale", "leave_one_frequency"),
        ("blocked_by_num_colloc", "4_bands"),
        ("blocked_by_resolution_gap", "4_bands"),
        ("dimension_transfer", "train_1d2d_test_3d"),
    ]:
        for row in results:
            if row["split"] == split and row["split_detail"] == detail:
                selected.append(row)
    if not selected:
        path.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>\n', encoding="utf-8")
        return
    width, height = 1080, 560
    ml, mr, mt, mb = 80, 30, 45, 150
    bar_w = max(8, (width - ml - mr) / len(selected) * 0.72)

    def sy(value: float) -> float:
        return height - mb - value * (height - mt - mb)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-family="Arial" font-size="18">Poisson oracle balanced accuracy</text>',
        f'<line x1="{ml}" y1="{height-mb}" x2="{width-mr}" y2="{height-mb}" stroke="#222"/>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{height-mb}" stroke="#222"/>',
        f'<text x="24" y="{height/2}" transform="rotate(-90 24 {height/2})" text-anchor="middle" font-family="Arial" font-size="13">balanced accuracy</text>',
    ]
    for tick in np.linspace(0, 1, 6):
        y = sy(float(tick))
        parts.append(f'<line x1="{ml-5}" y1="{y:.1f}" x2="{ml}" y2="{y:.1f}" stroke="#222"/>')
        parts.append(f'<text x="{ml-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:.1f}</text>')
    step = (width - ml - mr) / len(selected)
    for idx, row in enumerate(selected):
        x = ml + idx * step + (step - bar_w) / 2.0
        value = float(row["balanced_accuracy_mean"])
        y = sy(value)
        h = height - mb - y
        color = SVG_COLORS.get(row["model_type"], "#777")
        label = f'{row["split_detail"]}/{row["model_type"]}/{row["feature_set"]}'
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{color}"><title>{svg_text(label)}: {value:.3f}</title></rect>'
        )
        parts.append(
            f'<text x="{x + bar_w/2:.1f}" y="{height-mb+13}" text-anchor="end" transform="rotate(-60 {x + bar_w/2:.1f} {height-mb+13})" font-family="Arial" font-size="9">{svg_text(label)}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    config_rows = load_config_rows(args.input_csv)
    oracle_rows = compute_oracle_rows(
        config_rows,
        min_improvement_dex=args.min_improvement_dex,
        ambiguity_margin_dex=args.ambiguity_margin_dex,
    )
    binary_rows, labels = binary_rows_and_labels(oracle_rows)
    if len(set(labels.tolist())) < 2:
        raise SystemExit("Oracle labels do not contain both binary classes.")

    random_folds = stratified_kfold_indices(labels, args.folds, args.seed)
    results, skipped = evaluate_all(
        binary_rows,
        labels,
        folds=args.folds,
        blocked_bands=args.blocked_bands,
        seed=args.seed,
    )
    few_shot = few_shot_curve(binary_rows, labels, folds=random_folds, seed=args.seed)
    label_summary = summarize_labels(oracle_rows)
    label_summary["min_improvement_dex"] = args.min_improvement_dex
    label_summary["ambiguity_margin_dex"] = args.ambiguity_margin_dex
    label_summary["binary_feature_rows"] = len(binary_rows)

    label_fields = [
        "dimension",
        "frequency_scale",
        "num_colloc",
        "optimizer",
        "num_epochs",
        "seeds",
        "seed_count",
        "target_mean",
        "target_std",
        "log_target_mean",
        "log_target_std",
        "training_loss_mean",
        "log_frequency_scale",
        "log_num_colloc",
        "effective_resolution_gap",
        "current_log_error",
        "best_colloc_log_error",
        "best_frequency_log_error",
        "best_colloc_error",
        "best_frequency_error",
        "RFI_colloc",
        "RFI_frequency",
        "reachable_colloc_count",
        "reachable_frequency_count",
        "oracle_label",
        "binary_label",
        "exclusion_reason",
        "min_improvement_dex",
        "ambiguity_margin_dex",
    ]
    write_csv(args.output_dir / "poisson_oracle_label_table_v1.csv", oracle_rows, label_fields)
    write_json(
        args.output_dir / "poisson_oracle_results_v1.json",
        {
            "input_csv": args.input_csv.as_posix(),
            "label_summary": label_summary,
            "feature_sets": FEATURE_SETS,
            "structured_features": STRUCTURED_FEATURES,
            "results": results,
            "few_shot": few_shot,
            "skipped_splits": skipped,
        },
    )
    (args.output_dir / "poisson_oracle_report_v1.md").write_text(
        generate_report(label_summary, results, skipped, few_shot),
        encoding="utf-8",
    )
    write_case_studies(oracle_rows, args.output_dir / "poisson_oracle_case_studies_v1.md")
    write_label_scatter(oracle_rows, args.output_dir / "poisson_oracle_label_scatter_v1.svg")
    write_accuracy_svg(results, args.output_dir / "poisson_oracle_accuracy_v1.svg")

    print(f"Wrote {args.output_dir / 'poisson_oracle_label_table_v1.csv'}")
    print(f"Wrote {args.output_dir / 'poisson_oracle_results_v1.json'}")
    print(f"Wrote {args.output_dir / 'poisson_oracle_report_v1.md'}")
    print(f"Label counts: {label_summary['label_counts']}")
    print(f"Binary rows: {label_summary['binary_rows']}")


if __name__ == "__main__":
    main()
