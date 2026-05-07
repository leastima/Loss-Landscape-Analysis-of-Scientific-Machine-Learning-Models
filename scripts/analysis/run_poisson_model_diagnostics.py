#!/usr/bin/env python3
"""Run seed-level Poisson post-hoc model diagnostics."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.poisson_model_diagnostics_lib import (
    DEFAULT_OUTPUT_DIR,
    INVENTORY_FIELDNAMES,
    density_summary_features,
    deterministic_interior_probe_points,
    device_from_arg,
    linear_cka,
    load_inventory_csv,
    load_pinn_model,
    penultimate_hidden_activations,
    safe_log10,
    write_csv,
    write_json,
)


DEFAULT_INVENTORY_CSV = DEFAULT_OUTPUT_DIR / "poisson_model_inventory_v1.csv"

LABEL_TO_INT = {"reduce_frequency": 0, "increase_colloc": 1}
INT_TO_LABEL = {0: "reduce_frequency", 1: "increase_colloc"}

HESSIAN_FEATURES = [
    "log_hessian_trace",
    "log_hessian_top_eigenvalue",
    "log_trace_minus_log_top",
    "density_log_eigen_mean",
    "density_log_eigen_std",
    "density_upper_tail_mass_fraction",
]

CKA_FEATURES = [
    "cka_mean_to_increase",
    "cka_min_to_increase",
    "cka_max_to_increase",
    "cka_mean_to_reduce",
    "cka_min_to_reduce",
    "cka_max_to_reduce",
    "cka_class_margin",
]

FEATURE_SETS = {
    "config_raw_only": [
        "dimension",
        "log_frequency_scale",
        "log_num_colloc",
        "effective_resolution_gap",
    ],
    "model_hessian_only": HESSIAN_FEATURES,
    "model_cka_only": CKA_FEATURES,
    "model_combined": HESSIAN_FEATURES + CKA_FEATURES,
    "config_raw_plus_model": [
        "dimension",
        "log_frequency_scale",
        "log_num_colloc",
        "effective_resolution_gap",
    ]
    + HESSIAN_FEATURES
    + CKA_FEATURES,
}

SVG_COLORS = {
    "config_raw_only": "#4c78a8",
    "model_hessian_only": "#59a14f",
    "model_cka_only": "#f28e2b",
    "model_combined": "#e15759",
    "config_raw_plus_model": "#7f3c8d",
    "logistic": "#4c78a8",
    "tree_depth2": "#59a14f",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-csv", type=Path, default=DEFAULT_INVENTORY_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--probe-points", type=int, default=4096)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--blocked-bands", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def binary_rows_and_labels(rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    filtered = [row for row in rows if row.get("binary_label") in LABEL_TO_INT]
    labels = np.array([LABEL_TO_INT[str(row["binary_label"])] for row in filtered], dtype=int)
    return filtered, labels


def choose_low_mid_high(items: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if len(items) <= 3:
        return list(items)
    indices = [0, len(items) // 2, len(items) - 1]
    chosen: List[Dict[str, Any]] = []
    seen = set()
    for idx in indices:
        if idx not in seen:
            seen.add(idx)
            chosen.append(items[idx])
    return chosen


def select_anchor_rows(binary_rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_config: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in binary_rows:
        by_config[str(row["config_id"])].append(row)

    config_reps: Dict[Tuple[int, str], List[Dict[str, Any]]] = defaultdict(list)
    for config_id, rows in by_config.items():
        rep = rows[0]
        key = (int(rep["dimension"]), str(rep["binary_label"]))
        config_reps[key].append(rep)

    anchors: List[Dict[str, Any]] = []
    for (dimension, label), reps in sorted(config_reps.items()):
        ordered = sorted(reps, key=lambda row: float(row["effective_resolution_gap"]))
        selected_configs = choose_low_mid_high(ordered)
        for rank, config_row in enumerate(selected_configs):
            candidates = by_config[str(config_row["config_id"])]
            best_seed = min(
                candidates,
                key=lambda row: abs(safe_log10(row["test_error"]) - float(config_row["log_target_mean"])),
            )
            anchor = dict(best_seed)
            anchor.update(
                {
                    "anchor_rank": rank,
                    "anchor_rank_name": ["low", "mid", "high"][min(rank, 2)],
                }
            )
            anchors.append(anchor)
    return anchors


def compute_density_and_hessian_features(rows: Sequence[Dict[str, Any]]) -> None:
    for row in rows:
        row["log_hessian_trace"] = safe_log10(row.get("hessian_trace"))
        row["log_hessian_top_eigenvalue"] = safe_log10(row.get("hessian_top_eigenvalue"))
        row["log_trace_minus_log_top"] = row["log_hessian_trace"] - row["log_hessian_top_eigenvalue"]
        row.update(density_summary_features(Path(str(row["density_path"]))))


def compute_dimension_embeddings(
    rows: Sequence[Dict[str, Any]],
    *,
    device: torch.device,
    probe_points: int,
) -> Dict[int, Dict[int, np.ndarray]]:
    by_dim: Dict[int, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_dim[int(row["dimension"])].append((idx, row))

    embeddings: Dict[int, Dict[int, np.ndarray]] = {}
    for dimension, dim_rows in sorted(by_dim.items()):
        probe = deterministic_interior_probe_points(dim=dimension, num_points=probe_points, domain_length=1.0)
        probe_tensor = torch.tensor(probe, dtype=torch.float32, device=device)
        dim_embeddings: Dict[int, np.ndarray] = {}
        for count, (idx, row) in enumerate(dim_rows, start=1):
            model = load_pinn_model(Path(str(row["model_path"])), device)
            with torch.no_grad():
                hidden = penultimate_hidden_activations(model, probe_tensor).detach().cpu().numpy().astype(np.float32)
            dim_embeddings[idx] = hidden
            if count % 32 == 0 or count == len(dim_rows):
                print(f"[embeddings] dim={dimension} processed {count}/{len(dim_rows)}")
        embeddings[dimension] = dim_embeddings
    return embeddings


def add_global_cka_features(
    rows: Sequence[Dict[str, Any]],
    anchors: Sequence[Dict[str, Any]],
    embeddings: Dict[int, Dict[int, np.ndarray]],
) -> List[Dict[str, Any]]:
    row_index_by_identity = {
        (
            str(row["config_id"]),
            int(row["seed"]),
            str(row["model_path"]),
        ): idx
        for idx, row in enumerate(rows)
    }
    anchor_indices: Dict[int, Dict[str, List[int]]] = defaultdict(lambda: defaultdict(list))
    for anchor in anchors:
        idx = row_index_by_identity[(str(anchor["config_id"]), int(anchor["seed"]), str(anchor["model_path"]))]
        anchor_indices[int(anchor["dimension"])][str(anchor["binary_label"])].append(idx)

    for idx, row in enumerate(rows):
        dim = int(row["dimension"])
        source = embeddings[dim][idx]
        by_label_scores: Dict[str, List[float]] = {}
        for label in ["increase_colloc", "reduce_frequency"]:
            scores = [linear_cka(source, embeddings[dim][anchor_idx]) for anchor_idx in anchor_indices[dim][label]]
            by_label_scores[label] = scores
        inc = by_label_scores["increase_colloc"]
        red = by_label_scores["reduce_frequency"]
        row["cka_mean_to_increase"] = float(np.mean(inc))
        row["cka_min_to_increase"] = float(np.min(inc))
        row["cka_max_to_increase"] = float(np.max(inc))
        row["cka_mean_to_reduce"] = float(np.mean(red))
        row["cka_min_to_reduce"] = float(np.min(red))
        row["cka_max_to_reduce"] = float(np.max(red))
        row["cka_class_margin"] = row["cka_mean_to_increase"] - row["cka_mean_to_reduce"]
    return rows


def feature_table_fieldnames(rows: Sequence[Dict[str, Any]]) -> List[str]:
    extras = [
        "log_hessian_trace",
        "log_hessian_top_eigenvalue",
        "log_trace_minus_log_top",
        "density_log_eigen_mean",
        "density_log_eigen_std",
        "density_upper_tail_mass_fraction",
        "cka_mean_to_increase",
        "cka_min_to_increase",
        "cka_max_to_increase",
        "cka_mean_to_reduce",
        "cka_min_to_reduce",
        "cka_max_to_reduce",
        "cka_class_margin",
    ]
    return list(INVENTORY_FIELDNAMES) + extras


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
    *,
    min_samples_leaf: int,
) -> Tuple[Optional[int], Optional[float], float]:
    parent = gini(y)
    best_feature = None
    best_threshold = None
    best_gain = 0.0
    for feature_idx in range(x.shape[1]):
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
) -> TreeNode:
    prediction = majority(y)
    if max_depth <= 0 or len(np.unique(y)) == 1 or len(y) < 2 * min_samples_leaf:
        return TreeNode(prediction=prediction)
    feature_idx, threshold, gain = best_split(x, y, min_samples_leaf=min_samples_leaf)
    if feature_idx is None or threshold is None or gain <= 1e-12:
        return TreeNode(prediction=prediction)
    left = x[:, feature_idx] <= threshold
    right = ~left
    return TreeNode(
        prediction=prediction,
        feature_index=feature_idx,
        threshold=threshold,
        left=fit_tree(x[left], y[left], max_depth=max_depth - 1, min_samples_leaf=min_samples_leaf),
        right=fit_tree(x[right], y[right], max_depth=max_depth - 1, min_samples_leaf=min_samples_leaf),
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


def class_counts(labels: np.ndarray) -> Dict[str, int]:
    counts = Counter(int(x) for x in labels.tolist())
    return {INT_TO_LABEL[key]: int(counts.get(key, 0)) for key in [0, 1]}


def fit_predict(
    train_rows: Sequence[Dict[str, Any]],
    test_rows: Sequence[Dict[str, Any]],
    y_train: np.ndarray,
    *,
    model_type: str,
    feature_set: str,
) -> np.ndarray:
    features = FEATURE_SETS[feature_set]
    x_train, mean, scale = build_design_matrix(train_rows, features)
    x_test, _, _ = build_design_matrix(test_rows, features, mean=mean, scale=scale)
    if model_type == "logistic":
        return fit_logistic(x_train, y_train).predict(x_test)
    if model_type == "tree_depth2":
        return predict_tree(fit_tree(x_train, y_train, max_depth=2), x_test)
    raise ValueError(f"Unknown model_type={model_type}")


def valid_split(train_idx: np.ndarray, test_idx: np.ndarray, labels: np.ndarray) -> bool:
    return (
        len(train_idx) > 0
        and len(test_idx) > 0
        and len(set(labels[train_idx].tolist())) == 2
        and len(set(labels[test_idx].tolist())) == 2
    )


def group_data(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
) -> Tuple[List[Dict[str, Any]], Dict[str, List[int]]]:
    group_to_rows: Dict[str, List[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        group_to_rows[str(row["config_id"])].append(idx)
    groups = []
    for config_id, idxs in sorted(group_to_rows.items()):
        rep = rows[idxs[0]]
        group_labels = {int(labels[idx]) for idx in idxs}
        if len(group_labels) != 1:
            raise ValueError(f"Group {config_id} does not have a single binary label.")
        groups.append(
            {
                "config_id": config_id,
                "label": int(next(iter(group_labels))),
                "dimension": int(rep["dimension"]),
                "frequency_scale": float(rep["frequency_scale"]),
                "log_num_colloc": float(rep["log_num_colloc"]),
                "effective_resolution_gap": float(rep["effective_resolution_gap"]),
            }
        )
    return groups, group_to_rows


def expand_group_fold(
    train_groups: Sequence[str],
    test_groups: Sequence[str],
    group_to_rows: Dict[str, List[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    train_idx = np.array(sorted(idx for group in train_groups for idx in group_to_rows[group]), dtype=int)
    test_idx = np.array(sorted(idx for group in test_groups for idx in group_to_rows[group]), dtype=int)
    return train_idx, test_idx


def grouped_stratified_kfold(
    groups: Sequence[Dict[str, Any]],
    group_to_rows: Dict[str, List[int]],
    *,
    n_splits: int,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    by_class: Dict[int, List[str]] = defaultdict(list)
    for group in groups:
        by_class[int(group["label"])].append(str(group["config_id"]))
    n_splits = max(2, min(n_splits, min(len(v) for v in by_class.values())))
    fold_buckets: List[List[str]] = [[] for _ in range(n_splits)]
    for config_ids in by_class.values():
        config_ids = list(config_ids)
        rng.shuffle(config_ids)
        for fold_idx, split in enumerate(np.array_split(np.array(config_ids, dtype=object), n_splits)):
            fold_buckets[fold_idx].extend(split.tolist())
    all_groups = [str(group["config_id"]) for group in groups]
    folds = []
    for test_groups in fold_buckets:
        train_groups = [group for group in all_groups if group not in set(test_groups)]
        folds.append(expand_group_fold(train_groups, test_groups, group_to_rows))
    return folds


def grouped_unique_value_folds(
    groups: Sequence[Dict[str, Any]],
    group_to_rows: Dict[str, List[int]],
    labels: np.ndarray,
    column: str,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
    values = sorted({group[column] for group in groups})
    folds = []
    skipped = []
    for value in values:
        test_groups = [str(group["config_id"]) for group in groups if group[column] == value]
        train_groups = [str(group["config_id"]) for group in groups if group[column] != value]
        train_idx, test_idx = expand_group_fold(train_groups, test_groups, group_to_rows)
        if valid_split(train_idx, test_idx, labels):
            folds.append((train_idx, test_idx))
        else:
            skipped.append(
                {
                    "held_out": value,
                    "train_group_count": len(train_groups),
                    "test_group_count": len(test_groups),
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "train_class_counts": class_counts(labels[train_idx]),
                    "test_class_counts": class_counts(labels[test_idx]),
                    "reason": "insufficient_binary_class_coverage",
                }
            )
    return folds, skipped


def grouped_quantile_band_folds(
    groups: Sequence[Dict[str, Any]],
    group_to_rows: Dict[str, List[int]],
    labels: np.ndarray,
    *,
    column: str,
    n_bands: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
    unique = np.array(sorted({float(group[column]) for group in groups}), dtype=float)
    bands = [band for band in np.array_split(unique, min(n_bands, len(unique))) if len(band) > 0]
    folds = []
    skipped = []
    for band_idx, band in enumerate(bands):
        band_set = {float(x) for x in band.tolist()}
        test_groups = [str(group["config_id"]) for group in groups if float(group[column]) in band_set]
        train_groups = [str(group["config_id"]) for group in groups if float(group[column]) not in band_set]
        train_idx, test_idx = expand_group_fold(train_groups, test_groups, group_to_rows)
        if valid_split(train_idx, test_idx, labels):
            folds.append((train_idx, test_idx))
        else:
            skipped.append(
                {
                    "band_index": band_idx,
                    "min_value": float(np.min(band)),
                    "max_value": float(np.max(band)),
                    "train_group_count": len(train_groups),
                    "test_group_count": len(test_groups),
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "train_class_counts": class_counts(labels[train_idx]),
                    "test_class_counts": class_counts(labels[test_idx]),
                    "reason": "insufficient_binary_class_coverage",
                }
            )
    return folds, skipped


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
        pred = fit_predict(train_rows, test_rows, y_train, model_type=model_type, feature_set=feature_set)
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
        "feature_columns": FEATURE_SETS[feature_set],
        "fold_count": len(scores),
        "balanced_accuracy_mean": float(np.mean(scores)),
        "balanced_accuracy_std": float(np.std(scores)),
        "balanced_accuracy_per_fold": [float(x) for x in scores],
        "confusion_matrix": cm_total.tolist(),
        "per_class_metrics": per_class_metrics(cm_total),
        "folds": fold_summaries,
    }


def evaluate_all(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
    *,
    folds: int,
    blocked_bands: int,
    seed: int,
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    groups, group_to_rows = group_data(rows, labels)
    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    split_specs: List[Tuple[str, str, List[Tuple[np.ndarray, np.ndarray]]]] = [
        (
            "grouped_random_stratified",
            f"{folds}_fold",
            grouped_stratified_kfold(groups, group_to_rows, n_splits=folds, seed=seed),
        )
    ]

    frequency_folds, frequency_skipped = grouped_unique_value_folds(
        groups, group_to_rows, labels, "frequency_scale"
    )
    split_specs.append(("grouped_blocked_by_frequency", "leave_one_frequency", frequency_folds))
    skipped.extend({"split": "grouped_blocked_by_frequency", **item} for item in frequency_skipped)

    colloc_folds, colloc_skipped = grouped_quantile_band_folds(
        groups, group_to_rows, labels, column="log_num_colloc", n_bands=blocked_bands
    )
    split_specs.append(("grouped_blocked_by_num_colloc", f"{blocked_bands}_bands", colloc_folds))
    skipped.extend({"split": "grouped_blocked_by_num_colloc", **item} for item in colloc_skipped)

    gap_folds, gap_skipped = grouped_quantile_band_folds(
        groups, group_to_rows, labels, column="effective_resolution_gap", n_bands=blocked_bands
    )
    split_specs.append(("grouped_blocked_by_resolution_gap", f"{blocked_bands}_bands", gap_folds))
    skipped.extend({"split": "grouped_blocked_by_resolution_gap", **item} for item in gap_skipped)

    for split, detail, split_folds in split_specs:
        for model_type in ["logistic", "tree_depth2"]:
            for feature_set in FEATURE_SETS:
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


def best_by(
    results: Sequence[Dict[str, Any]],
    *,
    split: str,
    split_detail: str,
) -> Optional[Dict[str, Any]]:
    subset = [row for row in results if row["split"] == split and row["split_detail"] == split_detail]
    if not subset:
        return None
    return max(subset, key=lambda row: row["balanced_accuracy_mean"])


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
    rows: Sequence[Dict[str, Any]],
    binary_rows: Sequence[Dict[str, Any]],
    anchors: Sequence[Dict[str, Any]],
    results: Sequence[Dict[str, Any]],
    skipped: Sequence[Dict[str, Any]],
) -> str:
    label_counts = Counter(str(row["oracle_label"]) for row in rows)
    binary_counts = Counter(str(row["binary_label"]) for row in binary_rows)
    lines = [
        "# Poisson Post-Hoc Model Diagnostics V1",
        "",
        "## Data",
        f"- Seed-level model rows: `{len(rows)}`",
        f"- Unique configs: `{len({str(row['config_id']) for row in rows})}`",
        f"- Clear binary rows: `{len(binary_rows)}`",
        f"- Clear binary configs: `{len({str(row['config_id']) for row in binary_rows})}`",
        f"- Label counts (all rows): `{dict(sorted(label_counts.items()))}`",
        f"- Label counts (binary rows): `{dict(sorted(binary_counts.items()))}`",
        f"- Global anchor count: `{len(anchors)}`",
        "",
        "## Task",
        "- Each sample is one trained final Poisson model `(dimension, frequency_scale, num_colloc, seed)`.",
        "- The target is the inherited config-level oracle action label: `increase_colloc` vs `reduce_frequency`.",
        "- Splits are grouped by config, so the 3 seed models of the same config are never split across train and test.",
        "",
        "## Main Results",
    ]
    for split, detail in [
        ("grouped_random_stratified", "5_fold"),
        ("grouped_blocked_by_frequency", "leave_one_frequency"),
        ("grouped_blocked_by_num_colloc", "4_bands"),
        ("grouped_blocked_by_resolution_gap", "4_bands"),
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

    lines.extend(["", "## Baseline Comparison"])
    for split, detail in [
        ("grouped_random_stratified", "5_fold"),
        ("grouped_blocked_by_frequency", "leave_one_frequency"),
        ("grouped_blocked_by_num_colloc", "4_bands"),
        ("grouped_blocked_by_resolution_gap", "4_bands"),
    ]:
        raw = result_by(results, split=split, split_detail=detail, model_type="logistic", feature_set="config_raw_only")
        hessian = result_by(results, split=split, split_detail=detail, model_type="logistic", feature_set="model_hessian_only")
        cka = result_by(results, split=split, split_detail=detail, model_type="logistic", feature_set="model_cka_only")
        plus = result_by(results, split=split, split_detail=detail, model_type="logistic", feature_set="config_raw_plus_model")
        if raw is None:
            continue
        lines.append(
            f"- `{split}/{detail}` logistic: raw `{raw['balanced_accuracy_mean']:.3f}`, "
            f"hessian `{hessian['balanced_accuracy_mean']:.3f}`"
            if hessian is not None
            else f"- `{split}/{detail}` logistic: raw `{raw['balanced_accuracy_mean']:.3f}`"
        )
        if cka is not None or plus is not None:
            tail = []
            if cka is not None:
                tail.append(f"cka `{cka['balanced_accuracy_mean']:.3f}`")
            if plus is not None:
                tail.append(f"raw+model `{plus['balanced_accuracy_mean']:.3f}`")
            lines[-1] += ", " + ", ".join(tail)
        lines[-1] += "."

    lines.extend(
        [
            "",
            "## Caveats",
            "- This V1 is post-hoc model diagnostics, not pre-training prediction.",
            "- The Hessian features are single-model summaries and are the cleanest trained-model diagnostics feature family in this V1.",
            "- The CKA features use a fixed same-dimension anchor bank selected from clear-label configs; they are useful as an exploratory diagnostic representation, but not a blind nested benchmark.",
            "- Because the binary oracle labels are inherited from the same sweep geometry, high performance from raw config features is expected and should not be over-claimed.",
            "- The main question is whether Hessian/CKA features add information beyond the raw config baseline under grouped splits.",
        ]
    )
    if skipped:
        lines.extend(
            [
                "",
                "## Skipped Splits",
                f"- Skipped split entries: `{len(skipped)}`. Reasons are recorded in the JSON output.",
            ]
        )
    return "\n".join(lines) + "\n"


def svg_text(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_accuracy_svg(results: Sequence[Dict[str, Any]], path: Path) -> None:
    selected = []
    for split, detail in [
        ("grouped_random_stratified", "5_fold"),
        ("grouped_blocked_by_frequency", "leave_one_frequency"),
        ("grouped_blocked_by_num_colloc", "4_bands"),
        ("grouped_blocked_by_resolution_gap", "4_bands"),
    ]:
        for feature_set in FEATURE_SETS:
            row = result_by(
                results,
                split=split,
                split_detail=detail,
                model_type="logistic",
                feature_set=feature_set,
            )
            if row is not None:
                selected.append(row)
    if not selected:
        path.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>\n', encoding="utf-8")
        return

    width, height = 1240, 620
    ml, mr, mt, mb = 90, 20, 50, 170
    step = (width - ml - mr) / len(selected)
    bar_w = max(10, step * 0.72)

    def sy(value: float) -> float:
        return height - mb - value * (height - mt - mb)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="18">Poisson model diagnostics balanced accuracy</text>',
        f'<line x1="{ml}" y1="{height-mb}" x2="{width-mr}" y2="{height-mb}" stroke="#222"/>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{height-mb}" stroke="#222"/>',
        f'<text x="28" y="{height/2}" transform="rotate(-90 28 {height/2})" text-anchor="middle" font-family="Arial" font-size="13">balanced accuracy</text>',
    ]
    for tick in np.linspace(0, 1, 6):
        y = sy(float(tick))
        parts.append(f'<line x1="{ml-6}" y1="{y:.1f}" x2="{ml}" y2="{y:.1f}" stroke="#222"/>')
        parts.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:.1f}</text>')

    for idx, row in enumerate(selected):
        x = ml + idx * step + (step - bar_w) / 2.0
        value = float(row["balanced_accuracy_mean"])
        y = sy(value)
        h = height - mb - y
        color = SVG_COLORS.get(row["feature_set"], "#777")
        label = f'{row["split_detail"]}/{row["feature_set"]}'
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{color}"><title>{svg_text(label)} {value:.3f}</title></rect>'
        )
        parts.append(
            f'<text x="{x + bar_w/2:.1f}" y="{height-mb+12}" text-anchor="end" transform="rotate(-60 {x + bar_w/2:.1f} {height-mb+12})" font-family="Arial" font-size="9">{svg_text(label)}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_inventory_csv(args.inventory_csv)
    if not rows:
        raise SystemExit(f"No rows found in {args.inventory_csv}")
    binary_rows, labels = binary_rows_and_labels(rows)
    if len(set(labels.tolist())) < 2:
        raise SystemExit("Binary rows do not contain both classes.")

    compute_density_and_hessian_features(rows)
    device = device_from_arg(args.device)
    print(f"[device] using {device}")
    embeddings = compute_dimension_embeddings(rows, device=device, probe_points=args.probe_points)

    anchors = select_anchor_rows(binary_rows)
    feature_rows = add_global_cka_features(rows, anchors, embeddings)
    feature_fieldnames = feature_table_fieldnames(feature_rows)
    write_csv(args.output_dir / "poisson_model_feature_table_v1.csv", feature_rows, feature_fieldnames)

    anchor_fields = [
        "dimension",
        "binary_label",
        "anchor_rank",
        "anchor_rank_name",
        "config_id",
        "frequency_scale",
        "num_colloc",
        "effective_resolution_gap",
        "seed",
        "test_error",
        "model_path",
    ]
    write_csv(args.output_dir / "poisson_model_anchor_cka_summary_v1.csv", anchors, anchor_fields)

    binary_feature_rows, binary_feature_labels = binary_rows_and_labels(feature_rows)
    results, skipped = evaluate_all(
        binary_feature_rows,
        binary_feature_labels,
        folds=args.folds,
        blocked_bands=args.blocked_bands,
        seed=args.seed,
    )
    payload = {
        "inventory_csv": args.inventory_csv.as_posix(),
        "row_count": len(rows),
        "binary_row_count": len(binary_feature_rows),
        "binary_label_counts": dict(sorted(Counter(str(row["binary_label"]) for row in binary_feature_rows).items())),
        "feature_sets": FEATURE_SETS,
        "results": results,
        "skipped_splits": skipped,
        "notes": [
            "Samples are seed-level final models; grouped splits keep all seeds of a config together.",
            "CKA features are based on a fixed same-dimension clear-label anchor bank and should be treated as exploratory model diagnostics features.",
        ],
    }
    write_json(args.output_dir / "poisson_model_diagnostic_results_v1.json", payload)
    (args.output_dir / "poisson_model_diagnostic_report_v1.md").write_text(
        generate_report(feature_rows, binary_feature_rows, anchors, results, skipped),
        encoding="utf-8",
    )
    write_accuracy_svg(results, args.output_dir / "poisson_model_diagnostic_accuracy_v1.svg")

    print(f"Wrote {args.output_dir / 'poisson_model_feature_table_v1.csv'}")
    print(f"Wrote {args.output_dir / 'poisson_model_anchor_cka_summary_v1.csv'}")
    print(f"Wrote {args.output_dir / 'poisson_model_diagnostic_results_v1.json'}")
    print(f"Wrote {args.output_dir / 'poisson_model_diagnostic_report_v1.md'}")
    print(f"Binary rows: {len(binary_feature_rows)}")


if __name__ == "__main__":
    main()
