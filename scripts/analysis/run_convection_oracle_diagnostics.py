#!/usr/bin/env python3
"""
Build oracle intervention labels on the convection sweep and evaluate actionable diagnostics.

This script defines two binary tasks:
  Q1: increase collocation budget vs change optimizer/phase
  Q2: increase collocation budget vs reduce parameter-side difficulty

Labels are assigned from sweep-oracle room-for-improvement (RFI) computations,
not by manual inspection.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_INPUT = Path("fig2/convection_regime_predictor_v0/convection_regime_table_v0.csv")
DEFAULT_OUTPUT_DIR = Path("fig2/pretraining_oracle_v1")
RFI_MIN_IMPROVEMENT = 0.01
RFI_RELATIVE_MARGIN = 0.05
LABEL_ORDER = {
    "increase_colloc": 1,
    "change_optimizer": 0,
    "reduce_param_difficulty": 0,
}
SVG_COLORS = {
    "logistic_raw": "#2c7fb8",
    "logistic_raw_plus_categorical": "#f28e2b",
    "standard_tree": "#59a14f",
    "structured_tree": "#d62728",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run actionable oracle diagnostics on convection sweep data.")
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT, help="Convection regime table CSV.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--folds", type=int, default=5, help="Random stratified CV folds.")
    parser.add_argument("--blocked-bands", type=int, default=4, help="Blocked holdout band count.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def load_rows(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            rows.append(
                {
                    "source": row["source"],
                    "optimizer": row["optimizer"],
                    "phase": row["phase"],
                    "method_id": row["source"],
                    "beta": float(row["beta"]),
                    "num_colloc": int(float(row["num_colloc"])),
                    "log_beta": float(row["log_beta"]),
                    "log_num_colloc": float(row["log_num_colloc"]),
                    "training_loss": float(row["training_loss"]),
                    "test_error": float(row["test_error"]),
                    "regime_label": row["regime_label"],
                }
            )
    if not rows:
        raise ValueError(f"No rows loaded from {path}.")
    return rows


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def stratified_kfold_indices(labels: Sequence[int], n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    labels = np.asarray(labels, dtype=int)
    rng = np.random.default_rng(seed)
    class_indices = {}
    for cls in sorted(set(labels.tolist())):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        class_indices[cls] = idx

    fold_buckets: List[List[int]] = [[] for _ in range(n_splits)]
    for idx in class_indices.values():
        for fold_idx, split in enumerate(np.array_split(idx, n_splits)):
            fold_buckets[fold_idx].extend(split.tolist())

    all_indices = np.arange(len(labels))
    folds = []
    for fold_idx in range(n_splits):
        test_idx = np.array(sorted(fold_buckets[fold_idx]), dtype=int)
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[test_idx] = False
        folds.append((all_indices[train_mask], test_idx))
    return folds


def make_blocked_folds(values: Sequence[float], labels: Sequence[int], n_bands: int) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict[str, object]]:
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels, dtype=int)
    unique_values = np.array(sorted(set(values.tolist())), dtype=float)
    groups = [band.tolist() for band in np.array_split(unique_values, min(n_bands, len(unique_values))) if len(band) > 0]
    all_indices = np.arange(len(values))
    folds = []
    skipped = []
    for band_idx, band_values in enumerate(groups):
        band_set = set(float(v) for v in band_values)
        test_mask = np.array([float(v) in band_set for v in values], dtype=bool)
        test_idx = all_indices[test_mask]
        train_idx = all_indices[~test_mask]
        train_classes = set(labels[train_idx].tolist())
        test_classes = set(labels[test_idx].tolist())
        if len(test_idx) == 0 or len(train_idx) == 0 or len(train_classes) < 2 or len(test_classes) < 2:
            skipped.append(
                {
                    "band_index": band_idx,
                    "band_values": band_values,
                    "train_class_count": len(train_classes),
                    "test_class_count": len(test_classes),
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "reason": "insufficient_class_coverage",
                }
            )
            continue
        folds.append((train_idx, test_idx))
    return folds, {
        "requested_bands": n_bands,
        "constructed_bands": len(groups),
        "valid_fold_count": len(folds),
        "skipped_bands": skipped,
    }


def make_leave_one_source_out(rows: Sequence[Dict[str, object]], labels: Sequence[int]) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict[str, object]]:
    labels = np.asarray(labels, dtype=int)
    sources = sorted(set(str(row["method_id"]) for row in rows))
    all_indices = np.arange(len(rows))
    folds = []
    skipped = []
    for source in sources:
        test_mask = np.array([str(row["method_id"]) == source for row in rows], dtype=bool)
        test_idx = all_indices[test_mask]
        train_idx = all_indices[~test_mask]
        train_classes = set(labels[train_idx].tolist())
        test_classes = set(labels[test_idx].tolist())
        if len(test_idx) == 0 or len(train_idx) == 0 or len(train_classes) < 2 or len(test_classes) < 2:
            skipped.append(
                {
                    "held_out_source": source,
                    "train_class_count": len(train_classes),
                    "test_class_count": len(test_classes),
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                    "reason": "insufficient_class_coverage",
                }
            )
            continue
        folds.append((train_idx, test_idx))
    return folds, {
        "sources": sources,
        "valid_fold_count": len(folds),
        "skipped_sources": skipped,
    }


def build_design_matrix(
    rows: Sequence[Dict[str, object]],
    *,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    means: Optional[np.ndarray] = None,
    stds: Optional[np.ndarray] = None,
    categorical_vocabs: Optional[Dict[str, List[str]]] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    parts = []
    feature_names: List[str] = []

    if numeric_features:
        numeric = np.array([[float(row[name]) for name in numeric_features] for row in rows], dtype=float)
        if means is None:
            means = numeric.mean(axis=0)
        if stds is None:
            stds = numeric.std(axis=0)
        stds = np.where(stds <= 0, 1.0, stds)
        numeric_scaled = (numeric - means) / stds
        parts.append(numeric_scaled)
        feature_names.extend(list(numeric_features))
    else:
        means = np.array([], dtype=float)
        stds = np.array([], dtype=float)

    if categorical_vocabs is None:
        categorical_vocabs = {
            feature: sorted({str(row[feature]) for row in rows})
            for feature in categorical_features
        }

    for feature in categorical_features:
        vocab = categorical_vocabs[feature]
        index = {name: idx for idx, name in enumerate(vocab)}
        one_hot = np.zeros((len(rows), len(vocab)), dtype=float)
        for row_idx, row in enumerate(rows):
            value = str(row[feature])
            if value in index:
                one_hot[row_idx, index[value]] = 1.0
        parts.append(one_hot)
        feature_names.extend([f"{feature}={value}" for value in vocab])

    matrix = np.zeros((len(rows), 0), dtype=float) if not parts else np.concatenate(parts, axis=1)
    return matrix, {
        "means": means,
        "stds": stds,
        "categorical_vocabs": categorical_vocabs,
        "feature_names": feature_names,
    }


def sigmoid(logits: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(logits, -40.0, 40.0)))


@dataclass
class BinaryLogisticModel:
    weights: np.ndarray
    bias: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        probs = sigmoid(x @ self.weights + self.bias)
        return (probs >= 0.5).astype(int)


def fit_binary_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    learning_rate: float = 0.05,
    epochs: int = 3000,
    l2: float = 1e-3,
) -> BinaryLogisticModel:
    n_samples, n_features = x.shape
    weights = np.zeros(n_features, dtype=float)
    bias = 0.0
    class_counts = np.bincount(y, minlength=2).astype(float)
    class_weights = np.zeros(2, dtype=float)
    positive = class_counts > 0
    class_weights[positive] = n_samples / (2.0 * class_counts[positive])
    sample_weights = class_weights[y]
    y_float = y.astype(float)

    for _ in range(epochs):
        logits = x @ weights + bias
        probs = sigmoid(logits)
        error = (probs - y_float) * sample_weights
        grad_w = (x.T @ error) / n_samples + l2 * weights
        grad_b = error.mean()
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return BinaryLogisticModel(weights=weights, bias=bias)


def gini_impurity_binary(labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    p = labels.mean()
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


def majority_binary(y: np.ndarray) -> int:
    counts = np.bincount(y, minlength=2)
    return int(np.argmax(counts))


def best_split_for_features(x: np.ndarray, y: np.ndarray, feature_indices: Sequence[int]) -> Tuple[Optional[int], Optional[float], float]:
    if x.shape[1] == 0 or not feature_indices:
        return None, None, 0.0
    parent_impurity = gini_impurity_binary(y)
    best_gain = 0.0
    best_feature = None
    best_threshold = None

    for feature_idx in feature_indices:
        values = x[:, feature_idx]
        order = np.argsort(values)
        sorted_values = values[order]
        sorted_y = y[order]
        for split_idx in range(len(sorted_y) - 1):
            current = sorted_values[split_idx]
            next_value = sorted_values[split_idx + 1]
            if current == next_value:
                continue
            threshold = (current + next_value) / 2.0
            left_mask = values <= threshold
            right_mask = ~left_mask
            if left_mask.sum() == 0 or right_mask.sum() == 0:
                continue
            impurity = (
                left_mask.mean() * gini_impurity_binary(y[left_mask])
                + right_mask.mean() * gini_impurity_binary(y[right_mask])
            )
            gain = parent_impurity - impurity
            if gain > best_gain:
                best_gain = gain
                best_feature = feature_idx
                best_threshold = float(threshold)
    return best_feature, best_threshold, best_gain


def fit_standard_tree(x: np.ndarray, y: np.ndarray, *, max_depth: int = 2, min_samples_leaf: int = 8) -> TreeNode:
    prediction = majority_binary(y)
    if max_depth <= 0 or len(np.unique(y)) == 1 or len(y) < max(2 * min_samples_leaf, 2):
        return TreeNode(prediction=prediction)
    feature_indices = list(range(x.shape[1]))
    feature_idx, threshold, gain = best_split_for_features(x, y, feature_indices)
    if feature_idx is None or threshold is None or gain <= 1e-9:
        return TreeNode(prediction=prediction)
    left_mask = x[:, feature_idx] <= threshold
    right_mask = ~left_mask
    if left_mask.sum() < min_samples_leaf or right_mask.sum() < min_samples_leaf:
        return TreeNode(prediction=prediction)
    return TreeNode(
        prediction=prediction,
        feature_index=feature_idx,
        threshold=threshold,
        left=fit_standard_tree(x[left_mask], y[left_mask], max_depth=max_depth - 1, min_samples_leaf=min_samples_leaf),
        right=fit_standard_tree(x[right_mask], y[right_mask], max_depth=max_depth - 1, min_samples_leaf=min_samples_leaf),
    )


def fit_structured_tree(
    x: np.ndarray,
    y: np.ndarray,
    *,
    feature_groups: Sequence[Sequence[int]],
    depth_index: int = 0,
    min_samples_leaf: int = 8,
) -> TreeNode:
    prediction = majority_binary(y)
    if depth_index >= len(feature_groups) or len(np.unique(y)) == 1 or len(y) < max(2 * min_samples_leaf, 2):
        return TreeNode(prediction=prediction)
    feature_idx, threshold, gain = best_split_for_features(x, y, feature_groups[depth_index])
    if feature_idx is None or threshold is None or gain <= 1e-9:
        return fit_structured_tree(x, y, feature_groups=feature_groups, depth_index=depth_index + 1, min_samples_leaf=min_samples_leaf)
    left_mask = x[:, feature_idx] <= threshold
    right_mask = ~left_mask
    if left_mask.sum() < min_samples_leaf or right_mask.sum() < min_samples_leaf:
        return TreeNode(prediction=prediction)
    return TreeNode(
        prediction=prediction,
        feature_index=feature_idx,
        threshold=threshold,
        left=fit_structured_tree(x[left_mask], y[left_mask], feature_groups=feature_groups, depth_index=depth_index + 1, min_samples_leaf=min_samples_leaf),
        right=fit_structured_tree(x[right_mask], y[right_mask], feature_groups=feature_groups, depth_index=depth_index + 1, min_samples_leaf=min_samples_leaf),
    )


def predict_tree(node: TreeNode, x: np.ndarray) -> np.ndarray:
    return np.array([node.predict_one(row) for row in x], dtype=int)


def confusion_matrix_binary(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    matrix = np.zeros((2, 2), dtype=int)
    for true_cls, pred_cls in zip(y_true, y_pred):
        matrix[int(true_cls), int(pred_cls)] += 1
    return matrix


def balanced_accuracy_binary(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix_binary(y_true, y_pred)
    recalls = []
    for cls in range(2):
        denom = cm[cls].sum()
        recalls.append(0.0 if denom == 0 else cm[cls, cls] / denom)
    return float(np.mean(recalls))


def binary_metrics(cm: np.ndarray, positive_label: str) -> Dict[str, object]:
    metrics = {}
    names = {0: f"not_{positive_label}", 1: positive_label}
    for cls in range(2):
        tp = cm[cls, cls]
        precision_denom = cm[:, cls].sum()
        recall_denom = cm[cls, :].sum()
        precision = 0.0 if precision_denom == 0 else tp / precision_denom
        recall = 0.0 if recall_denom == 0 else tp / recall_denom
        f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
        metrics[names[cls]] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(recall_denom),
        }
    return metrics


def subset_training_indices(train_idx: np.ndarray, y: np.ndarray, sample_size: int, seed: int) -> np.ndarray:
    if sample_size >= len(train_idx):
        return train_idx
    rng = np.random.default_rng(seed)
    train_labels = y[train_idx]
    selected = []
    class_values = sorted(set(train_labels.tolist()))
    base_counts = {cls: max(1, int(round(sample_size * np.mean(train_labels == cls)))) for cls in class_values}
    total = sum(base_counts.values())
    while total > sample_size:
        for cls in reversed(class_values):
            if total <= sample_size:
                break
            if base_counts[cls] > 1:
                base_counts[cls] -= 1
                total -= 1
    while total < sample_size:
        for cls in class_values:
            if total >= sample_size:
                break
            base_counts[cls] += 1
            total += 1
    for cls in class_values:
        class_idx = train_idx[train_labels == cls]
        rng.shuffle(class_idx)
        selected.extend(class_idx[: min(len(class_idx), base_counts[cls])].tolist())
    if len(selected) > sample_size:
        rng.shuffle(selected)
        selected = selected[:sample_size]
    return np.array(sorted(selected), dtype=int)


def compute_oracle_rows(rows: List[Dict[str, object]]) -> List[Dict[str, object]]:
    by_source_beta = defaultdict(list)
    by_beta_num = defaultdict(list)
    by_source_num = defaultdict(list)
    for row in rows:
        by_source_beta[(row["method_id"], row["beta"])].append(row)
        by_beta_num[(row["beta"], row["num_colloc"])].append(row)
        by_source_num[(row["method_id"], row["num_colloc"])].append(row)

    enriched = []
    for row in rows:
        current_error = float(row["test_error"])
        same_source_beta = by_source_beta[(row["method_id"], row["beta"])]
        better_colloc = [candidate for candidate in same_source_beta if candidate["num_colloc"] > row["num_colloc"]]
        best_colloc_error = min((float(candidate["test_error"]) for candidate in better_colloc), default=current_error)
        rfi_colloc = current_error - best_colloc_error

        same_beta_num = by_beta_num[(row["beta"], row["num_colloc"])]
        better_optimizer = [candidate for candidate in same_beta_num if candidate["method_id"] != row["method_id"]]
        best_optimizer_error = min((float(candidate["test_error"]) for candidate in better_optimizer), default=current_error)
        rfi_optimizer = current_error - best_optimizer_error

        same_source_num = by_source_num[(row["method_id"], row["num_colloc"])]
        easier_param = [candidate for candidate in same_source_num if candidate["beta"] < row["beta"]]
        best_param_error = min((float(candidate["test_error"]) for candidate in easier_param), default=current_error)
        rfi_param = current_error - best_param_error

        ambiguity_margin = RFI_RELATIVE_MARGIN * max(current_error, 1e-8)

        q1_label = "ambiguous"
        if max(rfi_colloc, rfi_optimizer) < RFI_MIN_IMPROVEMENT:
            q1_label = "near_optimal"
        elif abs(rfi_colloc - rfi_optimizer) < ambiguity_margin:
            q1_label = "ambiguous"
        elif rfi_colloc > rfi_optimizer + ambiguity_margin:
            q1_label = "increase_colloc"
        elif rfi_optimizer > rfi_colloc + ambiguity_margin:
            q1_label = "change_optimizer"

        q2_label = "ambiguous"
        if max(rfi_colloc, rfi_param) < RFI_MIN_IMPROVEMENT:
            q2_label = "near_optimal"
        elif abs(rfi_colloc - rfi_param) < ambiguity_margin:
            q2_label = "ambiguous"
        elif rfi_colloc > rfi_param + ambiguity_margin:
            q2_label = "increase_colloc"
        elif rfi_param > rfi_colloc + ambiguity_margin:
            q2_label = "reduce_param_difficulty"

        enriched_row = dict(row)
        enriched_row.update(
            {
                "best_colloc_error": float(best_colloc_error),
                "best_optimizer_error": float(best_optimizer_error),
                "best_param_error": float(best_param_error),
                "RFI_colloc": float(rfi_colloc),
                "RFI_optimizer": float(rfi_optimizer),
                "RFI_param": float(rfi_param),
                "q1_oracle_label": q1_label,
                "q2_oracle_label": q2_label,
                "ambiguity_margin": float(ambiguity_margin),
            }
        )
        enriched.append(enriched_row)
    return enriched


def evaluate_model_family(
    rows: List[Dict[str, object]],
    *,
    label_key: str,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    model_type: str,
    seed: int,
) -> Optional[Dict[str, object]]:
    if not folds:
        return None
    filtered_rows = [row for row in rows if row[label_key] not in ("near_optimal", "ambiguous")]
    label_map = {"increase_colloc": 1, "change_optimizer": 0, "reduce_param_difficulty": 0}
    y = np.array([label_map[row[label_key]] for row in filtered_rows], dtype=int)
    n_positive_name = "increase_colloc"
    scores = []
    cm_total = np.zeros((2, 2), dtype=int)
    feature_names = None

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        train_rows = [filtered_rows[int(i)] for i in train_idx]
        test_rows = [filtered_rows[int(i)] for i in test_idx]
        x_train, metadata = build_design_matrix(
            train_rows,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        x_test, _ = build_design_matrix(
            test_rows,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            means=metadata["means"],
            stds=metadata["stds"],
            categorical_vocabs=metadata["categorical_vocabs"],
        )
        feature_names = metadata["feature_names"]
        y_train = y[train_idx]
        y_test = y[test_idx]

        if model_type == "logistic":
            model = fit_binary_logistic(x_train, y_train)
            pred = model.predict(x_test)
        elif model_type == "standard_tree":
            model = fit_standard_tree(x_train, y_train)
            pred = predict_tree(model, x_test)
        elif model_type == "structured_tree":
            budget_idx = [feature_names.index(name) for name in feature_names if name == "log_num_colloc"]
            param_idx = [feature_names.index(name) for name in feature_names if name == "log_beta"]
            optimizer_idx = [idx for idx, name in enumerate(feature_names) if name.startswith("method_id=")]
            model = fit_structured_tree(
                x_train,
                y_train,
                feature_groups=[budget_idx, param_idx, optimizer_idx],
            )
            pred = predict_tree(model, x_test)
        else:
            raise ValueError(f"Unknown model_type={model_type}")

        scores.append(balanced_accuracy_binary(y_test, pred))
        cm_total += confusion_matrix_binary(y_test, pred)

    return {
        "feature_names": feature_names,
        "balanced_accuracy_mean": float(np.mean(scores)),
        "balanced_accuracy_std": float(np.std(scores)),
        "balanced_accuracy_per_fold": [float(x) for x in scores],
        "confusion_matrix": cm_total.tolist(),
        "per_class_metrics": binary_metrics(cm_total, n_positive_name),
        "fold_count": len(folds),
        "model_type": model_type,
    }


def few_shot_curve(
    rows: List[Dict[str, object]],
    *,
    label_key: str,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    model_type: str,
    seed: int,
    sample_sizes: Sequence[int],
) -> List[Dict[str, object]]:
    filtered_rows = [row for row in rows if row[label_key] not in ("near_optimal", "ambiguous")]
    label_map = {"increase_colloc": 1, "change_optimizer": 0, "reduce_param_difficulty": 0}
    y = np.array([label_map[row[label_key]] for row in filtered_rows], dtype=int)
    curve = []
    for size in sample_sizes:
        scores = []
        for fold_idx, (train_idx, test_idx) in enumerate(folds):
            sub_train_idx = subset_training_indices(train_idx, y, size, seed + size * 17 + fold_idx)
            train_rows = [filtered_rows[int(i)] for i in sub_train_idx]
            test_rows = [filtered_rows[int(i)] for i in test_idx]
            x_train, metadata = build_design_matrix(
                train_rows,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
            )
            x_test, _ = build_design_matrix(
                test_rows,
                numeric_features=numeric_features,
                categorical_features=categorical_features,
                means=metadata["means"],
                stds=metadata["stds"],
                categorical_vocabs=metadata["categorical_vocabs"],
            )
            y_train = y[sub_train_idx]
            y_test = y[test_idx]
            if model_type == "logistic":
                model = fit_binary_logistic(x_train, y_train)
                pred = model.predict(x_test)
            elif model_type == "standard_tree":
                model = fit_standard_tree(x_train, y_train)
                pred = predict_tree(model, x_test)
            elif model_type == "structured_tree":
                feature_names = metadata["feature_names"]
                budget_idx = [feature_names.index(name) for name in feature_names if name == "log_num_colloc"]
                param_idx = [feature_names.index(name) for name in feature_names if name == "log_beta"]
                optimizer_idx = [idx for idx, name in enumerate(feature_names) if name.startswith("method_id=")]
                model = fit_structured_tree(x_train, y_train, feature_groups=[budget_idx, param_idx, optimizer_idx])
                pred = predict_tree(model, x_test)
            else:
                raise ValueError(model_type)
            scores.append(balanced_accuracy_binary(y_test, pred))
        curve.append(
            {
                "sample_size": int(size),
                "balanced_accuracy_mean": float(np.mean(scores)),
                "balanced_accuracy_std": float(np.std(scores)),
                "balanced_accuracy_per_fold": [float(x) for x in scores],
            }
        )
    return curve


def make_oracle_task_data(rows: List[Dict[str, object]], label_key: str) -> Tuple[List[Dict[str, object]], np.ndarray]:
    filtered_rows = [row for row in rows if row[label_key] not in ("near_optimal", "ambiguous")]
    label_map = {"increase_colloc": 1, "change_optimizer": 0, "reduce_param_difficulty": 0}
    y = np.array([label_map[row[label_key]] for row in filtered_rows], dtype=int)
    return filtered_rows, y


def svg_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def make_composite_svg(results: Dict[str, object], output_path: Path) -> None:
    width = 1360
    height = 680
    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfbf7"/>',
        '<text x="680" y="34" text-anchor="middle" font-size="24" font-family="Georgia, serif" fill="#181818">Oracle Diagnostics: Few-Shot and Transfer</text>',
    ]

    # Left panel: few-shot curves for Q1
    x0, y0, w0, h0 = 70, 90, 560, 470
    lines.extend([
        f'<rect x="{x0}" y="{y0}" width="{w0}" height="{h0}" rx="12" fill="#fffefb" stroke="#ded8cb"/>',
        f'<text x="{x0 + w0/2:.1f}" y="{y0 + 24}" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#222">Q1 Few-Shot Curve</text>',
    ])
    plot_left, plot_top, plot_w, plot_h = x0 + 60, y0 + 40, w0 - 90, h0 - 90
    lines.extend([
        f'<line x1="{plot_left}" y1="{plot_top + plot_h}" x2="{plot_left + plot_w}" y2="{plot_top + plot_h}" stroke="#333"/>',
        f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_top + plot_h}" stroke="#333"/>',
    ])
    for tick in np.linspace(0.0, 1.0, 6):
        y_px = plot_top + plot_h - tick * plot_h
        lines.append(f'<line x1="{plot_left - 6}" y1="{y_px:.1f}" x2="{plot_left}" y2="{y_px:.1f}" stroke="#333"/>')
        lines.append(f'<text x="{plot_left - 10}" y="{y_px + 4:.1f}" text-anchor="end" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#333">{tick:.2f}</text>')
    q1_few = results["tasks"]["q1"]["few_shot"]
    sample_sizes = q1_few["logistic_raw_plus_categorical"]
    x_values = [pt["sample_size"] for pt in sample_sizes]
    x_min, x_max = min(x_values), max(x_values)
    def x_to_px(sample_size: int) -> float:
        return plot_left + (sample_size - x_min) / (x_max - x_min if x_max > x_min else 1.0) * plot_w
    for sample_size in x_values:
        x_px = x_to_px(sample_size)
        lines.append(f'<line x1="{x_px:.1f}" y1="{plot_top + plot_h}" x2="{x_px:.1f}" y2="{plot_top + plot_h + 5}" stroke="#333"/>')
        lines.append(f'<text x="{x_px:.1f}" y="{plot_top + plot_h + 20}" text-anchor="middle" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#333">{sample_size}</text>')
    for model_key in ["logistic_raw", "logistic_raw_plus_categorical", "standard_tree", "structured_tree"]:
        pts = q1_few[model_key]
        path_cmd = []
        for idx, pt in enumerate(pts):
            x_px = x_to_px(pt["sample_size"])
            y_px = plot_top + plot_h - pt["balanced_accuracy_mean"] * plot_h
            path_cmd.append(("M" if idx == 0 else "L") + f" {x_px:.1f} {y_px:.1f}")
            lines.append(f'<circle cx="{x_px:.1f}" cy="{y_px:.1f}" r="4" fill="{SVG_COLORS[model_key]}"/>')
        lines.append(f'<path d="{" ".join(path_cmd)}" fill="none" stroke="{SVG_COLORS[model_key]}" stroke-width="2.2"/>')

    # Right panel: transfer bars Q1
    x1, y1, w1, h1 = 700, 90, 590, 470
    lines.extend([
        f'<rect x="{x1}" y="{y1}" width="{w1}" height="{h1}" rx="12" fill="#fffefb" stroke="#ded8cb"/>',
        f'<text x="{x1 + w1/2:.1f}" y="{y1 + 24}" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#222">Q1 Random / Blocked / Held-Out-Source</text>',
    ])
    plot_left2, plot_top2, plot_w2, plot_h2 = x1 + 60, y1 + 40, w1 - 90, h1 - 90
    lines.extend([
        f'<line x1="{plot_left2}" y1="{plot_top2 + plot_h2}" x2="{plot_left2 + plot_w2}" y2="{plot_top2 + plot_h2}" stroke="#333"/>',
        f'<line x1="{plot_left2}" y1="{plot_top2}" x2="{plot_left2}" y2="{plot_top2 + plot_h2}" stroke="#333"/>',
    ])
    for tick in np.linspace(0.0, 1.0, 6):
        y_px = plot_top2 + plot_h2 - tick * plot_h2
        lines.append(f'<line x1="{plot_left2 - 6}" y1="{y_px:.1f}" x2="{plot_left2}" y2="{y_px:.1f}" stroke="#333"/>')
        lines.append(f'<text x="{plot_left2 - 10}" y="{y_px + 4:.1f}" text-anchor="end" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#333">{tick:.2f}</text>')

    q1_eval = results["tasks"]["q1"]["evaluations"]
    groups = [
        ("random", q1_eval["random_stratified"]),
        ("blocked_beta", q1_eval["blocked_by_param"]),
        ("blocked_ncolloc", q1_eval["blocked_by_num_colloc"]),
        ("heldout_source", q1_eval["held_out_source"]),
    ]
    group_w = plot_w2 / len(groups)
    bar_w = 20
    offsets = {
        "logistic_raw": -1.5 * bar_w,
        "logistic_raw_plus_categorical": -0.5 * bar_w,
        "standard_tree": 0.5 * bar_w,
        "structured_tree": 1.5 * bar_w,
    }
    for group_idx, (group_label, group_values) in enumerate(groups):
        center_x = plot_left2 + group_w * (group_idx + 0.5)
        lines.append(f'<text x="{center_x:.1f}" y="{plot_top2 + plot_h2 + 22}" text-anchor="middle" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#333" transform="rotate(15 {center_x:.1f} {plot_top2 + plot_h2 + 22})">{svg_escape(group_label)}</text>')
        for model_key, dx in offsets.items():
            entry = group_values.get(model_key)
            if entry is None:
                continue
            value = entry["balanced_accuracy_mean"]
            x = center_x + dx
            h = value * plot_h2
            y = plot_top2 + plot_h2 - h
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{SVG_COLORS[model_key]}"/>')

    # Legend
    legend_x, legend_y = 950, 590
    lines.append(f'<rect x="{legend_x}" y="{legend_y}" width="280" height="70" rx="10" fill="#fffefb" stroke="#ded8cb"/>')
    labels = {
        "logistic_raw": "logistic_raw",
        "logistic_raw_plus_categorical": "logistic_raw+categorical",
        "standard_tree": "standard_tree",
        "structured_tree": "structured_tree",
    }
    for idx, (key, label) in enumerate(labels.items()):
        y = legend_y + 18 + idx * 14
        lines.append(f'<rect x="{legend_x + 12}" y="{y - 8}" width="12" height="10" fill="{SVG_COLORS[key]}"/>')
        lines.append(f'<text x="{legend_x + 32}" y="{y}" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#222">{svg_escape(label)}</text>')

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_case_studies(path: Path, rows: List[Dict[str, object]]) -> None:
    lines = ["# Oracle Case Studies", ""]
    for task_key, label_key in [("Q1", "q1_oracle_label"), ("Q2", "q2_oracle_label")]:
        lines.append(f"## {task_key}")
        task_rows = [row for row in rows if row[label_key] not in ("near_optimal", "ambiguous")]
        if not task_rows:
            lines.append("No clear samples.")
            lines.append("")
            continue
        gap_key = "RFI_optimizer" if task_key == "Q1" else "RFI_param"
        ranked = sorted(task_rows, key=lambda row: abs(float(row["RFI_colloc"]) - float(row[gap_key])), reverse=True)[:5]
        for row in ranked:
            lines.extend(
                [
                    f"- `source={row['source']}`, `beta={row['beta']}`, `num_colloc={row['num_colloc']}`, label=`{row[label_key]}`",
                    f"  current test error = {row['test_error']:.4f}",
                    f"  best colloc error = {row['best_colloc_error']:.4f}, RFI_colloc = {row['RFI_colloc']:.4f}",
                    (
                        f"  best optimizer error = {row['best_optimizer_error']:.4f}, RFI_optimizer = {row['RFI_optimizer']:.4f}"
                        if task_key == "Q1"
                        else f"  best easier-parameter error = {row['best_param_error']:.4f}, RFI_param = {row['RFI_param']:.4f}"
                    ),
                ]
            )
        lines.append("")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = compute_oracle_rows(load_rows(args.input_csv))

    # Write label table
    table_path = args.output_dir / "oracle_label_table_v1.csv"
    with table_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    results = {
        "input_csv": str(args.input_csv),
        "rfi_defaults": {
            "min_improvement_threshold": RFI_MIN_IMPROVEMENT,
            "relative_margin": RFI_RELATIVE_MARGIN,
        },
        "tasks": {},
    }

    for task_name, label_key in [("q1", "q1_oracle_label"), ("q2", "q2_oracle_label")]:
        task_rows, y = make_oracle_task_data(rows, label_key)
        random_folds = stratified_kfold_indices(y, n_splits=args.folds, seed=args.seed)
        blocked_beta_folds, blocked_beta_info = make_blocked_folds([row["beta"] for row in task_rows], y, args.blocked_bands)
        blocked_ncolloc_folds, blocked_ncolloc_info = make_blocked_folds([row["num_colloc"] for row in task_rows], y, args.blocked_bands)
        source_folds, source_info = make_leave_one_source_out(task_rows, y)

        evaluations = {
            "random_stratified": {},
            "blocked_by_param": {},
            "blocked_by_num_colloc": {},
            "held_out_source": {},
        }
        model_specs = {
            "logistic_raw": {
                "model_type": "logistic",
                "numeric_features": ["log_beta", "log_num_colloc"],
                "categorical_features": [],
            },
            "logistic_raw_plus_categorical": {
                "model_type": "logistic",
                "numeric_features": ["log_beta", "log_num_colloc"],
                "categorical_features": ["method_id"],
            },
            "standard_tree": {
                "model_type": "standard_tree",
                "numeric_features": ["log_beta", "log_num_colloc"],
                "categorical_features": ["method_id"],
            },
            "structured_tree": {
                "model_type": "structured_tree",
                "numeric_features": ["log_beta", "log_num_colloc"],
                "categorical_features": ["method_id"],
            },
        }
        for model_key, spec in model_specs.items():
            evaluations["random_stratified"][model_key] = evaluate_model_family(
                rows, label_key=label_key, numeric_features=spec["numeric_features"], categorical_features=spec["categorical_features"], folds=random_folds, model_type=spec["model_type"], seed=args.seed
            )
            evaluations["blocked_by_param"][model_key] = evaluate_model_family(
                rows, label_key=label_key, numeric_features=spec["numeric_features"], categorical_features=spec["categorical_features"], folds=blocked_beta_folds, model_type=spec["model_type"], seed=args.seed
            )
            evaluations["blocked_by_num_colloc"][model_key] = evaluate_model_family(
                rows, label_key=label_key, numeric_features=spec["numeric_features"], categorical_features=spec["categorical_features"], folds=blocked_ncolloc_folds, model_type=spec["model_type"], seed=args.seed
            )
            evaluations["held_out_source"][model_key] = evaluate_model_family(
                rows, label_key=label_key, numeric_features=spec["numeric_features"], categorical_features=spec["categorical_features"], folds=source_folds, model_type=spec["model_type"], seed=args.seed
            )

        few_shot = {}
        for model_key, spec in model_specs.items():
            few_shot[model_key] = few_shot_curve(
                rows,
                label_key=label_key,
                numeric_features=spec["numeric_features"],
                categorical_features=spec["categorical_features"],
                folds=random_folds,
                model_type=spec["model_type"],
                seed=args.seed,
                sample_sizes=[8, 16, 32, 64, len(task_rows) - len(task_rows) // args.folds],
            )

        results["tasks"][task_name] = {
            "label_counts_all_rows": dict(Counter(str(row[label_key]) for row in rows)),
            "label_counts_clear_rows": dict(Counter(str(row[label_key]) for row in task_rows)),
            "clear_row_count": len(task_rows),
            "blocking_info": {
                "param": blocked_beta_info,
                "num_colloc": blocked_ncolloc_info,
                "held_out_source": source_info,
            },
            "evaluations": evaluations,
            "few_shot": few_shot,
        }

    write_json(args.output_dir / "oracle_task_results_v1.json", results)

    # Report
    report_lines = [
        "Oracle Diagnostics V1",
        "",
        f"Input table: {args.input_csv}",
        f"RFI min improvement threshold: {RFI_MIN_IMPROVEMENT}",
        f"RFI relative ambiguity margin: {RFI_RELATIVE_MARGIN}",
        "",
    ]
    for task_name, title in [("q1", "Q1: increase colloc vs change optimizer"), ("q2", "Q2: increase colloc vs reduce parameter difficulty")]:
        task = results["tasks"][task_name]
        report_lines.extend(
            [
                title,
                f"  clear samples: {task['clear_row_count']}",
                f"  all-row labels: {task['label_counts_all_rows']}",
                f"  clear-row labels: {task['label_counts_clear_rows']}",
                f"  random logistic_raw+categorical: {task['evaluations']['random_stratified']['logistic_raw_plus_categorical']['balanced_accuracy_mean']:.4f}",
                (
                    f"  blocked-by-param logistic_raw+categorical: {task['evaluations']['blocked_by_param']['logistic_raw_plus_categorical']['balanced_accuracy_mean']:.4f}"
                    if task["evaluations"]["blocked_by_param"]["logistic_raw_plus_categorical"] is not None
                    else "  blocked-by-param logistic_raw+categorical: skipped"
                ),
                (
                    f"  blocked-by-num_colloc logistic_raw+categorical: {task['evaluations']['blocked_by_num_colloc']['logistic_raw_plus_categorical']['balanced_accuracy_mean']:.4f}"
                    if task["evaluations"]["blocked_by_num_colloc"]["logistic_raw_plus_categorical"] is not None
                    else "  blocked-by-num_colloc logistic_raw+categorical: skipped"
                ),
                (
                    f"  held-out-source logistic_raw+categorical: {task['evaluations']['held_out_source']['logistic_raw_plus_categorical']['balanced_accuracy_mean']:.4f}"
                    if task["evaluations"]["held_out_source"]["logistic_raw_plus_categorical"] is not None
                    else "  held-out-source logistic_raw+categorical: skipped"
                ),
                "",
            ]
        )
    report_lines.extend(
        [
            "Interpretation",
            "  These tasks are oracle-labeled binary intervention questions, not manual regime annotations.",
            "  If random CV is strong but blocked / held-out-source performance drops, the diagnostics still work in-distribution but transfer is harder.",
            "  Standard tree vs structured tree directly tests whether a fixed intervention hierarchy helps beyond generic splits.",
            "",
        ]
    )
    (args.output_dir / "oracle_task_report_v1.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")

    make_composite_svg(results, args.output_dir / "oracle_fewshot_or_transfer_accuracy.svg")
    write_case_studies(args.output_dir / "oracle_case_studies.md", rows)

    print(f"Wrote {table_path}")
    print(f"Wrote {args.output_dir / 'oracle_task_results_v1.json'}")
    print(f"Wrote {args.output_dir / 'oracle_task_report_v1.txt'}")
    print(f"Wrote {args.output_dir / 'oracle_fewshot_or_transfer_accuracy.svg'}")
    print(f"Wrote {args.output_dir / 'oracle_case_studies.md'}")
    print(
        "Q1 clear rows / random logistic_raw+categorical:",
        results["tasks"]["q1"]["clear_row_count"],
        "/",
        f"{results['tasks']['q1']['evaluations']['random_stratified']['logistic_raw_plus_categorical']['balanced_accuracy_mean']:.4f}",
    )


if __name__ == "__main__":
    main()
