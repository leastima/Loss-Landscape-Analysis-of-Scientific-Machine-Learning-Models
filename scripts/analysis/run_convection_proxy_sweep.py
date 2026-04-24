#!/usr/bin/env python3
"""
Run a small proxy sweep for the convection regime predictor.

This keeps the environment lightweight:
  - pure numpy logistic regression
  - optional shallow tree check for top-2 proxies
  - SVG outputs written directly
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_INPUT = Path("fig2/convection_regime_predictor_v0/convection_regime_table_v0.csv")
DEFAULT_OUTPUT_DIR = Path("fig2/convection_regime_predictor_v0/proxy_sweep_v2")
LABEL_ORDER = ["good", "underfitting", "overfitting"]
COLOR_MAP = {
    "good": "#1b9e77",
    "underfitting": "#d95f02",
    "overfitting": "#7570b3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run convection proxy sweep.")
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT, help="Long-table CSV path.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--folds", type=int, default=5, help="Number of stratified folds.")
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
                    "beta": float(row["beta"]),
                    "num_colloc": float(row["num_colloc"]),
                    "log_beta": float(row["log_beta"]),
                    "log_num_colloc": float(row["log_num_colloc"]),
                    "resolution_ratio": float(row["resolution_ratio"]),
                    "regime_label": row["regime_label"],
                }
            )
    if not rows:
        raise ValueError(f"No rows loaded from {path}.")
    return rows


def rows_to_labels(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    label_map = {label: idx for idx, label in enumerate(LABEL_ORDER)}
    return np.array([label_map[str(row["regime_label"])] for row in rows], dtype=int)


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


def build_design_matrix(
    rows: Sequence[Dict[str, object]],
    *,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    numeric_means: Optional[np.ndarray] = None,
    numeric_stds: Optional[np.ndarray] = None,
    categorical_vocabs: Optional[Dict[str, List[str]]] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    parts = []
    feature_names: List[str] = []

    if numeric_features:
        numeric = np.array([[float(row[name]) for name in numeric_features] for row in rows], dtype=float)
        if numeric_means is None:
            numeric_means = numeric.mean(axis=0)
        if numeric_stds is None:
            numeric_stds = numeric.std(axis=0)
        numeric_stds = np.where(numeric_stds <= 0, 1.0, numeric_stds)
        numeric_scaled = (numeric - numeric_means) / numeric_stds
        parts.append(numeric_scaled)
        feature_names.extend(list(numeric_features))
    else:
        numeric_means = np.array([], dtype=float)
        numeric_stds = np.array([], dtype=float)

    if categorical_vocabs is None:
        categorical_vocabs = {feature: sorted({str(row[feature]) for row in rows}) for feature in categorical_features}

    for feature in categorical_features:
        vocab = categorical_vocabs[feature]
        index = {name: idx for idx, name in enumerate(vocab)}
        one_hot = np.zeros((len(rows), len(vocab)), dtype=float)
        for row_idx, row in enumerate(rows):
            one_hot[row_idx, index[str(row[feature])]] = 1.0
        parts.append(one_hot)
        feature_names.extend([f"{feature}={value}" for value in vocab])

    matrix = np.zeros((len(rows), 0), dtype=float) if not parts else np.concatenate(parts, axis=1)
    metadata = {
        "numeric_means": numeric_means,
        "numeric_stds": numeric_stds,
        "categorical_vocabs": categorical_vocabs,
        "feature_names": feature_names,
    }
    return matrix, metadata


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass
class SoftmaxModel:
    weights: np.ndarray
    bias: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        logits = np.tile(self.bias, (x.shape[0], 1)) if x.shape[1] == 0 else x @ self.weights + self.bias
        return softmax(logits).argmax(axis=1)


def fit_softmax_regression(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_classes: int,
    learning_rate: float = 0.05,
    epochs: int = 4000,
    l2: float = 1e-3,
) -> SoftmaxModel:
    n_samples, n_features = x.shape
    weights = np.zeros((n_features, n_classes), dtype=float)
    bias = np.zeros(n_classes, dtype=float)

    y_one_hot = np.zeros((n_samples, n_classes), dtype=float)
    y_one_hot[np.arange(n_samples), y] = 1.0

    class_counts = np.bincount(y, minlength=n_classes).astype(float)
    class_weights = np.where(class_counts > 0, n_samples / (n_classes * class_counts), 0.0)
    sample_weights = class_weights[y]

    for _ in range(epochs):
        logits = np.tile(bias, (n_samples, 1)) if n_features == 0 else x @ weights + bias
        probs = softmax(logits)
        error = (probs - y_one_hot) * sample_weights[:, None]
        grad_w = np.zeros_like(weights) if n_features == 0 else (x.T @ error) / n_samples + l2 * weights
        grad_b = error.mean(axis=0)
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return SoftmaxModel(weights=weights, bias=bias)


def gini_impurity(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    probs = counts / total
    return float(1.0 - np.sum(probs * probs))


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


def majority_class(y: np.ndarray) -> int:
    counts = np.bincount(y, minlength=len(LABEL_ORDER))
    return int(np.argmax(counts))


def best_split(x: np.ndarray, y: np.ndarray, n_classes: int) -> Tuple[Optional[int], Optional[float], float]:
    if x.shape[1] == 0:
        return None, None, 0.0
    parent_counts = np.bincount(y, minlength=n_classes).astype(float)
    parent_impurity = gini_impurity(parent_counts)
    best_gain = 0.0
    best_feature = None
    best_threshold = None
    for feature_idx in range(x.shape[1]):
        values = x[:, feature_idx]
        order = np.argsort(values)
        sorted_values = values[order]
        sorted_y = y[order]
        left_counts = np.zeros(n_classes, dtype=float)
        right_counts = parent_counts.copy()
        for split_idx in range(len(sorted_y) - 1):
            cls = sorted_y[split_idx]
            left_counts[cls] += 1.0
            right_counts[cls] -= 1.0
            current = sorted_values[split_idx]
            next_value = sorted_values[split_idx + 1]
            if current == next_value:
                continue
            left_size = split_idx + 1
            right_size = len(sorted_y) - left_size
            weighted = (left_size / len(sorted_y)) * gini_impurity(left_counts) + (right_size / len(sorted_y)) * gini_impurity(right_counts)
            gain = parent_impurity - weighted
            if gain > best_gain:
                best_gain = gain
                best_feature = feature_idx
                best_threshold = float((current + next_value) / 2.0)
    return best_feature, best_threshold, best_gain


def fit_tree(x: np.ndarray, y: np.ndarray, *, n_classes: int, max_depth: int = 2, min_samples_leaf: int = 10) -> TreeNode:
    prediction = majority_class(y)
    if max_depth <= 0 or len(np.unique(y)) == 1 or len(y) < max(2 * min_samples_leaf, 2):
        return TreeNode(prediction=prediction)
    feature_idx, threshold, gain = best_split(x, y, n_classes)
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
        left=fit_tree(x[left_mask], y[left_mask], n_classes=n_classes, max_depth=max_depth - 1, min_samples_leaf=min_samples_leaf),
        right=fit_tree(x[right_mask], y[right_mask], n_classes=n_classes, max_depth=max_depth - 1, min_samples_leaf=min_samples_leaf),
    )


def predict_tree(node: TreeNode, x: np.ndarray) -> np.ndarray:
    return np.array([node.predict_one(row) for row in x], dtype=int)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> np.ndarray:
    matrix = np.zeros((n_classes, n_classes), dtype=int)
    for true_cls, pred_cls in zip(y_true, y_pred):
        matrix[int(true_cls), int(pred_cls)] += 1
    return matrix


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray, n_classes: int) -> float:
    cm = confusion_matrix(y_true, y_pred, n_classes)
    recalls = []
    for cls in range(n_classes):
        denom = cm[cls].sum()
        recalls.append(0.0 if denom == 0 else cm[cls, cls] / denom)
    return float(np.mean(recalls))


def precision_recall_f1(cm: np.ndarray) -> Dict[str, Dict[str, float]]:
    metrics = {}
    for idx, label in enumerate(LABEL_ORDER):
        tp = cm[idx, idx]
        precision_denom = cm[:, idx].sum()
        recall_denom = cm[idx, :].sum()
        precision = 0.0 if precision_denom == 0 else tp / precision_denom
        recall = 0.0 if recall_denom == 0 else tp / recall_denom
        f1 = 0.0 if (precision + recall) == 0 else 2.0 * precision * recall / (precision + recall)
        metrics[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(recall_denom),
        }
    return metrics


@dataclass
class ProxySpec:
    key: str
    display_name: str
    fn: Callable[[Dict[str, object]], float]


def build_proxy_registry() -> List[ProxySpec]:
    return [
        ProxySpec("beta", "beta", lambda row: float(row["beta"])),
        ProxySpec("inv_beta", "1 / beta", lambda row: 1.0 / float(row["beta"])),
        ProxySpec("sqrt_beta", "sqrt(beta)", lambda row: math.sqrt(float(row["beta"]))),
        ProxySpec("log_beta_proxy", "log_beta", lambda row: float(row["log_beta"])),
        ProxySpec("resolution_ratio_linear", "num_colloc / beta", lambda row: float(row["num_colloc"]) / float(row["beta"])),
        ProxySpec("resolution_ratio_quadratic", "num_colloc / beta^2", lambda row: float(row["num_colloc"]) / (float(row["beta"]) ** 2)),
        ProxySpec("resolution_ratio_sqrt", "num_colloc / sqrt(beta)", lambda row: float(row["num_colloc"]) / math.sqrt(float(row["beta"]))),
        ProxySpec("log_resolution_gap_linear", "log_num_colloc - log_beta", lambda row: float(row["log_num_colloc"]) - float(row["log_beta"])),
        ProxySpec("log_resolution_gap_half", "log_num_colloc - 0.5*log_beta", lambda row: float(row["log_num_colloc"]) - 0.5 * float(row["log_beta"])),
        ProxySpec("log_resolution_gap_quadratic", "log_num_colloc - 2*log_beta", lambda row: float(row["log_num_colloc"]) - 2.0 * float(row["log_beta"])),
    ]


def add_proxy_columns(rows: Sequence[Dict[str, object]], registry: Sequence[ProxySpec]) -> List[Dict[str, object]]:
    augmented = []
    for row in rows:
        new_row = dict(row)
        for spec in registry:
            value = float(spec.fn(row))
            if math.isnan(value) or math.isinf(value):
                raise ValueError(f"Invalid proxy value for {spec.key}: {value}")
            new_row[spec.key] = value
        augmented.append(new_row)
    return augmented


def evaluate_logistic_feature_set(
    rows: List[Dict[str, object]],
    *,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, object]:
    y = rows_to_labels(rows)
    n_classes = len(LABEL_ORDER)
    scores = []
    cm_total = np.zeros((n_classes, n_classes), dtype=int)
    feature_names = None

    for train_idx, test_idx in folds:
        train_rows = [rows[int(i)] for i in train_idx]
        test_rows = [rows[int(i)] for i in test_idx]
        x_train, metadata = build_design_matrix(
            train_rows,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        x_test, _ = build_design_matrix(
            test_rows,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            numeric_means=metadata["numeric_means"],
            numeric_stds=metadata["numeric_stds"],
            categorical_vocabs=metadata["categorical_vocabs"],
        )
        feature_names = metadata["feature_names"]
        model = fit_softmax_regression(x_train, y[train_idx], n_classes=n_classes)
        pred = model.predict(x_test)
        scores.append(balanced_accuracy(y[test_idx], pred, n_classes))
        cm_total += confusion_matrix(y[test_idx], pred, n_classes)

    return {
        "feature_names": feature_names,
        "balanced_accuracy_mean": float(np.mean(scores)),
        "balanced_accuracy_std": float(np.std(scores)),
        "balanced_accuracy_per_fold": [float(x) for x in scores],
        "confusion_matrix": cm_total.tolist(),
        "per_class_metrics": precision_recall_f1(cm_total),
    }


def evaluate_tree_feature_set(
    rows: List[Dict[str, object]],
    *,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> Dict[str, object]:
    y = rows_to_labels(rows)
    n_classes = len(LABEL_ORDER)
    scores = []
    cm_total = np.zeros((n_classes, n_classes), dtype=int)

    for train_idx, test_idx in folds:
        train_rows = [rows[int(i)] for i in train_idx]
        test_rows = [rows[int(i)] for i in test_idx]
        x_train, metadata = build_design_matrix(
            train_rows,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        x_test, _ = build_design_matrix(
            test_rows,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            numeric_means=metadata["numeric_means"],
            numeric_stds=metadata["numeric_stds"],
            categorical_vocabs=metadata["categorical_vocabs"],
        )
        model = fit_tree(x_train, y[train_idx], n_classes=n_classes, max_depth=2, min_samples_leaf=10)
        pred = predict_tree(model, x_test)
        scores.append(balanced_accuracy(y[test_idx], pred, n_classes))
        cm_total += confusion_matrix(y[test_idx], pred, n_classes)

    return {
        "balanced_accuracy_mean": float(np.mean(scores)),
        "balanced_accuracy_std": float(np.std(scores)),
        "balanced_accuracy_per_fold": [float(x) for x in scores],
        "confusion_matrix": cm_total.tolist(),
        "per_class_metrics": precision_recall_f1(cm_total),
    }


def permutation_importance_for_feature_set(
    rows: List[Dict[str, object]],
    *,
    numeric_features: Sequence[str],
    categorical_features: Sequence[str],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    seed: int,
    permute_feature: str,
    permute_kind: str,
) -> Dict[str, object]:
    y = rows_to_labels(rows)
    n_classes = len(LABEL_ORDER)
    rng = np.random.default_rng(seed)
    baseline_scores = []
    drops = []

    for train_idx, test_idx in folds:
        train_rows = [rows[int(i)] for i in train_idx]
        test_rows = [rows[int(i)] for i in test_idx]
        x_train, metadata = build_design_matrix(
            train_rows,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
        )
        x_test, _ = build_design_matrix(
            test_rows,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            numeric_means=metadata["numeric_means"],
            numeric_stds=metadata["numeric_stds"],
            categorical_vocabs=metadata["categorical_vocabs"],
        )
        model = fit_softmax_regression(x_train, y[train_idx], n_classes=n_classes)
        baseline_pred = model.predict(x_test)
        baseline_score = balanced_accuracy(y[test_idx], baseline_pred, n_classes)
        baseline_scores.append(baseline_score)

        permuted_rows = [dict(row) for row in test_rows]
        permutation = rng.permutation(len(permuted_rows))
        permuted_values = [test_rows[int(i)][permute_feature] for i in permutation]
        for row_idx, value in enumerate(permuted_values):
            permuted_rows[row_idx][permute_feature] = value

        x_perm, _ = build_design_matrix(
            permuted_rows,
            numeric_features=numeric_features,
            categorical_features=categorical_features,
            numeric_means=metadata["numeric_means"],
            numeric_stds=metadata["numeric_stds"],
            categorical_vocabs=metadata["categorical_vocabs"],
        )
        perm_pred = model.predict(x_perm)
        perm_score = balanced_accuracy(y[test_idx], perm_pred, n_classes)
        drops.append(float(baseline_score - perm_score))

    return {
        "feature": permute_feature,
        "kind": permute_kind,
        "baseline_balanced_accuracy_mean": float(np.mean(baseline_scores)),
        "accuracy_drop_mean": float(np.mean(drops)),
        "accuracy_drop_std": float(np.std(drops)),
        "accuracy_drop_per_fold": [float(x) for x in drops],
    }


def write_csv(path: Path, rows: Sequence[Dict[str, object]], fieldnames: Sequence[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def svg_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def make_gain_bar_svg(results: Sequence[Dict[str, object]], baseline: float, output_path: Path) -> None:
    width = 1220
    height = 680
    margin_left = 110
    margin_right = 36
    margin_top = 82
    margin_bottom = 180
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    gains = [r["raw_scales_plus_proxy"]["gain_vs_raw_scales"] for r in results]
    y_min = min(min(gains), -0.08)
    y_max = max(max(gains), 0.02)
    span = y_max - y_min if y_max > y_min else 1.0

    def y_to_px(value: float) -> float:
        return margin_top + plot_h - (value - y_min) / span * plot_h

    zero_y = y_to_px(0.0)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfbf7"/>',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" font-size="24" font-family="Georgia, serif" fill="#181818">Proxy Gain vs Raw Scales</text>',
        f'<text x="{width/2:.1f}" y="63" text-anchor="middle" font-size="14" font-family="Helvetica, Arial, sans-serif" fill="#444">Raw scales logistic balanced accuracy = {baseline:.4f}</text>',
        f'<line x1="{margin_left}" y1="{zero_y:.1f}" x2="{margin_left + plot_w}" y2="{zero_y:.1f}" stroke="#333" stroke-width="1.2"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#333"/>',
    ]

    for tick in np.linspace(y_min, y_max, 7):
        y_px = y_to_px(tick)
        lines.append(f'<line x1="{margin_left - 6}" y1="{y_px:.1f}" x2="{margin_left}" y2="{y_px:.1f}" stroke="#333"/>')
        lines.append(f'<text x="{margin_left - 10}" y="{y_px + 4:.1f}" text-anchor="end" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#333">{tick:.3f}</text>')
        lines.append(f'<line x1="{margin_left}" y1="{y_px:.1f}" x2="{margin_left + plot_w}" y2="{y_px:.1f}" stroke="#ece7de" stroke-width="1"/>')

    group_w = plot_w / max(len(results), 1)
    bar_w = min(58.0, group_w * 0.5)
    for idx, result in enumerate(results):
        center_x = margin_left + group_w * (idx + 0.5)
        gain = result["raw_scales_plus_proxy"]["gain_vs_raw_scales"]
        bar_h = abs(y_to_px(gain) - zero_y)
        bar_y = min(y_to_px(gain), zero_y)
        color = "#2c7fb8" if gain >= 0 else "#cf5c36"
        lines.append(f'<rect x="{center_x - bar_w/2:.1f}" y="{bar_y:.1f}" width="{bar_w:.1f}" height="{bar_h:.1f}" fill="{color}"/>')
        lines.append(f'<text x="{center_x:.1f}" y="{bar_y - 8:.1f}" text-anchor="middle" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#222">{gain:+.3f}</text>')
        lines.append(f'<text x="{center_x:.1f}" y="{margin_top + plot_h + 28}" text-anchor="middle" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#222" transform="rotate(20 {center_x:.1f} {margin_top + plot_h + 28})">{svg_escape(result["proxy_display_name"])}</text>')

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def make_best_proxy_scatter_svg(
    rows: Sequence[Dict[str, object]],
    *,
    proxy_key: str,
    proxy_display_name: str,
    output_path: Path,
) -> None:
    width = 980
    height = 720
    margin_left = 110
    margin_right = 36
    margin_top = 78
    margin_bottom = 90
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    x_vals = [float(row[proxy_key]) for row in rows]
    y_vals = [float(row["num_colloc"]) for row in rows]
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    x_span = x_max - x_min if x_max > x_min else 1.0
    y_log = [math.log10(v) for v in y_vals]
    y_log_min, y_log_max = min(y_log), max(y_log)
    y_span = y_log_max - y_log_min if y_log_max > y_log_min else 1.0

    def x_to_px(value: float) -> float:
        return margin_left + (value - x_min) / x_span * plot_w

    def y_to_px(value: float) -> float:
        return margin_top + plot_h - (math.log10(value) - y_log_min) / y_span * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf6"/>',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" font-size="24" font-family="Georgia, serif" fill="#1d1d1d">Best Proxy Scatter: {svg_escape(proxy_display_name)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#333"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#333"/>',
    ]

    for tick in np.linspace(x_min, x_max, 6):
        x_px = x_to_px(tick)
        lines.append(f'<line x1="{x_px:.1f}" y1="{margin_top + plot_h}" x2="{x_px:.1f}" y2="{margin_top + plot_h + 5}" stroke="#333"/>')
        lines.append(f'<text x="{x_px:.1f}" y="{margin_top + plot_h + 22}" text-anchor="middle" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#333">{tick:.3g}</text>')
    for tick in np.linspace(y_log_min, y_log_max, 6):
        y_px = margin_top + plot_h - (tick - y_log_min) / y_span * plot_h
        lines.append(f'<line x1="{margin_left - 5}" y1="{y_px:.1f}" x2="{margin_left}" y2="{y_px:.1f}" stroke="#333"/>')
        lines.append(f'<text x="{margin_left - 10}" y="{y_px + 4:.1f}" text-anchor="end" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#333">{10**tick:.3g}</text>')

    for row in rows:
        lines.append(
            f'<circle cx="{x_to_px(float(row[proxy_key])):.1f}" cy="{y_to_px(float(row["num_colloc"])):.1f}" r="5.0" fill="{COLOR_MAP[str(row["regime_label"])]}" fill-opacity="0.72" stroke="#fff" stroke-width="0.8"/>'
        )

    lines.append(f'<text x="{width/2:.1f}" y="{height - 22}" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#222">{svg_escape(proxy_display_name)}</text>')
    lines.append(f'<text x="26" y="{height/2:.1f}" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#222" transform="rotate(-90 26 {height/2:.1f})">num_colloc</text>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_report(
    path: Path,
    *,
    rows: Sequence[Dict[str, object]],
    raw_scales_result: Dict[str, object],
    full_current_result: Dict[str, object],
    proxy_results: Sequence[Dict[str, object]],
    best_proxy_result: Dict[str, object],
) -> None:
    lines = [
        "Convection Proxy Sweep V2",
        "",
        f"Rows: {len(rows)}",
        f"Class counts: {dict(Counter(str(row['regime_label']) for row in rows))}",
        "",
        f"Raw scales only logistic balanced accuracy: {raw_scales_result['balanced_accuracy_mean']:.4f}",
        f"Full current logistic balanced accuracy: {full_current_result['balanced_accuracy_mean']:.4f}",
        "",
        f"Best proxy by raw_scales+proxy gain: {best_proxy_result['proxy_key']} ({best_proxy_result['proxy_display_name']})",
        f"  proxy_only balanced accuracy: {best_proxy_result['proxy_only']['balanced_accuracy_mean']:.4f}",
        f"  raw_scales+proxy balanced accuracy: {best_proxy_result['raw_scales_plus_proxy']['balanced_accuracy_mean']:.4f}",
        f"  gain vs raw_scales_only: {best_proxy_result['raw_scales_plus_proxy']['gain_vs_raw_scales']:+.4f}",
        f"  proxy+optimizer+phase balanced accuracy: {best_proxy_result['proxy_plus_optimizer_phase']['balanced_accuracy_mean']:.4f}",
        "",
    ]
    if best_proxy_result["raw_scales_plus_proxy"]["gain_vs_raw_scales"] >= 0.01:
        lines.append("Interpretation")
        lines.append("  At least one proxy shows a non-trivial gain over raw scales and is worth further investigation.")
    else:
        lines.append("Interpretation")
        lines.append("  No proxy shows a convincing gain over raw scales. The current evidence still looks more like raw scale predictability than a compact PDE-aware proxy.")
    lines.append("")
    lines.append("Top Proxies by Gain")
    for result in sorted(proxy_results, key=lambda r: r["raw_scales_plus_proxy"]["gain_vs_raw_scales"], reverse=True)[:5]:
        lines.append(
            f"  {result['proxy_key']}: gain {result['raw_scales_plus_proxy']['gain_vs_raw_scales']:+.4f}, "
            f"proxy_only {result['proxy_only']['balanced_accuracy_mean']:.4f}, "
            f"importance {result['raw_scales_plus_proxy']['permutation_importance']['accuracy_drop_mean']:.4f}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    base_rows = load_rows(args.input_csv)
    proxy_registry = build_proxy_registry()
    rows = add_proxy_columns(base_rows, proxy_registry)
    labels = rows_to_labels(rows)
    folds = stratified_kfold_indices(labels, n_splits=args.folds, seed=args.seed)

    raw_scales_result = evaluate_logistic_feature_set(
        rows,
        numeric_features=["log_beta", "log_num_colloc"],
        categorical_features=[],
        folds=folds,
    )
    full_current_result = evaluate_logistic_feature_set(
        rows,
        numeric_features=["log_beta", "log_num_colloc", "resolution_ratio_linear"],
        categorical_features=["optimizer", "phase"],
        folds=folds,
    )

    proxy_results = []
    for spec in proxy_registry:
        proxy_only = evaluate_logistic_feature_set(
            rows,
            numeric_features=[spec.key],
            categorical_features=[],
            folds=folds,
        )
        raw_plus_proxy = evaluate_logistic_feature_set(
            rows,
            numeric_features=["log_beta", "log_num_colloc", spec.key],
            categorical_features=[],
            folds=folds,
        )
        raw_plus_proxy["gain_vs_raw_scales"] = float(raw_plus_proxy["balanced_accuracy_mean"] - raw_scales_result["balanced_accuracy_mean"])
        raw_plus_proxy["permutation_importance"] = permutation_importance_for_feature_set(
            rows,
            numeric_features=["log_beta", "log_num_colloc", spec.key],
            categorical_features=[],
            folds=folds,
            seed=args.seed,
            permute_feature=spec.key,
            permute_kind="numeric",
        )
        proxy_plus_optimizer_phase = evaluate_logistic_feature_set(
            rows,
            numeric_features=[spec.key],
            categorical_features=["optimizer", "phase"],
            folds=folds,
        )
        proxy_results.append(
            {
                "proxy_key": spec.key,
                "proxy_display_name": spec.display_name,
                "proxy_only": proxy_only,
                "raw_scales_plus_proxy": raw_plus_proxy,
                "proxy_plus_optimizer_phase": proxy_plus_optimizer_phase,
            }
        )

    ranked = sorted(proxy_results, key=lambda r: r["raw_scales_plus_proxy"]["gain_vs_raw_scales"], reverse=True)
    best_proxy_result = ranked[0]

    top2_for_tree = ranked[:2]
    for result in top2_for_tree:
        result["tree_check"] = evaluate_tree_feature_set(
            rows,
            numeric_features=["log_beta", "log_num_colloc", result["proxy_key"]],
            categorical_features=[],
            folds=folds,
        )

    fieldnames = [
        "source",
        "optimizer",
        "phase",
        "beta",
        "num_colloc",
        "log_beta",
        "log_num_colloc",
        "resolution_ratio",
        "regime_label",
    ] + [spec.key for spec in proxy_registry]
    write_csv(args.output_dir / "convection_proxy_sweep_table_v2.csv", rows, fieldnames)

    make_gain_bar_svg(ranked, raw_scales_result["balanced_accuracy_mean"], args.output_dir / "convection_proxy_gain_vs_raw_scales.svg")
    make_best_proxy_scatter_svg(
        rows,
        proxy_key=best_proxy_result["proxy_key"],
        proxy_display_name=best_proxy_result["proxy_display_name"],
        output_path=args.output_dir / "convection_best_proxy_scatter.svg",
    )

    summary = {
        "input_csv": str(args.input_csv),
        "row_count": len(rows),
        "class_counts": dict(Counter(str(row["regime_label"]) for row in rows)),
        "fold_count": args.folds,
        "class_order": LABEL_ORDER,
        "proxy_registry": [{"key": spec.key, "display_name": spec.display_name} for spec in proxy_registry],
        "raw_scales_only": raw_scales_result,
        "full_current": full_current_result,
        "proxy_results": proxy_results,
        "best_proxy": {
            "proxy_key": best_proxy_result["proxy_key"],
            "proxy_display_name": best_proxy_result["proxy_display_name"],
            "gain_vs_raw_scales": best_proxy_result["raw_scales_plus_proxy"]["gain_vs_raw_scales"],
        },
    }
    write_json(args.output_dir / "convection_proxy_sweep_results_v2.json", summary)
    write_report(
        args.output_dir / "convection_proxy_sweep_report_v2.txt",
        rows=rows,
        raw_scales_result=raw_scales_result,
        full_current_result=full_current_result,
        proxy_results=proxy_results,
        best_proxy_result=best_proxy_result,
    )

    print(f"Wrote {args.output_dir / 'convection_proxy_sweep_results_v2.json'}")
    print(f"Wrote {args.output_dir / 'convection_proxy_sweep_report_v2.txt'}")
    print(f"Wrote {args.output_dir / 'convection_proxy_sweep_table_v2.csv'}")
    print(f"Wrote {args.output_dir / 'convection_proxy_gain_vs_raw_scales.svg'}")
    print(f"Wrote {args.output_dir / 'convection_best_proxy_scatter.svg'}")
    print(f"Raw scales logistic balanced accuracy: {raw_scales_result['balanced_accuracy_mean']:.4f}")
    print(f"Best proxy: {best_proxy_result['proxy_key']} gain {best_proxy_result['raw_scales_plus_proxy']['gain_vs_raw_scales']:+.4f}")


if __name__ == "__main__":
    main()
