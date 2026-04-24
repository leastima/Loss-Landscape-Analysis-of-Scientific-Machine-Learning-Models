#!/usr/bin/env python3
"""
Run feature ablations and simple permutation importance for the convection regime predictor.

This script intentionally stays dependency-light:
  - pure numpy models and metrics
  - SVG output written directly
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_INPUT = Path("fig2/convection_regime_predictor_v0/convection_regime_table_v0.csv")
DEFAULT_OUTPUT_DIR = Path("fig2/convection_regime_predictor_v0/ablation_v1")
LABEL_ORDER = ["good", "underfitting", "overfitting"]
COLOR_MAP = {
    "good": "#1b9e77",
    "underfitting": "#d95f02",
    "overfitting": "#7570b3",
}

FEATURE_SET_REGISTRY = [
    {
        "key": "full",
        "display_name": "Full",
        "numeric": ["log_beta", "log_num_colloc", "resolution_ratio"],
        "categorical": ["optimizer", "phase"],
    },
    {
        "key": "no_optimizer_phase",
        "display_name": "No Optimizer/Phase",
        "numeric": ["log_beta", "log_num_colloc", "resolution_ratio"],
        "categorical": [],
    },
    {
        "key": "raw_scales_only",
        "display_name": "Raw Scales Only",
        "numeric": ["log_beta", "log_num_colloc"],
        "categorical": [],
    },
    {
        "key": "ratio_only",
        "display_name": "Ratio Only",
        "numeric": ["resolution_ratio"],
        "categorical": [],
    },
    {
        "key": "ratio_plus_optimizer",
        "display_name": "Ratio + Optimizer/Phase",
        "numeric": ["resolution_ratio"],
        "categorical": ["optimizer", "phase"],
    },
    {
        "key": "categorical_only",
        "display_name": "Categorical Only",
        "numeric": [],
        "categorical": ["optimizer", "phase"],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run convection regime predictor ablations.")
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
        categorical_vocabs = {
            feature: sorted({str(row[feature]) for row in rows})
            for feature in categorical_features
        }

    for feature in categorical_features:
        vocab = categorical_vocabs[feature]
        index = {name: idx for idx, name in enumerate(vocab)}
        one_hot = np.zeros((len(rows), len(vocab)), dtype=float)
        for row_idx, row in enumerate(rows):
            one_hot[row_idx, index[str(row[feature])]] = 1.0
        parts.append(one_hot)
        feature_names.extend([f"{feature}={value}" for value in vocab])

    if not parts:
        matrix = np.zeros((len(rows), 0), dtype=float)
    else:
        matrix = np.concatenate(parts, axis=1)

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
        if x.shape[1] == 0:
            logits = np.tile(self.bias, (x.shape[0], 1))
        else:
            logits = x @ self.weights + self.bias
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


def run_single_feature_set(
    rows: List[Dict[str, object]],
    *,
    feature_spec: Dict[str, object],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> Dict[str, object]:
    del seed
    y = rows_to_labels(rows)
    n_classes = len(LABEL_ORDER)

    logistic_scores = []
    tree_scores = []
    logistic_cm = np.zeros((n_classes, n_classes), dtype=int)
    tree_cm = np.zeros((n_classes, n_classes), dtype=int)
    feature_names = None

    for train_idx, test_idx in folds:
        train_rows = [rows[int(i)] for i in train_idx]
        test_rows = [rows[int(i)] for i in test_idx]

        x_train, metadata = build_design_matrix(
            train_rows,
            numeric_features=feature_spec["numeric"],
            categorical_features=feature_spec["categorical"],
        )
        x_test, _ = build_design_matrix(
            test_rows,
            numeric_features=feature_spec["numeric"],
            categorical_features=feature_spec["categorical"],
            numeric_means=metadata["numeric_means"],
            numeric_stds=metadata["numeric_stds"],
            categorical_vocabs=metadata["categorical_vocabs"],
        )
        feature_names = metadata["feature_names"]
        y_train = y[train_idx]
        y_test = y[test_idx]

        logistic_model = fit_softmax_regression(x_train, y_train, n_classes=n_classes)
        logistic_pred = logistic_model.predict(x_test)
        logistic_scores.append(balanced_accuracy(y_test, logistic_pred, n_classes))
        logistic_cm += confusion_matrix(y_test, logistic_pred, n_classes)

        tree_model = fit_tree(x_train, y_train, n_classes=n_classes, max_depth=2, min_samples_leaf=10)
        tree_pred = predict_tree(tree_model, x_test)
        tree_scores.append(balanced_accuracy(y_test, tree_pred, n_classes))
        tree_cm += confusion_matrix(y_test, tree_pred, n_classes)

    return {
        "feature_set": feature_spec["key"],
        "display_name": feature_spec["display_name"],
        "feature_names": feature_names,
        "logistic_regression": {
            "balanced_accuracy_mean": float(np.mean(logistic_scores)),
            "balanced_accuracy_std": float(np.std(logistic_scores)),
            "balanced_accuracy_per_fold": [float(x) for x in logistic_scores],
            "confusion_matrix": logistic_cm.tolist(),
            "per_class_metrics": precision_recall_f1(logistic_cm),
        },
        "decision_tree_depth2": {
            "balanced_accuracy_mean": float(np.mean(tree_scores)),
            "balanced_accuracy_std": float(np.std(tree_scores)),
            "balanced_accuracy_per_fold": [float(x) for x in tree_scores],
            "confusion_matrix": tree_cm.tolist(),
            "per_class_metrics": precision_recall_f1(tree_cm),
        },
    }


def permutation_importance(
    rows: List[Dict[str, object]],
    folds: List[Tuple[np.ndarray, np.ndarray]],
    seed: int,
) -> Dict[str, object]:
    y = rows_to_labels(rows)
    n_classes = len(LABEL_ORDER)
    feature_spec = next(spec for spec in FEATURE_SET_REGISTRY if spec["key"] == "full")
    feature_groups = {
        "log_beta": {"numeric": ["log_beta"], "categorical": []},
        "log_num_colloc": {"numeric": ["log_num_colloc"], "categorical": []},
        "resolution_ratio": {"numeric": ["resolution_ratio"], "categorical": []},
        "optimizer": {"numeric": [], "categorical": ["optimizer"]},
        "phase": {"numeric": [], "categorical": ["phase"]},
    }
    rng = np.random.default_rng(seed)
    baseline_scores = []
    drops = {name: [] for name in feature_groups}

    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        train_rows = [rows[int(i)] for i in train_idx]
        test_rows = [rows[int(i)] for i in test_idx]

        x_train, metadata = build_design_matrix(
            train_rows,
            numeric_features=feature_spec["numeric"],
            categorical_features=feature_spec["categorical"],
        )
        x_test, _ = build_design_matrix(
            test_rows,
            numeric_features=feature_spec["numeric"],
            categorical_features=feature_spec["categorical"],
            numeric_means=metadata["numeric_means"],
            numeric_stds=metadata["numeric_stds"],
            categorical_vocabs=metadata["categorical_vocabs"],
        )
        model = fit_softmax_regression(x_train, y[train_idx], n_classes=n_classes)
        baseline_pred = model.predict(x_test)
        baseline_score = balanced_accuracy(y[test_idx], baseline_pred, n_classes)
        baseline_scores.append(baseline_score)

        for group_name, group_spec in feature_groups.items():
            permuted_rows = []
            for row in test_rows:
                permuted_rows.append(dict(row))
            permutation = rng.permutation(len(permuted_rows))

            for feature in group_spec["numeric"]:
                values = [float(test_rows[int(i)][feature]) for i in permutation]
                for row_idx, value in enumerate(values):
                    permuted_rows[row_idx][feature] = value

            for feature in group_spec["categorical"]:
                values = [str(test_rows[int(i)][feature]) for i in permutation]
                for row_idx, value in enumerate(values):
                    permuted_rows[row_idx][feature] = value

            x_perm, _ = build_design_matrix(
                permuted_rows,
                numeric_features=feature_spec["numeric"],
                categorical_features=feature_spec["categorical"],
                numeric_means=metadata["numeric_means"],
                numeric_stds=metadata["numeric_stds"],
                categorical_vocabs=metadata["categorical_vocabs"],
            )
            perm_pred = model.predict(x_perm)
            perm_score = balanced_accuracy(y[test_idx], perm_pred, n_classes)
            drops[group_name].append(float(baseline_score - perm_score))

    return {
        "baseline_balanced_accuracy_mean": float(np.mean(baseline_scores)),
        "feature_importance": {
            name: {
                "accuracy_drop_mean": float(np.mean(values)),
                "accuracy_drop_std": float(np.std(values)),
                "accuracy_drop_per_fold": [float(x) for x in values],
            }
            for name, values in drops.items()
        },
    }


def svg_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def tick_values(vmin: float, vmax: float, num_ticks: int = 5) -> List[float]:
    if vmax <= vmin:
        return [vmin]
    return [vmin + i * (vmax - vmin) / (num_ticks - 1) for i in range(num_ticks)]


def make_optimizer_facet_scatter_svg(
    rows: Sequence[Dict[str, object]],
    *,
    x_key: str,
    y_key: str,
    title: str,
    x_label: str,
    y_label: str,
    output_path: Path,
    log_x: bool = False,
    log_y: bool = False,
) -> None:
    optimizers = sorted({str(row["optimizer"]) for row in rows})
    width = 1320
    height = 560
    header_h = 54
    footer_h = 72
    panel_w = 360
    panel_h = 340
    gap = 38
    margin_left = 64
    margin_top = 86

    def transform(value: float, use_log: bool) -> float:
        return math.log10(value) if use_log else value

    x_vals = [transform(float(row[x_key]), log_x) for row in rows]
    y_vals = [transform(float(row[y_key]), log_y) for row in rows]
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    x_span = x_max - x_min if x_max > x_min else 1.0
    y_span = y_max - y_min if y_max > y_min else 1.0

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfbf7"/>',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" font-size="24" font-family="Georgia, serif" fill="#181818">{svg_escape(title)}</text>',
    ]

    for panel_idx, optimizer in enumerate(optimizers):
        panel_x = margin_left + panel_idx * (panel_w + gap)
        panel_y = margin_top
        plot_left = panel_x + 56
        plot_top = panel_y + 24
        plot_w = panel_w - 78
        plot_h = panel_h - 62

        lines.append(f'<rect x="{panel_x}" y="{panel_y}" width="{panel_w}" height="{panel_h}" rx="14" fill="#fffefb" stroke="#ded8cb"/>')
        lines.append(f'<text x="{panel_x + panel_w/2:.1f}" y="{panel_y + 18}" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#222">{svg_escape(optimizer)}</text>')
        lines.append(f'<line x1="{plot_left}" y1="{plot_top + plot_h}" x2="{plot_left + plot_w}" y2="{plot_top + plot_h}" stroke="#333"/>')
        lines.append(f'<line x1="{plot_left}" y1="{plot_top}" x2="{plot_left}" y2="{plot_top + plot_h}" stroke="#333"/>')

        for tick in tick_values(x_min, x_max):
            x_px = plot_left + (tick - x_min) / x_span * plot_w
            label = f"{10**tick:.3g}" if log_x else f"{tick:.3g}"
            lines.append(f'<line x1="{x_px:.1f}" y1="{plot_top + plot_h}" x2="{x_px:.1f}" y2="{plot_top + plot_h + 5}" stroke="#333"/>')
            lines.append(f'<text x="{x_px:.1f}" y="{plot_top + plot_h + 20}" text-anchor="middle" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#333">{svg_escape(label)}</text>')

        for tick in tick_values(y_min, y_max):
            y_px = plot_top + plot_h - (tick - y_min) / y_span * plot_h
            label = f"{10**tick:.3g}" if log_y else f"{tick:.3g}"
            lines.append(f'<line x1="{plot_left - 5}" y1="{y_px:.1f}" x2="{plot_left}" y2="{y_px:.1f}" stroke="#333"/>')
            lines.append(f'<text x="{plot_left - 8}" y="{y_px + 4:.1f}" text-anchor="end" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#333">{svg_escape(label)}</text>')

        for row in rows:
            if str(row["optimizer"]) != optimizer:
                continue
            x_val = transform(float(row[x_key]), log_x)
            y_val = transform(float(row[y_key]), log_y)
            x_px = plot_left + (x_val - x_min) / x_span * plot_w
            y_px = plot_top + plot_h - (y_val - y_min) / y_span * plot_h
            lines.append(
                f'<circle cx="{x_px:.1f}" cy="{y_px:.1f}" r="4.6" fill="{COLOR_MAP[str(row["regime_label"])]}" fill-opacity="0.72" stroke="#fff" stroke-width="0.7"/>'
            )

    lines.append(f'<text x="{width/2:.1f}" y="{height - 20}" text-anchor="middle" font-size="17" font-family="Helvetica, Arial, sans-serif" fill="#222">{svg_escape(x_label)}</text>')
    lines.append(f'<text x="24" y="{margin_top + panel_h/2:.1f}" text-anchor="middle" font-size="17" font-family="Helvetica, Arial, sans-serif" fill="#222" transform="rotate(-90 24 {margin_top + panel_h/2:.1f})">{svg_escape(y_label)}</text>')

    legend_x = width - 212
    legend_y = height - 102
    lines.append(f'<rect x="{legend_x}" y="{legend_y}" width="164" height="78" rx="10" fill="#fffefb" stroke="#ded8cb"/>')
    for idx, label in enumerate(LABEL_ORDER):
        cy = legend_y + 20 + idx * 21
        lines.append(f'<circle cx="{legend_x + 16}" cy="{cy}" r="5.5" fill="{COLOR_MAP[label]}"/>')
        lines.append(f'<text x="{legend_x + 31}" y="{cy + 4}" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#222">{svg_escape(label)}</text>')

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def make_ablation_bar_svg(results: Sequence[Dict[str, object]], output_path: Path) -> None:
    width = 1080
    height = 640
    margin_left = 92
    margin_right = 36
    margin_top = 76
    margin_bottom = 160
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    max_value = max(
        max(r["logistic_regression"]["balanced_accuracy_mean"], r["decision_tree_depth2"]["balanced_accuracy_mean"])
        for r in results
    )
    y_max = max(1.0, max_value + 0.08)

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfbf7"/>',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" font-size="24" font-family="Georgia, serif" fill="#181818">Ablation Balanced Accuracy</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#333"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#333"/>',
    ]

    for tick in np.linspace(0.0, y_max, 6):
        y_px = margin_top + plot_h - (tick / y_max) * plot_h
        lines.append(f'<line x1="{margin_left - 6}" y1="{y_px:.1f}" x2="{margin_left}" y2="{y_px:.1f}" stroke="#333"/>')
        lines.append(f'<text x="{margin_left - 10}" y="{y_px + 4:.1f}" text-anchor="end" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#333">{tick:.2f}</text>')
        if tick > 0:
            lines.append(f'<line x1="{margin_left}" y1="{y_px:.1f}" x2="{margin_left + plot_w}" y2="{y_px:.1f}" stroke="#ece7de" stroke-width="1"/>')

    group_width = plot_w / max(len(results), 1)
    bar_width = min(54.0, group_width * 0.28)
    for idx, result in enumerate(results):
        center_x = margin_left + group_width * (idx + 0.5)
        logi = result["logistic_regression"]["balanced_accuracy_mean"]
        tree = result["decision_tree_depth2"]["balanced_accuracy_mean"]
        logi_h = (logi / y_max) * plot_h
        tree_h = (tree / y_max) * plot_h
        logi_x = center_x - bar_width - 6
        tree_x = center_x + 6
        lines.append(f'<rect x="{logi_x:.1f}" y="{margin_top + plot_h - logi_h:.1f}" width="{bar_width:.1f}" height="{logi_h:.1f}" fill="#2c7fb8"/>')
        lines.append(f'<rect x="{tree_x:.1f}" y="{margin_top + plot_h - tree_h:.1f}" width="{bar_width:.1f}" height="{tree_h:.1f}" fill="#f28e2b"/>')
        lines.append(f'<text x="{center_x:.1f}" y="{margin_top + plot_h + 28}" text-anchor="middle" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#222" transform="rotate(20 {center_x:.1f} {margin_top + plot_h + 28})">{svg_escape(result["display_name"])}</text>')
        lines.append(f'<text x="{logi_x + bar_width/2:.1f}" y="{margin_top + plot_h - logi_h - 8:.1f}" text-anchor="middle" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#222">{logi:.3f}</text>')
        lines.append(f'<text x="{tree_x + bar_width/2:.1f}" y="{margin_top + plot_h - tree_h - 8:.1f}" text-anchor="middle" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#222">{tree:.3f}</text>')

    legend_x = width - 200
    legend_y = 88
    lines.append(f'<rect x="{legend_x}" y="{legend_y}" width="146" height="60" rx="10" fill="#fffefb" stroke="#ded8cb"/>')
    lines.append(f'<rect x="{legend_x + 14}" y="{legend_y + 16}" width="16" height="12" fill="#2c7fb8"/>')
    lines.append(f'<text x="{legend_x + 40}" y="{legend_y + 26}" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#222">Logistic</text>')
    lines.append(f'<rect x="{legend_x + 14}" y="{legend_y + 36}" width="16" height="12" fill="#f28e2b"/>')
    lines.append(f'<text x="{legend_x + 40}" y="{legend_y + 46}" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#222">Tree depth=2</text>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_report(
    path: Path,
    rows: Sequence[Dict[str, object]],
    ablation_results: Sequence[Dict[str, object]],
    importance: Dict[str, object],
) -> None:
    by_key = {result["feature_set"]: result for result in ablation_results}
    full_logi = by_key["full"]["logistic_regression"]["balanced_accuracy_mean"]
    no_opt = by_key["no_optimizer_phase"]["logistic_regression"]["balanced_accuracy_mean"]
    raw_only = by_key["raw_scales_only"]["logistic_regression"]["balanced_accuracy_mean"]
    ratio_only = by_key["ratio_only"]["logistic_regression"]["balanced_accuracy_mean"]
    ratio_plus_opt = by_key["ratio_plus_optimizer"]["logistic_regression"]["balanced_accuracy_mean"]
    categorical_only = by_key["categorical_only"]["logistic_regression"]["balanced_accuracy_mean"]
    lines = [
        "Convection Regime Predictor Ablation V1",
        "",
        f"Rows: {len(rows)}",
        f"Class counts: {dict(Counter(str(row['regime_label']) for row in rows))}",
        "",
        "Headline",
        f"  Full logistic balanced accuracy: {full_logi:.4f}",
        f"  Removing optimizer/phase changes logistic balanced accuracy to: {no_opt:.4f} (drop {full_logi - no_opt:.4f})",
        f"  Raw scales only logistic balanced accuracy: {raw_only:.4f}",
        f"  Ratio only logistic balanced accuracy: {ratio_only:.4f}",
        f"  Ratio + optimizer/phase logistic balanced accuracy: {ratio_plus_opt:.4f}",
        f"  Categorical only logistic balanced accuracy: {categorical_only:.4f}",
        "",
        "Interpretation",
        "  If no_optimizer_phase stays strong, pre-training descriptors carry standalone signal.",
        "  If ratio_only or ratio_plus_optimizer beats raw_scales_only, the normalized ratio adds value beyond raw scales.",
        "  If categorical_only approaches full, treat optimizer/phase leakage risk as a caveat.",
        "",
        "Permutation Importance (Full Logistic)",
    ]
    for feature_name, stats in importance["feature_importance"].items():
        lines.append(f"  {feature_name}: mean accuracy drop {stats['accuracy_drop_mean']:.4f} ± {stats['accuracy_drop_std']:.4f}")
    lines.append("")
    lines.append("Caveat")
    lines.append("  convection_lbfgs and convection_nncg still share the same label distribution under the fixed-threshold regime definition.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.input_csv)
    labels = rows_to_labels(rows)
    folds = stratified_kfold_indices(labels, n_splits=args.folds, seed=args.seed)

    ablation_results = []
    for feature_spec in FEATURE_SET_REGISTRY:
        ablation_results.append(run_single_feature_set(rows, feature_spec=feature_spec, folds=folds, seed=args.seed))

    full_logistic = next(result for result in ablation_results if result["feature_set"] == "full")["logistic_regression"]["balanced_accuracy_mean"]
    full_tree = next(result for result in ablation_results if result["feature_set"] == "full")["decision_tree_depth2"]["balanced_accuracy_mean"]
    for result in ablation_results:
        result["logistic_regression"]["balanced_accuracy_drop_vs_full"] = float(full_logistic - result["logistic_regression"]["balanced_accuracy_mean"])
        result["decision_tree_depth2"]["balanced_accuracy_drop_vs_full"] = float(full_tree - result["decision_tree_depth2"]["balanced_accuracy_mean"])

    importance = permutation_importance(rows, folds=folds, seed=args.seed)

    make_optimizer_facet_scatter_svg(
        rows,
        x_key="beta",
        y_key="num_colloc",
        title="Convection Regime by Optimizer: beta vs num_colloc",
        x_label="beta",
        y_label="num_colloc",
        output_path=args.output_dir / "convection_regime_beta_vs_num_colloc_by_optimizer.svg",
        log_x=True,
        log_y=True,
    )
    make_optimizer_facet_scatter_svg(
        rows,
        x_key="resolution_ratio",
        y_key="beta",
        title="Convection Regime by Optimizer: resolution_ratio vs beta",
        x_label="resolution_ratio = num_colloc / beta",
        y_label="beta",
        output_path=args.output_dir / "convection_regime_resolution_ratio_vs_beta_by_optimizer.svg",
        log_x=True,
        log_y=True,
    )
    make_ablation_bar_svg(ablation_results, args.output_dir / "convection_regime_ablation_balanced_accuracy.svg")

    summary = {
        "input_csv": str(args.input_csv),
        "row_count": len(rows),
        "class_counts": dict(Counter(str(row["regime_label"]) for row in rows)),
        "fold_count": args.folds,
        "class_order": LABEL_ORDER,
        "feature_sets": FEATURE_SET_REGISTRY,
        "ablation_results": ablation_results,
        "permutation_importance_full_logistic": importance,
    }

    write_json(args.output_dir / "convection_regime_ablation_results_v1.json", summary)
    write_report(args.output_dir / "convection_regime_ablation_report_v1.txt", rows, ablation_results, importance)

    print(f"Wrote {args.output_dir / 'convection_regime_ablation_results_v1.json'}")
    print(f"Wrote {args.output_dir / 'convection_regime_ablation_report_v1.txt'}")
    print(f"Wrote {args.output_dir / 'convection_regime_beta_vs_num_colloc_by_optimizer.svg'}")
    print(f"Wrote {args.output_dir / 'convection_regime_resolution_ratio_vs_beta_by_optimizer.svg'}")
    print(f"Wrote {args.output_dir / 'convection_regime_ablation_balanced_accuracy.svg'}")
    print(f"Full logistic balanced accuracy: {full_logistic:.4f}")
    print(f"No-optimizer/phase logistic balanced accuracy: {next(r for r in ablation_results if r['feature_set'] == 'no_optimizer_phase')['logistic_regression']['balanced_accuracy_mean']:.4f}")


if __name__ == "__main__":
    main()
