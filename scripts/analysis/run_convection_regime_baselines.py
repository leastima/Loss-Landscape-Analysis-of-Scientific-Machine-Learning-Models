#!/usr/bin/env python3
"""
Run minimal regime-prediction baselines on the convection regime table.

This script intentionally avoids non-bundled ML/plotting dependencies:
  - multinomial logistic regression is implemented with numpy
  - a shallow CART-style tree is implemented with numpy
  - plots are written as plain SVG
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np


DEFAULT_INPUT = Path("fig2/convection_regime_predictor_v0/convection_regime_table_v0.csv")
DEFAULT_OUTPUT_DIR = Path("fig2/convection_regime_predictor_v0/baseline_v0")
LABEL_ORDER = ["good", "underfitting", "overfitting"]
COLOR_MAP = {
    "good": "#1b9e77",
    "underfitting": "#d95f02",
    "overfitting": "#7570b3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run baseline classifiers on the convection regime table.")
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT, help="Long-table CSV path.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--folds", type=int, default=5, help="Number of stratified CV folds.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for CV shuffling.")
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


def stratified_kfold_indices(labels: Sequence[int], n_splits: int, seed: int) -> List[Tuple[np.ndarray, np.ndarray]]:
    if n_splits < 2:
        raise ValueError("n_splits must be >= 2.")

    labels = np.asarray(labels, dtype=int)
    rng = np.random.default_rng(seed)
    per_class_indices: Dict[int, np.ndarray] = {}
    for cls in sorted(set(labels.tolist())):
        idx = np.where(labels == cls)[0]
        rng.shuffle(idx)
        per_class_indices[cls] = idx

    fold_buckets: List[List[int]] = [[] for _ in range(n_splits)]
    for idx in per_class_indices.values():
        splits = np.array_split(idx, n_splits)
        for fold_idx, split in enumerate(splits):
            fold_buckets[fold_idx].extend(split.tolist())

    folds: List[Tuple[np.ndarray, np.ndarray]] = []
    all_indices = np.arange(len(labels))
    for fold_idx in range(n_splits):
        test_idx = np.array(sorted(fold_buckets[fold_idx]), dtype=int)
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[test_idx] = False
        train_idx = all_indices[train_mask]
        folds.append((train_idx, test_idx))
    return folds


def build_design_matrix(
    rows: Sequence[Dict[str, object]],
    numeric_means: Optional[np.ndarray] = None,
    numeric_stds: Optional[np.ndarray] = None,
    optimizer_vocab: Optional[Sequence[str]] = None,
    phase_vocab: Optional[Sequence[str]] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    numeric = np.array(
        [[row["log_beta"], row["log_num_colloc"], row["resolution_ratio"]] for row in rows],
        dtype=float,
    )

    if numeric_means is None:
        numeric_means = numeric.mean(axis=0)
    if numeric_stds is None:
        numeric_stds = numeric.std(axis=0)
    numeric_stds = np.where(numeric_stds <= 0, 1.0, numeric_stds)
    numeric_scaled = (numeric - numeric_means) / numeric_stds

    if optimizer_vocab is None:
        optimizer_vocab = sorted({str(row["optimizer"]) for row in rows})
    if phase_vocab is None:
        phase_vocab = sorted({str(row["phase"]) for row in rows})

    optimizer_index = {name: idx for idx, name in enumerate(optimizer_vocab)}
    phase_index = {name: idx for idx, name in enumerate(phase_vocab)}

    optimizer_one_hot = np.zeros((len(rows), len(optimizer_vocab)), dtype=float)
    phase_one_hot = np.zeros((len(rows), len(phase_vocab)), dtype=float)
    for row_idx, row in enumerate(rows):
        optimizer_one_hot[row_idx, optimizer_index[str(row["optimizer"])]] = 1.0
        phase_one_hot[row_idx, phase_index[str(row["phase"])]] = 1.0

    matrix = np.concatenate([numeric_scaled, optimizer_one_hot, phase_one_hot], axis=1)
    metadata = {
        "numeric_means": numeric_means,
        "numeric_stds": numeric_stds,
        "optimizer_vocab": list(optimizer_vocab),
        "phase_vocab": list(phase_vocab),
        "feature_names": ["log_beta", "log_num_colloc", "resolution_ratio"]
        + [f"optimizer={name}" for name in optimizer_vocab]
        + [f"phase={name}" for name in phase_vocab],
    }
    return matrix, metadata


def rows_to_labels(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    label_map = {label: idx for idx, label in enumerate(LABEL_ORDER)}
    return np.array([label_map[str(row["regime_label"])] for row in rows], dtype=int)


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass
class SoftmaxModel:
    weights: np.ndarray
    bias: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
        probs = softmax(x @ self.weights + self.bias)
        return probs.argmax(axis=1)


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
        logits = x @ weights + bias
        probs = softmax(logits)
        error = (probs - y_one_hot) * sample_weights[:, None]
        grad_w = (x.T @ error) / n_samples + l2 * weights
        grad_b = error.mean(axis=0)
        weights -= learning_rate * grad_w
        bias -= learning_rate * grad_b

    return SoftmaxModel(weights=weights, bias=bias)


def gini_impurity(counts: np.ndarray) -> float:
    total = counts.sum()
    if total <= 0:
        return 0.0
    probs = counts / total
    return 1.0 - np.sum(probs * probs)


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


def best_split(x: np.ndarray, y: np.ndarray, n_classes: int) -> Tuple[Optional[int], Optional[float], float]:
    parent_counts = np.bincount(y, minlength=n_classes).astype(float)
    best_gain = 0.0
    best_feature = None
    best_threshold = None
    parent_impurity = gini_impurity(parent_counts)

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
            left_impurity = gini_impurity(left_counts)
            right_impurity = gini_impurity(right_counts)
            weighted_impurity = (left_size / len(sorted_y)) * left_impurity + (right_size / len(sorted_y)) * right_impurity
            gain = parent_impurity - weighted_impurity
            if gain > best_gain:
                best_gain = gain
                best_feature = feature_idx
                best_threshold = (current + next_value) / 2.0

    return best_feature, best_threshold, best_gain


def majority_class(y: np.ndarray) -> int:
    counts = np.bincount(y, minlength=len(LABEL_ORDER))
    return int(np.argmax(counts))


def fit_tree(x: np.ndarray, y: np.ndarray, *, n_classes: int, max_depth: int = 2, min_samples_leaf: int = 8) -> TreeNode:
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

    left = fit_tree(x[left_mask], y[left_mask], n_classes=n_classes, max_depth=max_depth - 1, min_samples_leaf=min_samples_leaf)
    right = fit_tree(x[right_mask], y[right_mask], n_classes=n_classes, max_depth=max_depth - 1, min_samples_leaf=min_samples_leaf)
    return TreeNode(
        prediction=prediction,
        feature_index=feature_idx,
        threshold=float(threshold),
        left=left,
        right=right,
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


def run_cv(rows: List[Dict[str, object]], n_splits: int, seed: int) -> Dict[str, object]:
    y = rows_to_labels(rows)
    folds = stratified_kfold_indices(y, n_splits=n_splits, seed=seed)
    n_classes = len(LABEL_ORDER)

    logistic_scores = []
    tree_scores = []
    logistic_cm = np.zeros((n_classes, n_classes), dtype=int)
    tree_cm = np.zeros((n_classes, n_classes), dtype=int)

    optimizer_vocab = sorted({str(row["optimizer"]) for row in rows})
    phase_vocab = sorted({str(row["phase"]) for row in rows})
    feature_names = None

    for train_idx, test_idx in folds:
        train_rows = [rows[int(i)] for i in train_idx]
        test_rows = [rows[int(i)] for i in test_idx]

        x_train, metadata = build_design_matrix(train_rows, optimizer_vocab=optimizer_vocab, phase_vocab=phase_vocab)
        x_test, _ = build_design_matrix(
            test_rows,
            numeric_means=metadata["numeric_means"],
            numeric_stds=metadata["numeric_stds"],
            optimizer_vocab=optimizer_vocab,
            phase_vocab=phase_vocab,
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
        "fold_count": n_splits,
        "class_order": LABEL_ORDER,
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


def svg_escape(text: str) -> str:
    return (
        text.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
        .replace('"', "&quot;")
    )


def make_scatter_svg(
    rows: Sequence[Dict[str, object]],
    *,
    x_key: str,
    y_key: str,
    x_label: str,
    y_label: str,
    title: str,
    output_path: Path,
    log_x: bool = False,
    log_y: bool = False,
) -> None:
    width = 980
    height = 720
    margin_left = 110
    margin_right = 40
    margin_top = 70
    margin_bottom = 90
    plot_width = width - margin_left - margin_right
    plot_height = height - margin_top - margin_bottom

    def transform_value(value: float, use_log: bool) -> float:
        return math.log10(value) if use_log else value

    x_values = [transform_value(float(row[x_key]), log_x) for row in rows]
    y_values = [transform_value(float(row[y_key]), log_y) for row in rows]
    x_min, x_max = min(x_values), max(x_values)
    y_min, y_max = min(y_values), max(y_values)
    x_span = x_max - x_min if x_max > x_min else 1.0
    y_span = y_max - y_min if y_max > y_min else 1.0

    def x_to_px(value: float) -> float:
        return margin_left + (value - x_min) / x_span * plot_width

    def y_to_px(value: float) -> float:
        return margin_top + plot_height - (value - y_min) / y_span * plot_height

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf6"/>',
        f'<text x="{width/2:.1f}" y="36" text-anchor="middle" font-size="24" font-family="Georgia, serif" fill="#1d1d1d">{svg_escape(title)}</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_height}" x2="{margin_left + plot_width}" y2="{margin_top + plot_height}" stroke="#333" stroke-width="1.5"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_height}" stroke="#333" stroke-width="1.5"/>',
    ]

    for tick_idx in range(6):
        frac = tick_idx / 5.0
        x_val = x_min + frac * x_span
        y_val = y_min + frac * y_span
        x_px = x_to_px(x_val)
        y_px = y_to_px(y_val)
        lines.append(f'<line x1="{x_px:.1f}" y1="{margin_top + plot_height}" x2="{x_px:.1f}" y2="{margin_top + plot_height + 6}" stroke="#333"/>')
        lines.append(f'<line x1="{margin_left - 6}" y1="{y_px:.1f}" x2="{margin_left}" y2="{y_px:.1f}" stroke="#333"/>')
        x_label_text = f"{10 ** x_val:.3g}" if log_x else f"{x_val:.3g}"
        y_label_text = f"{10 ** y_val:.3g}" if log_y else f"{y_val:.3g}"
        lines.append(f'<text x="{x_px:.1f}" y="{margin_top + plot_height + 24}" text-anchor="middle" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#333">{svg_escape(x_label_text)}</text>')
        lines.append(f'<text x="{margin_left - 12}" y="{y_px + 4:.1f}" text-anchor="end" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#333">{svg_escape(y_label_text)}</text>')

    for row in rows:
        x_val = transform_value(float(row[x_key]), log_x)
        y_val = transform_value(float(row[y_key]), log_y)
        px = x_to_px(x_val)
        py = y_to_px(y_val)
        color = COLOR_MAP[str(row["regime_label"])]
        lines.append(f'<circle cx="{px:.1f}" cy="{py:.1f}" r="5.4" fill="{color}" fill-opacity="0.68" stroke="#ffffff" stroke-width="0.8"/>')

    lines.append(f'<text x="{width/2:.1f}" y="{height - 24}" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#222">{svg_escape(x_label)}</text>')
    lines.append(
        f'<text x="28" y="{height/2:.1f}" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#222" transform="rotate(-90 28 {height/2:.1f})">{svg_escape(y_label)}</text>'
    )

    legend_x = width - 210
    legend_y = 96
    lines.append(f'<rect x="{legend_x}" y="{legend_y - 22}" width="165" height="90" rx="10" fill="#fffef9" stroke="#ddd5c8"/>')
    for idx, label in enumerate(LABEL_ORDER):
        cy = legend_y + idx * 24
        lines.append(f'<circle cx="{legend_x + 18}" cy="{cy}" r="6" fill="{COLOR_MAP[label]}" fill-opacity="0.8"/>')
        lines.append(f'<text x="{legend_x + 34}" y="{cy + 4}" font-size="13" font-family="Helvetica, Arial, sans-serif" fill="#222">{svg_escape(label)}</text>')

    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_text_report(path: Path, results: Dict[str, object], rows: Sequence[Dict[str, object]]) -> None:
    label_counts = Counter(str(row["regime_label"]) for row in rows)
    lines = [
        "Convection Regime Predictor Baseline V0",
        "",
        f"Rows: {len(rows)}",
        f"Class counts: {dict(label_counts)}",
        "",
        "Logistic Regression",
        f"  Balanced accuracy mean: {results['logistic_regression']['balanced_accuracy_mean']:.4f}",
        f"  Balanced accuracy std:  {results['logistic_regression']['balanced_accuracy_std']:.4f}",
        "",
        "Decision Tree (depth=2)",
        f"  Balanced accuracy mean: {results['decision_tree_depth2']['balanced_accuracy_mean']:.4f}",
        f"  Balanced accuracy std:  {results['decision_tree_depth2']['balanced_accuracy_std']:.4f}",
        "",
        "Caveat",
        "  convection_lbfgs and convection_nncg currently share identical regime counts under the fixed-threshold label definition.",
    ]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.input_csv)
    results = run_cv(rows, n_splits=args.folds, seed=args.seed)

    summary = {
        "input_csv": str(args.input_csv),
        "row_count": len(rows),
        "class_counts": dict(Counter(str(row["regime_label"]) for row in rows)),
        "cv_results": results,
    }

    make_scatter_svg(
        rows,
        x_key="beta",
        y_key="num_colloc",
        x_label="beta",
        y_label="num_colloc",
        title="Convection Regime Cells: beta vs num_colloc",
        output_path=args.output_dir / "convection_regime_beta_vs_num_colloc.svg",
        log_x=True,
        log_y=True,
    )
    make_scatter_svg(
        rows,
        x_key="resolution_ratio",
        y_key="beta",
        x_label="resolution_ratio = num_colloc / beta",
        y_label="beta",
        title="Convection Regime Cells: resolution_ratio vs beta",
        output_path=args.output_dir / "convection_regime_resolution_ratio_vs_beta.svg",
        log_x=True,
        log_y=True,
    )

    write_json(args.output_dir / "convection_regime_baseline_results_v0.json", summary)
    write_text_report(args.output_dir / "convection_regime_baseline_report_v0.txt", results, rows)

    print(f"Wrote {args.output_dir / 'convection_regime_baseline_results_v0.json'}")
    print(f"Wrote {args.output_dir / 'convection_regime_baseline_report_v0.txt'}")
    print(f"Wrote {args.output_dir / 'convection_regime_beta_vs_num_colloc.svg'}")
    print(f"Wrote {args.output_dir / 'convection_regime_resolution_ratio_vs_beta.svg'}")
    print(f"Logistic balanced accuracy mean: {results['logistic_regression']['balanced_accuracy_mean']:.4f}")
    print(f"Tree balanced accuracy mean: {results['decision_tree_depth2']['balanced_accuracy_mean']:.4f}")


if __name__ == "__main__":
    main()
