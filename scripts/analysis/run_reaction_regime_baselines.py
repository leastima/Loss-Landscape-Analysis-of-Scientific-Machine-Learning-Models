#!/usr/bin/env python3
"""
Run a minimal regime-prediction baseline for the reaction regime table.

This implementation mirrors the convection baseline approach while adapting
to the currently available single-source/single-phase reaction setup.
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


DEFAULT_INPUT = Path("fig2/reaction_regime_predictor_v0/reaction_regime_table_v0.csv")
DEFAULT_OUTPUT_DIR = Path("fig2/reaction_regime_predictor_v0/baseline_v0")
LABEL_ORDER = ["good", "underfitting", "overfitting"]
COLOR_MAP = {
    "good": "#1b9e77",
    "underfitting": "#d95f02",
    "overfitting": "#7570b3",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run reaction regime predictor baselines.")
    parser.add_argument("--input-csv", type=Path, default=DEFAULT_INPUT, help="Reaction regime CSV path.")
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
                    "reaction_param": float(row["reaction_param"]),
                    "num_colloc": float(row["num_colloc"]),
                    "log_param": float(row["log_param"]),
                    "log_num_colloc": float(row["log_num_colloc"]),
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


def evaluate_feature_set(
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


def svg_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def make_scatter_svg(rows: Sequence[Dict[str, object]], output_path: Path) -> None:
    width = 980
    height = 720
    margin_left = 110
    margin_right = 36
    margin_top = 78
    margin_bottom = 90
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom

    x_vals = [math.log10(float(row["reaction_param"])) for row in rows]
    y_vals = [math.log10(float(row["num_colloc"])) for row in rows]
    x_min, x_max = min(x_vals), max(x_vals)
    y_min, y_max = min(y_vals), max(y_vals)
    x_span = x_max - x_min if x_max > x_min else 1.0
    y_span = y_max - y_min if y_max > y_min else 1.0

    def x_to_px(value: float) -> float:
        return margin_left + (math.log10(value) - x_min) / x_span * plot_w

    def y_to_px(value: float) -> float:
        return margin_top + plot_h - (math.log10(value) - y_min) / y_span * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fbfaf6"/>',
        '<text x="490" y="36" text-anchor="middle" font-size="24" font-family="Georgia, serif" fill="#1d1d1d">Reaction Regime Scatter</text>',
        f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#333"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#333"/>',
    ]

    for tick in np.linspace(x_min, x_max, 6):
        x_px = margin_left + (tick - x_min) / x_span * plot_w
        lines.append(f'<line x1="{x_px:.1f}" y1="{margin_top + plot_h}" x2="{x_px:.1f}" y2="{margin_top + plot_h + 5}" stroke="#333"/>')
        lines.append(f'<text x="{x_px:.1f}" y="{margin_top + plot_h + 22}" text-anchor="middle" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#333">{10**tick:.3g}</text>')
    for tick in np.linspace(y_min, y_max, 6):
        y_px = margin_top + plot_h - (tick - y_min) / y_span * plot_h
        lines.append(f'<line x1="{margin_left - 5}" y1="{y_px:.1f}" x2="{margin_left}" y2="{y_px:.1f}" stroke="#333"/>')
        lines.append(f'<text x="{margin_left - 10}" y="{y_px + 4:.1f}" text-anchor="end" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#333">{10**tick:.3g}</text>')

    for row in rows:
        lines.append(
            f'<circle cx="{x_to_px(float(row["reaction_param"])):.1f}" cy="{y_to_px(float(row["num_colloc"])):.1f}" r="5.0" fill="{COLOR_MAP[str(row["regime_label"])]}" fill-opacity="0.72" stroke="#fff" stroke-width="0.8"/>'
        )

    lines.append('<text x="490" y="698" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#222">reaction_param</text>')
    lines.append(f'<text x="26" y="{height/2:.1f}" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#222" transform="rotate(-90 26 {height/2:.1f})">num_colloc</text>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_report(
    path: Path,
    *,
    rows: Sequence[Dict[str, object]],
    descriptor_only: Dict[str, object],
    note_single_source: bool,
) -> None:
    lines = [
        "Reaction Regime Predictor Baseline V0",
        "",
        f"Rows: {len(rows)}",
        f"Class counts: {dict(Counter(str(row['regime_label']) for row in rows))}",
        "",
        "Descriptor Only",
        f"  Balanced accuracy mean: {descriptor_only['balanced_accuracy_mean']:.4f}",
        f"  Balanced accuracy std:  {descriptor_only['balanced_accuracy_std']:.4f}",
        "",
        "Interpretation",
        "  This run tests whether reaction regime is predictable from pre-training scale descriptors alone.",
    ]
    if note_single_source:
        lines.append("  This family currently tests descriptor-only predictability, not optimizer attribution.")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = load_rows(args.input_csv)
    labels = rows_to_labels(rows)
    folds = stratified_kfold_indices(labels, n_splits=args.folds, seed=args.seed)

    unique_optimizers = sorted({str(row["optimizer"]) for row in rows})
    unique_phases = sorted({str(row["phase"]) for row in rows})
    single_source_mode = len(unique_optimizers) == 1 and len(unique_phases) == 1

    descriptor_only = evaluate_feature_set(
        rows,
        numeric_features=["log_param", "log_num_colloc"],
        categorical_features=[],
        folds=folds,
    )

    full_result = descriptor_only
    categorical_only = None
    if not single_source_mode:
        full_result = evaluate_feature_set(
            rows,
            numeric_features=["log_param", "log_num_colloc"],
            categorical_features=["optimizer", "phase"],
            folds=folds,
        )
        categorical_only = evaluate_feature_set(
            rows,
            numeric_features=[],
            categorical_features=["optimizer", "phase"],
            folds=folds,
        )

    make_scatter_svg(rows, args.output_dir / "reaction_regime_scatter.svg")

    summary = {
        "input_csv": str(args.input_csv),
        "row_count": len(rows),
        "class_counts": dict(Counter(str(row["regime_label"]) for row in rows)),
        "fold_count": args.folds,
        "class_order": LABEL_ORDER,
        "single_source_mode": single_source_mode,
        "descriptor_only": descriptor_only,
        "full": full_result,
        "categorical_only": categorical_only,
    }

    write_json(args.output_dir / "reaction_regime_baseline_results_v0.json", summary)
    write_report(
        args.output_dir / "reaction_regime_baseline_report_v0.txt",
        rows=rows,
        descriptor_only=descriptor_only,
        note_single_source=single_source_mode,
    )

    print(f"Wrote {args.output_dir / 'reaction_regime_baseline_results_v0.json'}")
    print(f"Wrote {args.output_dir / 'reaction_regime_baseline_report_v0.txt'}")
    print(f"Wrote {args.output_dir / 'reaction_regime_scatter.svg'}")
    print(f"Descriptor-only balanced accuracy: {descriptor_only['balanced_accuracy_mean']:.4f}")


if __name__ == "__main__":
    main()
