#!/usr/bin/env python3
"""
Run anti-triviality checks for pre-training regime prediction across convection and reaction.

This script focuses on three validation styles:
  - random stratified CV within each family
  - blocked holdout by parameter bands / collocation bands within each family
  - cross-family transfer between convection and reaction

The implementation stays dependency-light and uses pure numpy logistic regression.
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


DEFAULT_CONVECTION_INPUT = Path("fig2/convection_regime_predictor_v0/convection_regime_table_v0.csv")
DEFAULT_REACTION_INPUT = Path("fig2/reaction_regime_predictor_v0/reaction_regime_table_v0.csv")
DEFAULT_OUTPUT_DIR = Path("fig2/pretraining_generalization_v1")
LABEL_ORDER = ["good", "underfitting", "overfitting"]

FEATURE_SET_REGISTRY = [
    {
        "key": "raw_family_specific",
        "display_name": "Raw Family Specific",
        "numeric": ["log_param", "log_num_colloc"],
    },
    {
        "key": "normalized_family_aware",
        "display_name": "Normalized Family Aware",
        "numeric": ["log_param", "log_resolution_gap_linear"],
    },
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run pre-training generalization checks.")
    parser.add_argument("--convection-csv", type=Path, default=DEFAULT_CONVECTION_INPUT, help="Convection regime table CSV.")
    parser.add_argument("--reaction-csv", type=Path, default=DEFAULT_REACTION_INPUT, help="Reaction regime table CSV.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument("--folds", type=int, default=5, help="Random stratified fold count.")
    parser.add_argument("--blocked-bands", type=int, default=4, help="Number of blocked bands for param/collocation holdout.")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args()


def load_table(path: Path) -> List[Dict[str, object]]:
    with path.open("r", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        rows = []
        for row in reader:
            family = row["pde_family"]
            if family == "convection":
                param = float(row["beta"])
                log_param = float(row["log_beta"])
                input_json = row.get("train_json", "")
            elif family == "reaction":
                param = float(row["reaction_param"])
                log_param = float(row["log_param"])
                input_json = row.get("input_json", "")
            else:
                raise ValueError(f"Unsupported pde_family={family!r} in {path}.")

            log_num_colloc = float(row["log_num_colloc"])
            rows.append(
                {
                    "source": row["source"],
                    "pde_family": family,
                    "optimizer": row["optimizer"],
                    "phase": row["phase"],
                    "param": param,
                    "log_param": log_param,
                    "num_colloc": float(row["num_colloc"]),
                    "log_num_colloc": log_num_colloc,
                    "log_resolution_gap_linear": log_num_colloc - log_param,
                    "regime_label": row["regime_label"],
                    "input_ref": input_json,
                }
            )
    if not rows:
        raise ValueError(f"No rows loaded from {path}.")
    return rows


def rows_to_labels(rows: Sequence[Dict[str, object]]) -> np.ndarray:
    label_map = {label: idx for idx, label in enumerate(LABEL_ORDER)}
    return np.array([label_map[str(row["regime_label"])] for row in rows], dtype=int)


def build_design_matrix(
    rows: Sequence[Dict[str, object]],
    *,
    numeric_features: Sequence[str],
    means: Optional[np.ndarray] = None,
    stds: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, Dict[str, object]]:
    matrix = np.array([[float(row[name]) for name in numeric_features] for row in rows], dtype=float)
    if means is None:
        means = matrix.mean(axis=0)
    if stds is None:
        stds = matrix.std(axis=0)
    stds = np.where(stds <= 0, 1.0, stds)
    scaled = (matrix - means) / stds
    return scaled, {"means": means, "stds": stds, "feature_names": list(numeric_features)}


def softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(shifted)
    return exp / exp.sum(axis=1, keepdims=True)


@dataclass
class SoftmaxModel:
    weights: np.ndarray
    bias: np.ndarray

    def predict(self, x: np.ndarray) -> np.ndarray:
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
    class_weights = np.zeros(n_classes, dtype=float)
    positive_mask = class_counts > 0
    class_weights[positive_mask] = n_samples / (n_classes * class_counts[positive_mask])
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


def make_blocked_folds(rows: Sequence[Dict[str, object]], *, key: str, n_bands: int) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], Dict[str, object]]:
    values = np.array([float(row[key]) for row in rows], dtype=float)
    unique_values = np.array(sorted(set(values.tolist())), dtype=float)
    groups = [band.tolist() for band in np.array_split(unique_values, min(n_bands, len(unique_values))) if len(band) > 0]
    folds = []
    skipped = []
    labels = rows_to_labels(rows)
    all_indices = np.arange(len(rows))

    for band_idx, band_values in enumerate(groups):
        band_set = set(float(v) for v in band_values)
        test_mask = np.array([float(row[key]) in band_set for row in rows], dtype=bool)
        test_idx = all_indices[test_mask]
        train_idx = all_indices[~test_mask]
        train_classes = set(labels[train_idx].tolist())
        test_classes = set(labels[test_idx].tolist())
        if len(test_idx) == 0 or len(train_idx) == 0 or len(train_classes) < 2 or len(test_classes) < 2:
            skipped.append(
                {
                    "band_index": band_idx,
                    "band_values": band_values,
                    "reason": "insufficient_class_coverage",
                    "train_class_count": len(train_classes),
                    "test_class_count": len(test_classes),
                    "train_size": int(len(train_idx)),
                    "test_size": int(len(test_idx)),
                }
            )
            continue
        folds.append((train_idx, test_idx))

    info = {
        "blocking_key": key,
        "requested_bands": n_bands,
        "constructed_bands": len(groups),
        "valid_fold_count": len(folds),
        "skipped_bands": skipped,
    }
    return folds, info


def evaluate_folds(
    rows: List[Dict[str, object]],
    *,
    numeric_features: Sequence[str],
    folds: List[Tuple[np.ndarray, np.ndarray]],
) -> Optional[Dict[str, object]]:
    if not folds:
        return None
    y = rows_to_labels(rows)
    n_classes = len(LABEL_ORDER)
    scores = []
    cm_total = np.zeros((n_classes, n_classes), dtype=int)
    feature_names = None

    for train_idx, test_idx in folds:
        train_rows = [rows[int(i)] for i in train_idx]
        test_rows = [rows[int(i)] for i in test_idx]
        x_train, metadata = build_design_matrix(train_rows, numeric_features=numeric_features)
        x_test, _ = build_design_matrix(
            test_rows,
            numeric_features=numeric_features,
            means=metadata["means"],
            stds=metadata["stds"],
        )
        feature_names = metadata["feature_names"]
        model = fit_softmax_regression(x_train, y[train_idx], n_classes=n_classes)
        pred = model.predict(x_test)
        scores.append(balanced_accuracy(y[test_idx], pred, n_classes))
        cm_total += confusion_matrix(y[test_idx], pred, n_classes)

    return {
        "feature_names": feature_names,
        "fold_count": len(folds),
        "balanced_accuracy_mean": float(np.mean(scores)),
        "balanced_accuracy_std": float(np.std(scores)),
        "balanced_accuracy_per_fold": [float(x) for x in scores],
        "confusion_matrix": cm_total.tolist(),
        "per_class_metrics": precision_recall_f1(cm_total),
    }


def evaluate_cross_family_transfer(
    train_rows: List[Dict[str, object]],
    test_rows: List[Dict[str, object]],
    *,
    numeric_features: Sequence[str],
) -> Dict[str, object]:
    y_train = rows_to_labels(train_rows)
    y_test = rows_to_labels(test_rows)
    n_classes = len(LABEL_ORDER)
    x_train, metadata = build_design_matrix(train_rows, numeric_features=numeric_features)
    x_test, _ = build_design_matrix(
        test_rows,
        numeric_features=numeric_features,
        means=metadata["means"],
        stds=metadata["stds"],
    )
    model = fit_softmax_regression(x_train, y_train, n_classes=n_classes)
    pred = model.predict(x_test)
    cm = confusion_matrix(y_test, pred, n_classes)
    return {
        "feature_names": list(numeric_features),
        "balanced_accuracy": balanced_accuracy(y_test, pred, n_classes),
        "confusion_matrix": cm.tolist(),
        "per_class_metrics": precision_recall_f1(cm),
        "train_size": len(train_rows),
        "test_size": len(test_rows),
    }


def svg_escape(text: str) -> str:
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")


def make_grouped_bar_svg(
    groups: Sequence[Dict[str, object]],
    *,
    title: str,
    subtitle: Optional[str],
    output_path: Path,
) -> None:
    width = 1220
    height = 720
    margin_left = 100
    margin_right = 40
    margin_top = 88
    margin_bottom = 170
    plot_w = width - margin_left - margin_right
    plot_h = height - margin_top - margin_bottom
    y_max = 1.0

    def y_to_px(value: float) -> float:
        return margin_top + plot_h - (value / y_max) * plot_h

    lines = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="#fcfbf7"/>',
        f'<text x="{width/2:.1f}" y="38" text-anchor="middle" font-size="24" font-family="Georgia, serif" fill="#181818">{svg_escape(title)}</text>',
    ]
    if subtitle:
        lines.append(f'<text x="{width/2:.1f}" y="62" text-anchor="middle" font-size="14" font-family="Helvetica, Arial, sans-serif" fill="#444">{svg_escape(subtitle)}</text>')

    lines.extend(
        [
            f'<line x1="{margin_left}" y1="{margin_top + plot_h}" x2="{margin_left + plot_w}" y2="{margin_top + plot_h}" stroke="#333"/>',
            f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{margin_top + plot_h}" stroke="#333"/>',
        ]
    )

    for tick in np.linspace(0.0, 1.0, 6):
        y_px = y_to_px(float(tick))
        lines.append(f'<line x1="{margin_left - 6}" y1="{y_px:.1f}" x2="{margin_left}" y2="{y_px:.1f}" stroke="#333"/>')
        lines.append(f'<text x="{margin_left - 10}" y="{y_px + 4:.1f}" text-anchor="end" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#333">{tick:.2f}</text>')
        lines.append(f'<line x1="{margin_left}" y1="{y_px:.1f}" x2="{margin_left + plot_w}" y2="{y_px:.1f}" stroke="#ece7de" stroke-width="1"/>')

    group_w = plot_w / max(len(groups), 1)
    bar_w = min(48.0, group_w * 0.22)
    colors = {"raw_family_specific": "#2c7fb8", "normalized_family_aware": "#f28e2b"}
    offsets = {"raw_family_specific": -bar_w * 0.7, "normalized_family_aware": bar_w * 0.7}

    for idx, group in enumerate(groups):
        center_x = margin_left + group_w * (idx + 0.5)
        for feature_key in ["raw_family_specific", "normalized_family_aware"]:
            value = group["values"].get(feature_key)
            if value is None:
                continue
            x = center_x + offsets[feature_key] - bar_w / 2.0
            y = y_to_px(value)
            h = margin_top + plot_h - y
            lines.append(f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{colors[feature_key]}"/>')
            lines.append(f'<text x="{x + bar_w/2:.1f}" y="{y - 8:.1f}" text-anchor="middle" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#222">{value:.3f}</text>')
        lines.append(f'<text x="{center_x:.1f}" y="{margin_top + plot_h + 26}" text-anchor="middle" font-size="11" font-family="Helvetica, Arial, sans-serif" fill="#222" transform="rotate(18 {center_x:.1f} {margin_top + plot_h + 26})">{svg_escape(group["label"])}</text>')

    legend_x = width - 250
    legend_y = 92
    lines.append(f'<rect x="{legend_x}" y="{legend_y}" width="180" height="60" rx="10" fill="#fffefb" stroke="#ded8cb"/>')
    lines.append(f'<rect x="{legend_x + 14}" y="{legend_y + 16}" width="16" height="12" fill="#2c7fb8"/>')
    lines.append(f'<text x="{legend_x + 40}" y="{legend_y + 26}" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#222">raw_family_specific</text>')
    lines.append(f'<rect x="{legend_x + 14}" y="{legend_y + 36}" width="16" height="12" fill="#f28e2b"/>')
    lines.append(f'<text x="{legend_x + 40}" y="{legend_y + 46}" font-size="12" font-family="Helvetica, Arial, sans-serif" fill="#222">normalized_family_aware</text>')
    lines.append("</svg>")
    output_path.write_text("\n".join(lines), encoding="utf-8")


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_report(
    path: Path,
    *,
    family_results: Dict[str, object],
    cross_family_results: Dict[str, object],
) -> None:
    lines = [
        "Pre-Training Generalization Checks V1",
        "",
    ]

    for family_name, family_data in family_results.items():
        raw_random = family_data["random_stratified"]["raw_family_specific"]["balanced_accuracy_mean"]
        raw_param = family_data["blocked_by_param"]["raw_family_specific"]
        raw_colloc = family_data["blocked_by_num_colloc"]["raw_family_specific"]
        norm_random = family_data["random_stratified"]["normalized_family_aware"]["balanced_accuracy_mean"]
        norm_transfer_note = family_data["blocked_by_param"]["normalized_family_aware"]
        lines.extend(
            [
                f"{family_name.capitalize()}",
                f"  Random raw_family_specific: {raw_random:.4f}",
                f"  Random normalized_family_aware: {norm_random:.4f}",
                f"  Blocked-by-param raw_family_specific: {raw_param['balanced_accuracy_mean']:.4f}" if raw_param else "  Blocked-by-param raw_family_specific: skipped",
                f"  Blocked-by-num_colloc raw_family_specific: {raw_colloc['balanced_accuracy_mean']:.4f}" if raw_colloc else "  Blocked-by-num_colloc raw_family_specific: skipped",
                f"  Blocked-by-param normalized_family_aware: {norm_transfer_note['balanced_accuracy_mean']:.4f}" if norm_transfer_note else "  Blocked-by-param normalized_family_aware: skipped",
                "",
            ]
        )

    lines.extend(
        [
            "Cross-Family Transfer",
            f"  convection -> reaction raw_family_specific: {cross_family_results['convection_to_reaction']['raw_family_specific']['balanced_accuracy']:.4f}",
            f"  convection -> reaction normalized_family_aware: {cross_family_results['convection_to_reaction']['normalized_family_aware']['balanced_accuracy']:.4f}",
            f"  reaction -> convection raw_family_specific: {cross_family_results['reaction_to_convection']['raw_family_specific']['balanced_accuracy']:.4f}",
            f"  reaction -> convection normalized_family_aware: {cross_family_results['reaction_to_convection']['normalized_family_aware']['balanced_accuracy']:.4f}",
            "",
        ]
    )

    # Reviewer-style interpretation
    lines.append("Interpretation")
    conv_random = family_results["convection"]["random_stratified"]["raw_family_specific"]["balanced_accuracy_mean"]
    conv_param = family_results["convection"]["blocked_by_param"]["raw_family_specific"]
    react_random = family_results["reaction"]["random_stratified"]["raw_family_specific"]["balanced_accuracy_mean"]
    react_param = family_results["reaction"]["blocked_by_param"]["raw_family_specific"]
    if conv_param and conv_param["balanced_accuracy_mean"] < conv_random - 0.1:
        lines.append("  Convection shows a meaningful drop under blocked-by-parameter evaluation, so interpolation is easier than extrapolation.")
    else:
        lines.append("  Convection retains strong performance under blocked-by-parameter evaluation, which argues against pure grid memorization.")
    if react_param and react_param["balanced_accuracy_mean"] < react_random - 0.1:
        lines.append("  Reaction also becomes harder under blocked evaluation, suggesting stronger extrapolative tests matter.")
    else:
        lines.append("  Reaction remains reasonably strong under blocked evaluation.")

    c2r_raw = cross_family_results["convection_to_reaction"]["raw_family_specific"]["balanced_accuracy"]
    c2r_norm = cross_family_results["convection_to_reaction"]["normalized_family_aware"]["balanced_accuracy"]
    r2c_raw = cross_family_results["reaction_to_convection"]["raw_family_specific"]["balanced_accuracy"]
    r2c_norm = cross_family_results["reaction_to_convection"]["normalized_family_aware"]["balanced_accuracy"]
    if c2r_norm > c2r_raw or r2c_norm > r2c_raw:
        lines.append("  Normalized descriptors show at least some transfer advantage across families, which is the strongest current evidence for non-trivial structure.")
    else:
        lines.append("  Normalized descriptors do not currently outperform raw scales in transfer, so a strong physics-aware claim is still premature.")
    lines.append("  The safest current statement is that within-family pre-training predictability is strong, but more transferable descriptors are still needed.")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    convection_rows = load_table(args.convection_csv)
    reaction_rows = load_table(args.reaction_csv)
    combined_rows = convection_rows + reaction_rows

    family_rows = {
        "convection": convection_rows,
        "reaction": reaction_rows,
    }

    family_results: Dict[str, object] = {}
    for family_name, rows in family_rows.items():
        labels = rows_to_labels(rows)
        random_folds = stratified_kfold_indices(labels, n_splits=args.folds, seed=args.seed)
        param_folds, param_info = make_blocked_folds(rows, key="param", n_bands=args.blocked_bands)
        colloc_folds, colloc_info = make_blocked_folds(rows, key="num_colloc", n_bands=args.blocked_bands)

        family_result = {
            "row_count": len(rows),
            "class_counts": dict(Counter(str(row["regime_label"]) for row in rows)),
            "blocking_info": {
                "param": param_info,
                "num_colloc": colloc_info,
            },
            "random_stratified": {},
            "blocked_by_param": {},
            "blocked_by_num_colloc": {},
        }

        for feature_spec in FEATURE_SET_REGISTRY:
            feature_key = feature_spec["key"]
            numeric_features = feature_spec["numeric"]
            family_result["random_stratified"][feature_key] = evaluate_folds(rows, numeric_features=numeric_features, folds=random_folds)
            family_result["blocked_by_param"][feature_key] = evaluate_folds(rows, numeric_features=numeric_features, folds=param_folds)
            family_result["blocked_by_num_colloc"][feature_key] = evaluate_folds(rows, numeric_features=numeric_features, folds=colloc_folds)

        family_results[family_name] = family_result

    cross_family_results = {
        "convection_to_reaction": {},
        "reaction_to_convection": {},
    }
    for feature_spec in FEATURE_SET_REGISTRY:
        feature_key = feature_spec["key"]
        numeric_features = feature_spec["numeric"]
        cross_family_results["convection_to_reaction"][feature_key] = evaluate_cross_family_transfer(
            convection_rows,
            reaction_rows,
            numeric_features=numeric_features,
        )
        cross_family_results["reaction_to_convection"][feature_key] = evaluate_cross_family_transfer(
            reaction_rows,
            convection_rows,
            numeric_features=numeric_features,
        )

    blocked_groups = []
    for family_name in ["convection", "reaction"]:
        for split_key, label in [
            ("random_stratified", "Random"),
            ("blocked_by_param", "Blocked Param"),
            ("blocked_by_num_colloc", "Blocked Ncolloc"),
        ]:
            blocked_groups.append(
                {
                    "label": f"{family_name}:{label}",
                    "values": {
                        feature_spec["key"]: (
                            family_results[family_name][split_key][feature_spec["key"]]["balanced_accuracy_mean"]
                            if family_results[family_name][split_key][feature_spec["key"]] is not None
                            else None
                        )
                        for feature_spec in FEATURE_SET_REGISTRY
                    },
                }
            )

    transfer_groups = [
        {
            "label": "conv -> react",
            "values": {
                feature_spec["key"]: cross_family_results["convection_to_reaction"][feature_spec["key"]]["balanced_accuracy"]
                for feature_spec in FEATURE_SET_REGISTRY
            },
        },
        {
            "label": "react -> conv",
            "values": {
                feature_spec["key"]: cross_family_results["reaction_to_convection"][feature_spec["key"]]["balanced_accuracy"]
                for feature_spec in FEATURE_SET_REGISTRY
            },
        },
    ]

    make_grouped_bar_svg(
        blocked_groups,
        title="Blocked vs Random Balanced Accuracy",
        subtitle="Within-family evaluation under stronger generalization tests",
        output_path=args.output_dir / "blocked_vs_random_accuracy.svg",
    )
    make_grouped_bar_svg(
        transfer_groups,
        title="Cross-Family Transfer Balanced Accuracy",
        subtitle="Train on one family, test on the other",
        output_path=args.output_dir / "cross_family_transfer_accuracy.svg",
    )

    summary = {
        "inputs": {
            "convection_csv": str(args.convection_csv),
            "reaction_csv": str(args.reaction_csv),
        },
        "row_counts": {
            "convection": len(convection_rows),
            "reaction": len(reaction_rows),
            "combined": len(combined_rows),
        },
        "feature_sets": FEATURE_SET_REGISTRY,
        "family_results": family_results,
        "cross_family_results": cross_family_results,
    }

    write_json(args.output_dir / "pretraining_generalization_results_v1.json", summary)
    write_report(
        args.output_dir / "pretraining_generalization_report_v1.txt",
        family_results=family_results,
        cross_family_results=cross_family_results,
    )

    print(f"Wrote {args.output_dir / 'pretraining_generalization_results_v1.json'}")
    print(f"Wrote {args.output_dir / 'pretraining_generalization_report_v1.txt'}")
    print(f"Wrote {args.output_dir / 'blocked_vs_random_accuracy.svg'}")
    print(f"Wrote {args.output_dir / 'cross_family_transfer_accuracy.svg'}")
    print(
        "Convection raw random / blocked-param:",
        f"{family_results['convection']['random_stratified']['raw_family_specific']['balanced_accuracy_mean']:.4f}",
        "/",
        "skipped" if family_results["convection"]["blocked_by_param"]["raw_family_specific"] is None else f"{family_results['convection']['blocked_by_param']['raw_family_specific']['balanced_accuracy_mean']:.4f}",
    )


if __name__ == "__main__":
    main()
