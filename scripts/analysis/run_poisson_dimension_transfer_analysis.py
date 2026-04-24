#!/usr/bin/env python3
"""Analyze Poisson dimension-transfer predictability from pre-training features.

This script intentionally evaluates config-level predictions rather than seed-level
predictions, because seed rows for the same config share identical pre-training
features and would otherwise leak across random train/test splits.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence, Tuple

import numpy as np


DEFAULT_TABLE = Path(
    "fig2/dimension_transfer_v1/poisson_regime_predictor_v0/poisson_regime_table_v0.csv"
)
DEFAULT_OUTPUT_DIR = Path(
    "fig2/dimension_transfer_v1/poisson_dimension_transfer_analysis_v0"
)


FEATURE_SETS = {
    "raw_scales": {
        "display": "raw: d + log(freq) + log(N)",
        "columns": ["dimension", "log_frequency_scale", "log_num_colloc"],
    },
    "normalized_gap": {
        "display": "normalized: d + log(N)-d log(freq)",
        "columns": ["dimension", "effective_resolution_gap"],
    },
    "normalized_full": {
        "display": "normalized full: d + log(freq) + gap",
        "columns": ["dimension", "log_frequency_scale", "effective_resolution_gap"],
    },
    "gap_only": {
        "display": "gap only",
        "columns": ["effective_resolution_gap"],
    },
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--table", type=Path, default=DEFAULT_TABLE)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--target", default="test_error")
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--ridge", type=float, default=1e-6)
    return parser.parse_args()


def finite_float(value: Any) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return out


def load_rows(table: Path, target: str) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with table.open("r", newline="") as f:
        reader = csv.DictReader(f)
        for raw in reader:
            dim = finite_float(raw.get("dimension"))
            freq = finite_float(raw.get("frequency_scale"))
            n_colloc = finite_float(raw.get("num_colloc"))
            y = finite_float(raw.get(target))
            train_loss = finite_float(raw.get("training_loss"))
            if dim is None or freq is None or n_colloc is None or y is None:
                continue
            if dim <= 0 or freq <= 0 or n_colloc <= 0 or y <= 0:
                continue
            row = dict(raw)
            row["dimension"] = int(round(dim))
            row["frequency_scale"] = float(freq)
            row["num_colloc"] = int(round(n_colloc))
            row["target"] = float(y)
            row["training_loss"] = train_loss
            row["log_frequency_scale"] = math.log10(float(freq))
            row["log_num_colloc"] = math.log10(float(n_colloc))
            row["effective_resolution_gap"] = row["log_num_colloc"] - row[
                "dimension"
            ] * row["log_frequency_scale"]
            row["log_target"] = math.log10(float(y))
            rows.append(row)
    if not rows:
        raise SystemExit(f"No valid rows found in {table}")
    return rows


def aggregate_configs(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    groups: Dict[Tuple[Any, ...], List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        key = (
            row["dimension"],
            row["frequency_scale"],
            row["num_colloc"],
            row.get("optimizer", ""),
            row.get("num_epochs", ""),
        )
        groups[key].append(row)

    aggregated: List[Dict[str, Any]] = []
    for key, group_rows in sorted(groups.items()):
        target_values = np.array([r["target"] for r in group_rows], dtype=float)
        log_targets = np.array([r["log_target"] for r in group_rows], dtype=float)
        training_losses = [
            r["training_loss"] for r in group_rows if r.get("training_loss") is not None
        ]
        first = group_rows[0]
        out = {
            "dimension": first["dimension"],
            "frequency_scale": first["frequency_scale"],
            "num_colloc": first["num_colloc"],
            "optimizer": first.get("optimizer", ""),
            "num_epochs": first.get("num_epochs", ""),
            "seeds": ",".join(
                str(seed)
                for seed in sorted(
                    {
                        int(r["seed"])
                        for r in group_rows
                        if str(r.get("seed", "")).strip() not in {"", "nan"}
                    }
                )
            ),
            "seed_count": len(group_rows),
            "target_mean": float(target_values.mean()),
            "target_std": float(target_values.std(ddof=0)),
            "log_target_mean": float(log_targets.mean()),
            "log_target_std": float(log_targets.std(ddof=0)),
            "training_loss_mean": float(np.mean(training_losses))
            if training_losses
            else None,
            "log_frequency_scale": first["log_frequency_scale"],
            "log_num_colloc": first["log_num_colloc"],
            "effective_resolution_gap": first["effective_resolution_gap"],
        }
        aggregated.append(out)
    return aggregated


def write_aggregated_table(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    fieldnames = [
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
    ]
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def design_matrix(
    rows: Sequence[Dict[str, Any]],
    columns: Sequence[str],
    mean: np.ndarray | None = None,
    scale: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.array([[float(row[col]) for col in columns] for row in rows], dtype=float)
    if mean is None:
        mean = x.mean(axis=0)
    if scale is None:
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1.0
    x_scaled = (x - mean) / scale
    x_with_intercept = np.column_stack([np.ones(x_scaled.shape[0]), x_scaled])
    return x_with_intercept, mean, scale


def fit_ridge(x: np.ndarray, y: np.ndarray, ridge: float) -> np.ndarray:
    reg = np.eye(x.shape[1], dtype=float) * ridge
    reg[0, 0] = 0.0
    return np.linalg.solve(x.T @ x + reg, x.T @ y)


def predict_with_feature_set(
    train_rows: Sequence[Dict[str, Any]],
    test_rows: Sequence[Dict[str, Any]],
    columns: Sequence[str],
    ridge: float,
) -> Tuple[np.ndarray, np.ndarray]:
    x_train, mean, scale = design_matrix(train_rows, columns)
    y_train = np.array([float(row["log_target_mean"]) for row in train_rows], dtype=float)
    x_test, _, _ = design_matrix(test_rows, columns, mean=mean, scale=scale)
    coefs = fit_ridge(x_train, y_train, ridge)
    return x_test @ coefs, y_train


def metric_dict(y_true: np.ndarray, y_pred: np.ndarray, y_train: np.ndarray) -> Dict[str, float]:
    residual = y_pred - y_true
    train_mean = float(y_train.mean()) if len(y_train) else float(y_true.mean())
    baseline = np.full_like(y_true, train_mean, dtype=float)
    ss_tot = float(np.sum((y_true - y_true.mean()) ** 2))
    ss_res = float(np.sum((y_true - y_pred) ** 2))
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 1e-12 else float("nan")
    return {
        "n_test": int(len(y_true)),
        "mae_log10": float(np.mean(np.abs(residual))),
        "rmse_log10": float(math.sqrt(np.mean(residual**2))),
        "r2": r2,
        "baseline_mae_log10": float(np.mean(np.abs(baseline - y_true))),
        "baseline_rmse_log10": float(math.sqrt(np.mean((baseline - y_true) ** 2))),
    }


def evaluate_split(
    rows: Sequence[Dict[str, Any]],
    train_idx: Sequence[int],
    test_idx: Sequence[int],
    split_name: str,
    split_detail: str,
    feature_key: str,
    ridge: float,
) -> Dict[str, Any] | None:
    if not train_idx or not test_idx:
        return None
    train_rows = [rows[i] for i in train_idx]
    test_rows = [rows[i] for i in test_idx]
    columns = FEATURE_SETS[feature_key]["columns"]
    try:
        pred, y_train = predict_with_feature_set(train_rows, test_rows, columns, ridge)
    except np.linalg.LinAlgError:
        return None
    y_true = np.array([float(row["log_target_mean"]) for row in test_rows], dtype=float)
    metrics = metric_dict(y_true, pred, y_train)
    return {
        "split": split_name,
        "split_detail": split_detail,
        "feature_set": feature_key,
        "feature_display": FEATURE_SETS[feature_key]["display"],
        "train_count": int(len(train_idx)),
        "test_count": int(len(test_idx)),
        "train_dimensions": sorted({rows[i]["dimension"] for i in train_idx}),
        "test_dimensions": sorted({rows[i]["dimension"] for i in test_idx}),
        **metrics,
    }


def random_kfold_indices(n: int, k: int, seed: int) -> List[Tuple[List[int], List[int]]]:
    if n < 2:
        return []
    k = max(2, min(k, n))
    indices = list(range(n))
    rng = random.Random(seed)
    rng.shuffle(indices)
    folds = [indices[i::k] for i in range(k)]
    splits = []
    for fold in folds:
        test = sorted(fold)
        train = sorted(i for i in indices if i not in test)
        if train and test:
            splits.append((train, test))
    return splits


def quantile_band_splits(
    rows: Sequence[Dict[str, Any]],
    column: str,
    n_bands: int,
) -> List[Tuple[str, List[int], List[int]]]:
    values = np.array([float(row[column]) for row in rows], dtype=float)
    if len(np.unique(values)) < n_bands:
        return []
    quantiles = np.quantile(values, np.linspace(0.0, 1.0, n_bands + 1))
    splits = []
    for band in range(n_bands):
        lo = quantiles[band]
        hi = quantiles[band + 1]
        if band == 0:
            test = [i for i, value in enumerate(values) if lo <= value <= hi]
        else:
            test = [i for i, value in enumerate(values) if lo < value <= hi]
        train = [i for i in range(len(rows)) if i not in test]
        if train and test:
            splits.append((f"{column}_band_{band + 1}", train, test))
    return splits


def build_all_evaluations(
    rows: Sequence[Dict[str, Any]],
    seed: int,
    k_folds: int,
    ridge: float,
) -> List[Dict[str, Any]]:
    results: List[Dict[str, Any]] = []
    feature_keys = list(FEATURE_SETS.keys())

    random_splits = random_kfold_indices(len(rows), k_folds, seed)
    for feature_key in feature_keys:
        predictions: List[float] = []
        truths: List[float] = []
        train_targets: List[float] = []
        for train_idx, test_idx in random_splits:
            train_rows = [rows[i] for i in train_idx]
            test_rows = [rows[i] for i in test_idx]
            pred, y_train = predict_with_feature_set(
                train_rows, test_rows, FEATURE_SETS[feature_key]["columns"], ridge
            )
            predictions.extend(float(x) for x in pred)
            truths.extend(float(row["log_target_mean"]) for row in test_rows)
            train_targets.extend(float(x) for x in y_train)
        if predictions:
            metrics = metric_dict(
                np.array(truths, dtype=float),
                np.array(predictions, dtype=float),
                np.array(train_targets, dtype=float),
            )
            results.append(
                {
                    "split": "random_kfold_config",
                    "split_detail": f"{len(random_splits)} folds",
                    "feature_set": feature_key,
                    "feature_display": FEATURE_SETS[feature_key]["display"],
                    "train_count": None,
                    "test_count": int(len(truths)),
                    "train_dimensions": sorted({row["dimension"] for row in rows}),
                    "test_dimensions": sorted({row["dimension"] for row in rows}),
                    **metrics,
                }
            )

    for heldout_dim in sorted({row["dimension"] for row in rows}):
        train_idx = [i for i, row in enumerate(rows) if row["dimension"] != heldout_dim]
        test_idx = [i for i, row in enumerate(rows) if row["dimension"] == heldout_dim]
        for feature_key in feature_keys:
            result = evaluate_split(
                rows,
                train_idx,
                test_idx,
                "leave_one_dimension_out",
                f"test_dim_{heldout_dim}",
                feature_key,
                ridge,
            )
            if result:
                results.append(result)

    transfer_specs = [
        ("train_1d_test_2d", {1}, {2}),
        ("train_1d_test_3d", {1}, {3}),
        ("train_2d_test_3d", {2}, {3}),
        ("train_1d2d_test_3d", {1, 2}, {3}),
    ]
    for detail, train_dims, test_dims in transfer_specs:
        train_idx = [i for i, row in enumerate(rows) if row["dimension"] in train_dims]
        test_idx = [i for i, row in enumerate(rows) if row["dimension"] in test_dims]
        if not train_idx or not test_idx:
            continue
        for feature_key in feature_keys:
            result = evaluate_split(
                rows,
                train_idx,
                test_idx,
                "dimension_transfer",
                detail,
                feature_key,
                ridge,
            )
            if result:
                results.append(result)

    for detail, train_idx, test_idx in quantile_band_splits(
        rows, "effective_resolution_gap", 3
    ):
        for feature_key in feature_keys:
            result = evaluate_split(
                rows,
                train_idx,
                test_idx,
                "blocked_by_resolution_gap",
                detail,
                feature_key,
                ridge,
            )
            if result:
                results.append(result)

    for freq in sorted({row["frequency_scale"] for row in rows}):
        train_idx = [i for i, row in enumerate(rows) if row["frequency_scale"] != freq]
        test_idx = [i for i, row in enumerate(rows) if row["frequency_scale"] == freq]
        if not train_idx or not test_idx:
            continue
        for feature_key in feature_keys:
            result = evaluate_split(
                rows,
                train_idx,
                test_idx,
                "blocked_by_frequency_scale",
                f"test_frequency_{freq:g}",
                feature_key,
                ridge,
            )
            if result:
                results.append(result)

    return results


def summarize_input(rows: Sequence[Dict[str, Any]], config_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    return {
        "seed_level_rows": len(rows),
        "config_level_rows": len(config_rows),
        "dimensions": sorted({row["dimension"] for row in config_rows}),
        "frequency_scales": sorted({row["frequency_scale"] for row in config_rows}),
        "num_colloc_by_dimension": {
            str(dim): sorted(
                {row["num_colloc"] for row in config_rows if row["dimension"] == dim}
            )
            for dim in sorted({row["dimension"] for row in config_rows})
        },
        "seed_counts_by_config": sorted({row["seed_count"] for row in config_rows}),
        "test_error_min": float(min(row["target_mean"] for row in config_rows)),
        "test_error_max": float(max(row["target_mean"] for row in config_rows)),
    }


def write_json(data: Any, path: Path) -> None:
    with path.open("w") as f:
        json.dump(data, f, indent=2, sort_keys=True)


def best_result(
    results: Sequence[Dict[str, Any]],
    split: str,
    detail: str | None = None,
) -> Dict[str, Any] | None:
    candidates = [r for r in results if r["split"] == split]
    if detail is not None:
        candidates = [r for r in candidates if r["split_detail"] == detail]
    if not candidates:
        return None
    return min(candidates, key=lambda r: r["mae_log10"])


def generate_report(summary: Dict[str, Any], results: Sequence[Dict[str, Any]]) -> str:
    lines = [
        "# Poisson Dimension Transfer Analysis V0",
        "",
        "## Data",
        f"- Seed-level rows read: {summary['seed_level_rows']}",
        f"- Config-level rows after seed aggregation: {summary['config_level_rows']}",
        f"- Dimensions: {summary['dimensions']}",
        f"- Frequency scales: {summary['frequency_scales']}",
        f"- Test error range: {summary['test_error_min']:.3e} to {summary['test_error_max']:.3e}",
        "",
        "## Main Readout",
    ]

    random_best = best_result(results, "random_kfold_config")
    if random_best:
        lines.append(
            "- Best random config-level CV: "
            f"{random_best['feature_set']} with MAE(log10 test error)="
            f"{random_best['mae_log10']:.3f} "
            f"(constant baseline {random_best['baseline_mae_log10']:.3f})."
        )

    for detail in ["train_1d_test_2d", "train_1d2d_test_3d"]:
        transfer_best = best_result(results, "dimension_transfer", detail)
        if transfer_best:
            lines.append(
                f"- Best {detail}: {transfer_best['feature_set']} with "
                f"MAE(log10 test error)={transfer_best['mae_log10']:.3f} "
                f"(constant baseline {transfer_best['baseline_mae_log10']:.3f})."
            )

    if summary["config_level_rows"] <= 20 or len(summary["frequency_scales"]) <= 2:
        lines.extend(
            [
                "",
                "## Caveat",
                "- This looks like a smoke-scale dataset, so interpret numbers as a pipeline check rather than evidence about regime predictability.",
                "- The current smoke range is very easy: all test errors are small and there is not enough failure/regime separation to define stable labels.",
            ]
        )

    lines.extend(
        [
            "",
            "## What This Script Tests",
            "- It predicts continuous `log10(test_error)` from pre-training descriptors before any Poisson-specific regime threshold is fixed.",
            "- It aggregates seeds before splitting, avoiding same-config leakage.",
            "- It compares raw scale descriptors against dimension-aware normalized descriptors such as `log_num_colloc - d * log_frequency_scale`.",
        ]
    )
    return "\n".join(lines) + "\n"


def color_for_dimension(dim: int) -> str:
    return {1: "#1f77b4", 2: "#d95f02", 3: "#2ca02c"}.get(dim, "#555555")


def write_scatter_svg(rows: Sequence[Dict[str, Any]], path: Path) -> None:
    width, height = 760, 500
    margin_left, margin_right, margin_top, margin_bottom = 80, 30, 45, 70
    xs = np.array([row["effective_resolution_gap"] for row in rows], dtype=float)
    ys = np.array([row["log_target_mean"] for row in rows], dtype=float)
    x_min, x_max = float(xs.min()), float(xs.max())
    y_min, y_max = float(ys.min()), float(ys.max())
    if abs(x_max - x_min) < 1e-12:
        x_min -= 1
        x_max += 1
    if abs(y_max - y_min) < 1e-12:
        y_min -= 1
        y_max += 1

    def sx(x: float) -> float:
        return margin_left + (x - x_min) / (x_max - x_min) * (
            width - margin_left - margin_right
        )

    def sy(y: float) -> float:
        return height - margin_bottom - (y - y_min) / (y_max - y_min) * (
            height - margin_top - margin_bottom
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="24" text-anchor="middle" font-family="Arial" font-size="18">Poisson: normalized resolution gap vs test error</text>',
        f'<line x1="{margin_left}" y1="{height-margin_bottom}" x2="{width-margin_right}" y2="{height-margin_bottom}" stroke="#222"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height-margin_bottom}" stroke="#222"/>',
        f'<text x="{width/2}" y="{height-22}" text-anchor="middle" font-family="Arial" font-size="14">effective_resolution_gap = log10(N) - d log10(frequency_scale)</text>',
        f'<text x="20" y="{height/2}" transform="rotate(-90 20 {height/2})" text-anchor="middle" font-family="Arial" font-size="14">log10(test_error)</text>',
    ]
    for tick in np.linspace(x_min, x_max, 5):
        x = sx(float(tick))
        parts.append(f'<line x1="{x:.1f}" y1="{height-margin_bottom}" x2="{x:.1f}" y2="{height-margin_bottom+5}" stroke="#222"/>')
        parts.append(f'<text x="{x:.1f}" y="{height-margin_bottom+22}" text-anchor="middle" font-family="Arial" font-size="11">{tick:.2f}</text>')
    for tick in np.linspace(y_min, y_max, 5):
        y = sy(float(tick))
        parts.append(f'<line x1="{margin_left-5}" y1="{y:.1f}" x2="{margin_left}" y2="{y:.1f}" stroke="#222"/>')
        parts.append(f'<text x="{margin_left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:.2f}</text>')
    for row in rows:
        x = sx(float(row["effective_resolution_gap"]))
        y = sy(float(row["log_target_mean"]))
        dim = int(row["dimension"])
        radius = 4 + min(4, max(0, row["seed_count"] - 1))
        parts.append(
            f'<circle cx="{x:.1f}" cy="{y:.1f}" r="{radius}" fill="{color_for_dimension(dim)}" fill-opacity="0.78" stroke="white" stroke-width="1">'
            f'<title>d={dim}, freq={row["frequency_scale"]}, N={row["num_colloc"]}, test_error={row["target_mean"]:.3e}</title></circle>'
        )
    legend_x = width - 160
    legend_y = 60
    for offset, dim in enumerate(sorted({row["dimension"] for row in rows})):
        y = legend_y + offset * 22
        parts.append(f'<circle cx="{legend_x}" cy="{y}" r="6" fill="{color_for_dimension(dim)}"/>')
        parts.append(f'<text x="{legend_x+14}" y="{y+4}" font-family="Arial" font-size="12">dimension {dim}</text>')
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def write_bar_svg(results: Sequence[Dict[str, Any]], path: Path) -> None:
    selected = [
        r
        for r in results
        if r["split"] in {"random_kfold_config", "dimension_transfer"}
        and r["feature_set"] in {"raw_scales", "normalized_gap", "normalized_full", "gap_only"}
        and (
            r["split"] == "random_kfold_config"
            or r["split_detail"] in {"train_1d_test_2d", "train_1d2d_test_3d"}
        )
    ]
    if not selected:
        path.write_text("<svg xmlns=\"http://www.w3.org/2000/svg\"></svg>\n")
        return
    width, height = 900, 520
    margin_left, margin_right, margin_top, margin_bottom = 90, 30, 50, 130
    max_y = max(float(r["mae_log10"]) for r in selected)
    max_y = max(max_y, 1e-6)
    bar_w = (width - margin_left - margin_right) / max(1, len(selected))
    colors = {
        "raw_scales": "#4c78a8",
        "normalized_gap": "#f58518",
        "normalized_full": "#54a24b",
        "gap_only": "#b279a2",
    }

    def sy(value: float) -> float:
        return height - margin_bottom - value / max_y * (height - margin_top - margin_bottom)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="26" text-anchor="middle" font-family="Arial" font-size="18">Poisson dimension-transfer MAE</text>',
        f'<line x1="{margin_left}" y1="{height-margin_bottom}" x2="{width-margin_right}" y2="{height-margin_bottom}" stroke="#222"/>',
        f'<line x1="{margin_left}" y1="{margin_top}" x2="{margin_left}" y2="{height-margin_bottom}" stroke="#222"/>',
        f'<text x="22" y="{height/2}" transform="rotate(-90 22 {height/2})" text-anchor="middle" font-family="Arial" font-size="14">MAE(log10 test_error), lower is better</text>',
    ]
    for tick in np.linspace(0, max_y, 5):
        y = sy(float(tick))
        parts.append(f'<line x1="{margin_left-5}" y1="{y:.1f}" x2="{margin_left}" y2="{y:.1f}" stroke="#222"/>')
        parts.append(f'<text x="{margin_left-8}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:.2f}</text>')
    for i, row in enumerate(selected):
        x = margin_left + i * bar_w + bar_w * 0.12
        y = sy(float(row["mae_log10"]))
        h = height - margin_bottom - y
        label = row["split_detail"] if row["split"] != "random_kfold_config" else "random CV"
        feature = row["feature_set"]
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w*0.76:.1f}" height="{h:.1f}" fill="{colors.get(feature, "#777")}">'
            f'<title>{label}, {feature}: MAE={row["mae_log10"]:.3f}</title></rect>'
        )
        parts.append(
            f'<text x="{x + bar_w*0.38:.1f}" y="{height-margin_bottom+12}" text-anchor="end" transform="rotate(-55 {x + bar_w*0.38:.1f} {height-margin_bottom+12})" font-family="Arial" font-size="10">{label} / {feature}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    seed_rows = load_rows(args.table, args.target)
    config_rows = aggregate_configs(seed_rows)
    results = build_all_evaluations(config_rows, args.seed, args.k_folds, args.ridge)
    summary = summarize_input(seed_rows, config_rows)

    write_aggregated_table(
        config_rows, args.output_dir / "poisson_dimension_config_table_v0.csv"
    )
    write_json(
        {
            "input_table": str(args.table),
            "target": args.target,
            "feature_sets": FEATURE_SETS,
            "input_summary": summary,
            "results": results,
        },
        args.output_dir / "poisson_dimension_transfer_results_v0.json",
    )
    (args.output_dir / "poisson_dimension_transfer_report_v0.md").write_text(
        generate_report(summary, results)
    )
    write_scatter_svg(
        config_rows, args.output_dir / "effective_resolution_gap_vs_test_error.svg"
    )
    write_bar_svg(results, args.output_dir / "dimension_transfer_mae_v0.svg")
    print(f"Wrote {args.output_dir / 'poisson_dimension_transfer_results_v0.json'}")
    print(f"Wrote {args.output_dir / 'poisson_dimension_transfer_report_v0.md'}")
    print(f"Config rows: {len(config_rows)}; seed rows: {len(seed_rows)}")


if __name__ == "__main__":
    main()
