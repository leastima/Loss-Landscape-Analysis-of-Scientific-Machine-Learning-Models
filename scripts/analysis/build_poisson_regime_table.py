#!/usr/bin/env python3
"""
Build a long table from Poisson dimension-transfer run outputs.

This parser supports both current seed-level outputs and the older no-seed
layout. The table intentionally keeps labels optional: fixed regime thresholds
can be supplied later once the full sweep reveals a sensible error range.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import re
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np


DEFAULT_OUTPUT_DIR = Path("fig2/dimension_transfer_v1/poisson_regime_predictor_v0")


SEED_RE = re.compile(
    r"N_f_(?P<num_colloc>\d+)/"
    r"dim_(?P<dimension>\d+)_freq_(?P<frequency_scale>[0-9.]+)_len_(?P<domain_length>[0-9.]+)/"
    r"set_(?P<set_idx>\d+)/(?P<hc>[^/]+)/seed_(?P<seed>\d+)/final_metrics\.json$"
)

LEGACY_RE = re.compile(
    r"N_f_(?P<num_colloc>\d+)/"
    r"dim_(?P<dimension>\d+)_freq_(?P<frequency_scale>[0-9.]+)_len_(?P<domain_length>[0-9.]+)/"
    r"set_(?P<set_idx>\d+)/(?P<hc>[^/]+)/base_metrics\.npy$"
)


FIELDNAMES = [
    "pde_family",
    "layout",
    "source_root",
    "dimension",
    "frequency_scale",
    "domain_length",
    "num_colloc",
    "seed",
    "set_idx",
    "optimizer",
    "num_epochs",
    "model_param_count",
    "log_frequency_scale",
    "log_num_colloc",
    "effective_resolution_gap",
    "resolution_ratio_dimensional",
    "training_loss",
    "loss_res",
    "loss_bc",
    "loss_ic",
    "train_l1re",
    "train_l2re",
    "test_l1re",
    "test_l2re",
    "test_error",
    "hessian_trace",
    "hessian_top_eigenvalue",
    "regime_label",
    "label_source",
    "run_dir",
    "metrics_path",
    "stdout_log",
    "stderr_log",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a Poisson long table from run outputs.")
    parser.add_argument(
        "--input-root",
        type=Path,
        action="append",
        required=True,
        help="Run output root. Can be passed multiple times.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    parser.add_argument(
        "--label-mode",
        choices=["none", "fixed"],
        default="none",
        help="Optional regime labeling mode.",
    )
    parser.add_argument("--train-loss-threshold", type=float, default=None, help="Fixed underfitting threshold.")
    parser.add_argument("--test-error-threshold", type=float, default=None, help="Fixed test-error threshold.")
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        default=None,
        help="Only include this seed. Can be passed multiple times. Legacy no-seed rows are skipped when set.",
    )
    return parser.parse_args()


def read_json(path: Path) -> Dict[str, object]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def last_metric(metrics: Dict[str, object], key: str, fallback: Optional[str] = None) -> float:
    value = metrics.get(key)
    if value is None and fallback is not None:
        value = metrics.get(fallback)
    if isinstance(value, list):
        return float(value[-1]) if value else float("nan")
    if value is None:
        return float("nan")
    return float(value)


def normalize_metric_payload(payload: Dict[str, object]) -> Dict[str, float]:
    return {
        "training_loss": last_metric(payload, "loss"),
        "loss_res": last_metric(payload, "loss_res"),
        "loss_bc": last_metric(payload, "loss_bc"),
        "loss_ic": last_metric(payload, "loss_ic"),
        "train_l1re": last_metric(payload, "train/l1re", "train_l1re"),
        "train_l2re": last_metric(payload, "train/l2re", "train_l2re"),
        "test_l1re": last_metric(payload, "test/l1re", "test_l1re"),
        "test_l2re": last_metric(payload, "test/l2re", "test_l2re"),
        "hessian_trace": last_metric(payload, "hessian_trace"),
        "hessian_top_eigenvalue": last_metric(payload, "hessian_top_eigenvalue"),
    }


def parse_legacy_metrics(path: Path) -> Dict[str, float]:
    payload = np.load(path, allow_pickle=True).item()
    return normalize_metric_payload(payload)


def assign_label(row: Dict[str, object], args: argparse.Namespace) -> tuple[str, str]:
    if args.label_mode == "none":
        return "", "unlabeled"
    if args.train_loss_threshold is None or args.test_error_threshold is None:
        raise ValueError("fixed label mode requires --train-loss-threshold and --test-error-threshold.")
    train_loss = float(row["training_loss"])
    test_error = float(row["test_error"])
    if train_loss > args.train_loss_threshold:
        return "underfitting", f"fixed_train>{args.train_loss_threshold}_test>{args.test_error_threshold}"
    if test_error > args.test_error_threshold:
        return "overfitting", f"fixed_train>{args.train_loss_threshold}_test>{args.test_error_threshold}"
    return "good", f"fixed_train>{args.train_loss_threshold}_test>{args.test_error_threshold}"


def base_features(dimension: int, frequency_scale: float, num_colloc: int) -> Dict[str, float]:
    log_frequency = math.log10(frequency_scale)
    log_num_colloc = math.log10(num_colloc)
    effective_gap = log_num_colloc - dimension * log_frequency
    return {
        "log_frequency_scale": log_frequency,
        "log_num_colloc": log_num_colloc,
        "effective_resolution_gap": effective_gap,
        "resolution_ratio_dimensional": num_colloc / (frequency_scale ** dimension),
    }


def load_seed_rows(root: Path, args: argparse.Namespace) -> List[dict]:
    rows = []
    for path in sorted(root.glob("**/final_metrics.json")):
        match = SEED_RE.search(path.as_posix())
        if not match:
            continue
        groups = match.groupdict()
        seed = int(groups["seed"])
        if args.seed is not None and seed not in set(args.seed):
            continue
        run_dir = path.parent
        metrics = read_json(path)
        config_path = run_dir / "run_config.json"
        config = read_json(config_path) if config_path.exists() else {}
        dimension = int(groups["dimension"])
        frequency_scale = float(groups["frequency_scale"])
        num_colloc = int(groups["num_colloc"])
        row = {
            "pde_family": "poisson",
            "layout": "seed_level",
            "source_root": root.as_posix(),
            "dimension": dimension,
            "frequency_scale": frequency_scale,
            "domain_length": float(groups["domain_length"]),
            "num_colloc": num_colloc,
            "seed": seed,
            "set_idx": int(groups["set_idx"]),
            "optimizer": metrics.get("opt_name", config.get("opt_name", "")),
            "num_epochs": int(metrics.get("num_epochs", config.get("num_epochs", -1))),
            "model_param_count": int(config.get("model_param_count", -1)),
            "run_dir": run_dir.as_posix(),
            "metrics_path": path.as_posix(),
            "stdout_log": (run_dir / "stdout.log").as_posix(),
            "stderr_log": (run_dir / "stderr.log").as_posix(),
        }
        row.update(base_features(dimension, frequency_scale, num_colloc))
        row.update(normalize_metric_payload(metrics))
        row["test_error"] = row["test_l2re"]
        row["regime_label"], row["label_source"] = assign_label(row, args)
        rows.append(row)
    return rows


def load_legacy_rows(root: Path, args: argparse.Namespace) -> List[dict]:
    rows = []
    if args.seed is not None:
        return rows
    for path in sorted(root.glob("**/base_metrics.npy")):
        match = LEGACY_RE.search(path.as_posix())
        if not match:
            continue
        groups = match.groupdict()
        dimension = int(groups["dimension"])
        frequency_scale = float(groups["frequency_scale"])
        num_colloc = int(groups["num_colloc"])
        row = {
            "pde_family": "poisson",
            "layout": "legacy_no_seed",
            "source_root": root.as_posix(),
            "dimension": dimension,
            "frequency_scale": frequency_scale,
            "domain_length": float(groups["domain_length"]),
            "num_colloc": num_colloc,
            "seed": "",
            "set_idx": int(groups["set_idx"]),
            "optimizer": "",
            "num_epochs": "",
            "model_param_count": "",
            "run_dir": path.parent.as_posix(),
            "metrics_path": path.as_posix(),
            "stdout_log": "",
            "stderr_log": "",
        }
        row.update(base_features(dimension, frequency_scale, num_colloc))
        row.update(parse_legacy_metrics(path))
        row["test_error"] = row["test_l2re"]
        row["regime_label"], row["label_source"] = assign_label(row, args)
        rows.append(row)
    return rows


def summarize(rows: List[dict]) -> Dict[str, object]:
    def count_by(key: str) -> Dict[str, int]:
        counts: Dict[str, int] = {}
        for row in rows:
            value = str(row[key])
            counts[value] = counts.get(value, 0) + 1
        return counts

    test_errors = [float(row["test_error"]) for row in rows if math.isfinite(float(row["test_error"]))]
    train_losses = [float(row["training_loss"]) for row in rows if math.isfinite(float(row["training_loss"]))]
    return {
        "row_count": len(rows),
        "layout_counts": count_by("layout"),
        "dimension_counts": count_by("dimension"),
        "frequency_scale_values": sorted({float(row["frequency_scale"]) for row in rows}),
        "num_colloc_values_by_dim": {
            str(dim): sorted({int(row["num_colloc"]) for row in rows if int(row["dimension"]) == dim})
            for dim in sorted({int(row["dimension"]) for row in rows})
        },
        "seed_values": sorted({str(row["seed"]) for row in rows}),
        "regime_counts": count_by("regime_label") if any(row["regime_label"] for row in rows) else {},
        "test_error_min": min(test_errors) if test_errors else None,
        "test_error_max": max(test_errors) if test_errors else None,
        "training_loss_min": min(train_losses) if train_losses else None,
        "training_loss_max": max(train_losses) if train_losses else None,
    }


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rows: List[dict] = []
    for root in args.input_root:
        seed_rows = load_seed_rows(root, args)
        rows.extend(seed_rows if seed_rows else load_legacy_rows(root, args))
    rows = sorted(rows, key=lambda r: (int(r["dimension"]), float(r["frequency_scale"]), int(r["num_colloc"]), str(r["seed"])))
    summary = summarize(rows)

    csv_path = args.output_dir / "poisson_regime_table_v0.csv"
    json_path = args.output_dir / "poisson_regime_table_v0.json"
    summary_path = args.output_dir / "poisson_regime_summary_v0.json"
    write_csv(csv_path, rows, FIELDNAMES)
    write_json(json_path, rows)
    write_json(summary_path, summary)

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {summary_path}")
    print(f"Rows: {summary['row_count']}; layouts={summary['layout_counts']}")


if __name__ == "__main__":
    main()
