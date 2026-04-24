#!/usr/bin/env python3
"""
Build a summary table for Poisson dimension smoke runs.

The parser supports both result layouts:
  - legacy layout: .../set_0/none/base_metrics.npy
  - seed-level layout: .../set_0/none/seed_123/final_metrics.json

Use this immediately after downloading server runs to check coverage and
whether the run used the new seed-level logging structure.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np


DEFAULT_INPUT_ROOT = Path("poisson_runs")
DEFAULT_OUTPUT_DIR = Path("fig2/dimension_transfer_v1")


LEGACY_RE = re.compile(
    r"N_f_(?P<num_colloc>\d+)/"
    r"dim_(?P<dim>\d+)_freq_(?P<frequency_scale>[0-9.]+)_len_(?P<domain_length>[0-9.]+)/"
    r"set_(?P<set_idx>\d+)/(?P<hc>[^/]+)/base_metrics\.npy$"
)

SEED_RE = re.compile(
    r"N_f_(?P<num_colloc>\d+)/"
    r"dim_(?P<dim>\d+)_freq_(?P<frequency_scale>[0-9.]+)_len_(?P<domain_length>[0-9.]+)/"
    r"set_(?P<set_idx>\d+)/(?P<hc>[^/]+)/seed_(?P<seed>\d+)/final_metrics\.json$"
)


FIELDNAMES = [
    "layout",
    "dimension",
    "frequency_scale",
    "num_colloc",
    "domain_length",
    "set_idx",
    "hc",
    "seed",
    "loss",
    "loss_res",
    "loss_bc",
    "loss_ic",
    "train_l1re",
    "train_l2re",
    "test_l1re",
    "test_l2re",
    "hessian_trace",
    "hessian_top_eigenvalue",
    "path",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Summarize Poisson dimension smoke run outputs.")
    parser.add_argument("--input-root", type=Path, default=DEFAULT_INPUT_ROOT, help="Root containing poisson run outputs.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for summary outputs.")
    return parser.parse_args()


def load_legacy_metric(path: Path) -> Dict[str, float]:
    metrics = np.load(path, allow_pickle=True).item()
    result = {}
    for key, values in metrics.items():
        if len(values) > 0:
            result[key] = float(values[-1])
    return result


def normalize_metrics(metrics: Dict[str, object]) -> Dict[str, float]:
    return {
        "loss": float(metrics.get("loss", np.nan)),
        "loss_res": float(metrics.get("loss_res", np.nan)),
        "loss_bc": float(metrics.get("loss_bc", np.nan)),
        "loss_ic": float(metrics.get("loss_ic", np.nan)),
        "train_l1re": float(metrics.get("train/l1re", metrics.get("train_l1re", np.nan))),
        "train_l2re": float(metrics.get("train/l2re", metrics.get("train_l2re", np.nan))),
        "test_l1re": float(metrics.get("test/l1re", metrics.get("test_l1re", np.nan))),
        "test_l2re": float(metrics.get("test/l2re", metrics.get("test_l2re", np.nan))),
        "hessian_trace": float(metrics.get("hessian_trace", np.nan)),
        "hessian_top_eigenvalue": float(metrics.get("hessian_top_eigenvalue", np.nan)),
    }


def load_seed_rows(input_root: Path) -> List[dict]:
    rows = []
    for path in sorted(input_root.glob("**/final_metrics.json")):
        match = SEED_RE.search(path.as_posix())
        if not match:
            continue
        groups = match.groupdict()
        payload = json.loads(path.read_text(encoding="utf-8"))
        row = {
            "layout": "seed_level",
            "dimension": int(groups["dim"]),
            "frequency_scale": float(groups["frequency_scale"]),
            "num_colloc": int(groups["num_colloc"]),
            "domain_length": float(groups["domain_length"]),
            "set_idx": int(groups["set_idx"]),
            "hc": groups["hc"],
            "seed": int(groups["seed"]),
            "path": path.as_posix(),
        }
        row.update(normalize_metrics(payload))
        rows.append(row)
    return rows


def load_legacy_rows(input_root: Path) -> List[dict]:
    rows = []
    for path in sorted(input_root.glob("**/base_metrics.npy")):
        match = LEGACY_RE.search(path.as_posix())
        if not match:
            continue
        groups = match.groupdict()
        row = {
            "layout": "legacy_no_seed",
            "dimension": int(groups["dim"]),
            "frequency_scale": float(groups["frequency_scale"]),
            "num_colloc": int(groups["num_colloc"]),
            "domain_length": float(groups["domain_length"]),
            "set_idx": int(groups["set_idx"]),
            "hc": groups["hc"],
            "seed": "",
            "path": path.as_posix(),
        }
        row.update(normalize_metrics(load_legacy_metric(path)))
        rows.append(row)
    return rows


def write_csv(path: Path, rows: List[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def group_key(row: dict):
    return (row["dimension"], row["frequency_scale"], row["num_colloc"])


def build_summary(rows: List[dict]) -> Dict[str, object]:
    layouts = {}
    for row in rows:
        layouts[row["layout"]] = layouts.get(row["layout"], 0) + 1

    combo_counts = {}
    for row in rows:
        key = group_key(row)
        combo_counts[key] = combo_counts.get(key, 0) + 1

    missing_seed_level_logs = [
        row["path"]
        for row in rows
        if row["layout"] == "seed_level"
        and not (Path(row["path"]).parent / "stdout.log").exists()
    ]

    return {
        "row_count": len(rows),
        "layout_counts": layouts,
        "unique_config_count": len(combo_counts),
        "replicates_per_config": {
            f"dim={key[0]},freq={key[1]},n={key[2]}": count
            for key, count in sorted(combo_counts.items())
        },
        "all_seed_level": bool(rows) and all(row["layout"] == "seed_level" for row in rows),
        "has_legacy_outputs": any(row["layout"] == "legacy_no_seed" for row in rows),
        "missing_seed_level_stdout_logs": missing_seed_level_logs,
    }


def write_report(path: Path, rows: List[dict], summary: Dict[str, object]) -> None:
    lines = [
        "Poisson Smoke Summary",
        "",
        f"rows: {summary['row_count']}",
        f"layouts: {summary['layout_counts']}",
        f"unique configs: {summary['unique_config_count']}",
        "",
    ]
    if summary["has_legacy_outputs"]:
        lines.extend(
            [
                "Warning",
                "  These outputs use the legacy no-seed layout.",
                "  Multiple seeds for the same configuration may have overwritten each other.",
                "  Treat this as a single-run smoke trend check, not a multi-seed dataset.",
                "",
            ]
        )
    if summary["all_seed_level"]:
        lines.extend(
            [
                "Status",
                "  Outputs use the new seed-level layout and are ready for multi-seed parsing.",
                "",
            ]
        )

    lines.append("Final test/l2re by config")
    for row in sorted(rows, key=lambda r: (r["dimension"], r["frequency_scale"], r["num_colloc"], str(r["seed"]))):
        seed = row["seed"] if row["seed"] != "" else "unknown"
        lines.append(
            f"  dim={row['dimension']}, freq={row['frequency_scale']}, "
            f"n={row['num_colloc']}, seed={seed}: test/l2re={row['test_l2re']:.6g}, "
            f"loss={row['loss']:.6g}"
        )
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    seed_rows = load_seed_rows(args.input_root)
    rows = seed_rows if seed_rows else load_legacy_rows(args.input_root)
    rows = sorted(rows, key=lambda r: (r["dimension"], r["frequency_scale"], r["num_colloc"], str(r["seed"])))
    summary = build_summary(rows)

    csv_path = args.output_dir / "poisson_smoke_summary.csv"
    json_path = args.output_dir / "poisson_smoke_summary.json"
    report_path = args.output_dir / "poisson_smoke_summary.txt"
    write_csv(csv_path, rows)
    write_json(json_path, {"summary": summary, "rows": rows})
    write_report(report_path, rows, summary)

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {report_path}")
    print(f"Parsed {len(rows)} rows; layouts={summary['layout_counts']}")


if __name__ == "__main__":
    main()
