#!/usr/bin/env python3
"""
Extract seed-sensitivity statistics for convection experiments across methods.

Outputs fig2-style JSON heatmaps for paired training/test metrics so the existing
plot_fig2_jsons.py utility can render reviewer-facing figures directly.
"""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import re
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Dict, Iterable, List, Optional, Tuple

import numpy as np


DEFAULT_NNCG_DIR = Path("data/raw_data/nncg_results_3seeds")
DEFAULT_ROPINN_DIR = Path("data/raw_data/ropinn_runs_3seeds")
DEFAULT_OUTPUT_DIR = Path("fig2/seed_sensitivity")

TRAIN_LOSS_RE = re.compile(r"Train Loss:\s*([0-9.eE+-]+)")
TEST_L2_RE = re.compile(r"relative L2 error:\s*([0-9.eE+-]+)")
ROPINN_NAME_RE = re.compile(r"PINN_b(?P<beta>\d+(?:\.\d+)?)_n(?P<num_res>\d+)_s(?P<seed>\d+)_.*\.out$")
NNCG_NAME_RE = re.compile(
    r"convection_adam_lbfgs_nncg_b(?P<beta>\d+(?:\.\d+)?)_s(?P<seed>\d+)_r(?P<num_res>\d+)\.out$"
)
OLD_EPOCH_RE = re.compile(
    r"epoch\s+(?P<epoch>\d+),\s+loss:\s+(?P<loss>[\d.eE+-]+).*?Train_L2:\s+(?P<train_l2>[\d.eE+-]+),\s+Test_L2:\s+(?P<test_l2>[\d.eE+-]+)",
    re.IGNORECASE,
)
NEW_EPOCH_RE = re.compile(
    r"Epoch\s+(?P<epoch>\d+)/\d+:\s+Loss=(?P<loss>[\d.eE+-]+).*?Train_L2=(?P<train_l2>[\d.eE+-]+)\s+Test_L2=(?P<test_l2>[\d.eE+-]+)",
)


def normalize_scalar(value) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[-1]
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        value = value.reshape(-1)[-1]
    if isinstance(value, (int, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    return None


def load_parse_results_module():
    module_path = Path(__file__).with_name("parse_results.py")
    spec = importlib.util.spec_from_file_location("parse_results_module", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def read_reference_axes(reference_grid: Optional[Path]) -> Tuple[Optional[List[float]], Optional[List[int]]]:
    if reference_grid is None or not reference_grid.exists():
        return None, None
    payload = json.loads(reference_grid.read_text())
    x_axis = [float(x) for x in payload.get("x_axis", [])]
    y_axis = [int(y) for y in payload.get("y_axis", [])]
    return x_axis or None, y_axis or None


def infer_axes(
    cell_values: Dict[Tuple[float, int], Dict[int, float]],
    fallback_x: Optional[List[float]],
    fallback_y: Optional[List[int]],
) -> Tuple[List[float], List[int]]:
    x_axis = fallback_x or sorted({float(x) for x, _ in cell_values})
    y_axis = fallback_y or sorted({int(y) for _, y in cell_values})
    return [float(x) for x in x_axis], [int(y) for y in y_axis]


def build_fig2_payload(
    title: str,
    metric_label: str,
    statistic_name: str,
    x_axis: List[float],
    y_axis: List[int],
    data_matrix: List[List[Optional[float]]],
    notes: str,
    metadata: Dict[str, object],
) -> Dict[str, object]:
    return {
        "title": title,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "data_matrix": data_matrix,
        "units": {
            "x": "Beta (PDE Parameter)",
            "y": "Number of Collocation Points",
            "data": f"{metric_label} {statistic_name}",
        },
        "metadata": metadata,
        "notes": notes,
    }


def compute_cell_statistics(values: Iterable[float]) -> Dict[str, Optional[float]]:
    clean_values = [float(v) for v in values if normalize_scalar(v) is not None]
    if not clean_values:
        return {"count": 0, "mean": None, "std": None, "cv": None, "range": None}
    mu = mean(clean_values)
    sigma = pstdev(clean_values) if len(clean_values) > 1 else 0.0
    spread = max(clean_values) - min(clean_values)
    cv = None
    if mu != 0:
        cv = sigma / abs(mu)
    return {
        "count": len(clean_values),
        "mean": mu,
        "std": sigma,
        "cv": cv,
        "range": spread,
    }


def build_stat_matrices(
    cell_values: Dict[Tuple[float, int], Dict[int, float]],
    x_axis: List[float],
    y_axis: List[int],
) -> Tuple[Dict[str, List[List[Optional[float]]]], List[Dict[str, object]]]:
    matrices = {key: [] for key in ("mean", "std", "cv", "range", "count")}
    per_cell_rows: List[Dict[str, object]] = []

    for y in y_axis:
        row_stats = {key: [] for key in matrices}
        for x in x_axis:
            seed_map = cell_values.get((float(x), int(y)), {})
            stats = compute_cell_statistics(seed_map.values())
            row_stats["mean"].append(stats["mean"])
            row_stats["std"].append(stats["std"])
            row_stats["cv"].append(stats["cv"])
            row_stats["range"].append(stats["range"])
            row_stats["count"].append(float(stats["count"]) if stats["count"] else None)
            if stats["count"]:
                per_cell_rows.append(
                    {
                        "beta": float(x),
                        "num_res": int(y),
                        "seed_count": stats["count"],
                        "mean": stats["mean"],
                        "std": stats["std"],
                        "cv": stats["cv"],
                        "range": stats["range"],
                        "seed_values": {str(seed): float(value) for seed, value in sorted(seed_map.items())},
                    }
                )
        for key in matrices:
            matrices[key].append(row_stats[key])

    return matrices, per_cell_rows


def flatten_valid(matrix: List[List[Optional[float]]]) -> List[float]:
    return [float(value) for row in matrix for value in row if value is not None]


def summarize_cells(
    method: str,
    metric: str,
    statistic_matrices: Dict[str, List[List[Optional[float]]]],
    per_cell_rows: List[Dict[str, object]],
) -> Dict[str, object]:
    std_values = flatten_valid(statistic_matrices["std"])
    cv_values = flatten_valid(statistic_matrices["cv"])
    range_values = flatten_valid(statistic_matrices["range"])
    count_values = flatten_valid(statistic_matrices["count"])

    top_unstable = sorted(
        per_cell_rows,
        key=lambda row: (
            -1.0 if row["cv"] is None else float(row["cv"]),
            -1.0 if row["std"] is None else float(row["std"]),
        ),
        reverse=True,
    )[:10]

    return {
        "method": method,
        "metric": metric,
        "covered_cells": len(per_cell_rows),
        "avg_seed_count": mean(count_values) if count_values else 0.0,
        "median_std": median(std_values) if std_values else None,
        "mean_std": mean(std_values) if std_values else None,
        "median_cv": median(cv_values) if cv_values else None,
        "mean_cv": mean(cv_values) if cv_values else None,
        "max_cv": max(cv_values) if cv_values else None,
        "median_range": median(range_values) if range_values else None,
        "top_unstable_cells": top_unstable,
    }


def write_json(path: Path, payload: Dict[str, object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def write_csv(path: Path, rows: List[Dict[str, object]], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def fmt_stat(value: Optional[float], digits: int = 4) -> str:
    if value is None:
        return "N/A"
    return f"{value:.{digits}g}"


def write_markdown_report(path: Path, summaries: List[Dict[str, object]], fallback_message: Optional[str]) -> None:
    lines = ["# Convection Seed Sensitivity", ""]
    if fallback_message:
        lines.append(fallback_message)
        lines.append("")

    lines.extend(
        [
            "Lower CV indicates lower seed sensitivity.",
            "",
            "| Method | Metric | Covered cells | Median CV | Mean CV | Max CV | Median std | Source |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |",
        ]
    )
    for summary in summaries:
        lines.append(
            "| "
            + " | ".join(
                [
                    str(summary["method"]),
                    str(summary["metric"]),
                    str(summary["covered_cells"]),
                    fmt_stat(summary["median_cv"]),
                    fmt_stat(summary["mean_cv"]),
                    fmt_stat(summary["max_cv"]),
                    fmt_stat(summary["median_std"]),
                    str(summary["source_dir"]),
                ]
            )
            + " |"
        )

    lines.append("")
    for summary in summaries:
        lines.append(f"## {summary['method']} / {summary['metric']}")
        lines.append("")
        for row in summary["top_unstable_cells"][:5]:
            lines.append(
                f"- beta={row['beta']}, num_res={row['num_res']}, "
                f"cv={fmt_stat(row['cv'])}, std={fmt_stat(row['std'])}, "
                f"seed_count={row['seed_count']}"
            )
        lines.append("")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def write_nncg_stability_report(path: Path, summary: Dict[str, object], rows: List[Dict[str, object]]) -> None:
    lines = [
        "# NNCG Stability",
        "",
        "Cells with `fallback_rate > 0` are good slash-candidates for a reviewer figure.",
        "",
        f"- Total cells with data: {summary['covered_cells']}",
        f"- Total seeds observed: {summary['total_seed_observations']}",
        f"- Seeds reaching NNCG: {summary['reached_nncg_observations']}",
        f"- Seeds using LBFGS fallback: {summary['fallback_observations']}",
        f"- Median fallback rate per cell: {fmt_stat(summary['median_fallback_rate'])}",
        f"- Cells with any fallback: {summary['cells_with_any_fallback']}",
        f"- Cells where all observed seeds fell back: {summary['cells_all_fallback']}",
        "",
        "| beta | num_res | seed_count | reached_nncg | fallback | reach_rate | fallback_rate | slash_candidate |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for row in rows:
        lines.append(
            f"| {row['beta']} | {row['num_res']} | {row['seed_count']} | {row['reached_nncg_count']} | "
            f"{row['fallback_count']} | {fmt_stat(row['reach_rate'])} | {fmt_stat(row['fallback_rate'])} | "
            f"{'yes' if row['slash_candidate'] else 'no'} |"
        )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines))


def parse_nncg_epoch_rows(content: str) -> List[Dict[str, float]]:
    rows: List[Dict[str, float]] = []
    for line in content.splitlines():
        match = OLD_EPOCH_RE.search(line) or NEW_EPOCH_RE.search(line)
        if not match:
            continue
        rows.append(
            {
                "epoch": int(match.group("epoch")),
                "loss": float(match.group("loss")),
                "train_l2": float(match.group("train_l2")),
                "test_l2": float(match.group("test_l2")),
            }
        )
    return rows


def extract_nncg_phase_row(content: str, phase: str) -> Optional[Dict[str, float]]:
    rows = parse_nncg_epoch_rows(content)
    if not rows:
        return None

    lbfgs_match = re.search(r"Switching to LBFGS optimizer at epoch (\d+)", content)
    nncg_match = re.search(r"Switching to NysNewtonCG optimizer at epoch (\d+)", content)
    lbfgs_epoch = int(lbfgs_match.group(1)) if lbfgs_match else None
    nncg_epoch = int(nncg_match.group(1)) if nncg_match else None

    if phase == "lbfgs_end":
        if lbfgs_epoch is None:
            return None
        candidate = None
        for row in rows:
            if row["epoch"] <= lbfgs_epoch:
                candidate = row
            elif row["epoch"] == lbfgs_epoch:
                candidate = row
        if candidate is None:
            for row in rows:
                if row["epoch"] >= lbfgs_epoch:
                    return row
        return candidate

    if phase == "final":
        if nncg_epoch is None:
            return None
        nncg_rows = [row for row in rows if row["epoch"] >= nncg_epoch]
        return nncg_rows[-1] if nncg_rows else None

    raise ValueError(f"Unsupported phase: {phase}")


def extract_nncg_metric_from_row(row: Dict[str, float], metric: str) -> Optional[float]:
    if metric == "training_loss":
        return normalize_scalar(row.get("loss"))
    if metric == "test_error":
        return normalize_scalar(row.get("test_l2"))
    raise ValueError(f"Unsupported metric: {metric}")


def parse_nncg_log(path: Path, parser_module) -> Optional[Dict[str, object]]:
    match = NNCG_NAME_RE.match(path.name)
    if not match:
        return None
    beta = float(match.group("beta"))
    num_res = int(match.group("num_res"))
    seed = int(match.group("seed"))
    content = path.read_text(encoding="utf-8", errors="ignore")
    lbfgs_row = extract_nncg_phase_row(content, phase="lbfgs_end")
    nncg_row = extract_nncg_phase_row(content, phase="final")

    if "Selected PDE type:" in content:
        parsed = parser_module.parse_log_file(path)
        final_phase = parsed.get("metrics", {}).get("final")
        reached_nncg = "lbfgs_to_nncg" in parsed.get("switch_points", {})
        used_lbfgs_fallback = (
            (not reached_nncg)
            or (isinstance(final_phase, dict) and final_phase.get("fallback") == "lbfgs_end_due_to_nncg_crash")
        )
        if reached_nncg and final_phase is not None:
            nncg_final = {
                "loss": normalize_scalar(final_phase.get("total_loss", final_phase.get("loss"))),
                "test_l2": normalize_scalar(final_phase.get("test_l2re", final_phase.get("test_l2"))),
            }
        else:
            nncg_final = lbfgs_row
    else:
        reached_nncg = nncg_row is not None
        used_lbfgs_fallback = not reached_nncg
        nncg_final = nncg_row if nncg_row is not None else lbfgs_row

    if lbfgs_row is None and nncg_final is None:
        return None
    if reached_nncg and not used_lbfgs_fallback:
        status_label = "nncg_final"
    elif reached_nncg:
        status_label = "lbfgs_fallback_nncg_failed"
    else:
        status_label = "lbfgs_fallback_no_nncg"

    return {
        "beta": beta,
        "num_res": num_res,
        "seed": seed,
        "lbfgs_end": lbfgs_row,
        "nncg_final": nncg_final,
        "reached_nncg": reached_nncg,
        "used_lbfgs_fallback": used_lbfgs_fallback,
        "status_label": status_label,
        "source_file": str(path),
    }


def collect_nncg_entries(nncg_dir: Path) -> List[Dict[str, object]]:
    parser_module = load_parse_results_module()
    entries: List[Dict[str, object]] = []
    for path in sorted(nncg_dir.glob("*.out")):
        parsed = parse_nncg_log(path, parser_module)
        if parsed is not None:
            entries.append(parsed)
    return entries


def collect_nncg_values(
    entries: List[Dict[str, object]],
    metric: str,
    phase: str,
) -> Dict[Tuple[float, int], Dict[int, float]]:
    cell_values: Dict[Tuple[float, int], Dict[int, float]] = {}
    for entry in entries:
        row = entry.get("lbfgs_end") if phase == "lbfgs_end" else entry.get("nncg_final")
        value = extract_nncg_metric_from_row(row, metric) if isinstance(row, dict) else None
        if value is None:
            continue
        beta = float(entry["beta"])
        num_res = int(entry["num_res"])
        seed = int(entry["seed"])
        cell_values.setdefault((beta, num_res), {})[seed] = float(value)
    return cell_values


def build_nncg_stability_outputs(
    entries: List[Dict[str, object]],
    x_axis_hint: Optional[List[float]],
    y_axis_hint: Optional[List[int]],
    source_dir: Path,
) -> Tuple[Dict[str, Dict[str, object]], Dict[str, object], List[Dict[str, object]]]:
    status_cells: Dict[Tuple[float, int], Dict[int, Dict[str, object]]] = {}
    for entry in entries:
        key = (float(entry["beta"]), int(entry["num_res"]))
        status_cells.setdefault(key, {})[int(entry["seed"])] = {
            "reached_nncg": bool(entry["reached_nncg"]),
            "used_lbfgs_fallback": bool(entry["used_lbfgs_fallback"]),
        }

    x_axis, y_axis = infer_axes(status_cells, x_axis_hint, y_axis_hint)
    matrices = {key: [] for key in ("reach_rate", "fallback_rate", "slash_flag", "count")}
    rows: List[Dict[str, object]] = []

    total_seed_observations = 0
    reached_observations = 0
    fallback_observations = 0
    fallback_rates: List[float] = []
    cells_with_any_fallback = 0
    cells_all_fallback = 0

    for y in y_axis:
        row_values = {key: [] for key in matrices}
        for x in x_axis:
            seed_map = status_cells.get((float(x), int(y)), {})
            seed_count = len(seed_map)
            reached_count = sum(1 for status in seed_map.values() if status["reached_nncg"])
            fallback_count = sum(1 for status in seed_map.values() if status["used_lbfgs_fallback"])
            reach_rate = (reached_count / seed_count) if seed_count else None
            fallback_rate = (fallback_count / seed_count) if seed_count else None
            slash_flag = 1.0 if fallback_count > 0 else (0.0 if seed_count else None)

            row_values["reach_rate"].append(reach_rate)
            row_values["fallback_rate"].append(fallback_rate)
            row_values["slash_flag"].append(slash_flag)
            row_values["count"].append(float(seed_count) if seed_count else None)

            if seed_count:
                total_seed_observations += seed_count
                reached_observations += reached_count
                fallback_observations += fallback_count
                fallback_rates.append(float(fallback_rate))
                if fallback_count > 0:
                    cells_with_any_fallback += 1
                if fallback_count == seed_count:
                    cells_all_fallback += 1
                rows.append(
                    {
                        "beta": float(x),
                        "num_res": int(y),
                        "seed_count": seed_count,
                        "reached_nncg_count": reached_count,
                        "fallback_count": fallback_count,
                        "reach_rate": reach_rate,
                        "fallback_rate": fallback_rate,
                        "slash_candidate": fallback_count > 0,
                    }
                )
        for key in matrices:
            matrices[key].append(row_values[key])

    payloads = {}
    titles = {
        "reach_rate": "Reach Rate",
        "fallback_rate": "Fallback Rate",
        "slash_flag": "Slash Flag",
        "count": "Observed Seed Count",
    }
    notes = (
        "NNCG stability summary. "
        "fallback_rate marks seeds that did not reach NysNewtonCG or fell back to LBFGS; "
        "slash_flag=1 means the cell is a good slash-candidate in a reviewer figure."
    )
    for key, matrix in matrices.items():
        payloads[key] = build_fig2_payload(
            title=f"CONVECTION NNCG Stability {titles[key]}",
            metric_label="NNCG Stability",
            statistic_name=titles[key],
            x_axis=x_axis,
            y_axis=y_axis,
            data_matrix=matrix,
            notes=notes,
            metadata={"method": "nncg", "source_dir": str(source_dir), "statistic": key},
        )

    summary = {
        "covered_cells": len(rows),
        "total_seed_observations": total_seed_observations,
        "reached_nncg_observations": reached_observations,
        "fallback_observations": fallback_observations,
        "median_fallback_rate": median(fallback_rates) if fallback_rates else None,
        "cells_with_any_fallback": cells_with_any_fallback,
        "cells_all_fallback": cells_all_fallback,
        "source_dir": str(source_dir),
    }
    return payloads, summary, rows


def parse_ropinn_metric(path: Path, metric: str) -> Optional[float]:
    content = path.read_text(encoding="utf-8", errors="ignore")
    if metric == "training_loss":
        matches = TRAIN_LOSS_RE.findall(content)
    elif metric == "test_error":
        matches = TEST_L2_RE.findall(content)
    else:
        raise ValueError(f"Unsupported metric: {metric}")
    return float(matches[-1]) if matches else None


def collect_ropinn_values(
    ropinn_dir: Path,
    metric: str,
) -> Dict[Tuple[float, int], Dict[int, float]]:
    cell_values: Dict[Tuple[float, int], Dict[int, float]] = {}

    for path in sorted(ropinn_dir.glob("*.out")):
        match = ROPINN_NAME_RE.match(path.name)
        if not match:
            continue
        beta = float(match.group("beta"))
        num_res = int(match.group("num_res"))
        seed = int(match.group("seed"))
        value = parse_ropinn_metric(path, metric)
        if value is None:
            continue
        cell_values.setdefault((beta, num_res), {})[seed] = float(value)
    return cell_values


def build_method_payloads(
    method: str,
    metric: str,
    cell_values: Dict[Tuple[float, int], Dict[int, float]],
    x_axis_hint: Optional[List[float]],
    y_axis_hint: Optional[List[int]],
    source_dir: Path,
) -> Tuple[Dict[str, Dict[str, object]], Dict[str, object], List[Dict[str, object]]]:
    x_axis, y_axis = infer_axes(cell_values, x_axis_hint, y_axis_hint)
    stat_matrices, per_cell_rows = build_stat_matrices(cell_values, x_axis, y_axis)

    metric_title = "Training Loss" if metric == "training_loss" else "Test Error"
    notes = (
        "Statistics computed across seeds for each (beta, num_res) cell. "
        "CV denotes population std / |mean|. None indicates incomplete seed coverage."
    )

    payloads: Dict[str, Dict[str, object]] = {}
    for stat_name, matrix in stat_matrices.items():
        payloads[stat_name] = build_fig2_payload(
            title=f"CONVECTION {method.upper()} Seed {stat_name.upper()} {metric_title}",
            metric_label=metric_title,
            statistic_name=stat_name.upper(),
            x_axis=x_axis,
            y_axis=y_axis,
            data_matrix=matrix,
            notes=notes,
            metadata={
                "method": method,
                "metric": metric,
                "statistic": stat_name,
                "covered_cells": len(per_cell_rows),
                "source_dir": str(source_dir),
                "seed_counts": sorted(
                    {
                        int(seed)
                        for seed_map in cell_values.values()
                        for seed in seed_map.keys()
                    }
                ),
            },
        )

    summary = summarize_cells(method, metric, stat_matrices, per_cell_rows)
    summary["source_dir"] = str(source_dir)
    return payloads, summary, per_cell_rows


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract convection seed-sensitivity summaries.")
    parser.add_argument("--nncg-dir", type=Path, default=DEFAULT_NNCG_DIR)
    parser.add_argument("--ropinn-dir", type=Path, default=DEFAULT_ROPINN_DIR)
    parser.add_argument("--reference-grid", type=Path, default=Path("fig2/convection_nncg_train_loss.json"))
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ref_x, ref_y = read_reference_axes(args.reference_grid)

    nncg_entries = collect_nncg_entries(args.nncg_dir)
    lbfgs_train = collect_nncg_values(nncg_entries, "training_loss", "lbfgs_end")
    lbfgs_test = collect_nncg_values(nncg_entries, "test_error", "lbfgs_end")
    nncg_train = collect_nncg_values(nncg_entries, "training_loss", "final")
    nncg_test = collect_nncg_values(nncg_entries, "test_error", "final")

    method_configs = [
        ("lbfgs", "training_loss", lbfgs_train, args.nncg_dir),
        ("lbfgs", "test_error", lbfgs_test, args.nncg_dir),
        ("nncg", "training_loss", nncg_train, args.nncg_dir),
        ("nncg", "test_error", nncg_test, args.nncg_dir),
        ("ropinn", "training_loss", collect_ropinn_values(args.ropinn_dir, "training_loss"), args.ropinn_dir),
        ("ropinn", "test_error", collect_ropinn_values(args.ropinn_dir, "test_error"), args.ropinn_dir),
    ]

    summary_rows: List[Dict[str, object]] = []
    detailed_rows: List[Dict[str, object]] = []
    summary_payload = {"methods": []}

    for method, metric, cell_values, source_dir in method_configs:
        payloads, summary, per_cell_rows = build_method_payloads(
            method=method,
            metric=metric,
            cell_values=cell_values,
            x_axis_hint=ref_x,
            y_axis_hint=ref_y,
            source_dir=source_dir,
        )

        for stat_name, payload in payloads.items():
            filename = args.output_dir / f"convection_seed_sensitivity_{method}_{stat_name}_{metric}.json"
            write_json(filename, payload)

        summary_payload["methods"].append(summary)
        summary_rows.append(
            {
                "method": method,
                "metric": metric,
                "covered_cells": summary["covered_cells"],
                "avg_seed_count": summary["avg_seed_count"],
                "median_std": summary["median_std"],
                "mean_std": summary["mean_std"],
                "median_cv": summary["median_cv"],
                "mean_cv": summary["mean_cv"],
                "max_cv": summary["max_cv"],
                "median_range": summary["median_range"],
                "source_dir": str(source_dir),
            }
        )
        for row in per_cell_rows:
            detailed_rows.append(
                {
                    "method": method,
                    "metric": metric,
                    "beta": row["beta"],
                    "num_res": row["num_res"],
                    "seed_count": row["seed_count"],
                    "mean": row["mean"],
                    "std": row["std"],
                    "cv": row["cv"],
                    "range": row["range"],
                }
            )

    write_json(args.output_dir / "convection_seed_sensitivity_summary.json", summary_payload)
    write_csv(
        args.output_dir / "convection_seed_sensitivity_summary.csv",
        summary_rows,
        [
            "method",
            "metric",
            "covered_cells",
            "avg_seed_count",
            "median_std",
            "mean_std",
            "median_cv",
            "mean_cv",
            "max_cv",
            "median_range",
            "source_dir",
        ],
    )
    write_csv(
        args.output_dir / "convection_seed_sensitivity_cells.csv",
        detailed_rows,
        ["method", "metric", "beta", "num_res", "seed_count", "mean", "std", "cv", "range"],
    )
    write_markdown_report(
        args.output_dir / "convection_seed_sensitivity_report.md",
        summary_payload["methods"],
        None,
    )
    nncg_stability_payloads, nncg_stability_summary, nncg_stability_rows = build_nncg_stability_outputs(
        nncg_entries,
        x_axis_hint=ref_x,
        y_axis_hint=ref_y,
        source_dir=args.nncg_dir,
    )
    for stat_name, payload in nncg_stability_payloads.items():
        write_json(args.output_dir / f"convection_nncg_stability_{stat_name}.json", payload)
    write_json(args.output_dir / "convection_nncg_stability_summary.json", nncg_stability_summary)
    write_csv(
        args.output_dir / "convection_nncg_stability_cells.csv",
        nncg_stability_rows,
        [
            "beta",
            "num_res",
            "seed_count",
            "reached_nncg_count",
            "fallback_count",
            "reach_rate",
            "fallback_rate",
            "slash_candidate",
        ],
    )
    write_nncg_stability_report(
        args.output_dir / "convection_nncg_stability_report.md",
        nncg_stability_summary,
        nncg_stability_rows,
    )

    print(f"Wrote outputs to {args.output_dir}")
    for row in summary_rows:
        print(
            f"{row['method']:>6} | {row['metric']:<13} | cells={row['covered_cells']:<3} "
            f"| median_cv={row['median_cv'] if row['median_cv'] is not None else float('nan'):.4g} "
            f"| max_cv={row['max_cv'] if row['max_cv'] is not None else float('nan'):.4g}"
        )
    print(
        "NNCG stability | "
        f"cells_with_any_fallback={nncg_stability_summary['cells_with_any_fallback']} "
        f"| cells_all_fallback={nncg_stability_summary['cells_all_fallback']} "
        f"| reached_seeds={nncg_stability_summary['reached_nncg_observations']}/"
        f"{nncg_stability_summary['total_seed_observations']}"
    )


if __name__ == "__main__":
    main()
