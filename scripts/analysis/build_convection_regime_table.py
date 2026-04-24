#!/usr/bin/env python3
"""
Build a unified convection regime table from fig2-style JSON heatmaps.

The output is a cell-level long table where each row corresponds to one
aggregated grid cell `(beta, num_colloc, optimizer, phase)` with:
  - pre-training features
  - paired train/test metrics
  - a fixed regime label derived from explicit thresholds

This is intentionally conservative: it freezes the current label definition
instead of depending on contour extraction or plot-time smoothing.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple


DEFAULT_OUTPUT_DIR = Path("fig2/convection_regime_predictor_v0")
DEFAULT_MERGED_RESULTS = Path("artifacts/json/merged_results.json")

TRAIN_THRESHOLD = 0.004
TEST_THRESHOLD = 0.25
LABEL_SOURCE = "fixed_threshold_v0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a convection regime long table from fig2 JSON files.")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory where CSV/JSON outputs are written.",
    )
    parser.add_argument(
        "--merged-results",
        type=Path,
        default=DEFAULT_MERGED_RESULTS,
        help="Optional merged_results.json used only for coverage sanity checks.",
    )
    parser.add_argument(
        "--skip-merged-check",
        action="store_true",
        help="Do not load merged_results.json coverage stats.",
    )
    return parser.parse_args()


def _normalize_float(value: object) -> Optional[float]:
    if value is None:
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        value = float(value)
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    if isinstance(value, str):
        try:
            value = float(value)
        except ValueError:
            return None
        if math.isnan(value) or math.isinf(value):
            return None
        return value
    return None


def _normalize_int(value: object) -> Optional[int]:
    normalized = _normalize_float(value)
    if normalized is None:
        return None
    if not float(normalized).is_integer():
        return None
    return int(normalized)


def _to_jsonable(value: object) -> object:
    if isinstance(value, dict):
        return {str(k): _to_jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_to_jsonable(v) for v in value]
    return value


def load_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_grid_payload(payload: Dict[str, object], path: Path) -> Tuple[List[float], List[int], List[List[Optional[float]]]]:
    x_axis_raw = payload.get("x_axis", [])
    y_axis_raw = payload.get("y_axis", [])
    matrix_raw = payload.get("data_matrix", [])

    if not isinstance(x_axis_raw, list) or not isinstance(y_axis_raw, list) or not isinstance(matrix_raw, list):
        raise ValueError(f"{path} is missing list-based x_axis/y_axis/data_matrix.")

    x_axis = []
    for idx, value in enumerate(x_axis_raw):
        normalized = _normalize_float(value)
        if normalized is None:
            raise ValueError(f"{path} has non-numeric x_axis[{idx}]={value!r}.")
        x_axis.append(float(normalized))

    y_axis = []
    for idx, value in enumerate(y_axis_raw):
        normalized = _normalize_int(value)
        if normalized is None:
            raise ValueError(f"{path} has non-integer y_axis[{idx}]={value!r}.")
        y_axis.append(int(normalized))

    if len(y_axis) != len(matrix_raw):
        raise ValueError(f"{path} has len(y_axis)={len(y_axis)} but {len(matrix_raw)} matrix rows.")

    matrix: List[List[Optional[float]]] = []
    for row_idx, row in enumerate(matrix_raw):
        if not isinstance(row, list):
            raise ValueError(f"{path} row {row_idx} is not a list.")
        if len(row) != len(x_axis):
            raise ValueError(
                f"{path} row {row_idx} has length {len(row)} but len(x_axis)={len(x_axis)}."
            )
        matrix.append([_normalize_float(value) for value in row])

    return x_axis, y_axis, matrix


def validate_paired_axes(
    train_x: Sequence[float],
    train_y: Sequence[int],
    test_x: Sequence[float],
    test_y: Sequence[int],
    train_path: Path,
    test_path: Path,
) -> None:
    if list(train_x) != list(test_x) or list(train_y) != list(test_y):
        raise ValueError(
            f"Axis mismatch between {train_path} and {test_path}. "
            f"train shape=({len(train_y)}, {len(train_x)}), test shape=({len(test_y)}, {len(test_x)})."
        )


def infer_optimizer(payload: Dict[str, object], fallback: str) -> str:
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        value = metadata.get("optimizer")
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return fallback


def infer_phase(payload: Dict[str, object], fallback: str) -> str:
    metadata = payload.get("metadata")
    if isinstance(metadata, dict):
        value = metadata.get("phase")
        if isinstance(value, str) and value.strip():
            return value.strip().lower()
    return fallback


def classify_regime(training_loss: float, test_error: float) -> str:
    if training_loss > TRAIN_THRESHOLD:
        return "underfitting"
    if test_error > TEST_THRESHOLD:
        return "overfitting"
    return "good"


def log10_or_none(value: float) -> Optional[float]:
    if value <= 0:
        return None
    return math.log10(value)


def build_rows_for_source(
    *,
    source_name: str,
    train_path: Path,
    test_path: Path,
    optimizer_fallback: str,
    phase_fallback: str,
) -> Tuple[List[Dict[str, object]], Dict[str, object]]:
    train_payload = load_json(train_path)
    test_payload = load_json(test_path)

    train_x, train_y, train_matrix = validate_grid_payload(train_payload, train_path)
    test_x, test_y, test_matrix = validate_grid_payload(test_payload, test_path)
    validate_paired_axes(train_x, train_y, test_x, test_y, train_path, test_path)

    optimizer = infer_optimizer(train_payload, optimizer_fallback)
    phase = infer_phase(train_payload, phase_fallback)

    rows: List[Dict[str, object]] = []
    cell_ids = set()
    missing_cells = 0
    for row_idx, num_colloc in enumerate(train_y):
        for col_idx, beta in enumerate(train_x):
            training_loss = train_matrix[row_idx][col_idx]
            test_error = test_matrix[row_idx][col_idx]
            if training_loss is None or test_error is None:
                missing_cells += 1
                continue

            row = {
                "source": source_name,
                "pde_family": "convection",
                "optimizer": optimizer,
                "phase": phase,
                "beta": float(beta),
                "num_colloc": int(num_colloc),
                "log_beta": log10_or_none(float(beta)),
                "log_num_colloc": log10_or_none(float(num_colloc)),
                "difficulty_proxy": float(beta),
                "required_resolution_proxy": float(beta),
                "resolution_ratio": float(num_colloc) / float(beta),
                "training_loss": float(training_loss),
                "test_error": float(test_error),
                "regime_label": classify_regime(float(training_loss), float(test_error)),
                "label_source": LABEL_SOURCE,
                "train_threshold": TRAIN_THRESHOLD,
                "test_threshold": TEST_THRESHOLD,
                "train_json": str(train_path),
                "test_json": str(test_path),
            }
            unique_id = (source_name, optimizer, phase, float(beta), int(num_colloc))
            if unique_id in cell_ids:
                raise ValueError(f"Duplicate cell produced for {unique_id}.")
            cell_ids.add(unique_id)
            rows.append(row)

    summary = {
        "source": source_name,
        "optimizer": optimizer,
        "phase": phase,
        "train_json": str(train_path),
        "test_json": str(test_path),
        "x_axis_count": len(train_x),
        "y_axis_count": len(train_y),
        "grid_shape": [len(train_y), len(train_x)],
        "grid_cell_count": len(train_x) * len(train_y),
        "non_null_cell_count": len(rows),
        "missing_or_partial_cell_count": missing_cells,
        "x_axis": [float(x) for x in train_x],
        "y_axis": [int(y) for y in train_y],
    }
    return rows, summary


def build_source_specs(repo_root: Path) -> List[Dict[str, object]]:
    fig2_dir = repo_root / "fig2"
    return [
        {
            "source_name": "convection_lbfgs",
            "train_path": fig2_dir / "convection_lbfgs_train_loss.json",
            "test_path": fig2_dir / "convection_lbfgs_test_error.json",
            "optimizer_fallback": "adam_lbfgs_nncg",
            "phase_fallback": "lbfgs_end",
        },
        {
            "source_name": "convection_nncg",
            "train_path": fig2_dir / "convection_nncg_train_loss.json",
            "test_path": fig2_dir / "convection_nncg_test_error.json",
            "optimizer_fallback": "adam_lbfgs_nncg",
            "phase_fallback": "final",
        },
        {
            "source_name": "convection_ropinn",
            "train_path": fig2_dir / "ropinn_training_loss.json",
            "test_path": fig2_dir / "ropinn_test_error.json",
            "optimizer_fallback": "ropinn",
            "phase_fallback": "final",
        },
        {
            "source_name": "convection_alm",
            "train_path": fig2_dir / "convection_alm_training_loss.json",
            "test_path": fig2_dir / "convection_alm_test_error.json",
            "optimizer_fallback": "alm",
            "phase_fallback": "final",
        },
    ]


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    if not rows:
        raise ValueError("No rows to write.")
    fieldnames = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(_to_jsonable(payload), handle, indent=2)


def build_regime_summary(rows: List[Dict[str, object]]) -> Dict[str, object]:
    regime_counts = Counter(row["regime_label"] for row in rows)
    by_source: Dict[str, Counter] = defaultdict(Counter)
    by_optimizer_phase: Dict[str, Counter] = defaultdict(Counter)

    invalid_resolution_rows = 0
    null_log_rows = 0

    for row in rows:
        by_source[str(row["source"])][str(row["regime_label"])] += 1
        key = f"{row['optimizer']}::{row['phase']}"
        by_optimizer_phase[key][str(row["regime_label"])] += 1

        resolution_ratio = row["resolution_ratio"]
        if not isinstance(resolution_ratio, (int, float)) or resolution_ratio <= 0:
            invalid_resolution_rows += 1
        if row["log_beta"] is None or row["log_num_colloc"] is None:
            null_log_rows += 1

    return {
        "total_rows": len(rows),
        "regime_counts": dict(regime_counts),
        "by_source": {key: dict(counter) for key, counter in by_source.items()},
        "by_optimizer_phase": {key: dict(counter) for key, counter in by_optimizer_phase.items()},
        "invalid_resolution_rows": invalid_resolution_rows,
        "null_log_rows": null_log_rows,
    }


def load_merged_coverage(merged_results_path: Path) -> Dict[str, object]:
    if not merged_results_path.exists():
        return {
            "available": False,
            "path": str(merged_results_path),
            "reason": "file_not_found",
        }

    payload = load_json(merged_results_path)
    if not isinstance(payload, list):
        raise ValueError(f"{merged_results_path} is expected to contain a list.")

    per_phase_cells: Dict[str, set] = defaultdict(set)
    seed_count_by_cell: Dict[Tuple[float, int], int] = defaultdict(int)
    missing_final = 0
    missing_lbfgs_end = 0

    for entry in payload:
        if not isinstance(entry, dict):
            continue
        if entry.get("pde") != "convection":
            continue

        beta = _normalize_float(entry.get("beta"))
        num_colloc = _normalize_int(entry.get("num_res"))
        if beta is None or num_colloc is None:
            continue

        cell = (float(beta), int(num_colloc))
        seed_count_by_cell[cell] += 1

        metrics = entry.get("metrics")
        if not isinstance(metrics, dict):
            continue

        if isinstance(metrics.get("lbfgs_end"), dict):
            per_phase_cells["lbfgs_end"].add(cell)
        else:
            missing_lbfgs_end += 1

        if isinstance(metrics.get("final"), dict):
            per_phase_cells["final"].add(cell)
        else:
            missing_final += 1

    return {
        "available": True,
        "path": str(merged_results_path),
        "distinct_cell_count": len(seed_count_by_cell),
        "seed_count_values": sorted(set(seed_count_by_cell.values())),
        "phase_cell_counts": {phase: len(cells) for phase, cells in per_phase_cells.items()},
        "missing_lbfgs_end_entries": missing_lbfgs_end,
        "missing_final_entries": missing_final,
    }


def build_summary(
    rows: List[Dict[str, object]],
    source_summaries: List[Dict[str, object]],
    merged_coverage: Optional[Dict[str, object]],
) -> Dict[str, object]:
    return {
        "pde_family": "convection",
        "label_definition": {
            "underfitting": f"training_loss > {TRAIN_THRESHOLD}",
            "overfitting": f"training_loss <= {TRAIN_THRESHOLD} and test_error > {TEST_THRESHOLD}",
            "good": f"training_loss <= {TRAIN_THRESHOLD} and test_error <= {TEST_THRESHOLD}",
            "label_source": LABEL_SOURCE,
        },
        "feature_definition": {
            "difficulty_proxy": "beta",
            "required_resolution_proxy": "beta",
            "resolution_ratio": "num_colloc / beta",
        },
        "sources": source_summaries,
        "table_summary": build_regime_summary(rows),
        "merged_results_coverage": merged_coverage,
    }


def main() -> None:
    args = parse_args()
    repo_root = Path(__file__).resolve().parents[2]
    output_dir = args.output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict[str, object]] = []
    source_summaries: List[Dict[str, object]] = []

    for spec in build_source_specs(repo_root):
        rows, source_summary = build_rows_for_source(**spec)
        all_rows.extend(rows)
        source_summary["regime_counts"] = dict(Counter(row["regime_label"] for row in rows))
        source_summaries.append(source_summary)

    unique_ids = {
        (row["source"], row["optimizer"], row["phase"], row["beta"], row["num_colloc"])
        for row in all_rows
    }
    if len(unique_ids) != len(all_rows):
        raise ValueError("Generated rows are not unique by (source, optimizer, phase, beta, num_colloc).")

    all_rows.sort(key=lambda row: (str(row["source"]), str(row["optimizer"]), str(row["phase"]), row["beta"], row["num_colloc"]))

    merged_coverage = None
    if not args.skip_merged_check:
        merged_coverage = load_merged_coverage(args.merged_results)

    summary = build_summary(all_rows, source_summaries, merged_coverage)

    csv_path = output_dir / "convection_regime_table_v0.csv"
    json_path = output_dir / "convection_regime_table_v0.json"
    summary_path = output_dir / "convection_regime_summary_v0.json"

    write_csv(csv_path, all_rows)
    write_json(json_path, all_rows)
    write_json(summary_path, summary)

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {summary_path}")
    print(f"Total rows: {len(all_rows)}")


if __name__ == "__main__":
    main()
