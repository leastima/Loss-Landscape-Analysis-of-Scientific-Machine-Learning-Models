#!/usr/bin/env python3
"""
Build a reaction regime table from fig2/reaction_lbfgs.json.

The output mirrors the convection regime table shape where practical, while
staying minimal for the currently available single-source reaction data.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple


DEFAULT_INPUT = Path("fig2/reaction_lbfgs.json")
DEFAULT_OUTPUT_DIR = Path("fig2/reaction_regime_predictor_v0")
TRAIN_THRESHOLD = 0.005
TEST_THRESHOLD = 0.3
LABEL_SOURCE = "fixed_threshold_v0"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build a reaction regime long table from fig2 JSON.")
    parser.add_argument("--input-json", type=Path, default=DEFAULT_INPUT, help="Input reaction fig2 JSON.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    return parser.parse_args()


def normalize_float(value: object) -> Optional[float]:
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


def normalize_int(value: object) -> Optional[int]:
    normalized = normalize_float(value)
    if normalized is None:
        return None
    if not float(normalized).is_integer():
        return None
    return int(normalized)


def load_json(path: Path) -> Dict[str, object]:
    with path.open("r", encoding="utf-8") as handle:
        return json.load(handle)


def validate_payload(payload: Dict[str, object], path: Path) -> Tuple[List[float], List[int], List[List[Optional[float]]], List[List[Optional[float]]]]:
    x_axis_raw = payload.get("x_axis", [])
    y_axis_raw = payload.get("y_axis", [])
    training_raw = payload.get("training_loss", [])
    test_raw = payload.get("test_error", [])

    if not all(isinstance(item, list) for item in [x_axis_raw, y_axis_raw, training_raw, test_raw]):
        raise ValueError(f"{path} is missing list-based x_axis/y_axis/training_loss/test_error.")

    x_axis = []
    for idx, value in enumerate(x_axis_raw):
        normalized = normalize_float(value)
        if normalized is None:
            raise ValueError(f"{path} has non-numeric x_axis[{idx}]={value!r}.")
        x_axis.append(float(normalized))

    y_axis = []
    for idx, value in enumerate(y_axis_raw):
        normalized = normalize_int(value)
        if normalized is None:
            raise ValueError(f"{path} has non-integer y_axis[{idx}]={value!r}.")
        y_axis.append(int(normalized))

    if len(training_raw) != len(y_axis) or len(test_raw) != len(y_axis):
        raise ValueError(f"{path} training/test rows do not match y_axis length.")

    def normalize_matrix(matrix_raw: List[List[object]], label: str) -> List[List[Optional[float]]]:
        matrix: List[List[Optional[float]]] = []
        for row_idx, row in enumerate(matrix_raw):
            if not isinstance(row, list):
                raise ValueError(f"{path} {label} row {row_idx} is not a list.")
            if len(row) != len(x_axis):
                raise ValueError(f"{path} {label} row {row_idx} has length {len(row)} but expected {len(x_axis)}.")
            matrix.append([normalize_float(value) for value in row])
        return matrix

    return x_axis, y_axis, normalize_matrix(training_raw, "training_loss"), normalize_matrix(test_raw, "test_error")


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


def write_csv(path: Path, rows: List[Dict[str, object]]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    payload = load_json(args.input_json)
    x_axis, y_axis, training_loss, test_error = validate_payload(payload, args.input_json)

    rows: List[Dict[str, object]] = []
    unique_keys = set()
    for row_idx, num_colloc in enumerate(y_axis):
        for col_idx, reaction_param in enumerate(x_axis):
            train_value = training_loss[row_idx][col_idx]
            test_value = test_error[row_idx][col_idx]
            if train_value is None or test_value is None:
                continue
            key = ("reaction_lbfgs", "lbfgs", "final", float(reaction_param), int(num_colloc))
            if key in unique_keys:
                raise ValueError(f"Duplicate cell produced for {key}.")
            unique_keys.add(key)
            rows.append(
                {
                    "source": "reaction_lbfgs",
                    "pde_family": "reaction",
                    "optimizer": "lbfgs",
                    "phase": "final",
                    "reaction_param": float(reaction_param),
                    "num_colloc": int(num_colloc),
                    "log_param": log10_or_none(float(reaction_param)),
                    "log_num_colloc": log10_or_none(float(num_colloc)),
                    "difficulty_proxy": float(reaction_param),
                    "training_loss": float(train_value),
                    "test_error": float(test_value),
                    "regime_label": classify_regime(float(train_value), float(test_value)),
                    "label_source": LABEL_SOURCE,
                    "train_threshold": TRAIN_THRESHOLD,
                    "test_threshold": TEST_THRESHOLD,
                    "input_json": str(args.input_json.resolve()),
                }
            )

    rows.sort(key=lambda row: (row["reaction_param"], row["num_colloc"]))

    regime_counts = Counter(str(row["regime_label"]) for row in rows)
    summary = {
        "pde_family": "reaction",
        "source": "reaction_lbfgs",
        "optimizer": "lbfgs",
        "phase": "final",
        "input_json": str(args.input_json.resolve()),
        "label_definition": {
            "underfitting": f"training_loss > {TRAIN_THRESHOLD}",
            "overfitting": f"training_loss <= {TRAIN_THRESHOLD} and test_error > {TEST_THRESHOLD}",
            "good": f"training_loss <= {TRAIN_THRESHOLD} and test_error <= {TEST_THRESHOLD}",
            "label_source": LABEL_SOURCE,
        },
        "feature_definition": {
            "reaction_param": "x_axis value from fig2/reaction_lbfgs.json",
            "difficulty_proxy": "reaction_param",
        },
        "x_axis_count": len(x_axis),
        "y_axis_count": len(y_axis),
        "grid_shape": [len(y_axis), len(x_axis)],
        "non_null_cell_count": len(rows),
        "x_axis": [float(x) for x in x_axis],
        "y_axis": [int(y) for y in y_axis],
        "regime_counts": dict(regime_counts),
    }

    csv_path = args.output_dir / "reaction_regime_table_v0.csv"
    json_path = args.output_dir / "reaction_regime_table_v0.json"
    summary_path = args.output_dir / "reaction_regime_summary_v0.json"

    write_csv(csv_path, rows)
    write_json(json_path, rows)
    write_json(summary_path, summary)

    print(f"Wrote {csv_path}")
    print(f"Wrote {json_path}")
    print(f"Wrote {summary_path}")
    print(f"Total rows: {len(rows)}")


if __name__ == "__main__":
    main()
