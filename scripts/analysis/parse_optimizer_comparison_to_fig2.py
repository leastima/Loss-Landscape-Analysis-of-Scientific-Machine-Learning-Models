#!/usr/bin/env python3
"""
Parse optimizer_comparison_data.json into fig2-style JSON files.

Outputs (by default):
- fig2/convection_nncg_training_loss.json
- fig2/convection_nncg_test_error.json
- fig2/ropinn_training_loss.json
- fig2/ropinn_test_error.json

Format matches fig2/convection_alm_training_loss.json:
  {"x_axis": [...], "y_axis": [...], "title": ..., "data_matrix": [...], "units": {...}, "notes": ...}
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Dict, List, Optional, Tuple


DEFAULT_UNITS = {
    "training_loss": {
        "x": "PDE Parameter",
        "y": "Number of Samples",
        "data": "Training loss",
    },
    "test_error": {
        "x": "PDE Parameter",
        "y": "Number of Samples",
        "data": "Test error",
    },
}


def _find_optimizer_entry(data: Dict[str, Any], optimizer_key: str) -> Optional[Dict[str, Any]]:
    for entry in data.get("optimizers", []):
        if str(entry.get("optimizer", "")).strip().lower() == optimizer_key.lower():
            return entry
    return None


def _find_metric_dataset(datasets: List[Dict[str, Any]], keywords: List[str]) -> Optional[Dict[str, Any]]:
    for dataset in datasets:
        title = str(dataset.get("title", "")).lower()
        if any(k in title for k in keywords) and "improvement" not in title:
            return dataset
    return None


def _build_output_payload(
    optimizer_name: str,
    metric_key: str,
    dataset: Dict[str, Any],
    title_override: Optional[str] = None,
) -> Dict[str, Any]:
    x_axis = dataset.get("x_axis", [])
    y_axis = dataset.get("y_axis", [])
    data_matrix = dataset.get("data_matrix", [])

    units = dataset.get("units") or DEFAULT_UNITS.get(metric_key, {})

    notes = dataset.get("notes")
    if not notes:
        notes = f"Generated from optimizer_comparison_data.json for {optimizer_name}."

    title = title_override or dataset.get("title") or f"{optimizer_name} {metric_key.replace('_', ' ').title()}"

    return {
        "x_axis": x_axis,
        "y_axis": y_axis,
        "title": title,
        "data_matrix": data_matrix,
        "units": units,
        "notes": notes,
    }


def _write_json(path: str, payload: Dict[str, Any]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)


def parse_optimizer(
    data: Dict[str, Any],
    optimizer_key: str,
    output_dir: str,
    output_prefix: str,
    title_prefix: str,
) -> List[str]:
    entry = _find_optimizer_entry(data, optimizer_key)
    if not entry:
        raise ValueError(f"Optimizer '{optimizer_key}' not found in input data.")

    datasets = entry.get("datasets", [])

    training_dataset = _find_metric_dataset(datasets, ["training loss"])
    test_dataset = _find_metric_dataset(datasets, ["test error", "test l2"])

    if not training_dataset:
        raise ValueError(f"Training loss dataset not found for {optimizer_key}.")
    if not test_dataset:
        raise ValueError(f"Test error dataset not found for {optimizer_key}.")

    outputs: List[str] = []

    training_payload = _build_output_payload(
        optimizer_key,
        "training_loss",
        training_dataset,
        title_override=f"{title_prefix} Training loss",
    )
    training_path = os.path.join(output_dir, f"{output_prefix}_training_loss.json")
    _write_json(training_path, training_payload)
    outputs.append(training_path)

    test_payload = _build_output_payload(
        optimizer_key,
        "test_error",
        test_dataset,
        title_override=f"{title_prefix} Test error",
    )
    test_path = os.path.join(output_dir, f"{output_prefix}_test_error.json")
    _write_json(test_path, test_payload)
    outputs.append(test_path)

    return outputs


def main() -> None:
    parser = argparse.ArgumentParser(description="Parse optimizer comparison data into fig2 JSON files.")
    parser.add_argument(
        "--input",
        default="data/data/xiaokun/optimizer_comparison_data.json",
        help="Path to optimizer_comparison_data.json",
    )
    parser.add_argument(
        "--output-dir",
        default="fig2",
        help="Directory to write output JSON files",
    )
    args = parser.parse_args()

    with open(args.input, "r", encoding="utf-8") as f:
        data = json.load(f)

    written: List[str] = []
    written += parse_optimizer(
        data,
        optimizer_key="NNCG",
        output_dir=args.output_dir,
        output_prefix="convection_nncg",
        title_prefix="CONVECTION NNCG",
    )
    written += parse_optimizer(
        data,
        optimizer_key="RoPINN",
        output_dir=args.output_dir,
        output_prefix="ropinn",
        title_prefix="CONVECTION RoPINN",
    )

    print("Wrote:")
    for path in written:
        print(f"  {path}")


if __name__ == "__main__":
    main()
