#!/usr/bin/env python3
"""
Parse merged_results.json into 4 JSON files for fig2 plotting:
  - lbfgs_end training loss
  - lbfgs_end test error
  - nncg training loss
  - nncg test error
"""

import argparse
import json
import math
import os
from collections import defaultdict


def safe_mean(values):
    if not values:
        return None
    return sum(values) / len(values)


def get_param_value(entry, param_key):
    if param_key in entry and entry[param_key] is not None:
        return entry[param_key]
    # fallback keys for other PDEs
    for fallback_key in ("beta", "rho", "nu", "alpha"):
        if fallback_key in entry and entry[fallback_key] is not None:
            return entry[fallback_key]
    return None


def select_metric(metrics, phase):
    if not metrics:
        return None
    if phase == "lbfgs_end":
        return metrics.get("lbfgs_end")
    if phase == "nncg":
        return metrics.get("final")
    return None


def extract_metric_grid(
    data,
    pde,
    param_key,
    optimizer_filter,
    phase,
    metric_name,
):
    """
    metric_name: "training_loss" or "test_error"
    """
    values_by_cell = defaultdict(list)
    x_vals = set()
    y_vals = set()

    for entry in data:
        if pde and entry.get("pde") != pde:
            continue

        if optimizer_filter and entry.get("optimizer") not in optimizer_filter:
            continue

        x = get_param_value(entry, param_key)
        y = entry.get("num_res")
        if x is None or y is None:
            continue

        metrics_root = entry.get("metrics", {})
        metrics = select_metric(metrics_root, phase)
        used_lbfgs_fallback = False

        if phase == "nncg":
            if not metrics or metrics.get("fallback"):
                # NNCG missing/failed -> fallback to L-BFGS end if available
                metrics = metrics_root.get("lbfgs_end")
                used_lbfgs_fallback = True

        if not metrics:
            continue

        if metric_name == "training_loss":
            if used_lbfgs_fallback:
                value = metrics.get("loss")
            else:
                value = metrics.get("loss", metrics.get("total_loss"))
        else:
            if used_lbfgs_fallback:
                value = metrics.get("test_l2")
            else:
                value = metrics.get("test_l2", metrics.get("test_l2re"))

        if value is None or (isinstance(value, float) and math.isnan(value)):
            continue

        values_by_cell[(x, y)].append(value)
        x_vals.add(x)
        y_vals.add(y)

    x_axis = sorted(x_vals)
    y_axis = sorted(y_vals)

    data_matrix = []
    for y in y_axis:
        row = []
        for x in x_axis:
            row.append(safe_mean(values_by_cell.get((x, y), [])))
        data_matrix.append(row)

    return x_axis, y_axis, data_matrix


def build_output(
    pde,
    param_key,
    phase,
    metric_name,
    x_axis,
    y_axis,
    data_matrix,
):
    metric_label = "Training loss" if metric_name == "training_loss" else "Test error"
    phase_label = "LBFGS end" if phase == "lbfgs_end" else "NNCG final"
    title = f"{pde.upper()} {phase_label} {metric_label}"

    units = {
        "x": f"{param_key} (PDE Parameter)",
        "y": "Number of Samples",
        "data": metric_label,
    }

    return {
        "x_axis": x_axis,
        "y_axis": y_axis,
        "title": title,
        "data_matrix": data_matrix,
        "units": units,
        "notes": f"Generated from merged_results.json for {pde} using {phase_label}.",
    }


def main():
    parser = argparse.ArgumentParser(description="Extract fig2 metrics from merged_results.json")
    parser.add_argument("--input", default="merged_results.json", help="Path to merged_results.json")
    parser.add_argument("--output-dir", default="fig2", help="Output directory")
    parser.add_argument("--pde", default="convection", help="PDE name to filter (e.g., convection)")
    parser.add_argument("--param-key", default="beta", help="PDE parameter key (e.g., beta)")
    parser.add_argument(
        "--optimizer",
        action="append",
        help="Optimizer filter (repeatable). If omitted, includes all.",
    )
    args = parser.parse_args()

    with open(args.input, "r") as f:
        data = json.load(f)

    os.makedirs(args.output_dir, exist_ok=True)

    tasks = [
        ("lbfgs_end", "training_loss"),
        ("lbfgs_end", "test_error"),
        ("nncg", "training_loss"),
        ("nncg", "test_error"),
    ]

    for phase, metric_name in tasks:
        x_axis, y_axis, data_matrix = extract_metric_grid(
            data=data,
            pde=args.pde,
            param_key=args.param_key,
            optimizer_filter=args.optimizer,
            phase=phase,
            metric_name=metric_name,
        )
        output = build_output(
            pde=args.pde,
            param_key=args.param_key,
            phase=phase,
            metric_name=metric_name,
            x_axis=x_axis,
            y_axis=y_axis,
            data_matrix=data_matrix,
        )

        filename = f"{args.pde}_{phase}_{metric_name}.json"
        output_path = os.path.join(args.output_dir, filename)
        with open(output_path, "w") as f:
            json.dump(output, f, indent=2)

        print(f"Wrote {output_path}")


if __name__ == "__main__":
    main()
