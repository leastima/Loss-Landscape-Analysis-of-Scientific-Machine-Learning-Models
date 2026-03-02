#!/usr/bin/env python3
"""
Extract RoPINN training loss and test error datasets into fig2 JSON files.
"""

import argparse
import json
import os


def find_dataset(datasets, keyword):
    for ds in datasets:
        title = ds.get("title", "").lower()
        if keyword in title:
            return ds
    return None


def build_output(dataset, notes):
    return {
        "x_axis": dataset.get("x_axis", []),
        "y_axis": dataset.get("y_axis", []),
        "title": dataset.get("title", ""),
        "data_matrix": dataset.get("data_matrix", []),
        "units": {
            "x": "PDE Parameter",
            "y": "Number of Samples",
            "data": "Training loss" if "training" in dataset.get("title", "").lower() else "Test error",
        },
        "notes": notes,
    }


def main():
    parser = argparse.ArgumentParser(description="Extract RoPINN datasets for fig2 plotting")
    parser.add_argument("--input", default="RoPINN_comparison_data.json", help="Input JSON file")
    parser.add_argument("--output-dir", default="fig2", help="Output directory")
    parser.add_argument("--optimizer", default="RoPINN", help="Optimizer name to extract")
    args = parser.parse_args()

    with open(args.input, "r") as f:
        data = json.load(f)

    optimizer = next((o for o in data.get("optimizers", []) if o.get("optimizer") == args.optimizer), None)
    if not optimizer:
        raise SystemExit(f"Optimizer '{args.optimizer}' not found in {args.input}")

    datasets = optimizer.get("datasets", [])
    train_ds = find_dataset(datasets, "training loss")
    test_ds = find_dataset(datasets, "test error")

    if not train_ds or not test_ds:
        missing = []
        if not train_ds:
            missing.append("training loss")
        if not test_ds:
            missing.append("test error")
        raise SystemExit(f"Missing dataset(s): {', '.join(missing)}")

    os.makedirs(args.output_dir, exist_ok=True)

    train_out = build_output(
        train_ds,
        notes="Extracted from RoPINN_comparison_data.json (RoPINN training loss).",
    )
    test_out = build_output(
        test_ds,
        notes="Extracted from RoPINN_comparison_data.json (RoPINN test error).",
    )

    train_path = os.path.join(args.output_dir, "ropinn_training_loss.json")
    test_path = os.path.join(args.output_dir, "ropinn_test_error.json")

    with open(train_path, "w") as f:
        json.dump(train_out, f, indent=2)
    with open(test_path, "w") as f:
        json.dump(test_out, f, indent=2)

    print(f"Wrote {train_path}")
    print(f"Wrote {test_path}")


if __name__ == "__main__":
    main()
