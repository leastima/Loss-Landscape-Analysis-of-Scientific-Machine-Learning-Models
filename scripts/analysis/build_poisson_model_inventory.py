#!/usr/bin/env python3
"""Build a seed-level Poisson model inventory joined with oracle labels."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.poisson_model_diagnostics_lib import (
    DEFAULT_ORACLE_LABEL_CSV,
    DEFAULT_OUTPUT_DIR,
    INVENTORY_FIELDNAMES,
    build_inventory_rows,
    inventory_summary,
    write_csv,
    write_json,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        action="append",
        required=True,
        help="Root containing Poisson run outputs. Can be passed multiple times.",
    )
    parser.add_argument(
        "--oracle-label-csv",
        type=Path,
        default=DEFAULT_ORACLE_LABEL_CSV,
        help="Config-level Poisson oracle label table.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=DEFAULT_OUTPUT_DIR,
        help="Directory for inventory outputs.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rows = build_inventory_rows(args.input_root, args.oracle_label_csv)
    summary = inventory_summary(rows)

    inventory_csv = args.output_dir / "poisson_model_inventory_v1.csv"
    summary_json = args.output_dir / "poisson_model_inventory_summary_v1.json"
    write_csv(inventory_csv, rows, INVENTORY_FIELDNAMES)
    write_json(summary_json, summary)

    print(f"Wrote {inventory_csv}")
    print(f"Wrote {summary_json}")
    print(f"Rows: {summary['row_count']}; binary rows: {summary['binary_row_count']}")


if __name__ == "__main__":
    main()
