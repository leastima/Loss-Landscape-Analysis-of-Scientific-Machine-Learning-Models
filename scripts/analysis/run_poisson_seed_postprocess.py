#!/usr/bin/env python3
"""Run seed-aware Poisson postprocessing.

This is a thin orchestration wrapper around:
1. build_poisson_regime_table.py
2. run_poisson_dimension_transfer_analysis.py

Use it now with only seed 123. When seed 234/345 finish, pass multiple
``--seed`` values and the downstream transfer analysis will aggregate seeds at
the config level before splitting.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path
from typing import List


DEFAULT_OUTPUT_ROOT = Path("fig2/dimension_transfer_v1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        action="append",
        required=True,
        help="Poisson run output root. Can be passed multiple times for shards.",
    )
    parser.add_argument(
        "--seed",
        type=int,
        action="append",
        required=True,
        help="Seed to include. Can be passed multiple times.",
    )
    parser.add_argument(
        "--output-root",
        type=Path,
        default=DEFAULT_OUTPUT_ROOT,
        help="Parent directory for all postprocessed outputs.",
    )
    parser.add_argument(
        "--analysis-name",
        default=None,
        help="Output prefix. Defaults to poisson_seed<seed list>.",
    )
    parser.add_argument("--target", default="test_error", help="Transfer-analysis target column.")
    parser.add_argument("--k-folds", type=int, default=5)
    parser.add_argument("--ridge", type=float, default=1e-6)
    return parser.parse_args()


def analysis_name(seeds: List[int], explicit_name: str | None) -> str:
    if explicit_name:
        return explicit_name
    return "poisson_seed" + "_".join(str(seed) for seed in sorted(seeds))


def run_command(cmd: List[str]) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, check=True)


def main() -> None:
    args = parse_args()
    seeds = sorted(set(args.seed))
    name = analysis_name(seeds, args.analysis_name)
    table_dir = args.output_root / f"{name}_regime_predictor_v0"
    analysis_dir = args.output_root / f"{name}_dimension_transfer_analysis_v0"

    build_cmd = [
        sys.executable,
        "scripts/analysis/build_poisson_regime_table.py",
        "--output-dir",
        table_dir.as_posix(),
    ]
    for root in args.input_root:
        build_cmd.extend(["--input-root", root.as_posix()])
    for seed in seeds:
        build_cmd.extend(["--seed", str(seed)])

    table_path = table_dir / "poisson_regime_table_v0.csv"
    transfer_cmd = [
        sys.executable,
        "scripts/analysis/run_poisson_dimension_transfer_analysis.py",
        "--table",
        table_path.as_posix(),
        "--output-dir",
        analysis_dir.as_posix(),
        "--target",
        args.target,
        "--k-folds",
        str(args.k_folds),
        "--ridge",
        str(args.ridge),
    ]

    args.output_root.mkdir(parents=True, exist_ok=True)
    run_command(build_cmd)
    run_command(transfer_cmd)

    manifest = {
        "analysis_name": name,
        "input_roots": [root.as_posix() for root in args.input_root],
        "seeds": seeds,
        "target": args.target,
        "table_dir": table_dir.as_posix(),
        "analysis_dir": analysis_dir.as_posix(),
        "table_csv": table_path.as_posix(),
        "results_json": (analysis_dir / "poisson_dimension_transfer_results_v0.json").as_posix(),
        "report_md": (analysis_dir / "poisson_dimension_transfer_report_v0.md").as_posix(),
        "build_command": build_cmd,
        "transfer_command": transfer_cmd,
    }
    manifest_path = args.output_root / f"{name}_postprocess_manifest_v0.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    print(f"Wrote {manifest_path}")
    print(f"Table: {table_path}")
    print(f"Report: {analysis_dir / 'poisson_dimension_transfer_report_v0.md'}")


if __name__ == "__main__":
    main()
