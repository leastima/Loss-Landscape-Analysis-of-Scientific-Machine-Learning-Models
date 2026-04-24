#!/usr/bin/env python3
"""
Prepare a Poisson dimension-transfer experiment scaffold.

The repository currently does not include ready-to-run Poisson 1D/2D/3D sweep
results in the same format as the convection/reaction regime tables. This
script creates:
  - a proposed sweep manifest
  - a placeholder results JSON
  - a short report
  - a placeholder SVG

This makes the next targeted sweep explicit and reproducible without pretending
that the data already exists.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List


DEFAULT_OUTPUT_DIR = Path("fig2/dimension_transfer_v1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare Poisson dimension-transfer scaffold.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory.")
    return parser.parse_args()


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def write_json(path: Path, payload: object) -> None:
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2)


def write_placeholder_svg(path: Path) -> None:
    text = "\n".join(
        [
            '<svg xmlns="http://www.w3.org/2000/svg" width="1100" height="500" viewBox="0 0 1100 500">',
            '<rect width="100%" height="100%" fill="#fcfbf7"/>',
            '<rect x="70" y="70" width="960" height="320" rx="18" fill="#fffefb" stroke="#ded8cb"/>',
            '<text x="550" y="150" text-anchor="middle" font-size="28" font-family="Georgia, serif" fill="#1d1d1d">Poisson Dimension Transfer V1</text>',
            '<text x="550" y="215" text-anchor="middle" font-size="18" font-family="Helvetica, Arial, sans-serif" fill="#333">No 1D/2D/3D sweep results are currently available in-repo.</text>',
            '<text x="550" y="255" text-anchor="middle" font-size="18" font-family="Helvetica, Arial, sans-serif" fill="#333">Manifest and evaluation protocol have been prepared.</text>',
            '<text x="550" y="295" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#555">Next step: run targeted Poisson sweeps, then replace this placeholder with actual transfer accuracy bars.</text>',
            '</svg>',
        ]
    )
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Conservative, explicitly small sweep proposal.
    param_levels = [0.5, 1.0, 2.0, 4.0, 8.0, 12.0]
    colloc_by_dim = {
        1: [64, 128, 256, 512, 1024, 2048],
        2: [256, 512, 1024, 2048, 4096, 8192],
        3: [1024, 2048, 4096, 8192, 16384, 32768],
    }
    optimizer = "lbfgs"
    poisson_problem_class = "PoissonND"
    poisson_param_name = "frequency_scale"

    manifest_rows = []
    for dim, colloc_levels in colloc_by_dim.items():
        for param in param_levels:
            for num_colloc in colloc_levels:
                manifest_rows.append(
                    {
                        "pde_family": "poisson",
                        "problem_class": poisson_problem_class,
                        "dimension": dim,
                        "param_name": poisson_param_name,
                        "param_value": param,
                        "num_colloc": num_colloc,
                        "optimizer": optimizer,
                        "status": "planned",
                        "notes": "Targeted dimension-transfer sweep manifest created from scaffold.",
                    }
                )

    manifest_path = args.output_dir / "poisson_dimension_sweep_manifest_v1.csv"
    write_csv(
        manifest_path,
        manifest_rows,
        fieldnames=[
            "pde_family",
            "problem_class",
            "dimension",
            "param_name",
            "param_value",
            "num_colloc",
            "optimizer",
            "status",
            "notes",
        ],
    )

    summary = {
        "status": "pending_sweep_data",
        "reason": "No Poisson 1D/2D/3D sweep results are available in current repo outputs.",
        "manifest_csv": str(manifest_path),
        "recommended_problem_class": poisson_problem_class,
        "recommended_param_name": poisson_param_name,
        "dimensions": [1, 2, 3],
        "parameter_levels": param_levels,
        "collocation_levels_by_dimension": colloc_by_dim,
        "optimizer": optimizer,
        "planned_evaluation": {
            "within_dimension_random": ["1D", "2D", "3D"],
            "within_dimension_blocked": ["blocked_by_param", "blocked_by_num_colloc"],
            "transfer": ["1D_to_2D", "1D_plus_2D_to_3D"],
            "feature_sets": ["pretraining_raw", "pretraining_normalized"],
        },
        "available_poisson_classes_in_repo": [
            "Poisson2D_1",
            "Poisson2D_Hole",
            "Poisson2D_Classic",
            "Poisson2DManyArea",
            "Poisson3D",
            "PoissonND",
        ],
        "ready_for_analysis": False,
    }
    write_json(args.output_dir / "dimension_transfer_results_v1.json", summary)

    report_lines = [
        "Poisson Dimension Transfer V1",
        "",
        "Current status",
        "  Sweep scaffold prepared.",
        "  No actual Poisson 1D/2D/3D results are currently available in the repository outputs.",
        "",
        "Why this is still useful",
        "  The manifest fixes the proposed dimension ladder, parameter grid, collocation grid, and optimizer.",
        "  This avoids redesigning the experiment after new runs are launched.",
        "",
        "Recommended setup",
        f"  problem_class: {poisson_problem_class}",
        f"  param_name: {poisson_param_name}",
        f"  dimensions: {[1, 2, 3]}",
        f"  parameter_levels: {param_levels}",
        f"  optimizer: {optimizer}",
        "",
        "Planned evaluation",
        "  1. within-dimension random CV",
        "  2. within-dimension blocked-by-param / blocked-by-num_colloc",
        "  3. train on 1D, test on 2D",
        "  4. train on 1D+2D, test on 3D",
        "  5. compare raw vs normalized dimension-aware descriptors",
        "",
        f"Manifest: {manifest_path}",
    ]
    (args.output_dir / "dimension_transfer_report_v1.txt").write_text("\n".join(report_lines) + "\n", encoding="utf-8")
    write_placeholder_svg(args.output_dir / "dimension_transfer_accuracy.svg")

    print(f"Wrote {manifest_path}")
    print(f"Wrote {args.output_dir / 'dimension_transfer_results_v1.json'}")
    print(f"Wrote {args.output_dir / 'dimension_transfer_report_v1.txt'}")
    print(f"Wrote {args.output_dir / 'dimension_transfer_accuracy.svg'}")


if __name__ == "__main__":
    main()
