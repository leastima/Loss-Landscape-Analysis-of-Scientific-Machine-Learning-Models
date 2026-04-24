#!/usr/bin/env python3
"""
Prepare a convection dimension-transfer scaffold.

The repository already contains 1D convection sweep outputs and a 1D
Convection1D PDE class, but it does not currently expose ready-to-run 2D
convection sweep results in the same long-table format. This script fixes the
next experiment design for a targeted 1D -> 2D transfer study without
pretending that the 2D data already exists.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import List


DEFAULT_OUTPUT_DIR = Path("fig2/dimension_transfer_v1")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare convection dimension-transfer scaffold.")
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
            '<text x="550" y="150" text-anchor="middle" font-size="28" font-family="Georgia, serif" fill="#1d1d1d">Convection Dimension Transfer V1</text>',
            '<text x="550" y="215" text-anchor="middle" font-size="18" font-family="Helvetica, Arial, sans-serif" fill="#333">1D convection data exists in-repo; matched 2D convection sweep data does not yet.</text>',
            '<text x="550" y="255" text-anchor="middle" font-size="18" font-family="Helvetica, Arial, sans-serif" fill="#333">This scaffold fixes the 1D -> 2D transfer protocol and sweep manifest.</text>',
            '<text x="550" y="295" text-anchor="middle" font-size="16" font-family="Helvetica, Arial, sans-serif" fill="#555">Next step: run the targeted 2D convection sweep and replace this placeholder with actual transfer accuracy bars.</text>',
            '</svg>',
        ]
    )
    path.write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    beta_levels = [5.0, 10.0, 15.0, 20.0, 25.0, 30.0]
    colloc_by_dim = {
        1: [50, 100, 500, 1000, 5000, 10000],
        2: [500, 1000, 5000, 10000, 20000, 25000],
    }
    optimizer = "lbfgs"

    manifest_rows = []
    for dim, colloc_levels in colloc_by_dim.items():
        for beta in beta_levels:
            for num_colloc in colloc_levels:
                manifest_rows.append(
                    {
                        "pde_family": "convection",
                        "dimension": dim,
                        "problem_class": "Convection1D" if dim == 1 else "Convection2D_planned",
                        "param_name": "beta",
                        "param_value": beta,
                        "num_colloc": num_colloc,
                        "optimizer": optimizer,
                        "status": "available_in_repo" if dim == 1 else "planned",
                        "notes": (
                            "Matches existing 1D convection scale." if dim == 1 else
                            "Targeted 2D sweep to support 1D -> 2D transfer."
                        ),
                    }
                )

    manifest_path = args.output_dir / "convection_dimension_sweep_manifest_v1.csv"
    write_csv(
        manifest_path,
        manifest_rows,
        fieldnames=[
            "pde_family",
            "dimension",
            "problem_class",
            "param_name",
            "param_value",
            "num_colloc",
            "optimizer",
            "status",
            "notes",
        ],
    )

    summary = {
        "status": "pending_2d_convection_sweep",
        "reason": "1D convection regime data exists, but matched 2D convection sweep outputs are not currently available in repo.",
        "manifest_csv": str(manifest_path),
        "existing_1d_problem_class": "Convection1D",
        "planned_2d_problem_class": "Convection2D_planned",
        "dimensions": [1, 2],
        "parameter_name": "beta",
        "parameter_levels": beta_levels,
        "collocation_levels_by_dimension": colloc_by_dim,
        "optimizer": optimizer,
        "planned_evaluation": {
            "within_dimension_random": ["1D", "2D"],
            "within_dimension_blocked": ["blocked_by_param", "blocked_by_num_colloc"],
            "transfer": ["1D_to_2D"],
            "feature_sets": [
                "pretraining_raw",
                "pretraining_dimension_aware",
            ],
            "dimension_aware_descriptor": "effective_resolution_gap = log_num_colloc - d * log_beta",
        },
        "ready_for_analysis": False,
    }
    write_json(args.output_dir / "dimension_transfer_results_v1.json", summary)

    report_lines = [
        "Convection Dimension Transfer V1",
        "",
        "Current status",
        "  1D convection data already exists in the repo.",
        "  Matched 2D convection sweep results do not currently exist in repo outputs.",
        "",
        "Why switch from Poisson to convection",
        "  It aligns directly with the strongest existing pre-training predictor results.",
        "  It avoids introducing a new PDE family before transfer is tested.",
        "",
        "Recommended setup",
        "  dimension ladder: [1D, 2D]",
        "  existing 1D class: Convection1D",
        "  planned 2D class: Convection2D_planned",
        f"  beta levels: {beta_levels}",
        f"  collocation levels by dimension: {colloc_by_dim}",
        f"  optimizer: {optimizer}",
        "",
        "Planned evaluation",
        "  1. within-1D random CV",
        "  2. within-2D random CV",
        "  3. blocked-by-param / blocked-by-num_colloc within each dimension",
        "  4. train on 1D, test on 2D",
        "  5. compare raw vs dimension-aware descriptors",
        "",
        "Proposed dimension-aware descriptor",
        "  effective_resolution_gap = log_num_colloc - d * log_beta",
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
