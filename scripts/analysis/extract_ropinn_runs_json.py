#!/usr/bin/env python3
"""
Extract RoPINN training loss and test error from ropinn_runs/ into fig2-style JSONs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
from typing import Dict, List, Optional, Tuple


BETAS = [5, 6, 7, 8, 9, 10, 15, 20, 25, 30, 50, 70]
N_COLLOCS = [100, 150, 200, 250, 500, 1000, 2000, 5000, 10000, 15000, 20000, 25000]
SEEDS = [123, 234, 345]


TRAIN_LOSS_RE = re.compile(r"Train Loss:\s*([0-9.eE+-]+)")
TEST_L2_RE = re.compile(r"relative L2 error:\s*([0-9.eE+-]+)")


def parse_log_file(path: str) -> Tuple[Optional[float], Optional[float]]:
    if not os.path.exists(path):
        return None, None
    with open(path, "r") as f:
        content = f.read()
    train_matches = TRAIN_LOSS_RE.findall(content)
    test_matches = TEST_L2_RE.findall(content)
    train_loss = float(train_matches[-1]) if train_matches else None
    test_error = float(test_matches[-1]) if test_matches else None
    return train_loss, test_error


def build_matrix(
    runs: Dict[Tuple[int, int], List[Optional[float]]],
    betas: List[int],
    n_collocs: List[int],
) -> List[List[Optional[float]]]:
    matrix: List[List[Optional[float]]] = []
    for n in n_collocs:
        row: List[Optional[float]] = []
        for b in betas:
            values = [v for v in runs.get((b, n), []) if v is not None]
            row.append(sum(values) / len(values) if values else None)
        matrix.append(row)
    return matrix


def build_metadata(
    optimizer: str,
    metric: str,
    total_configs: int,
    avg_seeds_per_config: float,
) -> Dict[str, object]:
    return {
        "optimizer": optimizer,
        "pde_type": "convection",
        "metric": metric,
        "phase": "final",
        "total_configs": total_configs,
        "avg_seeds_per_config": avg_seeds_per_config,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Extract RoPINN runs into training loss / test error JSONs"
    )
    parser.add_argument("--runs-dir", default="ropinn_runs", help="Directory with RoPINN .out files")
    parser.add_argument("--output-train", default="fig2/ropinn_runs_training_loss.json")
    parser.add_argument("--output-test", default="fig2/ropinn_runs_test_error.json")
    args = parser.parse_args()

    train_runs: Dict[Tuple[int, int], List[Optional[float]]] = {}
    test_runs: Dict[Tuple[int, int], List[Optional[float]]] = {}
    total_seed_hits = 0

    for b in BETAS:
        for n in N_COLLOCS:
            for seed in SEEDS:
                filename = f"PINN_b{b}_n{n}_s{seed}_ir1e-5_sn1.out"
                path = os.path.join(args.runs_dir, filename)
                train_loss, test_error = parse_log_file(path)
                if train_loss is not None or test_error is not None:
                    total_seed_hits += 1
                train_runs.setdefault((b, n), []).append(train_loss)
                test_runs.setdefault((b, n), []).append(test_error)

    total_configs = len(BETAS) * len(N_COLLOCS)
    avg_seeds_per_config = total_seed_hits / total_configs if total_configs else 0.0

    os.makedirs(os.path.dirname(args.output_train) or ".", exist_ok=True)
    os.makedirs(os.path.dirname(args.output_test) or ".", exist_ok=True)

    train_out = {
        "title": "CONVECTION - ROPINN (Final)",
        "x_axis": [float(b) for b in BETAS],
        "y_axis": N_COLLOCS,
        "data_matrix": build_matrix(train_runs, BETAS, N_COLLOCS),
        "units": {
            "x": "Beta (PDE Parameter)",
            "y": "Number of Collocation Points",
            "data": "Training Loss",
        },
        "metadata": build_metadata(
            optimizer="ropinn",
            metric="train_loss",
            total_configs=total_configs,
            avg_seeds_per_config=round(avg_seeds_per_config, 3),
        ),
        "notes": "Averaged across seeds at Final phase. None values indicate missing/failed experiments.",
    }

    test_out = {
        "title": "CONVECTION - ROPINN (Final)",
        "x_axis": [float(b) for b in BETAS],
        "y_axis": N_COLLOCS,
        "data_matrix": build_matrix(test_runs, BETAS, N_COLLOCS),
        "units": {
            "x": "Beta (PDE Parameter)",
            "y": "Number of Collocation Points",
            "data": "Test Error (Relative L2)",
        },
        "metadata": build_metadata(
            optimizer="ropinn",
            metric="test_l2",
            total_configs=total_configs,
            avg_seeds_per_config=round(avg_seeds_per_config, 3),
        ),
        "notes": "Averaged across seeds at Final phase. None values indicate missing/failed experiments.",
    }

    with open(args.output_train, "w") as f:
        json.dump(train_out, f, indent=2)
    with open(args.output_test, "w") as f:
        json.dump(test_out, f, indent=2)

    print(f"Wrote {args.output_train}")
    print(f"Wrote {args.output_test}")
    print(f"Total configs: {total_configs} | avg seeds/config: {avg_seeds_per_config:.3f}")


if __name__ == "__main__":
    main()
