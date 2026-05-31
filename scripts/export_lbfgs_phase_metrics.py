#!/usr/bin/env python3
"""Export LBFGS train loss + global L2 test error into one JSON for NNCG stage."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_sweep_horizon_physics import fmt_tag, horizon_num_samples  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sweep-dir",
        type=str,
        default="sweep_horizon_physics_lbfgs1000_5seeds",
    )
    ap.add_argument(
        "--out-json",
        type=str,
        default="",
        help="Default: <sweep-dir>/lbfgs_phase_metrics.json",
    )
    args = ap.parse_args()

    sweep_dir = Path(args.sweep_dir)
    sweep_json = sweep_dir / "sweep_results.json"
    if not sweep_json.is_file():
        raise FileNotFoundError(sweep_json)

    with sweep_json.open() as f:
        meta = json.load(f)

    b_values = meta["b_values"]
    horizon_values = meta["horizon_values"]
    seeds = meta.get("seeds", [0])
    fixed_dt = float(meta["fixed_dt"])
    train_loss = np.array(meta["train_loss_matrix"], dtype=float)
    test_global_l2 = np.array(meta["test_error_matrix"], dtype=float)

    cells = []
    ckpt_dir = sweep_dir / "checkpoints"
    for i, horizon in enumerate(horizon_values):
        for j, b in enumerate(b_values):
            inv_b = 1.0 / b if b != 0 else float("inf")
            cell = {
                "train_horizon": horizon,
                "num_samples": int(round(horizon / fixed_dt)),
                "b": b,
                "inv_b": inv_b,
                "train_loss_mse_mean": float(train_loss[i, j]),
                "test_rollout_global_l2_mean": float(test_global_l2[i, j]),
                "per_seed": [],
            }
            for seed in seeds:
                ckpt = ckpt_dir / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}_seed{seed}.pt"
                entry = {
                    "seed": seed,
                    "pretrain_checkpoint": str(ckpt.relative_to(sweep_dir)),
                    "checkpoint_exists": ckpt.is_file(),
                }
                cell["per_seed"].append(entry)
            cells.append(cell)

    out = {
        "stage": "lbfgs_pretrain",
        "source_sweep_dir": str(sweep_dir.resolve()),
        "optimizer": "LBFGS" if meta.get("lbfgs_max_iter") else meta.get("optimizer", "LBFGS"),
        "lbfgs_max_iter": meta.get("lbfgs_max_iter"),
        "physics_mode": meta.get("physics_mode", "pinn"),
        "lamb": meta.get("lamb", 1.0),
        "rho": meta.get("rho", 1.0),
        "constraint_method": meta.get("constraint_method", "penalty"),
        "fixed_dt": fixed_dt,
        "fixed_test_dt": float(meta.get("fixed_test_dt", 0.05)),
        "test_horizon": float(meta.get("test_horizon", 20.0)),
        "b_values": b_values,
        "inv_b_values": meta.get("inv_b_values"),
        "horizon_values": horizon_values,
        "y_axis_num_samples": meta.get(
            "y_axis_num_samples",
            [int(round(v)) for v in horizon_num_samples(horizon_values, fixed_dt)],
        ),
        "seeds": seeds,
        "matrices": {
            "train_loss_mse": train_loss.tolist(),
            "test_rollout_global_l2": test_global_l2.tolist(),
        },
        "cells": cells,
    }

    out_path = Path(args.out_json) if args.out_json else sweep_dir / "lbfgs_phase_metrics.json"
    with out_path.open("w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote {out_path} ({len(cells)} cells, {len(seeds)} seeds/cell)")


if __name__ == "__main__":
    main()
