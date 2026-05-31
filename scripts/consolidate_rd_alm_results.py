#!/usr/bin/env python3
"""Export reaction_diffusion ALM sweep matrices to one JSON (PINN total + test L2re)."""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_rd_alm_L1_phaseplots import cell_dir, load_scalar  # noqa: E402
from rd_seed_aggregate import (  # noqa: E402
    aggregate_seed_values,
    mean_excluding_loss_above,
    mean_trim_by_reference,
)


def _aggregate(
    ref_vals: list[float],
    metric_vals: list[float],
    how: str,
    max_seed_loss: float | None = None,
) -> float:
    if max_seed_loss is not None:
        return mean_excluding_loss_above(ref_vals, metric_vals, max_seed_loss)
    if how == "trim_by_loss":
        return mean_trim_by_reference(ref_vals, metric_vals)
    return aggregate_seed_values(metric_vals, how)


def build_matrices(
    results_root: str,
    rho_list: list[float],
    nf_list: list[int],
    set_idxs: list[int],
    seed_aggregate: str,
    max_seed_loss: float | None = None,
) -> tuple[np.ndarray, np.ndarray, int]:
    M_train = np.full((len(nf_list), len(rho_list)), np.nan)
    M_test = np.full((len(nf_list), len(rho_list)), np.nan)
    n_cells = 0

    for i, nf in enumerate(nf_list):
        for j, rho in enumerate(rho_list):
            vals_loss, vals_pinn, vals_test = [], [], []
            for set_idx in set_idxs:
                p = os.path.join(cell_dir(results_root, nf, rho, set_idx), "base_metrics.npy")
                if not os.path.isfile(p):
                    continue
                d = np.load(p, allow_pickle=True).item()
                vals_loss.append(load_scalar(d, "loss"))
                vals_pinn.append(load_scalar(d, "loss"))
                vals_test.append(load_scalar(d, "test/l2re"))
            if not vals_pinn:
                continue
            M_train[i, j] = _aggregate(vals_loss, vals_pinn, seed_aggregate, max_seed_loss)
            if vals_test:
                M_test[i, j] = _aggregate(vals_loss, vals_test, seed_aggregate, max_seed_loss)
            n_cells += 1

    return M_train, M_test, n_cells


def build_cells(
    rho_list: list[float],
    nf_list: list[int],
    M_train: np.ndarray,
    M_test: np.ndarray,
) -> list[dict]:
    cells = []
    for i, nf in enumerate(nf_list):
        for j, rho in enumerate(rho_list):
            tl, te = M_train[i, j], M_test[i, j]
            if not (np.isfinite(tl) or np.isfinite(te)):
                continue
            cells.append(
                {
                    "rho": float(rho),
                    "num_res": int(nf),
                    "N_f": int(nf),
                    "matrix_index": {"nf_i": i, "rho_j": j},
                    "training_loss": float(tl) if np.isfinite(tl) else None,
                    "test_error": float(te) if np.isfinite(te) else None,
                }
            )
    return cells


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-root",
        type=str,
        default="output_rd_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds",
    )
    ap.add_argument("--rho", type=float, nargs="+", default=[1, 2, 3, 5, 7, 10, 15, 20, 25, 30])
    ap.add_argument(
        "--nf",
        type=int,
        nargs="+",
        default=[5, 10, 50, 100, 500, 1000, 2000, 5000, 10000],
        help="num_res / N_f grid (default: from 5 upward, matching phase_plot_nf5up).",
    )
    ap.add_argument(
        "--set-idx",
        type=int,
        nargs="+",
        default=[0, 1, 2, 3, 4],
        help="set_* folders to average; use 0–9 after seeds 5–9 sweep completes.",
    )
    ap.add_argument(
        "--seed-aggregate",
        choices=("mean", "trim", "trim_by_loss"),
        default="mean",
    )
    ap.add_argument(
        "--max-seed-loss",
        type=float,
        default=None,
        help="Drop seeds with PINN total loss above this value per cell before averaging.",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="",
        help="Output JSON path (default: <results_root>/rd_alm_sweep_results.json).",
    )
    args = ap.parse_args()

    root = Path(args.results_root).resolve()
    M_train, M_test, n_present = build_matrices(
        str(root),
        list(args.rho),
        list(args.nf),
        list(args.set_idx),
        args.seed_aggregate,
        args.max_seed_loss,
    )

    payload = {
        "pde": "reaction_diffusion",
        "method": "alm",
        "results_root": str(root),
        "rho_values": [float(x) for x in args.rho],
        "num_res_values": [int(x) for x in args.nf],
        "N_f_values": [int(x) for x in args.nf],
        "seeds": [int(x) for x in args.set_idx],
        "seed_aggregate": args.seed_aggregate,
        "max_seed_loss": args.max_seed_loss,
        "seed_filter_note": (
            f"Per cell: exclude seeds with training loss > {args.max_seed_loss:g}, then mean."
            if args.max_seed_loss is not None
            else None
        ),
        "alm_config": {
            "L": 1,
            "alm_L": 100,
            "alm_beta": 1.05,
            "alm_iter": 200,
            "hc": "alm",
            "optimizer_pretrain": "lbfgs",
        },
        "training_loss_definition": (
            "training_loss_matrix: nanmean over seeds of PINN total train loss "
            "(base_metrics['loss'] = L*loss_res+loss_bc+loss_ic on train collocation)."
        ),
        "test_error_definition": (
            "test_error_matrix: nanmean over seeds of test L2 relative error "
            "(base_metrics['test/l2re'])."
        ),
        "training_loss_matrix": M_train.tolist(),
        "test_error_matrix": M_test.tolist(),
        "train_total_loss_matrix": M_train.tolist(),
        "cells": build_cells(list(args.rho), list(args.nf), M_train, M_test),
        "grid_shape": {"num_res_rows": len(args.nf), "rho_cols": len(args.rho)},
        "cells_with_data": int(n_present),
        "cells_expected": len(args.nf) * len(args.rho),
    }

    out_path = Path(args.out) if args.out else root / "rd_alm_sweep_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    finite_train = M_train[np.isfinite(M_train)]
    finite_test = M_test[np.isfinite(M_test)]
    print(f"wrote {out_path}")
    print(f"  cells with data: {n_present} / {payload['cells_expected']}")
    if finite_train.size:
        print(f"  training_loss: min={finite_train.min():.6g} max={finite_train.max():.6g}")
    if finite_test.size:
        print(f"  test_error:    min={finite_test.min():.6g} max={finite_test.max():.6g}")


if __name__ == "__main__":
    main()
