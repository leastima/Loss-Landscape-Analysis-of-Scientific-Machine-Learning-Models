#!/usr/bin/env python3
"""Recompute test_error_matrix (global rel. L2) from checkpoints and replot heatmaps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_sweep_horizon_physics import (  # noqa: E402
    ShallowODE,
    build_data,
    build_regime_overlay_from_shape,
    fmt_tag,
    horizon_num_samples,
    numpy_to_torch,
    plot_heatmap,
    rollout_metrics,
)


def _nanmean(vals):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.nanmean(arr)) if arr.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-dir",
        type=str,
        default="sweep_horizon_physics_lbfgs1000_5seeds",
    )
    ap.add_argument("--fixed-test-dt", type=float, default=None)
    ap.add_argument("--test-horizon", type=float, default=None)
    ap.add_argument("--boundary-percentile", type=float, default=75.0)
    args = ap.parse_args()

    results_dir = Path(args.results_dir)
    sweep_json = results_dir / "sweep_results.json"
    if not sweep_json.is_file():
        raise FileNotFoundError(sweep_json)

    with sweep_json.open() as f:
        meta = json.load(f)

    b_values = meta["b_values"]
    horizon_values = meta["horizon_values"]
    seeds = meta.get("seeds", [0])
    train_dt = float(meta.get("fixed_dt", 0.05))
    test_horizon = float(
        args.test_horizon if args.test_horizon is not None else meta.get("test_horizon", 20.0)
    )
    test_dt = float(
        args.fixed_test_dt
        if args.fixed_test_dt is not None
        else meta.get("fixed_test_dt", 0.05)
    )

    ckpt_dir = results_dir / "checkpoints"
    n_h, n_b = len(horizon_values), len(b_values)
    test_error_matrix = np.full((n_h, n_b), np.nan)
    test_perstep_rel_l2_matrix = np.full((n_h, n_b), np.nan)

    for i, horizon in enumerate(horizon_values):
        for j, b in enumerate(b_values):
            global_list = []
            perstep_list = []
            for seed in seeds:
                ckpt_path = ckpt_dir / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}_seed{seed}.pt"
                if not ckpt_path.is_file():
                    ckpt_path = ckpt_dir / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}.pt"
                if not ckpt_path.is_file():
                    continue
                ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
                state_dim = int(ckpt["state_dim"])
                hidden = int(ckpt["hidden"])
                rep = ckpt.get("state_representation", "state")
                b_ckpt = float(ckpt.get("b", b))

                _, xtest, _, dt_test = build_data(
                    b=b_ckpt,
                    dt=train_dt,
                    dt_test=test_dt,
                    tmax=test_horizon,
                    train_theta=1.7,
                    test_theta=2.8,
                    representation=rep,
                )
                net = ShallowODE(
                    in_dim=state_dim, out_dim=state_dim, hidden=hidden, Act=torch.nn.Tanh
                )
                net.load_state_dict(ckpt["state_dict"])
                net.eval()
                xt = numpy_to_torch(xtest, dtype=torch.float32)
                _, _, per_step, global_l2 = rollout_metrics(xt, net, dt_test, method="euler")
                global_list.append(global_l2)
                perstep_list.append(float(np.mean(per_step)) if per_step.size else float("nan"))

            if global_list:
                test_error_matrix[i, j] = _nanmean(global_list)
                test_perstep_rel_l2_matrix[i, j] = _nanmean(perstep_list)
                print(
                    f"[ok] b={b:g} hor={horizon:g} global_l2={test_error_matrix[i, j]:.4f} "
                    f"perstep_mean={test_perstep_rel_l2_matrix[i, j]:.4f}"
                )

    train_loss_matrix = np.array(meta["train_loss_matrix"], dtype=float)
    inv_b = 1.0 / np.array(b_values, dtype=float)
    x_order = np.argsort(inv_b)
    inv_b_sorted = inv_b[x_order].tolist()
    nt_values = horizon_num_samples(horizon_values, train_dt)
    test_plot = test_error_matrix[:, x_order]
    perstep_plot = test_perstep_rel_l2_matrix[:, x_order]
    train_plot = train_loss_matrix[:, x_order]
    regime_overlay = build_regime_overlay_from_shape(train_plot.shape)
    x_label, y_label = "1/b", "Number of Samples"

    plot_heatmap(
        train_plot,
        inv_b_sorted,
        nt_values,
        "Training Loss",
        results_dir / "train_loss_heatmap.png",
        x_label,
        y_label,
        boundary_data={"training_loss": train_plot, "test_error": test_plot},
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        test_plot,
        inv_b_sorted,
        nt_values,
        "Test Error (rollout global rel. L2)",
        results_dir / "test_error_heatmap.png",
        x_label,
        y_label,
        boundary_data={"training_loss": train_plot, "test_error": test_plot},
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
        cbar_percentile=(5.0, 95.0),
    )
    plot_heatmap(
        perstep_plot,
        inv_b_sorted,
        nt_values,
        "Test Error (rollout mean per-step rel. L2)",
        results_dir / "test_perstep_rel_l2_heatmap.png",
        x_label,
        y_label,
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
        vmin=0.45,
        vmax=8.0,
    )

    np.save(results_dir / "test_error_matrix.npy", test_error_matrix)
    np.save(results_dir / "test_perstep_rel_l2_matrix.npy", test_perstep_rel_l2_matrix)

    meta["test_error_matrix"] = test_error_matrix.tolist()
    meta["test_perstep_rel_l2_matrix"] = test_perstep_rel_l2_matrix.tolist()
    meta["test_error_definition"] = (
        "test_error_matrix: nanmean over seeds of global relative L2 on rollout "
        f"(||pred-true||/||true||, test_horizon={test_horizon}, test_dt={test_dt})"
    )
    meta["test_perstep_rel_l2_definition"] = (
        "test_perstep_rel_l2_matrix: nanmean over seeds of mean per-step rel. L2 "
        "(legacy; can inflate when ||y_true|| is small)"
    )
    with sweep_json.open("w") as f:
        json.dump(meta, f, indent=2)

    print(f"Updated {sweep_json} and heatmaps in {results_dir}")


if __name__ == "__main__":
    main()
