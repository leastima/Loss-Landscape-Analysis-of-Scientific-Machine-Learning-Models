#!/usr/bin/env python3
"""Re-evaluate rollout test error from LBFGS checkpoints at a new test_dt (no retrain)."""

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
    numpy_to_torch,
    plot_heatmap,
    rollout_global_l2re,
    truncated_cmap,
)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results-dir",
        type=str,
        default="sweep_horizon_physics_lbfgs500",
        help="Directory with checkpoints/ and sweep_results.json",
    )
    ap.add_argument("--fixed-test-dt", type=float, default=0.05)
    ap.add_argument("--test-horizon", type=float, default=20.0)
    ap.add_argument("--train-dt", type=float, default=0.05)
    ap.add_argument(
        "--out-dir",
        type=str,
        default="",
        help="Default: <results-dir>_testdt<tag>",
    )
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
    train_dt = float(meta.get("fixed_dt", args.train_dt))
    test_horizon = float(meta.get("test_horizon", args.test_horizon))
    test_dt = args.fixed_test_dt

    tag = fmt_tag(test_dt).replace(".", "p")
    out_dir = Path(args.out_dir) if args.out_dir else Path(f"{results_dir}_testdt{tag}")
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = results_dir / "checkpoints"

    n_h, n_b = len(horizon_values), len(b_values)
    test_error_matrix = np.full((n_h, n_b), np.nan)
    train_loss_matrix = np.array(meta["train_loss_matrix"], dtype=float)

    for i, horizon in enumerate(horizon_values):
        for j, b in enumerate(b_values):
            ckpt_path = ckpt_dir / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}.pt"
            if not ckpt_path.is_file():
                print(f"[skip] missing {ckpt_path}")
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
            net = ShallowODE(in_dim=state_dim, out_dim=state_dim, hidden=hidden)
            net.load_state_dict(ckpt["state_dict"])
            net.eval()
            xt = numpy_to_torch(xtest, dtype=torch.float32)
            val = rollout_global_l2re(xt, net, dt_test, method="euler")
            test_error_matrix[i, j] = val
            print(f"[ok] b={b} hor={horizon} test_dt={test_dt} rollout_global_l2={val:.4f}")

    inv_b = 1.0 / np.array(b_values, dtype=float)
    x_order = np.argsort(inv_b)
    inv_b_sorted = inv_b[x_order].tolist()
    nt_values = [t / train_dt for t in horizon_values]
    test_plot = test_error_matrix[:, x_order]
    train_plot = train_loss_matrix[:, x_order]

    regime_overlay = build_regime_overlay_from_shape(train_plot.shape)
    plot_heatmap(
        train_plot,
        inv_b_sorted,
        nt_values,
        "Training Loss",
        out_dir / "train_loss_heatmap.png",
        "1/b",
        "Number of Samples",
        boundary_data={"training_loss": train_plot, "test_error": test_plot},
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        test_plot,
        inv_b_sorted,
        nt_values,
        f"Test Error (rollout mean rel. L2, test_dt={test_dt})",
        out_dir / "test_error_heatmap_fullscale.png",
        "1/b",
        "Number of Samples",
        boundary_data={"training_loss": train_plot, "test_error": test_plot},
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
    )
    plot_heatmap(
        test_plot,
        inv_b_sorted,
        nt_values,
        f"Test Error (rollout mean rel. L2, test_dt={test_dt})",
        out_dir / "test_error_heatmap.png",
        "1/b",
        "Number of Samples",
        boundary_data={"training_loss": train_plot, "test_error": test_plot},
        regime_overlay=regime_overlay,
        boundary_percentile=args.boundary_percentile,
        cbar_percentile=(2.0, 98.0),
    )

    np.save(out_dir / "test_error_matrix.npy", test_error_matrix)
    out_meta = {**meta, "fixed_test_dt": test_dt, "test_error_matrix": test_error_matrix.tolist()}
    out_meta["test_error_definition"] = (
        f"mean per-step relative L2, rollout test_horizon={test_horizon}, test_dt={test_dt}"
    )
    with (out_dir / "sweep_results.json").open("w") as f:
        json.dump(out_meta, f, indent=2)

    print(f"\nSaved to {out_dir.resolve()}")
    fin = test_error_matrix[np.isfinite(test_error_matrix)]
    print(f"test_error stats: min={fin.min():.4f} max={fin.max():.4f} median={np.median(fin):.4f}")


if __name__ == "__main__":
    main()
