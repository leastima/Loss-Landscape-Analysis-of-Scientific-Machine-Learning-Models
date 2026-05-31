#!/usr/bin/env python3
"""Phase plots from rd_alm_sweep_results*.json (training_loss + test_error)."""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from plot_rd_alm_L1_phaseplots import plot_matrix  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--json",
        type=str,
        default="output_rd_alm_rho1to30_nf1to10000_almL100_b105_i200_5seeds/rd_alm_sweep_results_nf5up.json",
    )
    ap.add_argument("--out-dir", type=str, default="")
    ap.add_argument("--pinn-vmax", type=float, default=1e-3)
    args = ap.parse_args()

    with open(args.json, encoding="utf-8") as f:
        d = json.load(f)

    rho = [float(x) for x in d["rho_values"]]
    nf = [int(x) for x in d["num_res_values"]]
    M_train = np.array(d["training_loss_matrix"], dtype=float)
    M_test = np.array(d["test_error_matrix"], dtype=float)
    agg = d.get("seed_aggregate", "mean")
    n_seeds = len(d.get("seeds", []))
    sub = f"\nnanmean over {n_seeds} seeds; {agg}" if n_seeds else ""

    out_dir = args.out_dir or os.path.join(os.path.dirname(args.json), "phase_plot_from_json")
    os.makedirs(out_dir, exist_ok=True)

    plot_matrix(
        M_train,
        rho,
        nf,
        "Training loss (PINN total)" + sub,
        os.path.join(out_dir, "training_loss.png"),
        force_vmax=args.pinn_vmax,
    )
    plot_matrix(
        M_test,
        rho,
        nf,
        "Test error (L2 relative)" + sub,
        os.path.join(out_dir, "test_error.png"),
        cbar_fmt="%.3f",
    )

    fig, axes = plt.subplots(1, 2, figsize=(16, 6))
    for ax, M, title, fmt, vmax in zip(
        axes,
        [M_train, M_test],
        ["Training loss (PINN total)", "Test error (L2 relative)"],
        ["%.2e", "%.3f"],
        [args.pinn_vmax, None],
    ):
        vmin = float(np.nanmin(M))
        vmax_u = float(np.nanmax(M)) if vmax is None else float(vmax)
        if vmin == vmax_u:
            vmax_u = vmin + 1e-30
        im = ax.imshow(M, aspect="auto", cmap="viridis_r", origin="lower", vmin=vmin, vmax=vmax_u)
        plt.colorbar(im, ax=ax, format=FormatStrFormatter(fmt))
        ax.set_xticks(np.arange(len(rho)))
        ax.set_xticklabels([str(int(x)) if float(x).is_integer() else str(x) for x in rho])
        ax.set_yticks(np.arange(len(nf)))
        ax.set_yticklabels([str(x) for x in nf])
        ax.set_xlabel(r"$\rho$")
        ax.set_ylabel("num_res")
        ax.set_title(title, fontsize=13)
    fig.suptitle("Reaction-diffusion ALM (from JSON)", fontsize=14)
    fig.tight_layout()
    combo = os.path.join(out_dir, "phase_plot_pair.png")
    fig.savefig(combo, dpi=160, bbox_inches="tight")
    plt.close(fig)

    print(f"wrote {out_dir}/")
    print(f"  training_loss.png  test_error.png  phase_plot_pair.png")


if __name__ == "__main__":
    main()
