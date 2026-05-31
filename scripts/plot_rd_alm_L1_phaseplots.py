#!/usr/bin/env python3
"""Phase plots for reaction_diffusion ALM sweep (custom grid + save root).

Three heatmaps (aggregate over seeds in --set_idx; default nanmean).
--seed_aggregate trim: drop min/max of each metric per cell.
--seed_aggregate trim_by_loss: drop seeds with min/max train loss, then mean all metrics.
  1) ALM augmented Lagrangian objective after last inner step (base_metrics['alm_augmented_loss_final'])
  2) PINN composite train loss: nanmean(base_metrics['loss'])  (= L*res+bc+ic on train collocation)
  3) Test L2 relative error: nanmean(base_metrics['test/l2re'])
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rd_seed_aggregate import (
    aggregate_seed_values,
    mean_excluding_loss_above,
    mean_trim_by_reference,
)


def cell_dir(root: str, nf: int, rho: float, set_idx: int, init_run: int | None = None) -> str:
    """ALM metrics folder. If init_run is set, use .../set_<set_idx>/alm/init_<init_run>/ (run_experiment --alm_init_subdir)."""
    p = os.path.join(
        root,
        "system_reaction_diffusion",
        f"N_f_{nf}",
        f"nu_2.0_rho_{float(rho)}",
        f"set_{set_idx}",
        "alm",
    )
    if init_run is not None:
        p = os.path.join(p, f"init_{int(init_run)}")
    return p


def load_scalar(d: dict, key: str) -> float:
    if key not in d:
        return float("nan")
    v = d[key]
    if isinstance(v, (list, tuple, np.ndarray)):
        return float(np.nanmean(np.asarray(v, dtype=float)))
    return float(v)


def plot_matrix(
    M: np.ndarray,
    rho_list: list[float],
    nf_list: list[int],
    title: str,
    out_path: str,
    cbar_fmt: str = "%.2e",
    force_vmin: float | None = None,
    force_vmax: float | None = None,
):
    if not np.any(np.isfinite(M)):
        print(f"[skip] no data for {out_path}")
        return
    vmin = np.nanmin(M)
    vmax = np.nanmax(M)
    if not np.isfinite(vmin) or not np.isfinite(vmax):
        print(f"[skip] no finite data for {out_path}")
        return
    if force_vmin is not None:
        vmin = float(force_vmin)
    if force_vmax is not None:
        vmax = float(force_vmax)
    if vmin == vmax:
        vmax = vmin + 1e-30

    plt.rcParams.update({"xtick.labelsize": 18, "ytick.labelsize": 18, "axes.labelsize": 22})
    fig, ax = plt.subplots(figsize=(9, 6.5))
    im = ax.imshow(M, aspect="auto", cmap="viridis_r", origin="lower", vmin=vmin, vmax=vmax)
    cbar = plt.colorbar(im, ax=ax)
    cbar.ax.tick_params(labelsize=14)
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter(cbar_fmt))
    ax.set_xticks(np.arange(len(rho_list)))
    ax.set_xticklabels([str(int(x)) if float(x).is_integer() else str(x) for x in rho_list])
    ax.set_yticks(np.arange(len(nf_list)))
    ax.set_yticklabels([str(x) for x in nf_list])
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel("num_res")
    ax.set_title(title, fontsize=15)
    mid = 0.5 * (vmin + vmax)

    def _txt(v: float) -> str:
        if not np.isfinite(v):
            return ""
        a = abs(v)
        if 1e-2 <= a < 1000 and a != 0:
            return f"{v:.3g}"
        return f"{v:.1e}"

    for i in range(M.shape[0]):
        for j in range(M.shape[1]):
            v = M[i, j]
            if not np.isfinite(v):
                continue
            ax.text(
                j,
                i,
                _txt(v),
                ha="center",
                va="center",
                fontsize=11,
                color="white" if v < mid else "black",
            )
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    plt.tight_layout()
    plt.savefig(out_path, dpi=170, bbox_inches="tight")
    plt.close()
    print("wrote", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--results_root",
        type=str,
        default="output_rd_alm_L1_sweep",
        help="Same as run_experiment --save_path for this sweep",
    )
    ap.add_argument(
        "--rho",
        type=float,
        nargs="+",
        default=[1, 5, 10, 15, 20],
    )
    ap.add_argument(
        "--nf",
        type=int,
        nargs="+",
        default=[100, 500, 1000, 2000, 10000],
    )
    ap.add_argument(
        "--set_idx",
        type=int,
        nargs="+",
        default=[0, 1, 2],
        help="Which set_* folders to average (must match seeds used in sweep)",
    )
    ap.add_argument("--out_dir", type=str, default=None, help="default: <results_root>/phase_plot")
    ap.add_argument(
        "--plots",
        nargs="+",
        choices=("alm", "pinn", "test"),
        default=["alm", "pinn", "test"],
        help="Which heatmaps to write (default: all three).",
    )
    ap.add_argument(
        "--run_label",
        type=str,
        default="",
        help="Second line of title, e.g. 'L=10, alm_L=100, β=1.2, iter=50'",
    )
    ap.add_argument(
        "--seed_aggregate",
        choices=("mean", "trim", "trim_by_loss"),
        default="mean",
        help=(
            "Per cell: 'mean' = nanmean over seeds; 'trim' = drop min+max of each metric; "
            "'trim_by_loss' = drop seeds with min/max train loss, mean the rest (≥3 seeds)."
        ),
    )
    ap.add_argument(
        "--max-seed-loss",
        type=float,
        default=None,
        help=(
            "If set (e.g. 5e-3), drop seeds with PINN total loss > this threshold per cell "
            "before averaging all metrics (overrides --seed_aggregate)."
        ),
    )
    ap.add_argument(
        "--init_seeds",
        type=int,
        nargs="*",
        default=None,
        help=(
            "If set (e.g. 0 1 2), average over .../set_<set_idx>/alm/init_<k>/base_metrics.npy "
            "for each k. Requires exactly one --set_idx (dataset index). Omit for classic multi-set_* layout."
        ),
    )
    ap.add_argument(
        "--pinn-vmax",
        type=float,
        default=None,
        help="Optional fixed colorbar upper bound for PINN train-loss heatmap.",
    )
    args = ap.parse_args()

    want = set(args.plots)
    rho_list = list(args.rho)
    nf_list = list(args.nf)
    out_dir = args.out_dir or os.path.join(args.results_root, "phase_plot")
    os.makedirs(out_dir, exist_ok=True)

    M_alm = np.full((len(nf_list), len(rho_list)), np.nan)
    M_pinn = np.full((len(nf_list), len(rho_list)), np.nan)
    M_test = np.full((len(nf_list), len(rho_list)), np.nan)

    agg = args.seed_aggregate
    init_seeds = args.init_seeds
    if init_seeds:
        if len(args.set_idx) != 1:
            raise SystemExit("--init_seeds requires exactly one --set_idx (e.g. --set_idx 0)")
        set_data_idx = args.set_idx[0]
    trim_ref_key = "loss"

    max_seed_loss = getattr(args, "max_seed_loss", None)

    def _aggregate(ref_vals: list[float], metric_vals: list[float]) -> float:
        if max_seed_loss is not None:
            return mean_excluding_loss_above(ref_vals, metric_vals, max_seed_loss)
        if agg == "trim_by_loss":
            return mean_trim_by_reference(ref_vals, metric_vals)
        return aggregate_seed_values(metric_vals, agg)

    for i, nf in enumerate(nf_list):
        for j, rho in enumerate(rho_list):
            vals_loss, vals_alm, vals_pinn, vals_test = [], [], [], []
            if init_seeds:
                for ik in init_seeds:
                    p = os.path.join(
                        cell_dir(args.results_root, nf, rho, set_data_idx, init_run=ik),
                        "base_metrics.npy",
                    )
                    if not os.path.isfile(p):
                        continue
                    d = np.load(p, allow_pickle=True).item()
                    vals_loss.append(load_scalar(d, trim_ref_key))
                    vals_alm.append(load_scalar(d, "alm_augmented_loss_final"))
                    vals_pinn.append(load_scalar(d, "loss"))
                    vals_test.append(load_scalar(d, "test/l2re"))
            else:
                for sid in args.set_idx:
                    p = os.path.join(cell_dir(args.results_root, nf, rho, sid), "base_metrics.npy")
                    if not os.path.isfile(p):
                        continue
                    d = np.load(p, allow_pickle=True).item()
                    vals_loss.append(load_scalar(d, trim_ref_key))
                    vals_alm.append(load_scalar(d, "alm_augmented_loss_final"))
                    vals_pinn.append(load_scalar(d, "loss"))
                    vals_test.append(load_scalar(d, "test/l2re"))
            if vals_alm:
                M_alm[i, j] = _aggregate(vals_loss, vals_alm)
            if vals_pinn:
                M_pinn[i, j] = _aggregate(vals_loss, vals_pinn)
            if vals_test:
                M_test[i, j] = _aggregate(vals_loss, vals_test)

    sub = args.run_label.strip()
    if init_seeds:
        if agg == "trim":
            seed_note = "mean after drop min/max over init_* runs (≥3 inits)"
        else:
            seed_note = f"mean over initial_seed runs (init_{min(init_seeds)}…{max(init_seeds)})"
    elif max_seed_loss is not None:
        seed_note = f"mean over seeds with train loss ≤ {max_seed_loss:g}"
    elif agg == "trim_by_loss":
        seed_note = "mean after dropping min & max train-loss seed per cell (≥3 seeds)"
    elif agg == "trim":
        seed_note = "mean after dropping min & max seed per cell (≥3 seeds)"
    else:
        seed_note = "nanmean over seeds"
    sub = f"\n{seed_note}; {sub}" if sub else f"\n{seed_note}"

    if "alm" in want:
        plot_matrix(
            M_alm,
            rho_list,
            nf_list,
            "ALM augmented Lagrangian (final inner step, train points)" + sub,
            os.path.join(out_dir, "phase_alm_augmented_loss.png"),
        )
    if "pinn" in want:
        plot_matrix(
            M_pinn,
            rho_list,
            nf_list,
            r"PINN train loss: nanmean(loss) = $L\cdot$loss_res+loss_bc+loss_ic (train collocation)" + sub,
            os.path.join(out_dir, "phase_pinn_train_loss.png"),
            force_vmax=args.pinn_vmax,
        )
    if "test" in want:
        plot_matrix(
            M_test,
            rho_list,
            nf_list,
            "Test L2 relative error (nanmean)" + sub,
            os.path.join(out_dir, "phase_test_l2re.png"),
            cbar_fmt="%.3f",
        )


if __name__ == "__main__":
    main()
