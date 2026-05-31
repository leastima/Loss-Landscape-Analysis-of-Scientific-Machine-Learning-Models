#!/usr/bin/env python3
"""
One PNG dashboard: phase heatmaps for reaction_diffusion ALM runs.

Panels: per-cell aggregate over --set_idx seeds (default: nanmean; use --seed_aggregate trim
to drop the highest-seed and lowest-seed value in each cell before averaging).
"""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import FormatStrFormatter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from rd_seed_aggregate import aggregate_seed_values, mean_trim_by_reference


def cell_dir(root: str, nf: int, rho: float, set_idx: int, init_run: int | None = None) -> str:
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


def nanmean_key(d: dict, key: str) -> float:
    if key not in d:
        return float("nan")
    v = d[key]
    if isinstance(v, (list, tuple, np.ndarray)):
        return float(np.nanmean(np.asarray(v, dtype=float)))
    return float(v)


def build_matrix(
    root: str,
    rho_list: list[float],
    nf_list: list[int],
    set_idxs: list[int],
    key: str,
    seed_aggregate: str = "mean",
    init_seeds: list[int] | None = None,
    trim_ref_key: str = "loss",
) -> np.ndarray:
    M = np.full((len(nf_list), len(rho_list)), np.nan)
    if init_seeds:
        if len(set_idxs) != 1:
            raise ValueError("build_matrix: init_seeds requires exactly one set_idx")
        set_data_idx = set_idxs[0]
    for i, nf in enumerate(nf_list):
        for j, rho in enumerate(rho_list):
            vals_ref, vals = [], []
            if init_seeds:
                for ik in init_seeds:
                    p = os.path.join(
                        cell_dir(root, nf, rho, set_data_idx, init_run=ik),
                        "base_metrics.npy",
                    )
                    if not os.path.isfile(p):
                        continue
                    d = np.load(p, allow_pickle=True).item()
                    vals_ref.append(nanmean_key(d, trim_ref_key))
                    vals.append(nanmean_key(d, key))
            else:
                for sid in set_idxs:
                    p = os.path.join(cell_dir(root, nf, rho, sid), "base_metrics.npy")
                    if not os.path.isfile(p):
                        continue
                    d = np.load(p, allow_pickle=True).item()
                    vals_ref.append(nanmean_key(d, trim_ref_key))
                    vals.append(nanmean_key(d, key))
            if vals:
                if seed_aggregate == "trim_by_loss":
                    M[i, j] = mean_trim_by_reference(vals_ref, vals)
                else:
                    M[i, j] = aggregate_seed_values(vals, seed_aggregate)
    return M


def _annotate(ax, M: np.ndarray, vmin: float, vmax: float):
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
                j, i, _txt(v), ha="center", va="center", fontsize=9,
                color="white" if v < mid else "black",
            )


def draw_panel(
    ax,
    M: np.ndarray,
    rho_list: list[float],
    nf_list: list[int],
    title: str,
    cbar_fmt: str,
    annotate: bool = True,
    force_vmin: float | None = None,
    force_vmax: float | None = None,
):
    if not np.any(np.isfinite(M)):
        ax.set_axis_off()
        ax.text(0.5, 0.5, "no data", ha="center", va="center", transform=ax.transAxes)
        ax.set_title(title, fontsize=11)
        return
    vmin = float(np.nanmin(M))
    vmax = float(np.nanmax(M))
    if force_vmin is not None:
        vmin = float(force_vmin)
    if force_vmax is not None:
        vmax = float(force_vmax)
    if vmin == vmax:
        vmax = vmin + 1e-30
    im = ax.imshow(M, aspect="auto", cmap="viridis_r", origin="lower", vmin=vmin, vmax=vmax)
    cb = plt.colorbar(im, ax=ax, fraction=0.046, pad=0.02)
    cb.ax.tick_params(labelsize=8)
    cb.ax.yaxis.set_major_formatter(FormatStrFormatter(cbar_fmt))
    ax.set_xticks(np.arange(len(rho_list)))
    ax.set_xticklabels([str(int(x)) if float(x).is_integer() else str(x) for x in rho_list], fontsize=9)
    ax.set_yticks(np.arange(len(nf_list)))
    ax.set_yticklabels([str(x) for x in nf_list], fontsize=9)
    ax.set_xlabel(r"$\rho$", fontsize=10)
    ax.set_ylabel("num_res", fontsize=10)
    ax.set_title(title, fontsize=11)
    if annotate:
        _annotate(ax, M, vmin, vmax)


def save_figure_dashboard(
    out_path: str,
    matrices: list[tuple[str, str, str, np.ndarray]],
    rho_list: list[float],
    nf_list: list[int],
    run_label: str,
    trim_note: str,
    annotate_cells: bool = True,
    panel_vmin: dict[str, float] | None = None,
    panel_vmax: dict[str, float] | None = None,
):
    fig, axes = plt.subplots(2, 3, figsize=(16, 9.5))
    axes_flat = axes.ravel()
    panel_vmin = panel_vmin or {}
    panel_vmax = panel_vmax or {}
    for ax, (key, title, fmt, M) in zip(axes_flat, matrices):
        draw_panel(
            ax,
            M,
            rho_list,
            nf_list,
            title,
            fmt,
            annotate=annotate_cells,
            force_vmin=panel_vmin.get(key),
            force_vmax=panel_vmax.get(key),
        )

    supt = "Reaction–diffusion ALM — phase plots (mean over seeds)"
    if run_label.strip():
        supt += "\n" + run_label.strip()
    if trim_note.strip():
        supt += "\n" + trim_note.strip()
    fig.suptitle(supt, fontsize=13, y=1.02)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=str, default="output_rd_alm_L10_rho3x3")
    ap.add_argument("--rho", type=float, nargs="+", default=[5, 10, 20])
    ap.add_argument("--nf", type=int, nargs="+", default=[100, 1000, 10000])
    ap.add_argument("--set_idx", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument(
        "--init_seeds",
        type=int,
        nargs="*",
        default=None,
        help=(
            "If set (e.g. 0 1 2), load .../set_<set_idx>/alm/init_<k>/base_metrics.npy per k. "
            "Requires exactly one --set_idx."
        ),
    )
    ap.add_argument(
        "--out",
        type=str,
        default=None,
        help="Output PNG path (default: <results_root>/phase_plot/dashboard_all_losses.png)",
    )
    ap.add_argument(
        "--run_label",
        type=str,
        default="",
        help="Figure suptitle line (e.g. hyperparameters)",
    )
    ap.add_argument(
        "--seed_aggregate",
        choices=("mean", "trim", "trim_by_loss"),
        default="mean",
        help=(
            "How to combine seeds inside each (ρ, num_res) cell: "
            "'mean' = nanmean over --set_idx; "
            "'trim' = drop min/max of each panel's metric; "
            "'trim_by_loss' = drop min/max train-loss seeds, mean the rest."
        ),
    )
    ap.add_argument(
        "--also_seed_trim",
        action="store_true",
        help=(
            "When --seed_aggregate mean, also write dashboard_all_losses_seed_trim.png "
            "using per-cell seed trim (for comparison)."
        ),
    )
    ap.add_argument(
        "--no_cell_labels",
        action="store_true",
        help="Omit numeric annotations on heatmap cells.",
    )
    ap.add_argument(
        "--pinn-vmax",
        type=float,
        default=None,
        help="Optional fixed colorbar upper bound for PINN total panel (key: loss).",
    )
    args = ap.parse_args()

    rho_list = list(args.rho)
    nf_list = list(args.nf)
    sids = list(args.set_idx)
    init_seeds = args.init_seeds
    if init_seeds and len(sids) != 1:
        raise SystemExit("--init_seeds requires exactly one --set_idx")
    out = args.out or os.path.join(args.results_root, "phase_plot", "dashboard_all_losses.png")

    specs = [
        ("loss", "PINN total (nanmean(loss))", "%.2e"),
        ("loss_res", "loss_res (PDE term MSE)", "%.2e"),
        ("loss_bc", "loss_bc", "%.2e"),
        ("loss_ic", "loss_ic", "%.2e"),
        ("test/l2re", "Test L2 relative error", "%.3f"),
        ("alm_augmented_loss_final", "ALM augmented Lagrangian\n(final inner step)", "%.2e"),
    ]

    agg = args.seed_aggregate
    matrices = [
        (
            key,
            title,
            fmt,
            build_matrix(args.results_root, rho_list, nf_list, sids, key, agg, init_seeds=init_seeds),
        )
        for key, title, fmt in specs
    ]

    annotate = not args.no_cell_labels
    panel_vmax: dict[str, float] = {}
    if args.pinn_vmax is not None:
        panel_vmax["loss"] = float(args.pinn_vmax)
    trim_note = ""
    if init_seeds:
        if agg == "trim":
            trim_note = "Per cell: mean after drop min/max over init_* runs (≥3 inits)"
        else:
            trim_note = f"Mean over initial_seed dirs init_{min(init_seeds)}…{max(init_seeds)}"
    elif agg == "trim_by_loss":
        trim_note = "Per cell: mean after dropping min & max train-loss seed (≥3 seeds; else plain mean)"
    elif agg == "trim":
        trim_note = "Per cell: mean after dropping min & max seed (≥3 seeds; else plain mean)"
    save_figure_dashboard(
        out,
        matrices,
        rho_list,
        nf_list,
        args.run_label,
        trim_note,
        annotate_cells=annotate,
        panel_vmax=panel_vmax,
    )

    if agg == "mean" and args.also_seed_trim:
        trim_out = os.path.join(args.results_root, "phase_plot", "dashboard_all_losses_seed_trim.png")
        matrices_st = [
            (
                key,
                title,
                fmt,
                build_matrix(args.results_root, rho_list, nf_list, sids, key, "trim", init_seeds=init_seeds),
            )
            for key, title, fmt in specs
        ]
        note = "Per cell: mean after dropping min & max seed (≥3 seeds; else plain mean)"
        save_figure_dashboard(
            trim_out,
            matrices_st,
            rho_list,
            nf_list,
            args.run_label,
            note,
            annotate_cells=annotate,
            panel_vmax=panel_vmax,
        )


if __name__ == "__main__":
    main()
