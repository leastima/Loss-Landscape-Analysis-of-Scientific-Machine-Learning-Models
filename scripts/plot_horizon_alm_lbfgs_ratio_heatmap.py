#!/usr/bin/env python3
"""Plot ALM vs LBFGS rollout rel-L2: ratio and relative-improvement heatmaps."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.ndimage import gaussian_filter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

def load_test_error_matrix(sweep_dir: Path) -> tuple[np.ndarray, list[float], list[float], float]:
    data = json.loads((sweep_dir / "sweep_results.json").read_text())
    te = np.array(data["test_error_matrix"], dtype=float)
    inv_b = data.get("inv_b_values")
    if not inv_b:
        inv_b = [1.0 / float(b) for b in data["b_values"]]
    horizons = [float(h) for h in data["horizon_values"]]
    dt = float(data.get("fixed_dt", 0.05))
    return te, inv_b, horizons, dt


def plot_ratio_heatmap(
    ratio: np.ndarray,
    inv_b_sorted: list[float],
    nt_values: list[float],
    out_path: Path,
    title: str,
    vmin: float = 0.0,
    vmax: float = 2.0,
) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    mat = np.array(ratio, dtype=float)
    x_idx, y_idx = np.meshgrid(np.arange(len(inv_b_sorted)), np.arange(len(nt_values)))

    mat_filled = np.ma.filled(np.ma.masked_invalid(mat), np.nan)
    if mat_filled.shape[0] > 2 and mat_filled.shape[1] > 2:
        mat_smooth = gaussian_filter(mat_filled, sigma=0.15)
    else:
        mat_smooth = mat_filled
    mat_smooth = np.ma.array(mat_smooth, mask=np.isnan(mat_filled))

    # diverging: blue <1 (ALM wins), white ~1, red >1 (LBFGS wins)
    cmap = plt.cm.RdYlBu_r
    levels = np.linspace(vmin, vmax, 100)

    if mat_filled.shape[0] < 2 or mat_filled.shape[1] < 2:
        mappable = ax.imshow(
            mat_filled,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            extent=[-0.5, len(inv_b_sorted) - 0.5, -0.5, len(nt_values) - 0.5],
        )
    else:
        mappable = ax.contourf(
            x_idx,
            y_idx,
            mat_smooth,
            levels=levels,
            cmap=cmap,
            extend="both",
            antialiased=False,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(len(inv_b_sorted)))

    def fmt_tick(v: float) -> str:
        return f"{v:.1f}".rstrip("0").rstrip(".")

    x_labels = [fmt_tick(v) for v in inv_b_sorted]
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("1/b")

    y_labels = [str(int(round(v))) if abs(v - round(v)) < 1e-6 else fmt_tick(v) for v in nt_values]
    ax.set_yticks(np.arange(len(nt_values)))
    ax.set_yticklabels(y_labels)
    ax.set_ylabel("Number of Samples")

    cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("ALM / LBFGS  (<1 ⇒ ALM lower error)")

    # mark ratio = 1 contour
    if mat_filled.shape[0] >= 2 and mat_filled.shape[1] >= 2:
        ax.contour(
            x_idx,
            y_idx,
            mat_smooth,
            levels=[1.0],
            colors="black",
            linewidths=1.2,
            linestyles="--",
        )

    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")


def plot_improvement_heatmap(
    improve: np.ndarray,
    inv_b_sorted: list[float],
    nt_values: list[float],
    out_path: Path,
    title: str,
    vmin: float = -0.5,
    vmax: float = 0.5,
) -> None:
    """Relative improvement (LBFGS − ALM) / LBFGS; positive ⇒ ALM lower rollout error."""
    fig, ax = plt.subplots(figsize=(5.5, 4.2))
    mat = np.array(improve, dtype=float)
    x_idx, y_idx = np.meshgrid(np.arange(len(inv_b_sorted)), np.arange(len(nt_values)))

    mat_filled = np.ma.filled(np.ma.masked_invalid(mat), np.nan)
    if mat_filled.shape[0] > 2 and mat_filled.shape[1] > 2:
        mat_smooth = gaussian_filter(mat_filled, sigma=0.15)
    else:
        mat_smooth = mat_filled
    mat_smooth = np.ma.array(mat_smooth, mask=np.isnan(mat_filled))

    cmap = plt.cm.RdYlGn
    levels = np.linspace(vmin, vmax, 100)

    if mat_filled.shape[0] < 2 or mat_filled.shape[1] < 2:
        mappable = ax.imshow(
            mat_filled,
            origin="lower",
            aspect="auto",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            extent=[-0.5, len(inv_b_sorted) - 0.5, -0.5, len(nt_values) - 0.5],
        )
    else:
        mappable = ax.contourf(
            x_idx,
            y_idx,
            mat_smooth,
            levels=levels,
            cmap=cmap,
            extend="both",
            antialiased=False,
        )

    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(len(inv_b_sorted)))

    def fmt_tick(v: float) -> str:
        return f"{v:.1f}".rstrip("0").rstrip(".")

    x_labels = [fmt_tick(v) for v in inv_b_sorted]
    ax.set_xticklabels(x_labels)
    ax.set_xlabel("1/b")

    y_labels = [str(int(round(v))) if abs(v - round(v)) < 1e-6 else fmt_tick(v) for v in nt_values]
    ax.set_yticks(np.arange(len(nt_values)))
    ax.set_yticklabels(y_labels)
    ax.set_ylabel("Number of Samples")

    cbar = fig.colorbar(mappable, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Relative improvement  (LBFGS−ALM)/LBFGS  (>0 ⇒ ALM better)")

    if mat_filled.shape[0] >= 2 and mat_filled.shape[1] >= 2:
        ax.contour(
            x_idx,
            y_idx,
            mat_smooth,
            levels=[0.0],
            colors="black",
            linewidths=1.2,
            linestyles="--",
        )

    ax.set_title(title)
    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"[saved] {out_path}")


def _sort_ratio_matrix(
    ratio: np.ndarray, inv_b: list[float], horizons: list[float], dt: float
) -> tuple[np.ndarray, list[float], list[float]]:
    inv_b_arr = np.array(inv_b, dtype=float)
    x_order = np.argsort(inv_b_arr)
    inv_b_sorted = inv_b_arr[x_order].tolist()
    ratio_plot = ratio[:, x_order]
    nt_values = [h / dt for h in horizons]
    return ratio_plot, inv_b_sorted, nt_values


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--alm-dir",
        type=str,
        default="sweep_horizon_physics_pinn_alm_lbfgs_physics_8x8_5seeds",
    )
    ap.add_argument(
        "--lbfgs-dir",
        type=str,
        default="sweep_horizon_physics_lbfgs1000_5seeds",
    )
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument("--vmin", type=float, default=0.0)
    ap.add_argument("--vmax", type=float, default=2.0)
    ap.add_argument("--clip-max", type=float, default=5.0, help="Clip ratio before plot")
    ap.add_argument(
        "--improve-vmin",
        type=float,
        default=-0.5,
        help="Color scale min for improvement heatmap (fraction)",
    )
    ap.add_argument(
        "--improve-vmax",
        type=float,
        default=0.5,
        help="Color scale max for improvement heatmap (fraction)",
    )
    ap.add_argument(
        "--improve-clip",
        type=float,
        default=2.0,
        help="Clip |improvement| before plotting (fraction)",
    )
    ap.add_argument("--skip-ratio", action="store_true")
    ap.add_argument("--skip-improve", action="store_true")
    args = ap.parse_args()

    alm_dir = ROOT / args.alm_dir
    lbfgs_dir = ROOT / args.lbfgs_dir
    te_a, inv_b, horizons, dt = load_test_error_matrix(alm_dir)
    te_l, inv_b_l, horizons_l, _ = load_test_error_matrix(lbfgs_dir)

    if inv_b != inv_b_l or horizons != horizons_l:
        raise SystemExit("Grid mismatch between ALM and LBFGS sweep_results.json")

    ratio = te_a / te_l
    ratio_clip = np.clip(ratio, args.vmin, args.clip_max)
    improve = (te_l - te_a) / te_l
    improve_clip = np.clip(improve, -args.improve_clip, args.improve_clip)

    ratio_plot, inv_b_sorted, nt_values = _sort_ratio_matrix(ratio_clip, inv_b, horizons, dt)
    improve_plot, _, _ = _sort_ratio_matrix(improve_clip, inv_b, horizons, dt)

    phase_dir = alm_dir / "phase_plot"
    phase_dir.mkdir(parents=True, exist_ok=True)

    if not args.skip_ratio:
        out_ratio = (
            Path(args.out)
            if args.out
            else phase_dir / "test_error_ratio_alm_over_lbfgs.png"
        )
        plot_ratio_heatmap(
            ratio_plot,
            inv_b_sorted,
            nt_values,
            out_ratio,
            title="Test Rollout Ratio  (ALM / LBFGS rel-L2)",
            vmin=args.vmin,
            vmax=args.vmax,
        )
        np.save(alm_dir / "test_error_ratio_alm_over_lbfgs.npy", ratio_plot)

    if not args.skip_improve:
        out_improve = phase_dir / "test_rollout_improvement_alm_over_lbfgs.png"
        plot_improvement_heatmap(
            improve_plot,
            inv_b_sorted,
            nt_values,
            out_improve,
            title="Rollout Improvement  ((LBFGS−ALM)/LBFGS, rel-L2)",
            vmin=args.improve_vmin,
            vmax=args.improve_vmax,
        )
        np.save(alm_dir / "test_rollout_improvement_alm_over_lbfgs.npy", improve_plot)

    summary = {
        "median_ratio": float(np.nanmedian(ratio)),
        "mean_ratio": float(np.nanmean(ratio)),
        "alm_better_fraction": float(np.nanmean(ratio < 1.0)),
        "median_relative_improvement": float(np.nanmedian(improve)),
        "mean_relative_improvement": float(np.nanmean(improve)),
        "cells": int(np.isfinite(ratio).sum()),
    }
    (alm_dir / "test_error_ratio_summary.json").write_text(
        json.dumps(summary, indent=2)
    )
    print(f"[summary] {summary}")


if __name__ == "__main__":
    main()
