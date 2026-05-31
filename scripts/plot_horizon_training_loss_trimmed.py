#!/usr/bin/env python3
"""Replot training-loss phase heatmap from sweep_results_trimmed.json (or build it first)."""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_sweep_horizon_physics_cl import build_regime_overlay_from_shape, plot_heatmap  # noqa: E402


def load_trimmed(sweep_dir: Path) -> tuple[np.ndarray, np.ndarray, list[float], list[float], float]:
    p = sweep_dir / "sweep_results_trimmed.json"
    if not p.is_file():
        subprocess.run(
            [
                sys.executable,
                str(ROOT / "scripts/aggregate_horizon_case_jsons_trimmed.py"),
                "--out-dir",
                str(sweep_dir),
            ],
            check=True,
        )
    sr = json.loads(p.read_text())
    trim = np.array(sr["train_total_loss_matrix"], dtype=float)
    mean_ref = np.array(
        sr.get("nanmean_reference", {}).get("train_total_loss_matrix", trim),
        dtype=float,
    )
    inv_b = sr.get("inv_b_values") or [1.0 / float(b) for b in sr["b_values"]]
    horizons = [float(h) for h in sr["horizon_values"]]
    dt = float(sr.get("fixed_dt", 0.05))
    return mean_ref, trim, inv_b, horizons, dt


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--sweep-dir",
        type=str,
        default="sweep_horizon_physics_pinn_alm_debug_ib8_hor020_uncon1_iter50",
    )
    ap.add_argument(
        "--metric",
        type=str,
        default="train_total_loss",
        help="Scalar in per-cell JSON (default: train_total_loss)",
    )
    ap.add_argument(
        "--out-name",
        type=str,
        default="training_loss_trimmed_seeds.png",
    )
    args = ap.parse_args()

    sweep_dir = Path(args.sweep_dir)
    if not sweep_dir.is_absolute():
        sweep_dir = ROOT / sweep_dir

    mean_mat, trim_mat, inv_b, horizons, dt = load_trimmed(sweep_dir)
    if args.metric != "train_total_loss":
        sr = json.loads((sweep_dir / "sweep_results_trimmed.json").read_text())
        key_map = {
            "train_total_loss": "train_total_loss_matrix",
            "test_rollout_l2": "test_error_matrix",
        }
        mk = key_map.get(args.metric, args.metric)
        trim_mat = np.array(sr[mk], dtype=float)
        ref = sr.get("nanmean_reference", {}).get(mk)
        mean_mat = np.array(ref, dtype=float) if ref else trim_mat

    inv_b_arr = np.array(inv_b, dtype=float)
    x_order = np.argsort(inv_b_arr)
    inv_b_sorted = inv_b_arr[x_order].tolist()
    mean_plot = mean_mat[:, x_order]
    trim_plot = trim_mat[:, x_order]
    nt_values = [h / dt for h in horizons]
    regime = build_regime_overlay_from_shape(trim_plot.shape)

    phase_dir = sweep_dir / "phase_plot"
    phase_dir.mkdir(parents=True, exist_ok=True)
    out_path = phase_dir / args.out_name

    plot_heatmap(
        trim_plot,
        inv_b_sorted,
        nt_values,
        "Training Loss (trimmed over seeds: drop min & max)",
        out_path,
        "1/b",
        "Number of Samples",
        regime_overlay=regime,
        boundary_percentile=70.0,
    )

    # Side-by-side diagnostic: original nanmean
    compare_path = phase_dir / args.out_name.replace(".png", "_vs_nanmean.png")
    try:
        import matplotlib.pyplot as plt
        from scipy.ndimage import gaussian_filter

        fig, axes = plt.subplots(1, 2, figsize=(10, 4.2))

        def _panel(ax, mat, title):
            mf = np.ma.filled(np.ma.masked_invalid(mat), np.nan)
            if mf.shape[0] > 2 and mf.shape[1] > 2:
                ms = gaussian_filter(mf, sigma=0.15)
            else:
                ms = mf
            vmin, vmax = np.nanmin(mf), np.nanmax(mf)
            if not np.isfinite(vmin) or vmin == vmax:
                vmin, vmax = 0.0, 1e-8
            xi, yi = np.meshgrid(np.arange(len(inv_b_sorted)), np.arange(len(nt_values)))
            ax.contourf(xi, yi, ms, levels=np.linspace(vmin, vmax, 80), cmap="viridis_r")
            ax.set_title(title, fontsize=11)
            ax.set_xlabel("1/b")
            ax.set_ylabel("N samples")

        _panel(axes[0], mean_plot, "nanmean over seeds")
        _panel(axes[1], trim_plot, "trimmed (drop min/max seed)")
        fig.tight_layout()
        fig.savefig(compare_path, dpi=200, bbox_inches="tight")
        plt.close(fig)
        print(f"[saved] {compare_path}")
    except Exception as exc:
        print(f"[warn] compare panel skipped: {exc}")

    np.save(sweep_dir / "train_total_loss_trimmed_matrix.npy", trim_plot)
    print(f"[saved] {out_path}")
    print(
        f"[info] {int(np.isfinite(trim_plot).sum())} cells; "
        f"median |trim-mean|/mean = "
        f"{np.nanmedian(np.abs(trim_plot - mean_plot) / mean_plot):.4g}"
    )


if __name__ == "__main__":
    main()
