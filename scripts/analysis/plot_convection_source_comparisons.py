#!/usr/bin/env python3
"""
Plot standalone convection comparison heatmaps from compare_convection_sources.py.
Sign convention in the plot is baseline - other.
"""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from mpl_toolkits.axes_grid1 import make_axes_locatable


def load_json(path: Path):
    return json.loads(path.read_text())


def fmt_tick(v):
    try:
        return f"{float(v):.1f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(v)


def compute_symmetric_limits(matrix):
    arr = np.array(matrix, dtype=float)
    vals = arr[np.isfinite(arr)]
    if vals.size == 0:
        return -1.0, 1.0
    vmax = float(np.nanpercentile(np.abs(vals), 95.0))
    if not np.isfinite(vmax) or vmax == 0:
        vmax = 1.0
    return -vmax, vmax


def add_colorbar(fig, ax, mappable):
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3.5%", pad=0.08)
    cbar = fig.colorbar(mappable, cax=cax)
    cbar.ax.tick_params(labelsize=10)


def plot_matrix(ax, matrix, x_axis, y_axis, vmin, vmax, show_ylabel):
    arr = np.array(matrix, dtype=float)
    masked = np.ma.masked_invalid(arr)
    pos = ax.imshow(masked, aspect="auto", cmap="RdBu_r", origin="lower", vmin=vmin, vmax=vmax)

    ax.set_xlabel("β", fontsize=12)
    ax.set_ylabel("Collocation Points" if show_ylabel else "", fontsize=12)
    if not show_ylabel:
        ax.tick_params(axis="y", labelleft=False)

    x_labels = [fmt_tick(v) for v in x_axis]
    y_labels = [str(int(v)) if float(v).is_integer() else fmt_tick(v) for v in y_axis]

    ax.set_xticks(np.arange(len(x_labels)))
    ax.set_xticklabels(x_labels, fontsize=10)
    ax.set_yticks(np.arange(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=10)
    return pos


def main():
    parser = argparse.ArgumentParser(description="Plot standalone convection comparison heatmaps.")
    parser.add_argument("--input-dir", default="fig2/parsed_comparisons")
    parser.add_argument("--output-dir", default="fig2/plots")
    parser.add_argument("--metric", default="training_loss", choices=["training_loss", "test_error", "train_error", "hessian_trace", "hessian_top_eigenvalue"])
    parser.add_argument("--prefix", default="convection")
    parser.add_argument("--baseline", default="soap", choices=["soap", "adam"])
    parser.add_argument("--others", default="nncg,ropinn", help="Comma-separated source list to compare against the baseline.")
    args = parser.parse_args()

    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    others = [item.strip() for item in args.others.split(",") if item.strip()]

    for other in others:
        comparison_path = input_dir / f"{args.prefix}_{args.baseline}_vs_{other}_{args.metric}.json"
        if not comparison_path.exists():
            continue

        payload = load_json(comparison_path)
        # Stored convention is other - baseline; requested plot is baseline - other.
        matrix = [[None if value is None else -value for value in row] for row in payload["difference_matrix"]]
        vmin, vmax = compute_symmetric_limits(matrix)

        fig, ax = plt.subplots(figsize=(5.0, 4.2))
        mappable = plot_matrix(
            ax,
            matrix,
            payload["x_axis"],
            payload["y_axis"],
            vmin=vmin,
            vmax=vmax,
            show_ylabel=True,
        )
        add_colorbar(fig, ax, mappable)
        fig.tight_layout()

        out_path = output_dir / f"{args.prefix}_{args.baseline}_minus_{other}_{args.metric}.png"
        fig.savefig(out_path, dpi=220, bbox_inches="tight")
        plt.close(fig)
        print(f"Saved {out_path}")


if __name__ == "__main__":
    main()
