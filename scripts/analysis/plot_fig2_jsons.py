#!/usr/bin/env python3
"""
Plot fig2-style heatmaps from JSON files produced by extract scripts.
Creates paired plots (training left, test right) when both metrics exist.
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
import matplotlib.pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import FuncFormatter
from matplotlib import patheffects

from plot_boundary_utils import extract_boundary_polygon, truncated_cmap


REGIME_NAMES = {1: "I", 2: "II", 3: "III"}
REGIME_LABEL_STYLE = {"fontsize": 20, "fontweight": "normal", "color": "white", "family": "serif"}
REGIME_POSITION_FRAC_DEFAULT = {1: (0.2, 0.8), 2: (0.8, 0.8), 3: (0.5, 0.08)}
REGIME_POSITION_FRAC_SHIFTED = {1: (0.32, 0.9), 2: (0.92, 0.9), 3: (0.62, 0.18)}
PAIR_GAP_CM = 0.08
COLORBAR_PAD_CM = 0.04
COLORBAR_SIZE = "2.5%"
ROBUST_PCT_LOW = 5.0
ROBUST_PCT_HIGH = 95.0
BOUNDARY_LEVEL = 0.32
PAIR_LEFT = 0.08
PAIR_RIGHT = 0.98
PAIR_BOTTOM = 0.12
PAIR_TOP = 0.92


def build_regime_overlay_from_shape(shape, pos_frac=None):
    if not shape or len(shape) != 2:
        return None
    n_rows, n_cols = shape
    pos_frac = pos_frac or REGIME_POSITION_FRAC_DEFAULT
    labels = {}
    for regime_id, (fx, fy) in pos_frac.items():
        x = fx * (n_cols - 1 if n_cols > 1 else 0)
        y = fy * (n_rows - 1 if n_rows > 1 else 0)
        labels[regime_id] = (x, y)
    return {"labels": labels, "lines": []}


def fmt_tick(v):
    try:
        return f"{float(v):.1f}".rstrip("0").rstrip(".")
    except (TypeError, ValueError):
        return str(v)


def compute_smoothed_matrix(matrix):
    mat = np.array(matrix, dtype=float)
    mat_filled = np.ma.filled(np.ma.masked_invalid(mat), np.nan)
    if mat_filled.shape[0] > 5 and mat_filled.shape[1] > 5:
        mat_smooth = gaussian_filter(mat_filled, sigma=0.1)
    else:
        mat_smooth = mat_filled
    mat_smooth = np.ma.array(mat_smooth, mask=np.isnan(mat_filled))
    return mat, mat_filled, mat_smooth


def add_colorbar(fig, ax, pos, vmin, vmax):
    divider = make_axes_locatable(ax)
    pad_in = COLORBAR_PAD_CM / 2.54
    cax = divider.append_axes("right", size=COLORBAR_SIZE, pad=pad_in)
    cbar = fig.colorbar(pos, cax=cax)

    max_abs = np.nanmax(np.abs([vmin, vmax]))
    if not np.isfinite(max_abs) or max_abs == 0:
        exponent = 0
    else:
        exponent = int(np.floor(np.log10(max_abs)))
    scale = 10**exponent

    def cb_formatter(val, _pos=None):
        if not np.isfinite(val):
            return ""
        return f"{val / scale:.1f}"

    cbar.formatter = FuncFormatter(cb_formatter)
    cbar.update_ticks()
    cbar.ax.set_title(f"e{exponent:+d}", fontsize=12, pad=2)
    cbar.ax.tick_params(labelsize=12)


def plot_heatmap(
    ax,
    matrix,
    x_values,
    y_values,
    title,
    x_label,
    y_label,
    boundary_data=None,
    regime_overlay=None,
    show_y_axis=True,
):
    mat, mat_filled, mat_smooth = compute_smoothed_matrix(matrix)
    x_idx, y_idx = np.meshgrid(np.arange(len(x_values)), np.arange(len(y_values)))

    vmin = np.nanpercentile(mat_filled, ROBUST_PCT_LOW)
    vmax = np.nanpercentile(mat_filled, ROBUST_PCT_HIGH)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin = 0.0 if not np.isfinite(vmin) else vmin
        vmax = vmin + 1e-8

    cmap = truncated_cmap("viridis_r", minval=0.0, maxval=0.8)
    levels = np.linspace(vmin, vmax, 100)
    pos = ax.contourf(
        x_idx,
        y_idx,
        mat_smooth,
        levels=levels,
        cmap=cmap,
        extend="both",
        antialiased=False,
    )
    collections = getattr(pos, "collections", None)
    if collections:
        for collection in collections:
            collection.set_rasterized(True)
    else:
        pos.set_rasterized(True)

    ax.set_aspect("equal", adjustable="box")
    ax.set_xticks(np.arange(len(x_values)))
    ax.set_yticks(np.arange(len(y_values)))

    x_labels = [fmt_tick(v) for v in x_values]
    if len(x_labels) > 10:
        step = int(np.ceil(len(x_labels) / 10))
        x_tick_idx = np.arange(0, len(x_labels), step)
        ax.set_xticks(x_tick_idx)
        ax.set_xticklabels([x_labels[i] for i in x_tick_idx])
    else:
        ax.set_xticklabels(x_labels)

    y_values_arr = np.array(y_values, dtype=float)
    y_is_int = np.allclose(y_values_arr, np.round(y_values_arr), atol=1e-6)
    if y_is_int:
        y_labels = [str(int(round(v))) for v in y_values_arr]
    else:
        y_labels = [fmt_tick(v) for v in y_values_arr]

    if len(y_labels) > 8:
        step = int(np.ceil(len(y_labels) / 8))
        tick_idx = np.arange(0, len(y_labels), step)
        ax.set_yticks(tick_idx)
        ax.set_yticklabels([y_labels[i] for i in tick_idx])
    else:
        ax.set_yticklabels(y_labels)

    ax.set_xlabel(x_label, fontsize=18)
    if show_y_axis:
        ax.set_ylabel(y_label, fontsize=18)
    else:
        ax.set_ylabel("")
        ax.tick_params(axis="y", labelleft=False)
    ax.set_title(title, fontsize=18)
    ax.tick_params(axis="both", labelsize=12)
    ax.tick_params(which="both", width=0)

    if boundary_data and "training_loss" in boundary_data and "test_error" in boundary_data:
        train_raw = np.array(boundary_data["training_loss"], dtype=float)
        test_raw = np.array(boundary_data["test_error"], dtype=float)
        smooth_sigma = 0.7
        train_smooth = gaussian_filter(train_raw, sigma=smooth_sigma)
        test_smooth = gaussian_filter(test_raw, sigma=smooth_sigma)

        train_vmin = np.nanpercentile(train_smooth, ROBUST_PCT_LOW)
        train_vmax = np.nanpercentile(train_smooth, ROBUST_PCT_HIGH)
        test_vmin = np.nanpercentile(test_smooth, ROBUST_PCT_LOW)
        test_vmax = np.nanpercentile(test_smooth, ROBUST_PCT_HIGH)

        train_thresh = train_vmin + BOUNDARY_LEVEL * (train_vmax - train_vmin)
        test_thresh = test_vmin + BOUNDARY_LEVEL * (test_vmax - test_vmin)

        if np.isfinite(test_thresh) and test_thresh > 0:
            test_masked = np.ma.masked_where(train_smooth > train_thresh, test_smooth)
            ax.contour(
                x_idx,
                y_idx,
                test_masked,
                levels=[test_thresh],
                colors="white",
                linewidths=2.5,
                linestyles="dashed",
                alpha=0.9,
            )
        if np.isfinite(train_thresh) and train_thresh > 0:
            ax.contour(
                x_idx,
                y_idx,
                train_smooth,
                levels=[train_thresh],
                colors="white",
                linewidths=2.5,
                linestyles="solid",
                alpha=0.9,
            )
    else:
        max_val = np.nanmax(mat_filled)
        robust_min = np.nanpercentile(mat_filled, ROBUST_PCT_LOW)
        robust_max = np.nanpercentile(mat_filled, ROBUST_PCT_HIGH)
        threshold_ratio = 0.3
        if (
            np.isfinite(max_val)
            and max_val != 0
            and np.isfinite(robust_min)
            and np.isfinite(robust_max)
            and robust_max > robust_min
        ):
            threshold_val = robust_min + BOUNDARY_LEVEL * (robust_max - robust_min)
            threshold_ratio = float(threshold_val) / float(max_val)
        boundary = extract_boundary_polygon(
            mat,
            smoothing_sigma=1.0,
            threshold_ratio=threshold_ratio,
            use_binary_mask=False,
        )
        if boundary and boundary.get("polygon") is not None:
            poly = boundary["polygon"]
            ax.plot(poly[:, 1], poly[:, 0], color="white", linewidth=2.5, alpha=0.9)
            if boundary.get("start_point") is not None:
                peak_x, peak_y = boundary["start_point"]
                ax.plot(
                    peak_x,
                    peak_y,
                    marker="D",
                    markersize=6,
                    markerfacecolor="none",
                    markeredgecolor="white",
                    markeredgewidth=1.4,
                    linestyle="None",
                )

    if regime_overlay:
        for regime_id, (x_pos, y_pos) in regime_overlay.get("labels", {}).items():
            name = REGIME_NAMES.get(regime_id)
            if not name:
                continue
            label = ax.text(x_pos, y_pos, name, ha="center", va="center", **REGIME_LABEL_STYLE)
            label.set_path_effects(
                [patheffects.Stroke(linewidth=2.2, foreground="black"), patheffects.Normal()]
            )

    return pos, vmin, vmax


def load_json(path):
    with Path(path).open("r") as f:
        return json.load(f)


def normalize_key(stem):
    for suffix in ("_training_loss", "_train_loss", "_test_error"):
        if stem.endswith(suffix):
            return stem[: -len(suffix)]
    return stem


def title_for_metric(title_candidate: str, stem: str) -> str:
    title_lower = title_candidate.lower()
    if "training" in title_lower or "train" in title_lower or stem.endswith(("_training_loss", "_train_loss")):
        return "Training loss"
    if "test" in title_lower or stem.endswith("_test_error"):
        return "Test error"
    return title_candidate or stem


def infer_x_label(title_candidate: str, stem: str) -> str:
    title_lower = title_candidate.lower()
    stem_lower = stem.lower()
    combined = f"{title_lower} {stem_lower}"
    if "convection" in combined:
        return "β"
    if "reaction" in combined:
        return "ρ"
    if "wave" in combined:
        return "c"
    if "poisson" in combined or "ad_fno" in combined or "advection" in combined:
        return "κ"
    if "neuralode" in combined or "neural_ode" in combined or "ode" in combined:
        return "1/b"
    return "PDE Parameter"


def is_neuralode(title_candidate: str, stem: str) -> bool:
    title_lower = title_candidate.lower()
    stem_lower = stem.lower()
    combined = f"{title_lower} {stem_lower}"
    return "neuralode" in combined or "neural_ode" in combined


def set_pair_layout(fig, gap_cm: float) -> None:
    fig.subplots_adjust(left=PAIR_LEFT, right=PAIR_RIGHT, bottom=PAIR_BOTTOM, top=PAIR_TOP)
    gap_in = gap_cm / 2.54
    fig_width_in = fig.get_size_inches()[0]
    width_in = (PAIR_RIGHT - PAIR_LEFT) * fig_width_in
    if width_in <= 0 or gap_in <= 0 or width_in <= gap_in:
        return
    wspace = (gap_in * 2) / (width_in - gap_in)
    fig.subplots_adjust(wspace=wspace)


def collect_datasets(input_dir):
    pairs = {}
    singles = []
    for path in sorted(Path(input_dir).glob("*.json")):
        data = load_json(path)
        if isinstance(data, list):
            # If list entries look like datasets, expand them; otherwise skip.
            expanded = False
            for idx, item in enumerate(data):
                if not isinstance(item, dict):
                    continue
                if "x_axis" in item and "y_axis" in item and "data_matrix" in item:
                    stem = f"{path.stem}_{idx}"
                    base = normalize_key(stem)
                    title_lower = item.get("title", "").lower()
                    if "training" in title_lower:
                        pairs.setdefault(base, {})["training"] = (path, item)
                    elif "test" in title_lower:
                        pairs.setdefault(base, {})["test"] = (path, item)
                    else:
                        singles.append((path, item))
                    expanded = True
            if expanded:
                continue
            # Skip non-fig2 JSONs (e.g., raw merged results)
            continue
        stem = path.stem
        base = normalize_key(stem)
        title_lower = data.get("title", "").lower()

        if "data_matrix" in data:
            if "training" in title_lower or "train" in title_lower or stem.endswith(("_training_loss", "_train_loss")):
                entry = pairs.setdefault(base, {})
                entry["training"] = (path, data)
            elif "test" in title_lower or stem.endswith("_test_error"):
                entry = pairs.setdefault(base, {})
                entry["test"] = (path, data)
            else:
                singles.append((path, data))
            continue

        if "data_matrices" in data and isinstance(data["data_matrices"], dict):
            matrices = data["data_matrices"]
            if "training_loss" in matrices:
                train_ds = {
                    "x_axis": data.get("x_axis", []),
                    "y_axis": data.get("y_axis", []),
                    "title": f"{stem} training loss",
                    "data_matrix": matrices["training_loss"],
                    "units": data.get("units", {}),
                }
                pairs.setdefault(base, {})["training"] = (path, train_ds)
            if "test_error" in matrices:
                test_ds = {
                    "x_axis": data.get("x_axis", []),
                    "y_axis": data.get("y_axis", []),
                    "title": f"{stem} test error",
                    "data_matrix": matrices["test_error"],
                    "units": data.get("units", {}),
                }
                pairs.setdefault(base, {})["test"] = (path, test_ds)
            continue

        if "training_loss" in data and "test_error" in data:
            train_ds = {
                "x_axis": data.get("x_axis", []),
                "y_axis": data.get("y_axis", []),
                "title": f"{stem} training loss",
                "data_matrix": data["training_loss"],
                "units": {"x": "PDE Parameter", "y": "Number of Samples", "data": "Training loss"},
            }
            test_ds = {
                "x_axis": data.get("x_axis", []),
                "y_axis": data.get("y_axis", []),
                "title": f"{stem} test error",
                "data_matrix": data["test_error"],
                "units": {"x": "PDE Parameter", "y": "Number of Samples", "data": "Test error"},
            }
            pairs.setdefault(base, {})["training"] = (path, train_ds)
            pairs.setdefault(base, {})["test"] = (path, test_ds)
            continue

        # Unknown structure
        singles.append((path, data))
    return pairs, singles


def main():
    parser = argparse.ArgumentParser(description="Plot fig2 JSON heatmaps.")
    parser.add_argument("--input-dir", default="fig2", help="Directory of fig2 JSON files")
    parser.add_argument("--output-dir", default="fig2/plots", help="Output directory for plots")
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    pairs, singles = collect_datasets(args.input_dir)

    for base, entry in pairs.items():
        if "training" in entry and "test" in entry:
            train_data = entry["training"][1]
            test_data = entry["test"][1]

            x_axis = train_data.get("x_axis", [])
            y_axis = train_data.get("y_axis", [])
            x_label = infer_x_label(train_data.get("title", ""), base)
            y_label = "Number of Samples"

            train_matrix = train_data.get("data_matrix", [])
            test_matrix = test_data.get("data_matrix", [])

            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))
            regime_positions = (
                REGIME_POSITION_FRAC_DEFAULT
                if is_neuralode(train_data.get("title", ""), base)
                else REGIME_POSITION_FRAC_SHIFTED
            )
            regime_overlay = build_regime_overlay_from_shape(
                np.array(train_matrix).shape, pos_frac=regime_positions
            )

            pos1, vmin1, vmax1 = plot_heatmap(
                ax1,
                train_matrix,
                x_axis,
                y_axis,
                "Training loss",
                x_label,
                y_label,
                boundary_data={"training_loss": train_matrix, "test_error": test_matrix},
                regime_overlay=regime_overlay,
                show_y_axis=True,
            )
            add_colorbar(fig, ax1, pos1, vmin1, vmax1)

            pos2, vmin2, vmax2 = plot_heatmap(
                ax2,
                test_matrix,
                x_axis,
                y_axis,
                "Test error",
                x_label,
                y_label,
                boundary_data={"training_loss": train_matrix, "test_error": test_matrix},
                regime_overlay=regime_overlay,
                show_y_axis=False,
            )
            add_colorbar(fig, ax2, pos2, vmin2, vmax2)

            set_pair_layout(fig, PAIR_GAP_CM)
            out_path = output_dir / f"{base}_pair.png"
            fig.savefig(out_path, dpi=200, bbox_inches="tight")
            plt.close(fig)
        else:
            # fall back to single plot if only one metric found
            data = entry.get("training", entry.get("test"))
            if not data:
                continue
            path, dataset = data
            x_axis = dataset.get("x_axis", [])
            y_axis = dataset.get("y_axis", [])
            x_label = infer_x_label(dataset.get("title", ""), path.stem)
            y_label = "Number of Samples"
            matrix = dataset.get("data_matrix", [])

            fig, ax = plt.subplots(figsize=(5, 4))
            regime_positions = (
                REGIME_POSITION_FRAC_DEFAULT
                if is_neuralode(dataset.get("title", ""), path.stem)
                else REGIME_POSITION_FRAC_SHIFTED
            )
            regime_overlay = build_regime_overlay_from_shape(
                np.array(matrix).shape, pos_frac=regime_positions
            )
            pos, vmin, vmax = plot_heatmap(
                ax,
                matrix,
                x_axis,
                y_axis,
                title_for_metric(dataset.get("title", ""), path.stem),
                x_label,
                y_label,
                regime_overlay=regime_overlay,
                show_y_axis=True,
            )
            add_colorbar(fig, ax, pos, vmin, vmax)
            fig.tight_layout()
            out_path = output_dir / f"{path.stem}.png"
            fig.savefig(out_path, dpi=200, bbox_inches="tight")
            plt.close(fig)

    for path, dataset in singles:
        x_axis = dataset.get("x_axis", [])
        y_axis = dataset.get("y_axis", [])
        x_label = infer_x_label(dataset.get("title", ""), path.stem)
        y_label = "Number of Samples"
        matrix = dataset.get("data_matrix", [])

        fig, ax = plt.subplots(figsize=(5, 4))
        regime_positions = (
            REGIME_POSITION_FRAC_DEFAULT
            if is_neuralode(dataset.get("title", ""), path.stem)
            else REGIME_POSITION_FRAC_SHIFTED
        )
        regime_overlay = build_regime_overlay_from_shape(
            np.array(matrix).shape, pos_frac=regime_positions
        )
        pos, vmin, vmax = plot_heatmap(
            ax,
            matrix,
            x_axis,
            y_axis,
            title_for_metric(dataset.get("title", ""), path.stem),
            x_label,
            y_label,
            regime_overlay=regime_overlay,
            show_y_axis=True,
        )
        add_colorbar(fig, ax, pos, vmin, vmax)
        fig.tight_layout()
        out_path = output_dir / f"{path.stem}.png"
        fig.savefig(out_path, dpi=200, bbox_inches="tight")
        plt.close(fig)

    print(f"Saved plots to: {output_dir}")


if __name__ == "__main__":
    main()
