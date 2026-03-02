#!/usr/bin/env python3
"""
Compare RoPINN vs L-BFGS convection results and plot improvement heatmaps.

Improvement (%) = (LBFGS - RoPINN) / LBFGS * 100
Positive = RoPINN improved (lower loss/error).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects
from scipy.ndimage import gaussian_filter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.ticker import FuncFormatter


REGIME_NAMES = {1: "I", 2: "II", 3: "III"}
REGIME_LABEL_STYLE = {"fontsize": 20, "fontweight": "normal", "color": "white", "family": "serif"}
TEXT_PATH_EFFECTS = [PathEffects.withStroke(linewidth=2.5, foreground="black")]
REGIME_POSITION_FRAC_DEFAULT = {1: (0.2, 0.8), 2: (0.95, 0.8), 3: (0.7, 0.08)}


def load_json(path: Path) -> dict:
    with path.open("r") as f:
        return json.load(f)


def _find_idx(values: Iterable[float], target: float, tol: float = 1e-6) -> Optional[int]:
    for i, v in enumerate(values):
        if abs(float(v) - float(target)) <= tol:
            return i
    return None


def intersect_axis(primary: List[float], other: List[float], tol: float = 1e-6) -> List[float]:
    shared = []
    for v in primary:
        if _find_idx(other, v, tol=tol) is not None:
            shared.append(v)
    return shared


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


def align_matrix(
    matrix: List[List[Optional[float]]],
    src_x: List[float],
    src_y: List[float],
    target_x: List[float],
    target_y: List[float],
) -> np.ndarray:
    mat = np.array(matrix, dtype=float)
    out = np.full((len(target_y), len(target_x)), np.nan, dtype=float)

    for yi, y in enumerate(target_y):
        src_y_idx = _find_idx(src_y, y)
        if src_y_idx is None:
            continue
        for xi, x in enumerate(target_x):
            src_x_idx = _find_idx(src_x, x)
            if src_x_idx is None:
                continue
            out[yi, xi] = mat[src_y_idx, src_x_idx]
    return out


def calculate_improvement(lbfgs: np.ndarray, ropinn: np.ndarray) -> np.ndarray:
    improvement = np.full_like(lbfgs, np.nan, dtype=float)
    valid = np.isfinite(lbfgs) & np.isfinite(ropinn) & (lbfgs != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        improvement[valid] = ((lbfgs[valid] - ropinn[valid]) / lbfgs[valid]) * 100.0
    return improvement


def get_robust_bounds(data: np.ndarray, cap_at: float = 200.0) -> Tuple[float, float]:
    valid = data[np.isfinite(data)]
    if len(valid) == 0:
        return -100.0, 100.0
    p10 = np.percentile(valid, 10)
    p90 = np.percentile(valid, 90)
    max_abs = min(max(abs(p10), abs(p90)), cap_at)
    return -max_abs, max_abs


def truncated_cmap(cmap_name: str, minval: float = 0.0, maxval: float = 1.0, n: int = 256):
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(np.linspace(minval, maxval, n))
    return plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        f"{cmap_name}_trunc", colors
    )


def plot_improvement_heatmap(
    improvement: np.ndarray,
    x_values: List[float],
    y_values: List[float],
    title: str,
    out_path: Path,
    boundary_data: Optional[dict] = None,
    regime_overlay: Optional[dict] = None,
):
    fig, ax = plt.subplots(figsize=(5, 4))

    mat = np.array(improvement, dtype=float)
    mat_filled = np.ma.filled(np.ma.masked_invalid(mat), np.nan)
    if mat_filled.shape[0] > 5 and mat_filled.shape[1] > 5:
        mat_smooth = gaussian_filter(mat_filled, sigma=0.1)
    else:
        mat_smooth = mat_filled
    mat_smooth = np.ma.array(mat_smooth, mask=np.isnan(mat_filled))

    vmin, vmax = get_robust_bounds(mat_filled, cap_at=200.0)
    if not np.isfinite(vmin) or not np.isfinite(vmax) or vmin == vmax:
        vmin, vmax = -1.0, 1.0

    x_idx, y_idx = np.meshgrid(np.arange(len(x_values)), np.arange(len(y_values)))

    cmap = truncated_cmap("coolwarm", minval=0.12, maxval=0.88)
    levels = np.linspace(vmin, vmax, 100)
    ax.set_facecolor("#D3D3D3")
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

    def fmt_tick(v):
        return f"{v:.1f}".rstrip("0").rstrip(".")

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

    ax.set_xlabel(r"$\beta$", fontsize=18)
    ax.set_ylabel("Collocation Points", fontsize=18)
    ax.set_title(title, fontsize=18)
    ax.tick_params(axis="both", labelsize=12)
    ax.tick_params(which="both", width=0)

    if boundary_data and "training_loss" in boundary_data and "test_error" in boundary_data:
        train_raw = np.array(boundary_data["training_loss"], dtype=float)
        test_raw = np.array(boundary_data["test_error"], dtype=float)
        smooth_sigma = 0.7
        train_smooth = gaussian_filter(train_raw, sigma=smooth_sigma)
        test_smooth = gaussian_filter(test_raw, sigma=smooth_sigma)

        train_thresh = np.nanmax(train_smooth) * 0.3
        test_thresh = np.nanmax(test_smooth) * 0.3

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

    if regime_overlay:
        for regime_id, (x_pos, y_pos) in regime_overlay.get("labels", {}).items():
            name = REGIME_NAMES.get(regime_id)
            if not name:
                continue
            txt = ax.text(x_pos, y_pos, name, ha="center", va="center", **REGIME_LABEL_STYLE)
            txt.set_path_effects(TEXT_PATH_EFFECTS)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="3%", pad=0.1)
    cbar = fig.colorbar(pos, cax=cax)

    def cb_formatter(val, _pos=None):
        if not np.isfinite(val):
            return ""
        return f"{val:.1f}"

    cbar.formatter = FuncFormatter(cb_formatter)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=12)

    fig.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def resolve_default_paths(data_dir: Path) -> Tuple[Path, Path, Path, Path]:
    ropinn_train = data_dir / "ropinn_training_loss.json"
    ropinn_test = data_dir / "ropinn_test_error.json"
    lbfgs_train = data_dir / "convection_lbfgs_train_loss.json"
    lbfgs_test = data_dir / "convection_lbfgs_test_error.json"
    return ropinn_train, ropinn_test, lbfgs_train, lbfgs_test


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare RoPINN vs LBFGS improvements.")
    parser.add_argument("--data-dir", default="fig2", help="Folder containing both RoPINN and LBFGS JSONs.")
    parser.add_argument("--ropinn-train", default="", help="RoPINN training loss JSON.")
    parser.add_argument("--ropinn-test", default="", help="RoPINN test error JSON.")
    parser.add_argument("--lbfgs-train", default="", help="LBFGS training loss JSON.")
    parser.add_argument("--lbfgs-test", default="", help="LBFGS test error JSON.")
    parser.add_argument(
        "--out-dir",
        default="data/2d_plots/convection/ropinn_vs_lbfgs_improvements",
        help="Output directory for plots.",
    )
    args = parser.parse_args()

    data_dir = Path(args.data_dir)
    default_paths = resolve_default_paths(data_dir)
    ropinn_train_path = Path(args.ropinn_train) if args.ropinn_train else default_paths[0]
    ropinn_test_path = Path(args.ropinn_test) if args.ropinn_test else default_paths[1]
    lbfgs_train_path = Path(args.lbfgs_train) if args.lbfgs_train else default_paths[2]
    lbfgs_test_path = Path(args.lbfgs_test) if args.lbfgs_test else default_paths[3]

    ropinn_train = load_json(ropinn_train_path)
    ropinn_test = load_json(ropinn_test_path)
    lbfgs_train = load_json(lbfgs_train_path)
    lbfgs_test = load_json(lbfgs_test_path)

    ropinn_x = ropinn_train["x_axis"]
    ropinn_y = ropinn_train["y_axis"]
    lbfgs_x = lbfgs_train["x_axis"]
    lbfgs_y = lbfgs_train["y_axis"]

    target_x = intersect_axis(ropinn_x, lbfgs_x)
    target_y = intersect_axis(ropinn_y, lbfgs_y)
    if not target_x or not target_y:
        raise SystemExit("No overlapping axes between RoPINN and LBFGS.")

    ropinn_train_aligned = align_matrix(
        ropinn_train["data_matrix"], ropinn_x, ropinn_y, target_x, target_y
    )
    ropinn_test_aligned = align_matrix(
        ropinn_test["data_matrix"], ropinn_x, ropinn_y, target_x, target_y
    )
    lbfgs_train_aligned = align_matrix(
        lbfgs_train["data_matrix"], lbfgs_x, lbfgs_y, target_x, target_y
    )
    lbfgs_test_aligned = align_matrix(
        lbfgs_test["data_matrix"], lbfgs_x, lbfgs_y, target_x, target_y
    )

    loss_improvement = calculate_improvement(lbfgs_train_aligned, ropinn_train_aligned)
    test_improvement = calculate_improvement(lbfgs_test_aligned, ropinn_test_aligned)

    out_dir = Path(args.out_dir)
    regime_overlay = build_regime_overlay_from_shape(loss_improvement.shape)
    plot_improvement_heatmap(
        loss_improvement,
        target_x,
        target_y,
        "Training Loss Improvement %",
        out_dir / "ropinn_vs_lbfgs_train_loss_improvement.pdf",
        boundary_data={
            "training_loss": ropinn_train_aligned,
            "test_error": ropinn_test_aligned,
        },
        regime_overlay=regime_overlay,
    )
    plot_improvement_heatmap(
        test_improvement,
        target_x,
        target_y,
        "Test Error Improvement %",
        out_dir / "ropinn_vs_lbfgs_test_error_improvement.pdf",
        boundary_data={
            "training_loss": ropinn_train_aligned,
            "test_error": ropinn_test_aligned,
        },
        regime_overlay=regime_overlay,
    )

    valid_loss = loss_improvement[np.isfinite(loss_improvement)]
    valid_test = test_improvement[np.isfinite(test_improvement)]
    if len(valid_loss) > 0:
        print(f"Training loss improvement: mean={np.mean(valid_loss):.2f}%, median={np.median(valid_loss):.2f}%")
    if len(valid_test) > 0:
        print(f"Test error improvement: mean={np.mean(valid_test):.2f}%, median={np.median(valid_test):.2f}%")
    print(f"Saved plots to: {out_dir}")


if __name__ == "__main__":
    main()
