#!/usr/bin/env python3
"""
Compare ALM vs L-BFGS results and plot improvement heatmaps.

Improvement (%) = (L-BFGS - ALM) / L-BFGS * 100
Positive values mean ALM achieved lower loss/error than L-BFGS.

Defaults target the reaction PDE data, but the script also accepts explicit
JSON paths so it can be reused for other PDEs.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Iterable, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects
import numpy as np
from matplotlib.ticker import FuncFormatter
from mpl_toolkits.axes_grid1 import make_axes_locatable
from scipy.ndimage import gaussian_filter


REGIME_NAMES = {1: "I", 2: "II", 3: "III"}
REGIME_LABEL_STYLE = {"fontsize": 16, "fontweight": "normal", "color": "white", "family": "serif"}
TEXT_PATH_EFFECTS = [PathEffects.withStroke(linewidth=2.5, foreground="black")]
REACTION_REGIME_POSITION_FRAC = {1: (0.15, 0.6), 2: (0.8, 0.7), 3: (0.8, 0.2)}
DEFAULT_REGIME_POSITION_FRAC = {1: (0.2, 0.8), 2: (0.9, 0.8), 3: (0.65, 0.1)}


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


def calculate_improvement(lbfgs: np.ndarray, alm: np.ndarray) -> np.ndarray:
    improvement = np.full_like(lbfgs, np.nan, dtype=float)
    valid = np.isfinite(lbfgs) & np.isfinite(alm) & (lbfgs != 0)
    with np.errstate(divide="ignore", invalid="ignore"):
        improvement[valid] = ((lbfgs[valid] - alm[valid]) / lbfgs[valid]) * 100.0
    return improvement


def get_robust_bounds(data: np.ndarray, cap_at: float = 200.0) -> Tuple[float, float]:
    valid = data[np.isfinite(data)]
    if len(valid) == 0:
        return -100.0, 100.0
    p10 = np.percentile(valid, 10)
    p90 = np.percentile(valid, 90)
    max_abs = min(max(abs(p10), abs(p90)), cap_at)
    if max_abs == 0:
        max_abs = 1.0
    return -max_abs, max_abs


def truncated_cmap(cmap_name: str, minval: float = 0.0, maxval: float = 1.0, n: int = 256):
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(np.linspace(minval, maxval, n))
    return plt.matplotlib.colors.LinearSegmentedColormap.from_list(
        f"{cmap_name}_trunc", colors
    )


def build_regime_overlay_from_shape(shape, pos_frac=None):
    if not shape or len(shape) != 2:
        return None
    n_rows, n_cols = shape
    pos_frac = pos_frac or DEFAULT_REGIME_POSITION_FRAC
    labels = {}
    for regime_id, (fx, fy) in pos_frac.items():
        x = fx * (n_cols - 1 if n_cols > 1 else 0)
        y = fy * (n_rows - 1 if n_rows > 1 else 0)
        labels[regime_id] = (x, y)
    return {"labels": labels, "lines": []}


def plot_reaction_boundaries(ax, x_values: List[float], y_values: List[float]):
    def nearest_index(values, target):
        arr = np.array(values, dtype=float)
        return int(np.nanargmin(np.abs(arr - target)))

    x_start_idx = nearest_index(x_values, 6)
    x_diag_end_idx = nearest_index(x_values, 9)
    y_start_idx = nearest_index(y_values, 1000)
    y_end_idx = nearest_index(y_values, 5000)

    ax.plot(
        [x_start_idx, x_diag_end_idx],
        [y_start_idx, y_end_idx],
        color="white",
        linewidth=2.5,
        linestyle="solid",
        alpha=0.9,
    )
    ax.plot(
        [x_diag_end_idx, len(x_values) - 1],
        [y_end_idx, y_end_idx],
        color="white",
        linewidth=2.5,
        linestyle="solid",
        alpha=0.9,
    )


def plot_improvement_heatmap(
    improvement: np.ndarray,
    x_values: List[float],
    y_values: List[float],
    title: str,
    x_label: str,
    y_label: str,
    out_path: Path,
    regime_overlay: Optional[dict] = None,
    use_reaction_boundaries: bool = False,
):
    fig, ax = plt.subplots(figsize=(5, 4))

    mat = np.array(improvement, dtype=float)
    nan_mask = ~np.isfinite(mat)
    filled = np.where(nan_mask, 0.0, mat)
    if filled.shape[0] > 5 and filled.shape[1] > 5:
        smooth = gaussian_filter(filled, sigma=0.2)
    else:
        smooth = filled

    vmin, vmax = get_robust_bounds(mat, cap_at=200.0)
    x_idx, y_idx = np.meshgrid(np.arange(len(x_values)), np.arange(len(y_values)))

    cmap = truncated_cmap("coolwarm", minval=0.12, maxval=0.88)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    zero_color = cmap(norm(0.0))
    cmap.set_bad(zero_color)
    ax.set_facecolor(zero_color)

    levels = np.linspace(vmin, vmax, 120)
    pos = ax.contourf(
        x_idx,
        y_idx,
        np.ma.array(smooth, mask=nan_mask),
        levels=levels,
        cmap=cmap,
        norm=norm,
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
    ax.set_xlim(0, len(x_values) - 1)
    ax.set_ylim(0, len(y_values) - 1)
    for spine in ax.spines.values():
        spine.set_visible(False)

    ax.set_xticks(np.arange(len(x_values)))
    ax.set_xticklabels([str(int(v)) if float(v).is_integer() else str(v) for v in x_values], fontsize=10)
    ax.set_yticks(np.arange(len(y_values)))
    ax.set_yticklabels([str(int(v)) if float(v).is_integer() else str(v) for v in y_values], fontsize=10)
    ax.set_xlabel(x_label, fontsize=16)
    ax.set_ylabel(y_label, fontsize=16)
    ax.set_title(title, fontsize=16)

    if use_reaction_boundaries:
        plot_reaction_boundaries(ax, x_values, y_values)

    if regime_overlay:
        for regime_id, (x_pos, y_pos) in regime_overlay.get("labels", {}).items():
            name = REGIME_NAMES.get(regime_id)
            if not name:
                continue
            txt = ax.text(x_pos, y_pos, name, ha="center", va="center", **REGIME_LABEL_STYLE)
            txt.set_path_effects(TEXT_PATH_EFFECTS)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.15)
    cbar = fig.colorbar(pos, cax=cax, extend="both")

    def cb_formatter(val, _pos=None):
        if not np.isfinite(val):
            return ""
        if abs(val) < 1:
            return f"{val:.2f}"
        if abs(val) < 10:
            return f"{val:.1f}"
        return f"{val:.0f}"

    cbar.formatter = FuncFormatter(cb_formatter)
    cbar.update_ticks()
    cbar.ax.tick_params(labelsize=10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def resolve_lbfgs_matrices(bundle: dict, train_key: str, test_key: str) -> Tuple[List, List]:
    if train_key not in bundle or test_key not in bundle:
        raise KeyError(f"Missing '{train_key}' or '{test_key}' in bundled L-BFGS JSON.")
    return bundle[train_key], bundle[test_key]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compare ALM vs L-BFGS improvements.")
    parser.add_argument(
        "--alm-train",
        default="data/data/yuxin/jsons/reaction/alm_training_loss.json",
        help="ALM training loss JSON.",
    )
    parser.add_argument(
        "--alm-test",
        default="data/data/yuxin/jsons/reaction/alm_test_error.json",
        help="ALM test error JSON.",
    )
    parser.add_argument(
        "--lbfgs",
        default="fig2/reaction_lbfgs.json",
        help="Bundled L-BFGS JSON containing both training and test metrics.",
    )
    parser.add_argument("--lbfgs-train", default="", help="Standalone L-BFGS training-loss JSON.")
    parser.add_argument("--lbfgs-test", default="", help="Standalone L-BFGS test-error JSON.")
    parser.add_argument(
        "--lbfgs-train-key",
        default="training_loss",
        help="Training metric key inside the bundled L-BFGS JSON.",
    )
    parser.add_argument(
        "--lbfgs-test-key",
        default="test_error",
        help="Test metric key inside the bundled L-BFGS JSON.",
    )
    parser.add_argument(
        "--out-dir",
        default="data/2d_plots/reaction/alm_vs_lbfgs_improvements",
        help="Output directory for plots.",
    )
    parser.add_argument("--title-prefix", default="ALM vs L-BFGS", help="Plot title prefix.")
    parser.add_argument("--x-label", default=r"$\rho$ (Reaction Rate)", help="X-axis label.")
    parser.add_argument("--y-label", default="Collocation Points", help="Y-axis label.")
    parser.add_argument(
        "--regime-layout",
        choices=["reaction", "default", "none"],
        default="reaction",
        help="Regime label placement and boundary styling.",
    )
    args = parser.parse_args()

    alm_train = load_json(Path(args.alm_train))
    alm_test = load_json(Path(args.alm_test))
    lbfgs_train_json = load_json(Path(args.lbfgs_train)) if args.lbfgs_train else None
    lbfgs_test_json = load_json(Path(args.lbfgs_test)) if args.lbfgs_test else None

    if lbfgs_train_json and lbfgs_test_json:
        lbfgs_x = lbfgs_train_json["x_axis"]
        lbfgs_y = lbfgs_train_json["y_axis"]
        lbfgs_train_matrix = lbfgs_train_json["data_matrix"]
        lbfgs_test_matrix = lbfgs_test_json["data_matrix"]
    else:
        lbfgs_bundle = load_json(Path(args.lbfgs))
        lbfgs_x = lbfgs_bundle["x_axis"]
        lbfgs_y = lbfgs_bundle["y_axis"]
        lbfgs_train_matrix, lbfgs_test_matrix = resolve_lbfgs_matrices(
            lbfgs_bundle, args.lbfgs_train_key, args.lbfgs_test_key
        )

    alm_x = alm_train["x_axis"]
    alm_y = alm_train["y_axis"]

    target_x = intersect_axis(alm_x, lbfgs_x)
    target_y = intersect_axis(alm_y, lbfgs_y)
    if not target_x or not target_y:
        raise SystemExit("No overlapping axes between ALM and L-BFGS.")

    alm_train_aligned = align_matrix(alm_train["data_matrix"], alm_x, alm_y, target_x, target_y)
    alm_test_aligned = align_matrix(alm_test["data_matrix"], alm_x, alm_y, target_x, target_y)
    lbfgs_train_aligned = align_matrix(lbfgs_train_matrix, lbfgs_x, lbfgs_y, target_x, target_y)
    lbfgs_test_aligned = align_matrix(lbfgs_test_matrix, lbfgs_x, lbfgs_y, target_x, target_y)

    loss_improvement = calculate_improvement(lbfgs_train_aligned, alm_train_aligned)
    test_improvement = calculate_improvement(lbfgs_test_aligned, alm_test_aligned)

    if args.regime_layout == "reaction":
        regime_overlay = build_regime_overlay_from_shape(
            loss_improvement.shape, pos_frac=REACTION_REGIME_POSITION_FRAC
        )
        use_reaction_boundaries = True
    elif args.regime_layout == "default":
        regime_overlay = build_regime_overlay_from_shape(loss_improvement.shape)
        use_reaction_boundaries = False
    else:
        regime_overlay = None
        use_reaction_boundaries = False

    out_dir = Path(args.out_dir)
    plot_improvement_heatmap(
        loss_improvement,
        target_x,
        target_y,
        f"{args.title_prefix}\nTraining Loss Improvement (%)",
        args.x_label,
        args.y_label,
        out_dir / "alm_vs_lbfgs_training_loss_improvement.pdf",
        regime_overlay=regime_overlay,
        use_reaction_boundaries=use_reaction_boundaries,
    )
    plot_improvement_heatmap(
        test_improvement,
        target_x,
        target_y,
        f"{args.title_prefix}\nTest Error Improvement (%)",
        args.x_label,
        args.y_label,
        out_dir / "alm_vs_lbfgs_test_error_improvement.pdf",
        regime_overlay=regime_overlay,
        use_reaction_boundaries=use_reaction_boundaries,
    )

    valid_loss = loss_improvement[np.isfinite(loss_improvement)]
    valid_test = test_improvement[np.isfinite(test_improvement)]
    if len(valid_loss) > 0:
        print(
            "Training loss improvement: "
            f"mean={np.mean(valid_loss):.2f}%, median={np.median(valid_loss):.2f}%, "
            f"improved={np.sum(valid_loss > 0)}/{len(valid_loss)}"
        )
    if len(valid_test) > 0:
        print(
            "Test error improvement: "
            f"mean={np.mean(valid_test):.2f}%, median={np.median(valid_test):.2f}%, "
            f"improved={np.sum(valid_test > 0)}/{len(valid_test)}"
        )
    print(f"Saved plots to: {out_dir}")


if __name__ == "__main__":
    main()
