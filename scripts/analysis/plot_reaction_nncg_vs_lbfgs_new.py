#!/usr/bin/env python3
"""
Generate NNCG vs L-BFGS improvement comparison plots for new reaction data.
Compares Adam+L-BFGS end (baseline) against NNCG final results.
Uses adaptive boundary detection similar to convection comparison scripts.
"""

import matplotlib.pyplot as plt
import matplotlib.patheffects as PathEffects
import numpy as np
import json
import os
from pathlib import Path
from scipy.ndimage import gaussian_filter

from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LinearSegmentedColormap


# Regime overlay configuration for reaction
REGIME_NAMES = {1: "I", 2: "II", 3: "III"}
REGIME_LABEL_STYLE = {"fontsize": 16, "fontweight": "normal", "color": "white", "family": "serif"}
TEXT_PATH_EFFECTS = [PathEffects.withStroke(linewidth=2.5, foreground="black")]
REGIME_POSITION_FRAC = {1: (0.15, 0.6), 2: (0.8, 0.7), 3: (0.8, 0.2)}

# Adaptive boundary parameters for reaction PDE
FUSED_BOUNDARY_PARAMS = {
    "train_thresh": 0.005,      # Training loss threshold (adjusted for reaction)
    "test_thresh": 0.3,         # Test error threshold (adjusted for reaction)
    "train_buffer": 0.003,      # Buffer zone for masking
    "test_buffer": 0.25,        # Buffer zone for masking
    "smooth_sigma": 0.7,        # Gaussian smoothing strength
}

HEATMAP_SMOOTH_SIGMA = 0.2


def build_regime_labels(shape):
    """Build regime label positions."""
    if not shape or len(shape) != 2:
        return None
    n_rows, n_cols = shape
    
    labels = {}
    for regime_id, (fx, fy) in REGIME_POSITION_FRAC.items():
        x = fx * (n_cols - 1 if n_cols > 1 else 0)
        y = fy * (n_rows - 1 if n_rows > 1 else 0)
        labels[regime_id] = (x, y)
    
    return {"labels": labels}


def truncated_cmap(cmap_name, minval=0.0, maxval=1.0, n=256):
    """Return a copy of cmap_name trimmed to [minval, maxval] to soften extremes."""
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(np.linspace(minval, maxval, n))
    return LinearSegmentedColormap.from_list(f"{cmap_name}_trunc", colors)


def smooth_matrix_preserve_nans(data, sigma):
    """Smooth a matrix while keeping original NaNs masked to avoid seam artifacts."""
    arr = np.array(data, dtype=float)
    nan_mask = ~np.isfinite(arr)

    if sigma is None or sigma <= 0 or arr.size == 0:
        return np.ma.array(arr, mask=nan_mask)

    if np.all(nan_mask):
        return np.ma.array(arr, mask=nan_mask)

    fill_value = np.nanmean(arr)
    filled = np.where(nan_mask, fill_value, arr)

    pad_width = int(np.ceil(3 * sigma))
    if pad_width > 0:
        padded = np.pad(filled, pad_width=((pad_width, pad_width), (pad_width, pad_width)), mode="edge")
        smoothed = gaussian_filter(padded, sigma=sigma)
        smoothed = smoothed[pad_width:-pad_width, pad_width:-pad_width]
    else:
        smoothed = gaussian_filter(filled, sigma=sigma)

    return np.ma.array(smoothed, mask=nan_mask)


def calculate_improvement(baseline_data, optimizer_data):
    """
    Calculate percentage improvement over baseline.
    Positive = improvement (optimizer is better)
    Negative = worse (optimizer is worse)
    
    For loss/error metrics (lower is better):
    improvement% = ((baseline - optimizer) / baseline) * 100
    """
    baseline = np.array(baseline_data, dtype=float)
    optimizer = np.array(optimizer_data, dtype=float)
    
    with np.errstate(divide='ignore', invalid='ignore'):
        improvement = ((baseline - optimizer) / baseline) * 100
        improvement = np.where(np.isfinite(improvement), improvement, np.nan)
    
    return improvement


def get_robust_bounds(data, cap_at=200):
    """Get color scale bounds using percentile strategy. Returns symmetric bounds centered at 0."""
    valid_data = data[~np.isnan(data)]
    if len(valid_data) == 0:
        return -100, 100
    
    p10 = np.percentile(valid_data, 10)
    p90 = np.percentile(valid_data, 90)
    max_abs = max(abs(p10), abs(p90))
    max_abs = min(max_abs, cap_at)
    
    return -max_abs, max_abs


def plot_improvement_heatmap(improvement_matrix, x_label_list, y_label_list, 
                             optimizer_name, metric_name, metric_title,
                             vmin=None, vmax=None, regime_overlay=None, 
                             nncg_matrix=None, lbfgs_matrix=None,
                             train_loss_data=None, test_error_data=None,
                             output_dir='./data/2d_plots/reaction/nncg_vs_lbfgs_improvements_new'):
    """
    Plot improvement heatmap with adaptive regime boundaries.
    Red = improvement, Blue = worse performance
    """
    x_label_list = [int(x) if isinstance(x, (int, float)) and x >= 1 else x for x in x_label_list]
    
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    x_idx, y_idx = np.meshgrid(np.arange(len(x_label_list)), np.arange(len(y_label_list)))

    if vmin is None or vmax is None:
        max_abs = np.nanmax(np.abs(improvement_matrix))
        vmin, vmax = -max_abs, max_abs
    
    # Mask invalid data and apply smoothing with NaN fill to soften transitions
    improvement_filled = np.array(improvement_matrix, dtype=float)
    nan_mask = ~np.isfinite(improvement_filled)
    filled_for_plot = np.where(nan_mask, 0.0, improvement_filled)
    if filled_for_plot.shape[0] > 5 and filled_for_plot.shape[1] > 5:
        pad_width = int(np.ceil(3 * HEATMAP_SMOOTH_SIGMA))
        if pad_width > 0:
            padded = np.pad(
                filled_for_plot,
                pad_width=((pad_width, pad_width), (pad_width, pad_width)),
                mode="edge",
            )
            smooth_values = gaussian_filter(padded, sigma=HEATMAP_SMOOTH_SIGMA)
            smooth_values = smooth_values[pad_width:-pad_width, pad_width:-pad_width]
        else:
            smooth_values = gaussian_filter(filled_for_plot, sigma=HEATMAP_SMOOTH_SIGMA)
    else:
        smooth_values = filled_for_plot

    soft_coolwarm = truncated_cmap('coolwarm', minval=0.12, maxval=0.87)
    norm = plt.Normalize(vmin=vmin, vmax=vmax)
    zero_color = soft_coolwarm(norm(0.0))
    soft_coolwarm.set_bad(zero_color)

    # Match NaN background to zero color to avoid harsh contrast
    ax.set_facecolor(zero_color)

    levels = np.linspace(vmin, vmax, 120)
    pos = ax.contourf(
        x_idx,
        y_idx,
        smooth_values,
        levels=levels,
        cmap=soft_coolwarm,
        norm=norm,
        extend='both',
        antialiased=False,
    )
    if hasattr(pos, "collections"):
        for collection in pos.collections:
            collection.set_rasterized(True)

    ax.set_aspect('equal', adjustable='box')

    # Set axis limits to match contourf extent exactly (no grey border)
    ax.set_xlim(0, len(x_label_list) - 1)
    ax.set_ylim(0, len(y_label_list) - 1)

    # Disable spines to prevent border artifacts
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_xticks(np.arange(len(x_label_list)))
    ax.set_xticklabels([str(x) for x in x_label_list], fontsize=10)
    ax.set_yticks(np.arange(len(y_label_list)))
    ax.set_yticklabels([str(y) for y in y_label_list], fontsize=10)
    ax.set_xlabel(r'$\rho$ (Reaction Rate)', fontsize=16)
    ax.set_ylabel('Collocation Points', fontsize=16)
    
    title = f"{optimizer_name} vs L-BFGS End\n{metric_title} Improvement (%)"
    ax.set_title(title, fontsize=16)

    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.15)
    cbar = plt.colorbar(pos, cax=cax, extend='both')
    cbar.ax.tick_params(labelsize=10)
    
    def format_tick(x, p):
        abs_x = abs(x)
        if abs_x < 1:
            return f'{x:.2f}'
        elif abs_x < 10:
            return f'{x:.1f}'
        else:
            return f'{x:.0f}'
    
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(format_tick))
    
    # Draw adaptive regime boundaries using fused contour approach
    if train_loss_data is not None and test_error_data is not None:
        # Convert to float arrays with nans (in case of None values)
        train_data = np.array(train_loss_data, dtype=float)
        test_data = np.array(test_error_data, dtype=float)
        
        # Replace NaNs with the mean to avoid propagation during smoothing
        train_data_clean = np.where(np.isnan(train_data), np.nanmean(train_data), train_data)
        test_data_clean = np.where(np.isnan(test_data), np.nanmean(test_data), test_data)
        
        # Smooth data for boundary detection
        smooth_sigma = FUSED_BOUNDARY_PARAMS["smooth_sigma"]
        train_smooth = gaussian_filter(train_data_clean, sigma=smooth_sigma)
        test_smooth = gaussian_filter(test_data_clean, sigma=smooth_sigma)
        
        # Get thresholds and buffers
        train_thresh = FUSED_BOUNDARY_PARAMS["train_thresh"]
        test_thresh = FUSED_BOUNDARY_PARAMS["test_thresh"]
        train_buffer = FUSED_BOUNDARY_PARAMS["train_buffer"]
        test_buffer = FUSED_BOUNDARY_PARAMS["test_buffer"]
        
        # Create mesh for contours
        x_idx, y_idx = np.meshgrid(np.arange(len(x_label_list)), np.arange(len(y_label_list)))
        
        # Draw dashed I/II boundary (test error) without masking to keep continuity
        ax.contour(
            x_idx, y_idx, test_smooth,
            levels=[test_thresh],
            colors="white",
            linewidths=2.5,
            linestyles="dashed",
            alpha=0.9,
        )
        
        # Draw solid boundary as a diagonal segment followed by a horizontal segment
        # Anchor: from (rho=6, y=1000) to (rho=9, y=5000), then horizontal to rightmost.
        def _nearest_index(values, target):
            arr = np.array(values, dtype=float)
            return int(np.nanargmin(np.abs(arr - target)))

        x_start_idx = _nearest_index(x_label_list, 6)
        x_diag_end_idx = _nearest_index(x_label_list, 9)
        y_start_idx = _nearest_index(y_label_list, 1000)
        y_end_idx = _nearest_index(y_label_list, 5000)

        # Draw diagonal segment
        ax.plot([x_start_idx, x_diag_end_idx], [y_start_idx, y_end_idx],
                color='white', linewidth=2.5, linestyle='solid', alpha=0.9)

        # Draw horizontal segment to rightmost
        ax.plot([x_diag_end_idx, len(x_label_list) - 1], [y_end_idx, y_end_idx],
                color='white', linewidth=2.5, linestyle='solid', alpha=0.9)
    
    # Draw regime labels
    if regime_overlay:
        for regime_id, (x_pos, y_pos) in regime_overlay.get("labels", {}).items():
            name = REGIME_NAMES.get(regime_id)
            if name:
                txt = ax.text(x_pos, y_pos, name, ha='center', va='center', **REGIME_LABEL_STYLE)
                txt.set_path_effects(TEXT_PATH_EFFECTS)
    
    os.makedirs(output_dir, exist_ok=True)
    filename = f"{optimizer_name.lower()}_vs_lbfgs_end_{metric_name}_improvement.pdf"
    plt.tight_layout()
    plt.savefig(f'{output_dir}/{filename}', bbox_inches='tight')
    print(f"  Saved: {filename}")
    plt.close()


def main():
    print("="*60)
    print("Generating Improvement Plots: NNCG vs L-BFGS End Baseline")
    print("For NEW REACTION PDE DATA (with adaptive boundaries)")
    print("="*60)
    
    lbfgs_file = Path('reaction_lbfgs_end_new.json')
    nncg_file = Path('reaction_nncg_final_new.json')
    
    if not lbfgs_file.exists():
        print(f"\nError: Missing {lbfgs_file}")
        print("Run: python extract_reaction_lbfgs_end.py parsed_results_reaction_new.json reaction_lbfgs_end_new.json")
        return
    
    if not nncg_file.exists():
        print(f"\nError: Missing {nncg_file}")
        print("Run: python extract_reaction_nncg_final.py parsed_results_reaction_new.json reaction_nncg_final_new.json")
        return
    
    print(f"\nLoading L-BFGS end data from: {lbfgs_file}")
    with open(lbfgs_file, 'r') as f:
        lbfgs_data = json.load(f)
    
    print(f"Loading NNCG end data from: {nncg_file}")
    with open(nncg_file, 'r') as f:
        nncg_data = json.load(f)
    
    x_axis = lbfgs_data['x_axis']
    y_axis = lbfgs_data['y_axis']
    regime_overlay = build_regime_labels((len(y_axis), len(x_axis)))
    
    # Load NNCG data for adaptive boundaries (boundaries should reflect NNCG performance)
    nncg_train_loss = np.array(nncg_data['data_matrices']['loss'])
    nncg_test_error = np.array(nncg_data['data_matrices']['test_l2'])
    
    optimizer_name = "NNCG"
    print(f"\nProcessing {optimizer_name}...")
    
    # Training Loss comparison
    if 'data_matrices' in lbfgs_data and 'loss' in lbfgs_data['data_matrices']:
        print(f"  Training Loss:")
        lbfgs_loss_matrix = np.array(lbfgs_data['data_matrices']['loss'])
        nncg_loss_matrix = np.array(nncg_data['data_matrices']['loss'])
        
        if lbfgs_loss_matrix.shape != nncg_loss_matrix.shape:
            print(f"  Warning: Shape mismatch for Training Loss")
        else:
            loss_improvement_matrix = calculate_improvement(lbfgs_loss_matrix, nncg_loss_matrix)
            vmin, vmax = get_robust_bounds(loss_improvement_matrix, cap_at=200)
            
            valid_improvements = loss_improvement_matrix[~np.isnan(loss_improvement_matrix)]
            if len(valid_improvements) > 0:
                print(f"    Mean improvement: {np.mean(valid_improvements):.2f}%")
                print(f"    Median improvement: {np.median(valid_improvements):.2f}%")
                print(f"    Cells improved: {np.sum(valid_improvements > 0)}/{len(valid_improvements)}")
                print(f"    Color range: [{vmin:.2f}, {vmax:.2f}]")
            
            plot_improvement_heatmap(
                loss_improvement_matrix, x_axis, y_axis,
                optimizer_name, 'training_loss', 'Training Loss',
                vmin=vmin, vmax=vmax, regime_overlay=regime_overlay,
                nncg_matrix=nncg_loss_matrix, lbfgs_matrix=lbfgs_loss_matrix,
                train_loss_data=nncg_train_loss, test_error_data=nncg_test_error
            )
    
    # Test Error comparison
    if 'data_matrices' in lbfgs_data and 'test_l2' in lbfgs_data['data_matrices']:
        print(f"  Test Error:")
        lbfgs_test_matrix = np.array(lbfgs_data['data_matrices']['test_l2'])
        nncg_test_matrix = np.array(nncg_data['data_matrices']['test_l2'])
        
        if lbfgs_test_matrix.shape != nncg_test_matrix.shape:
            print(f"  Warning: Shape mismatch for Test Error")
        else:
            test_improvement_matrix = calculate_improvement(lbfgs_test_matrix, nncg_test_matrix)
            vmin, vmax = get_robust_bounds(test_improvement_matrix, cap_at=200)
            
            valid_improvements = test_improvement_matrix[~np.isnan(test_improvement_matrix)]
            if len(valid_improvements) > 0:
                print(f"    Mean improvement: {np.mean(valid_improvements):.2f}%")
                print(f"    Median improvement: {np.median(valid_improvements):.2f}%")
                print(f"    Cells improved: {np.sum(valid_improvements > 0)}/{len(valid_improvements)}")
                print(f"    Color range: [{vmin:.2f}, {vmax:.2f}]")
            
            plot_improvement_heatmap(
                test_improvement_matrix, x_axis, y_axis,
                optimizer_name, 'test_error', 'Test Error',
                vmin=vmin, vmax=vmax, regime_overlay=regime_overlay,
                nncg_matrix=nncg_test_matrix, lbfgs_matrix=lbfgs_test_matrix,
                train_loss_data=nncg_train_loss, test_error_data=nncg_test_error
            )
    
    print("\n" + "="*60)
    print("All improvement plots generated!")
    print("Saved to: ./data/2d_plots/reaction/nncg_vs_lbfgs_improvements_new/")
    print("="*60)


if __name__ == '__main__':
    main()
