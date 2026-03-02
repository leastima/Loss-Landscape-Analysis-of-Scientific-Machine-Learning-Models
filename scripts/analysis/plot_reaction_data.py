#!/usr/bin/env python3
"""
Plot reaction experiment data from JSON file.
Compatible with both single-metric and multi-metric formats.
"""

import json
import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import os

from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.ticker import FuncFormatter


def truncated_cmap(cmap_name, minval=0.0, maxval=1.0, n=256):
    """Return a copy of cmap_name trimmed to [minval, maxval] to soften extremes."""
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(np.linspace(minval, maxval, n))
    return LinearSegmentedColormap.from_list(f"{cmap_name}_trunc", colors)


def vminmax_reaction(metric):
    """Return color scale bounds for reaction PDE metrics."""
    vmin = vmax = None
    
    metric = (metric or "").lower()
    
    if "loss" in metric and "train" not in metric and "test" not in metric:
        # Total loss
        vmin, vmax = 0, 0.25
    elif "training_loss" in metric or "train" in metric:
        vmin, vmax = 0, 1.0
    elif "test_error" in metric or "test_l2" in metric or "test" in metric:
        vmin, vmax = 0, 1.2
    
    return vmin, vmax


def plot_2d_reaction(phase2d, x_label_list, y_label_list, title, metric_name, output_dir):
    """Plot 2D heatmap for reaction data."""
    
    # Convert x_labels to integers if they're close to integers
    x_label_list = [int(x) if isinstance(x, (int, float)) and x >= 1 else x for x in x_label_list]
    
    # Treat missing values as masked so they show up as empty cells
    phase2d = np.ma.masked_invalid(np.array(phase2d, dtype=float))
    
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    
    X, Y = np.meshgrid(np.arange(len(x_label_list)), np.arange(len(y_label_list)))
    
    vmin, vmax = vminmax_reaction(metric_name)
    color_kwargs = {"shading": 'auto', "rasterized": True}
    
    if vmin is not None:
        color_kwargs["vmin"] = vmin
    if vmax is not None:
        color_kwargs["vmax"] = vmax
    
    # Use viridis_r for most metrics (lower is better)
    soft_cmap = truncated_cmap("viridis_r", minval=0.0, maxval=0.8)
    pos = ax.pcolormesh(X, Y, phase2d, cmap=soft_cmap, **color_kwargs)
    
    # Make each cell square
    ax.set_aspect("equal", adjustable="box")
    
    ax.set_xticks(np.arange(len(x_label_list)))
    ax.set_xticklabels([str(x) for x in x_label_list], fontsize=10)
    
    ax.set_yticks(np.arange(len(y_label_list)))
    ax.set_yticklabels([str(y) for y in y_label_list], fontsize=10)
    
    ax.set_xlabel(r"$\rho$ (Reaction Rate)", fontsize=16)
    ax.set_ylabel("Collocation Points", fontsize=16)
    ax.set_title(title, fontsize=16)
    
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.15)
    cbar = plt.colorbar(pos, cax=cax)
    cbar.ax.tick_params(labelsize=10)
    
    def format_tick(x, _):
        abs_x = abs(x)
        if abs_x < 1:
            return f"{x:.3f}"
        if abs_x < 10:
            return f"{x:.2f}"
        if abs_x < 100:
            return f"{x:.1f}"
        return f"{x:.0f}"
    
    cbar.ax.yaxis.set_major_formatter(FuncFormatter(format_tick))
    
    plt.tight_layout()
    
    # Save figure
    os.makedirs(output_dir, exist_ok=True)
    clean_filename = title.lower().replace(" ", "_").replace("(", "").replace(")", "").replace("-", "_")
    output_path = os.path.join(output_dir, f"{clean_filename}.pdf")
    plt.savefig(output_path, bbox_inches='tight')
    print(f"  Saved: {output_path}")
    plt.close(fig)


def print_data_summary(data):
    """Print a summary of the data."""
    print("\n" + "="*80)
    print("DATA SUMMARY")
    print("="*80)
    print(f"Title: {data.get('title', 'N/A')}")
    print(f"PDE Type: {data.get('pde_type', 'N/A')}")
    print(f"Optimizer: {data.get('optimizer', 'N/A')}")
    print(f"X-axis ({data.get('pde_param_name', 'param')}): {data.get('x_axis', [])}")
    print(f"Y-axis (Collocation Points): {data.get('y_axis', [])}")
    
    # Check if it's multi-metric format
    if 'data_matrices' in data:
        print(f"\nFormat: Multi-metric (data_matrices)")
        print(f"Available metrics: {list(data['data_matrices'].keys())}")
        for metric_name, matrix in data['data_matrices'].items():
            data_matrix = np.array(matrix, dtype=float)
            print(f"\n  {metric_name}:")
            print(f"    Shape: {data_matrix.shape}")
            print(f"    Valid values: {np.sum(~np.isnan(data_matrix))} / {data_matrix.size}")
            print(f"    Missing values: {np.sum(np.isnan(data_matrix))}")
            print(f"    Data range: [{np.nanmin(data_matrix):.6e}, {np.nanmax(data_matrix):.6e}]")
    else:
        print(f"\nFormat: Single metric (data_matrix)")
        print(f"Metric: {data.get('metric', 'N/A')}")
        data_matrix = np.array(data.get('data_matrix', []), dtype=float)
        print(f"Data matrix shape: {data_matrix.shape}")
        print(f"Valid values: {np.sum(~np.isnan(data_matrix))} / {data_matrix.size}")
        print(f"Missing values: {np.sum(np.isnan(data_matrix))}")
        print(f"Data range: [{np.nanmin(data_matrix):.6f}, {np.nanmax(data_matrix):.6f}]")
    print("="*80 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Plot reaction experiment data from JSON file.")
    parser.add_argument("json_file", type=str, help="Path to the JSON data file")
    parser.add_argument("--output-dir", type=str, default="./data/2d_plots/reaction",
                        help="Output directory for plots")
    parser.add_argument("--print-summary", action="store_true",
                        help="Print data summary before plotting")
    args = parser.parse_args()
    
    # Load the JSON file
    json_path = Path(args.json_file)
    if not json_path.exists():
        print(f"Error: File not found: {json_path}")
        return
    
    print(f"Loading: {json_path}")
    with open(json_path, 'r') as f:
        data = json.load(f)
    
    # Validate required fields
    required_fields = ['x_axis', 'y_axis']
    missing = [f for f in required_fields if f not in data]
    if missing:
        print(f"Error: Missing required fields: {missing}")
        return
    
    # Check if we have data_matrix or data_matrices
    has_single = 'data_matrix' in data
    has_multi = 'data_matrices' in data
    
    if not has_single and not has_multi:
        print("Error: Must have either 'data_matrix' or 'data_matrices'")
        return
    
    if args.print_summary:
        print_data_summary(data)
    
    # Extract data
    x_axis = data['x_axis']
    y_axis = data['y_axis']
    base_title = data.get('title', 'Reaction')
    
    # Plot based on format
    if has_multi:
        # Multiple metrics in data_matrices
        print(f"Plotting multiple metrics from: {json_path.name}")
        
        metric_titles = {
            'test_l2': 'Test L2 Error',
            'train_l2': 'Training L2 Error',
            'loss': 'Total Loss'
        }
        
        for metric_key, data_matrix in data['data_matrices'].items():
            metric_title = metric_titles.get(metric_key, metric_key.replace('_', ' ').title())
            title = f"{base_title} - {metric_title}"
            
            print(f"  Plotting: {metric_title}")
            plot_2d_reaction(
                data_matrix,
                x_axis,
                y_axis,
                title,
                metric_key,
                args.output_dir
            )
    else:
        # Single metric in data_matrix
        data_matrix = data['data_matrix']
        metric = data.get('metric', 'test_l2')
        title = base_title if base_title else 'Reaction Test Error'
        
        print(f"Plotting: {title}")
        plot_2d_reaction(
            data_matrix,
            x_axis,
            y_axis,
            title,
            metric,
            args.output_dir
        )
    
    print(f"\n✓ All plots saved to: {args.output_dir}/")


if __name__ == '__main__':
    main()
