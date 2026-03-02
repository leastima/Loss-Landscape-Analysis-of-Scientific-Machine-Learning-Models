#!/usr/bin/env python3
"""
Plot all 4 NNCG comparison heatmaps:
1. LBFGS Training Loss (After Adam+LBFGS, before NNCG)
2. NNCG Training Loss (After full Adam+LBFGS+NNCG)
3. LBFGS Test Error (After Adam+LBFGS, before NNCG)
4. NNCG Test Error (After full Adam+LBFGS+NNCG)
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib as mpl
import numpy as np
import os

from mpl_toolkits.axes_grid1 import make_axes_locatable
from matplotlib.colors import LinearSegmentedColormap


def truncated_cmap(cmap_name, minval=0.0, maxval=1.0, n=256):
    """Return a copy of cmap_name trimmed to [minval, maxval] to soften extremes."""
    cmap = plt.get_cmap(cmap_name)
    colors = cmap(np.linspace(minval, maxval, n))
    return LinearSegmentedColormap.from_list(f"{cmap_name}_trunc", colors)


def vminmax(metric, phase):
    """Return color scale bounds for known metric/phase combos."""
    vmin = vmax = None
    
    metric = (metric or "").lower()
    phase = (phase or "").lower()
    
    if "training_loss" in metric:
        vmin, vmax = 0, 0.025
    elif "test_error" in metric or "test_l2" in metric:
        vmin, vmax = 0, 2
    
    return vmin, vmax


def plot_2Dphase_optimizer(phase2D, x_label_list, y_label_list, title, optimizer_name, metric_name):
    """Plot 2D heatmap for optimizer comparison data."""
    x_label_list = [int(x) if x >= 1 else x for x in x_label_list]
    
    fig, ax = plt.subplots(1, 1, figsize=(5, 4))
    X, Y = np.meshgrid(np.arange(len(x_label_list)), np.arange(len(y_label_list)))
    
    vmin, vmax = vminmax(metric_name, optimizer_name)
    color_kwargs = {"shading": 'auto', "rasterized": True}
    
    if vmin is not None:
        color_kwargs["vmin"] = vmin
    if vmax is not None:
        color_kwargs["vmax"] = vmax
    
    soft_seismic = truncated_cmap("viridis_r", minval=0.0, maxval=0.8)
    pos = ax.pcolormesh(X, Y, phase2D, cmap=soft_seismic, **color_kwargs)
    
    ax.set_aspect('equal', adjustable='box')
    ax.set_xticks(np.arange(len(x_label_list)))
    ax.set_xticklabels([str(x) for x in x_label_list], fontsize=10)
    ax.set_yticks(np.arange(len(y_label_list)))
    ax.set_yticklabels([str(y) for y in y_label_list], fontsize=10)
    
    ax.set_xlabel(r'$\beta$', fontsize=16)
    ax.set_ylabel('Collocation Points', fontsize=16)
    ax.set_title(title, fontsize=16)
    
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.15)
    cbar = plt.colorbar(pos, cax=cax)
    cbar.ax.tick_params(labelsize=10)
    
    def format_tick(x, p):
        abs_x = abs(x)
        if abs_x < 1:
            return f'{x:.3f}'
        elif abs_x < 10:
            return f'{x:.2f}'
        elif abs_x < 100:
            return f'{x:.1f}'
        else:
            return f'{x:.0f}'
    
    cbar.ax.yaxis.set_major_formatter(plt.FuncFormatter(format_tick))
    
    save_dir = './data/2d_plots/convection'
    os.makedirs(save_dir, exist_ok=True)
    
    filename = f"{optimizer_name.lower()}_{metric_name}.pdf"
    
    plt.tight_layout()
    plt.savefig(f'{save_dir}/{filename}', bbox_inches='tight')
    print(f"    Saved: {filename}")
    plt.close()


def plot_single_file(json_file, output_prefix):
    """Plot a single JSON file."""
    print(f"\nProcessing: {json_file}")
    
    with open(json_file, 'r') as f:
        data = json.load(f)
    
    for optimizer_data in data['optimizers']:
        optimizer_name = optimizer_data['optimizer']
        print(f"  Optimizer: {optimizer_name}")
        
        for dataset in optimizer_data['datasets']:
            title = dataset['title']
            x_axis = dataset['x_axis']
            y_axis = dataset['y_axis']
            data_matrix = np.array(dataset['data_matrix'])
            
            # Determine metric name from file
            metric_name = output_prefix
            
            # Clean up title
            if "After LBFGS" in title:
                title_clean = f"Phase 1: After Adam+LBFGS"
            elif "Final" in title:
                title_clean = f"Phase 2: After NNCG"
            else:
                title_clean = title.replace(optimizer_name, '').replace('CONVECTION -', '').strip()
            
            # Add metric to title
            if 'training_loss' in metric_name:
                title_clean += " (Training Loss)"
            elif 'test_error' in metric_name:
                title_clean += " (Test L2 Error)"
            
            print(f"    Plotting: {title_clean}")
            
            plot_2Dphase_optimizer(
                data_matrix, x_axis, y_axis, 
                title_clean, output_prefix, metric_name
            )
    
    print(f"  ✓ Completed {output_prefix}")


def main():
    # Define the 4 files to process
    data_dir = Path(__file__).parent / 'data' / 'xiaokun'
    
    files_to_plot = [
        (data_dir / 'lbfgs_training_loss.json', 'lbfgs_training_loss'),
        (data_dir / 'nncg_training_loss.json', 'nncg_training_loss'),
        (data_dir / 'lbfgs_test_error.json', 'lbfgs_test_error'),
        (data_dir / 'nncg_test_error.json', 'nncg_test_error'),
    ]
    
    print("="*80)
    print("Plotting all 4 NNCG comparison heatmaps")
    print("="*80)
    
    for json_file, output_prefix in files_to_plot:
        if not json_file.exists():
            print(f"Warning: {json_file} not found, skipping")
            continue
        
        plot_single_file(json_file, output_prefix)
    
    print("\n" + "="*80)
    print("All plots generated!")
    print("="*80)
    print("\nOutput location: data/2d_plots/convection/")
    print("Files:")
    print("  - lbfgs_training_loss_training_loss.pdf")
    print("  - nncg_training_loss_training_loss.pdf")
    print("  - lbfgs_test_error_test_error.pdf")
    print("  - nncg_test_error_test_error.pdf")
    print()


if __name__ == '__main__':
    main()
