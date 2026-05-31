"""
visualize_phaseplot_v2.py
=========================
Phase-plot visualization for the convection PINN sweep.

Two sweep modes
---------------
numres : beta (x-axis) × numres (y-axis), fixed width=50 depth=4
arch   : width (x-axis) × depth (y-axis), for each of 3 fixed beta values

Five metrics
------------
training_loss          : final training loss
test_error             : test L2 relative error
max_hessian_eigenvalue : top Hessian eigenvalue after training
k                      : ZD dominant subspace dimension
avg_cross_overlap      : average off-diagonal cross-component Hessian subspace overlap

For each metric × sweep_mode (× beta for arch mode), a 1×3 panel PDF is produced
with one heatmap per optimizer (SGD / Adam / LBFGS).

Output
------
output/phase_plot_v2/numres/{metric}.pdf
output/phase_plot_v2/arch/beta{B}/{metric}.pdf

Usage
-----
python visualize_phaseplot_v2.py --mode numres
python visualize_phaseplot_v2.py --mode arch
python visualize_phaseplot_v2.py --mode all
python visualize_phaseplot_v2.py --mode numres --show_values 1
"""

import argparse
import os
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import FormatStrFormatter

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
OPT_LIST   = ['sgd', 'adam', 'lbfgs']
OPT_LABELS = {'sgd': 'SGD', 'adam': 'Adam', 'lbfgs': 'L-BFGS'}
SEEDS      = [0, 1, 2]

NUMRES_BETA_LIST  = [10, 20, 30, 50, 70]
NUMRES_NF_LIST    = [100, 500, 1000, 2000, 5000, 10000]
NUMRES_FIXED_W    = 50
NUMRES_FIXED_D    = 4

ARCH_BETA_LIST    = [10, 30, 50]
ARCH_WIDTH_LIST   = [10, 50, 100, 200]
ARCH_DEPTH_LIST   = [2, 4, 6, 8]
ARCH_FIXED_NUMRES = 10000

METRICS = [
    ('training_loss',          'Training Loss'),
    ('test_error',             'Test L2 Relative Error'),
    ('max_hessian_eigenvalue', 'Max Hessian Eigenvalue'),
    ('k',                      'ZD Subspace Dim (k)'),
    ('avg_cross_overlap',      'Avg Cross-Component Overlap'),
]

# ---------------------------------------------------------------------------
# Path helpers
# ---------------------------------------------------------------------------

def numres_folder(opt, beta, numres):
    return os.path.join(
        f'output/{opt}',
        f'system_convection',
        f'N_f_{numres}',
        f'beta_{float(beta)}',
        'set_0', 'none'
    )


def arch_folder(opt, beta, width, depth):
    return os.path.join(
        f'output/{opt}/w{width}_d{depth}',
        f'system_convection',
        f'N_f_{ARCH_FIXED_NUMRES}',
        f'beta_{float(beta)}',
        'set_0', 'none'
    )


# ---------------------------------------------------------------------------
# Metric extraction from base_metrics.npy
# ---------------------------------------------------------------------------

def load_metrics(folder):
    path = os.path.join(folder, 'base_metrics.npy')
    if not os.path.exists(path):
        return None
    try:
        return np.load(path, allow_pickle=True).item()
    except Exception:
        return None


def extract_metric(m, metric_key):
    """Extract a scalar from the metrics dict; returns np.nan on failure."""
    if m is None:
        return np.nan
    try:
        if metric_key == 'training_loss':
            return float(np.nanmean(m['loss']))
        elif metric_key == 'test_error':
            return float(np.nanmean(m['test/l2re']))
        elif metric_key == 'max_hessian_eigenvalue':
            v = m.get('hessian_top_eigenvalue', [])
            return float(np.nanmean(v)) if len(v) > 0 else np.nan
        elif metric_key == 'k':
            v = m.get('k', np.nan)
            return float(v) if v != -1 else np.nan
        elif metric_key == 'avg_cross_overlap':
            v = m.get('avg_cross_overlap', np.nan)
            return float(v)
        else:
            return np.nan
    except Exception:
        return np.nan


def agg_seeds(folder_fn, metric_key, seed_args):
    """Average metric over seeds; seed_args is a list of kwargs for folder_fn."""
    vals = []
    for kw in seed_args:
        for seed in SEEDS:
            folder = folder_fn(seed=seed, **kw)
            m = load_metrics(folder)
            vals.append(extract_metric(m, metric_key))
    arr = np.array(vals, dtype=float)
    return float(np.nanmean(arr)) if not np.all(np.isnan(arr)) else np.nan


# We need per-seed folders; redefine helpers to accept seed (unused for path,
# seeds are separate runs saved under the same folder via base_metrics.npy
# append mechanism — each seed appends one entry to the lists).
# Actually, each seed run writes to the SAME folder and appends to base_metrics.npy.
# So we load the folder once and take the mean of however many entries are there.

def get_cell_value(folder, metric_key):
    """Load base_metrics.npy and average over all seed entries present."""
    m = load_metrics(folder)
    if m is None:
        return np.nan
    return extract_metric(m, metric_key)


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
TICKS_FS  = 18
LABEL_FS  = 22
TITLE_FS  = 20
CBAR_FS   = 16


def _build_cmap_kwargs(data_flat, metric_key):
    finite = data_flat[np.isfinite(data_flat)]
    if len(finite) == 0:
        return {}
    vmin, vmax = float(np.nanmin(finite)), float(np.nanmax(finite))
    if vmin == vmax:
        vmin -= 1e-8; vmax += 1e-8
    return {'vmin': vmin, 'vmax': vmax}


def plot_panel(grid_list, x_labels, y_labels, metric_key, metric_title,
               x_axis_label, y_axis_label,
               save_path, show_values=False):
    """
    grid_list : list of 3 2D np.ndarrays (one per optimizer), shape [ny, nx]
    """
    n_opts = len(OPT_LIST)
    fig, axes = plt.subplots(1, n_opts, figsize=(8 * n_opts, 6),
                             constrained_layout=True)
    if n_opts == 1:
        axes = [axes]

    all_vals = np.concatenate([g.ravel() for g in grid_list])
    ckw = _build_cmap_kwargs(all_vals, metric_key)

    ims = []
    for ax, grid, opt in zip(axes, grid_list, OPT_LIST):
        im = ax.imshow(grid, aspect='auto', cmap='viridis_r', origin='lower', **ckw)
        ims.append(im)

        ax.set_xticks(np.arange(len(x_labels)))
        ax.set_xticklabels([str(v) for v in x_labels], fontsize=TICKS_FS)
        ax.set_yticks(np.arange(len(y_labels)))
        ax.set_yticklabels([str(v) for v in y_labels], fontsize=TICKS_FS)
        ax.set_xlabel(x_axis_label, fontsize=LABEL_FS)
        ax.set_ylabel(y_axis_label, fontsize=LABEL_FS)
        ax.set_title(OPT_LABELS[opt], fontsize=TITLE_FS)

        if show_values:
            for i in range(len(y_labels)):
                for j in range(len(x_labels)):
                    val = grid[i, j]
                    if np.isfinite(val):
                        ax.text(j, i, f'{val:.2e}', ha='center', va='center',
                                color='white', fontsize=11,
                                bbox=dict(boxstyle='round,pad=0.1',
                                          fc='black', alpha=0.3, lw=0))

    # shared colorbar on the right
    cbar = fig.colorbar(ims[-1], ax=axes, shrink=0.8)
    cbar.ax.tick_params(labelsize=CBAR_FS)
    cbar.ax.yaxis.set_major_formatter(FormatStrFormatter('%.3g'))
    cbar.set_label(metric_title, fontsize=LABEL_FS)

    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    fig.savefig(save_path, bbox_inches='tight', dpi=150)
    plt.close(fig)

    # also save data as JSON for later inspection
    json_path = save_path.replace('.pdf', '.json')
    json_data = {
        'metric': metric_key,
        'metric_title': metric_title,
        'x_labels': list(x_labels),
        'y_labels': list(y_labels),
        'x_axis_label': x_axis_label,
        'y_axis_label': y_axis_label,
        'grids': {opt: grid.tolist() for opt, grid in zip(OPT_LIST, grid_list)},
    }
    with open(json_path, 'w') as f:
        json.dump(json_data, f, indent=2)
    print(f'  saved -> {save_path}')


# ---------------------------------------------------------------------------
# numres sweep plots
# ---------------------------------------------------------------------------

def plot_numres_sweep(show_values=False):
    print('\n=== numres sweep ===')
    x_labels = NUMRES_BETA_LIST   # x-axis: beta
    y_labels = NUMRES_NF_LIST     # y-axis: Nf

    for metric_key, metric_title in METRICS:
        grids = []
        for opt in OPT_LIST:
            grid = np.full((len(y_labels), len(x_labels)), np.nan)
            for j, beta in enumerate(x_labels):
                for i, nf in enumerate(y_labels):
                    folder = numres_folder(opt, beta, nf)
                    grid[i, j] = get_cell_value(folder, metric_key)
            grids.append(grid)

        save_path = f'output/phase_plot_v2/numres/{metric_key}.pdf'
        plot_panel(grids, x_labels, y_labels, metric_key, metric_title,
                   x_axis_label=r'$\beta$',
                   y_axis_label=r'$N_f$ (residual points)',
                   save_path=save_path,
                   show_values=show_values)


# ---------------------------------------------------------------------------
# arch sweep plots
# ---------------------------------------------------------------------------

def plot_arch_sweep(show_values=False):
    print('\n=== arch sweep ===')
    x_labels = ARCH_WIDTH_LIST    # x-axis: width
    y_labels = ARCH_DEPTH_LIST    # y-axis: depth

    for beta in ARCH_BETA_LIST:
        print(f'  beta={beta}')
        for metric_key, metric_title in METRICS:
            grids = []
            for opt in OPT_LIST:
                grid = np.full((len(y_labels), len(x_labels)), np.nan)
                for j, w in enumerate(x_labels):
                    for i, d in enumerate(y_labels):
                        folder = arch_folder(opt, beta, w, d)
                        grid[i, j] = get_cell_value(folder, metric_key)
                grids.append(grid)

            save_path = f'output/phase_plot_v2/arch/beta{beta}/{metric_key}.pdf'
            plot_panel(grids, x_labels, y_labels, metric_key, metric_title,
                       x_axis_label='Width',
                       y_axis_label='Depth',
                       save_path=save_path,
                       show_values=show_values)


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', type=str, default='all',
                        choices=['numres', 'arch', 'all'],
                        help='Which sweep mode to visualize')
    parser.add_argument('--show_values', type=int, default=0,
                        help='Overlay numeric values on cells (1=yes)')
    args = parser.parse_args()

    show_values = bool(args.show_values)

    if args.mode in ('numres', 'all'):
        plot_numres_sweep(show_values=show_values)
    if args.mode in ('arch', 'all'):
        plot_arch_sweep(show_values=show_values)

    print('\nDone. PDFs saved under output/phase_plot_v2/')
