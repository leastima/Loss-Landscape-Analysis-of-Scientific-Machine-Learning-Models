#!/usr/bin/env python3
"""
Plot Hessian spectral density for all loss components (total, res, bc, ic).

Reads density_data.npz from an experiment folder. Each component has
  eigen_<comp>, weight_<comp>  (Lanczos spectrum over multiple runs).

Usage:
  python plot_hessian_density.py --folder output/system_convection/N_f_10000/beta_50.0/set_15/none
  python plot_hessian_density.py --folder ... --out_dir output/stratification
  python plot_hessian_density.py --folder ... --compute   # compute density from model if npz missing or old format
"""

import argparse
import json
import os
import re
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

COMP_NAMES  = ['total', 'res', 'bc', 'ic']
COMP_LABELS = ['Total', 'PDE', 'BC', 'IC']
COMP_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']


def load_density_data(folder):
    """Load density_data.npz; return dict with eigen_* and weight_* per component."""
    path = os.path.join(folder, 'density_data.npz')
    if not os.path.exists(path):
        return None
    data = dict(np.load(path, allow_pickle=True))
    # Support both old format (eigen, weight) and new (eigen_total, weight_total, ...)
    result = {}
    for c in COMP_NAMES:
        ek, wk = f'eigen_{c}', f'weight_{c}'
        if ek in data and wk in data:
            e = np.asarray(data[ek]).flatten()
            if np.iscomplexobj(e):
                e = e.real
            result[c] = (e, np.asarray(data[wk]).flatten())
    if result:
        return result
    # Old single-component format
    if 'eigen' in data and 'weight' in data:
        e = np.concatenate([np.asarray(r).flatten() for r in data['eigen']])
        w = np.concatenate([np.asarray(r).flatten() for r in data['weight']])
        if np.iscomplexobj(e):
            e = e.real
        result['total'] = (e, w)
        return result
    return None


def plot_spectral_density(ax, eigen, weight, label, color, bins=80):
    """
    Weighted histogram: x = eigenvalue, y = density (weight sum per bin).
    Use symlog for x if range spans both signs or many orders.
    """
    e = np.asarray(eigen).flatten()
    if np.iscomplexobj(e):
        e = e.real
    w = np.asarray(weight).flatten()
    if len(e) != len(w) or len(e) == 0:
        ax.set_visible(False)
        return
    # Normalize weights to sum to 1
    w = w / (np.sum(w) + 1e-30)
    # Remove nans/infs
    mask = np.isfinite(e) & np.isfinite(w)
    e, w = e[mask], w[mask]
    if len(e) == 0:
        ax.set_visible(False)
        return

    # Bins: use symlog-like bins if range is huge or crosses zero
    emin, emax = np.nanmin(e), np.nanmax(e)
    if emin <= 0 and emax > 0:
        # Symmetric log: use linear around 0, log elsewhere
        neg = e[e < 0]; pos = e[e > 0]
        n_neg = max(1, len(neg)); n_pos = max(1, len(pos))
        bins_neg = np.linspace(emin, 0, n_neg + 1) if n_neg else []
        bins_pos = np.linspace(0, emax, n_pos + 1) if n_pos else []
        # Simpler: just use more bins linearly
        bins_arr = np.linspace(emin, emax, bins + 1)
    else:
        bins_arr = np.linspace(emin, emax, bins + 1)

    hist, bin_edges = np.histogram(e, bins=bins_arr, weights=w)
    bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
    width = np.diff(bin_edges)
    ax.bar(bin_centers, hist, width=width * 0.9, color=color, alpha=0.8, edgecolor='none')
    ax.set_ylabel('Density', fontsize=9)
    ax.set_xlabel('Eigenvalue', fontsize=9)
    ax.set_title(label, fontsize=10)
    ax.tick_params(labelsize=7)
    if np.any(e != 0) and (np.abs(emin) > 1e2 or np.abs(emax) > 1e2 or (emin < 0 and emax > 0)):
        ax.set_xscale('symlog', linthresh=np.maximum(np.abs(emin), np.abs(emax)) * 1e-4)
    ax.axvline(0, color='black', linewidth=0.5, alpha=0.5)
    ax.grid(True, which='both', alpha=0.2)


def parse_folder(folder):
    """Parse experiment folder path to get pde, num_res, set_idx, pde_params."""
    folder = folder.rstrip('/')
    parts = folder.split(os.sep)
    out = {}
    for i, p in enumerate(parts):
        if p.startswith('system_') and i + 4 < len(parts):
            out['pde'] = p.replace('system_', '')
        if p.startswith('N_f_'):
            out['num_res'] = int(p.split('_')[-1])
        if p.startswith('set_'):
            out['set_idx'] = int(p.split('_')[-1])
        if p.startswith('beta_'):
            out['pde_params'] = {'beta': float(re.sub(r'\.0$', '', p.replace('beta_', '')))}
        if p.startswith('rho_'):
            out['pde_params'] = {'rho': float(re.sub(r'\.0$', '', p.replace('rho_', '')))}
    return out if out.get('pde') and 'pde_params' in out else None


def compute_density_and_save(folder, num_iter=100, num_run=10):
    """Load model + data from folder, compute 4-component density, save npz."""
    from src.train_utils import get_pde, get_data, set_random_seed
    from src.pyhessian import hessian
    from src.models import PINN
    from src.train_utils import predict  # same predict as in train

    parsed = parse_folder(folder)
    if not parsed:
        print('Could not parse folder path for pde/params.')
        return None
    pde, num_res = parsed['pde'], parsed['num_res']
    set_idx = parsed.get('set_idx', 15)
    pde_params = parsed['pde_params']
    set_random_seed(0)
    device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

    x_range, t_range, loss_func, _, _ = get_pde(pde, json.dumps(pde_params), 'mse')
    n_x, n_t = 257, 101
    x, t, _ = get_data(x_range, t_range, n_x, n_t, random=True, num_res_samples=num_res, device=device)
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(device)
    for ckpt in ['seed_0.pt', 'model_after.pt', 'seed_0.pt']:
        cpath = os.path.join(folder, ckpt)
        if os.path.exists(cpath):
            model.load_state_dict(torch.load(cpath, map_location=device))
            break
    else:
        print(f'No model checkpoint found in {folder}.')
        return None
    model.eval()

    density_save = {}
    for comp_name, loss_comp in [('total', None), ('res', 'res'), ('bc', 'bc'), ('ic', 'ic')]:
        print(f'  Computing density for {comp_name} ...')
        h = hessian(model, predict, loss_func, data=(x, t), loss_comp=loss_comp, device=device)
        eigen_list_full, weight_list_full = h.density(num_iter=num_iter, num_run=num_run)
        e = np.concatenate([np.asarray(r).flatten() for r in eigen_list_full])
        w = np.concatenate([np.asarray(r).flatten() for r in weight_list_full])
        if np.iscomplexobj(e):
            e = e.real
        density_save[f'eigen_{comp_name}'] = e
        density_save[f'weight_{comp_name}'] = w
    npz_path = os.path.join(folder, 'density_data.npz')
    np.savez(npz_path, **density_save)
    print(f'Saved {npz_path}')
    return load_density_data(folder)


def main():
    parser = argparse.ArgumentParser(description='Plot Hessian spectral density for all loss components')
    parser.add_argument('--folder', type=str, required=True,
                        help='Experiment folder containing density_data.npz')
    parser.add_argument('--out_dir', type=str, default=None,
                        help='Output directory for PDF (default: same as folder)')
    parser.add_argument('--bins', type=int, default=80, help='Number of histogram bins')
    parser.add_argument('--compute', action='store_true',
                        help='Compute density from loaded model if npz missing or only has total')
    parser.add_argument('--num_iter', type=int, default=100, help='Lanczos iterations per run (when --compute)')
    parser.add_argument('--num_run', type=int, default=10, help='Number of Lanczos runs (when --compute)')
    args = parser.parse_args()

    folder = args.folder.rstrip('/')
    data = load_density_data(folder)
    if data is None or (args.compute and len(data) < 4):
        if args.compute:
            data = compute_density_and_save(folder, num_iter=args.num_iter, num_run=args.num_run)
        if data is None:
            print(f'No density_data.npz found in {folder}, or missing eigen_*/weight_* keys.')
            print('Re-run training or use --compute to compute from model.')
            return

    out_dir = args.out_dir or folder
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()
    for i, (name, label, color) in enumerate(zip(COMP_NAMES, COMP_LABELS, COMP_COLORS)):
        if name not in data:
            axes[i].set_visible(False)
            continue
        eigen, weight = data[name]
        plot_spectral_density(axes[i], eigen, weight, label, color, bins=args.bins)

    fig.suptitle('Hessian Spectral Density (Lanczos)\n' + os.path.basename(folder), fontsize=11)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out_path = os.path.join(out_dir, 'hessian_density_all_components.pdf')
    fig.savefig(out_path, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out_path}')


if __name__ == '__main__':
    main()
