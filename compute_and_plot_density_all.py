#!/usr/bin/env python3
"""
For each Convection Nf=10000 beta:
  1. Compute 4-component Hessian spectral density (if not yet saved)
  2. Plot a 4-row × 8-col grid:  Total / PDE / BC / IC  ×  each beta
     with top-50 spectrum (from eigenvectors_after.npz) overlaid as rug marks,
     and k* annotated.
"""

import json, os, sys, re
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── Config ──────────────────────────────────────────────────────────────────
BETAS       = [5, 10, 20, 30, 50, 75, 100, 150]
COMP_NAMES  = ['total', 'res', 'bc', 'ic']
COMP_LABELS = ['Total', 'PDE', 'BC', 'IC']
COMP_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
BASE        = 'output/system_convection/N_f_10000'
SEED        = 0
OUT_DIR     = 'output/stratification'
NUM_ITER    = 100
NUM_RUN     = 5        # 5 runs × 100 iter = 500 Rademacher samples per beta
BINS        = 120

os.makedirs(OUT_DIR, exist_ok=True)
sys.path.insert(0, '.')

from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed
from src.pyhessian import hessian
from src.train_utils import predict  # noqa: E402  (defined as module-level function)


# ── Helpers ──────────────────────────────────────────────────────────────────

def folder_for(beta):
    return f'{BASE}/beta_{beta}.0/set_15/none'


def has_4comp(folder):
    p = os.path.join(folder, 'density_data.npz')
    if not os.path.exists(p):
        return False
    d = np.load(p, allow_pickle=True)
    return all(f'eigen_{c}' in d for c in COMP_NAMES)


def load_density(folder):
    d = np.load(os.path.join(folder, 'density_data.npz'), allow_pickle=True)
    result = {}
    for c in COMP_NAMES:
        ek, wk = f'eigen_{c}', f'weight_{c}'
        if ek in d and wk in d:
            e = np.asarray(d[ek]).flatten()
            w = np.asarray(d[wk]).flatten()
            if np.iscomplexobj(e): e = e.real
            result[c] = (e, w)
    return result


def load_top50_eigenvalues(folder):
    """Load signed eigenvalues sorted by value descending from eigenvectors_after.npz."""
    p = os.path.join(folder, f'subspace_analysis_seed_{SEED}', 'eigenvectors_after.npz')
    if not os.path.exists(p):
        return {}
    d = np.load(p, allow_pickle=True)
    out = {}
    for c in COMP_NAMES:
        k = f'{c}_eigenvalues'
        if k in d:
            ev = np.asarray(d[k]).flatten()
            out[c] = np.sort(ev)[::-1]   # descending by value
    return out


def find_knee(ev_signed, min_ratio=3.0):
    """k* based on consecutive ratio of positive eigenvalues."""
    mag = ev_signed[ev_signed > 1e-15]
    if len(mag) < 3:
        return len(mag)
    ratios = mag[:-1] / (mag[1:] + 1e-30)
    above = np.where(ratios > min_ratio)[0]
    if len(above):
        return int(above[0]) + 1
    drops = np.log(mag[:-1] + 1e-30) - np.log(mag[1:] + 1e-30)
    return int(np.argmax(drops)) + 1


# ── Step 1: compute missing densities ────────────────────────────────────────

print('=== Step 1: compute 4-component densities ===')
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'

for beta in BETAS:
    folder = folder_for(beta)
    if has_4comp(folder):
        print(f'beta={beta}: density already exists, skipping.')
        continue
    print(f'beta={beta}: computing density ...')
    set_random_seed(0)
    # loss_func only depends on beta; rebuild each time
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': beta}), 'mse')
    x, t, _ = get_data(x_range, t_range, 257, 101,
                       random=True, num_res_samples=10000, device=device)
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(device)
    ckpt = os.path.join(folder, 'seed_0.pt')
    if not os.path.exists(ckpt):
        ckpt = os.path.join(folder, 'model_after.pt')
    if not os.path.exists(ckpt):
        print(f'  No checkpoint found, skip.')
        continue
    model.load_state_dict(torch.load(ckpt, map_location=device))
    model.eval()

    density_save = {}
    for comp_name, loss_comp in [('total', None), ('res', 'res'), ('bc', 'bc'), ('ic', 'ic')]:
        print(f'  [{comp_name}] Lanczos density ...')
        h = hessian(model, predict, loss_func, data=(x, t),
                    loss_comp=loss_comp, device=device)
        eigen_list, weight_list = h.density(num_iter=NUM_ITER, num_run=NUM_RUN)
        e = np.concatenate([np.asarray(r).flatten() for r in eigen_list])
        w = np.concatenate([np.asarray(r).flatten() for r in weight_list])
        if np.iscomplexobj(e): e = e.real
        density_save[f'eigen_{comp_name}'] = e
        density_save[f'weight_{comp_name}'] = w

    npz_path = os.path.join(folder, 'density_data.npz')
    np.savez(npz_path, **density_save)
    print(f'  Saved {npz_path}')


# ── Step 2: plot 4-row × 8-col grid ──────────────────────────────────────────

print('\n=== Step 2: plotting ===')

n_c, n_b = len(COMP_NAMES), len(BETAS)
fig, axes = plt.subplots(n_c, n_b, figsize=(2.8 * n_b, 3.5 * n_c))

for ci, (name, label, color) in enumerate(zip(COMP_NAMES, COMP_LABELS, COMP_COLORS)):
    for bi, beta in enumerate(BETAS):
        ax = axes[ci, bi]
        folder = folder_for(beta)

        # --- density histogram ---
        dens = load_density(folder)
        ev50 = load_top50_eigenvalues(folder)

        if name not in dens:
            ax.text(0.5, 0.5, 'N/A', ha='center', va='center', transform=ax.transAxes)
        else:
            e, w = dens[name]
            e = np.asarray(e).flatten()
            w = np.asarray(w).flatten()
            if np.iscomplexobj(e): e = e.real
            if np.iscomplexobj(w): w = w.real
            # normalize weights
            w = w / (np.sum(w) + 1e-30)
            mask = np.isfinite(e) & np.isfinite(w)
            e, w = e[mask], w[mask]

            emin, emax = float(np.nanmin(e)), float(np.nanmax(e))
            bins_arr = np.linspace(emin, emax, BINS + 1)
            hist, bin_edges = np.histogram(e, bins=bins_arr, weights=w)
            bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2
            bw = np.diff(bin_edges)

            ax.bar(bin_centers, hist, width=bw * 0.9, color=color,
                   alpha=0.65, edgecolor='none', label='SLQ density')
            ax.axvline(0, color='black', linewidth=0.5, alpha=0.5)

            # symlog x-axis if range is huge or crosses 0
            if abs(emax) > 1e3 or abs(emin) > 1e3 or (emin < 0 and emax > 0):
                linthresh = max(abs(emax) * 5e-4, abs(emin) * 5e-4, 1e-2)
                ax.set_xscale('symlog', linthresh=linthresh)

        # --- top-50 eigenvalues as vertical rug lines + k* ---
        if name in ev50:
            ev_signed = ev50[name]
            pos_ev = ev_signed[ev_signed > 0]
            neg_ev = ev_signed[ev_signed < 0]

            # draw rug at bottom of plot (ymin/ymax are axis fractions)
            for v in pos_ev:
                ax.axvline(float(v), color=color, linewidth=0.7, alpha=0.55, ymax=0.10)
            for v in neg_ev:
                ax.axvline(float(v), color='#888888', linewidth=0.7, alpha=0.55, ymax=0.10)

            # --- k* annotation (done after bar+rug so ylim is set) ---
            k_star = find_knee(ev_signed)
            if k_star > 0 and k_star <= len(pos_ev):
                k_val = float(pos_ev[k_star - 1])  # eigenvalue at rank k*
                ylo, yhi = ax.get_ylim()
                ax.axvline(k_val, color='red', linewidth=1.6, linestyle='--', alpha=0.9)
                # place label above midpoint
                ax.text(k_val, yhi * 0.96, f'k*={k_star}',
                        color='red', fontsize=7.5, ha='left', va='top',
                        fontweight='bold',
                        bbox=dict(boxstyle='round,pad=0.15', fc='white', alpha=0.7, ec='none'))

        ax.set_xlabel('Eigenvalue', fontsize=7)
        ax.set_ylabel('Density', fontsize=7)
        ax.tick_params(labelsize=6)
        ax.grid(True, which='both', alpha=0.2)

        if ci == 0:
            ax.set_title(f'β={beta}', fontsize=9)
        if bi == 0:
            ax.set_ylabel(f'{label}\nDensity', fontsize=8)

# Shared legend
from matplotlib.lines import Line2D
legend_handles = [
    plt.Rectangle((0, 0), 1, 1, fc='grey', alpha=0.6, label='SLQ spectral density'),
    Line2D([0], [0], color='red', linestyle='--', lw=1.5, label='k* (top/bulk boundary)'),
    Line2D([0], [0], color='steelblue', lw=0.8, alpha=0.6, label='top-50 eigenvalue rug (+)'),
    Line2D([0], [0], color='#888888', lw=0.8, alpha=0.6, label='top-50 eigenvalue rug (-)'),
]
fig.legend(handles=legend_handles, loc='lower center', ncol=4, fontsize=8,
           bbox_to_anchor=(0.5, 0.0))
fig.suptitle(
    'Hessian Spectral Density (SLQ)  +  top-50 eigenvalue rug  |  '
    'Convection Nf=10000 (after training)\n'
    'red dashed = k* (top/bulk boundary from consecutive ratio ≥3)',
    fontsize=10)
fig.tight_layout(rect=[0, 0.04, 1, 0.96])

out = os.path.join(OUT_DIR, 'density_all_betas_after.pdf')
fig.savefig(out, bbox_inches='tight')
plt.close(fig)
print(f'Saved → {out}')
