#!/usr/bin/env python3
"""
Plot Hessian spectral density in the style of spectral_densities.ipynb:
- Gaussian KDE smoothing over SLQ eigenvalue/weight arrays
- semilogy y-axis (density), symlog x-axis (eigenvalue)
- One subplot per beta, each subplot overlays 4 loss-component curves
- Plus: red dashed line at k* (top/bulk boundary from eigenvectors_after.npz)

Layout: 2 rows × 4 cols  (betas=[5,10,20,30,50,75,100,150])
Also saves individual PDFs per beta.
"""

import os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

sys.path.insert(0, '.')

# ── Config ──────────────────────────────────────────────────────────────────
BETAS       = [5, 10, 20, 30, 50, 75, 100, 150]
COMP_NAMES  = ['total', 'res', 'bc', 'ic']
COMP_LABELS = ['Total', 'PDE', 'BC', 'IC']
COMP_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
COMP_LS     = ['-', '--', '-.', ':']
BASE        = 'output/system_convection/N_f_10000'
SEED        = 0
OUT_DIR     = 'output/stratification'
FONT_SIZE   = 11

NUM_RUNS    = 5      # how data was saved
NUM_ITER    = 100    # per run

# Gaussian KDE params (match notebook defaults)
SIGMA_SQ    = 5e-5
NUM_GRID    = int(1e5)      # match spectral_densities.py (100k grid points)
Y_CUTOFF    = 1e-10
LINTHRESH   = 1.0           # symlog linear threshold

os.makedirs(OUT_DIR, exist_ok=True)
mpl.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})


# ── Gaussian KDE density (identical to notebook) ─────────────────────────────

def generate_density(eigenvalues, weights,
                     num_grid_points=NUM_GRID,
                     sigma_squared=SIGMA_SQ,
                     boundary_margin=1e-3):
    """Smooth SLQ eigenvalue/weight arrays into a density curve.

    Parameters
    ----------
    eigenvalues, weights : ndarray, shape (num_runs, num_iter)
    """
    def gaussian(x, x0, variance):
        return np.exp(-(x0 - x) ** 2 / (2.0 * variance)) / np.sqrt(2 * np.pi * variance)

    eigenvalues = np.array(eigenvalues).real.astype(np.float64)
    weights = np.array(weights).real.astype(np.float64)

    num_runs, num_eigvals = eigenvalues.shape

    lambda_max = np.mean(np.max(eigenvalues, axis=1)) + boundary_margin
    lambda_min = np.mean(np.min(eigenvalues, axis=1)) - boundary_margin

    grid_points = np.linspace(lambda_min, lambda_max, num=num_grid_points)
    grid_length = (lambda_max - lambda_min) / (num_grid_points - 1)

    sigma = sigma_squared * max(1.0, (lambda_max - lambda_min))

    densities = np.zeros((num_runs, num_grid_points), dtype=np.float64)
    for i in range(num_runs):
        for j in range(num_grid_points):
            x = grid_points[j]
            conv = gaussian(eigenvalues[i, :], x, sigma)
            densities[i, j] = np.sum(conv * weights[i, :])

    densities = np.mean(densities, axis=0)
    total = np.sum(densities) * grid_length
    if total > 0:
        densities /= total

    return densities, grid_points


# ── Load helpers ─────────────────────────────────────────────────────────────

def load_density(beta):
    p = f'{BASE}/beta_{beta}.0/set_{15}/none/density_data.npz'
    d = np.load(p, allow_pickle=True)
    result = {}
    for c in COMP_NAMES:
        ek, wk = f'eigen_{c}', f'weight_{c}'
        if ek in d and wk in d:
            e = np.asarray(d[ek]).flatten()
            w = np.asarray(d[wk]).flatten()
            if np.iscomplexobj(e): e = e.real
            if np.iscomplexobj(w): w = w.real
            n = len(e)
            # reshape to (num_runs, num_iter); try NUM_RUNS first
            for nr in [NUM_RUNS, 10, 1]:
                if n % nr == 0:
                    result[c] = (e.reshape(nr, n // nr), w.reshape(nr, n // nr))
                    break
            else:
                result[c] = (e.reshape(1, n), w.reshape(1, n))
    return result


def load_top50_eigenvalues(beta):
    p = f'{BASE}/beta_{beta}.0/set_15/none/subspace_analysis_seed_{SEED}/eigenvectors_after.npz'
    if not os.path.exists(p):
        return {}
    d = np.load(p, allow_pickle=True)
    out = {}
    for c in COMP_NAMES:
        k = f'{c}_eigenvalues'
        if k in d:
            ev = np.asarray(d[k]).flatten()
            out[c] = np.sort(ev)[::-1]  # descending by value
    return out


def find_knee(ev_signed, min_ratio=3.0):
    pos = ev_signed[ev_signed > 1e-15]
    if len(pos) < 3:
        return len(pos)
    ratios = pos[:-1] / (pos[1:] + 1e-30)
    above = np.where(ratios > min_ratio)[0]
    if len(above):
        return int(above[0]) + 1
    drops = np.log(pos[:-1] + 1e-30) - np.log(pos[1:] + 1e-30)
    return int(np.argmax(drops)) + 1


# ── Plot one beta panel ───────────────────────────────────────────────────────

def plot_one_beta(ax, beta, dens_data, ev50):
    """Draw density curves + k* lines for all 4 components onto ax."""
    all_grids, all_dens = [], []

    for name, label, color, ls in zip(COMP_NAMES, COMP_LABELS, COMP_COLORS, COMP_LS):
        if name not in dens_data:
            continue
        e_mat, w_mat = dens_data[name]
        dens, grid = generate_density(e_mat, w_mat)
        all_grids.append(grid)
        all_dens.append(dens)

        # mask below cutoff
        plot_dens = np.where(dens >= Y_CUTOFF, dens, np.nan)
        ax.semilogy(grid, plot_dens, color=color, linestyle=ls,
                    linewidth=1.6, label=label)

    # symlog x-axis (matching notebook)
    ax.set_xscale('symlog', linthresh=LINTHRESH)
    ax.xaxis.set_major_locator(
        SymmetricalLogLocator(base=10, linthresh=LINTHRESH))
    ax.xaxis.set_major_formatter(
        LogFormatterSciNotation(base=10, linthresh=LINTHRESH))

    ax.set_ylim(bottom=Y_CUTOFF)
    ax.grid(True, which='both', alpha=0.2)
    ax.axvline(0, color='black', linewidth=0.6, alpha=0.4)

    # ── k* vertical lines ────────────────────────────────────────────────────
    for name, color in zip(COMP_NAMES, COMP_COLORS):
        if name not in ev50:
            continue
        ev_signed = ev50[name]
        k_star = find_knee(ev_signed)
        pos_ev = ev_signed[ev_signed > 0]
        if k_star > 0 and k_star <= len(pos_ev):
            k_val = float(pos_ev[k_star - 1])
            ax.axvline(k_val, color=color, linewidth=1.2,
                       linestyle='--', alpha=0.7)
            # small annotation at top
            ylo, yhi = ax.get_ylim()
            ax.text(k_val, yhi ** 0.55, f'k*={k_star}',
                    color=color, fontsize=7, ha='left', va='bottom', alpha=0.85)

    ax.set_xlabel('Eigenvalue', fontsize=FONT_SIZE - 1)
    ax.set_ylabel('Density', fontsize=FONT_SIZE - 1)
    ax.set_title(rf'Convection  $\beta={beta}$', fontsize=FONT_SIZE)
    ax.tick_params(labelsize=FONT_SIZE - 2)


# ── Main: combined figure ─────────────────────────────────────────────────────

print('Loading data and computing densities ...')

# 2 rows × 4 cols
fig, axes = plt.subplots(2, 4, figsize=(18, 8))
axes = axes.flatten()

for idx, beta in enumerate(BETAS):
    ax = axes[idx]
    try:
        dens_data = load_density(beta)
        ev50 = load_top50_eigenvalues(beta)
        plot_one_beta(ax, beta, dens_data, ev50)
    except Exception as ex:
        ax.text(0.5, 0.5, f'Error:\n{ex}', ha='center', va='center',
                transform=ax.transAxes, fontsize=8)
        ax.set_title(f'β={beta}')

# Shared legend at bottom
comp_handles = [
    plt.Line2D([0], [0], color=c, linestyle=ls, linewidth=1.6, label=lbl)
    for lbl, c, ls in zip(COMP_LABELS, COMP_COLORS, COMP_LS)
]
dashed_handle = plt.Line2D([0], [0], color='grey', linestyle='--',
                            linewidth=1.2, alpha=0.7, label='k* per component')
fig.legend(handles=comp_handles + [dashed_handle],
           loc='lower center', ncol=5, fontsize=FONT_SIZE,
           bbox_to_anchor=(0.5, 0.0))

fig.suptitle(
    r'Hessian Spectral Density  —  Convection $N_f=10000$ (after training)'
    '\n(dashed vertical = k*, the top/bulk eigenvalue boundary)',
    fontsize=FONT_SIZE + 1)
fig.tight_layout(rect=[0, 0.05, 1, 0.95])

out_combined = os.path.join(OUT_DIR, 'density_all_betas_kde.pdf')
fig.savefig(out_combined, bbox_inches='tight')
plt.close(fig)
print(f'Saved combined → {out_combined}')


# ── Individual PDFs per beta ──────────────────────────────────────────────────
ind_dir = os.path.join(OUT_DIR, 'density_per_beta_kde')
os.makedirs(ind_dir, exist_ok=True)

for beta in BETAS:
    fig_s, ax_s = plt.subplots(figsize=(6, 4))
    try:
        dens_data = load_density(beta)
        ev50 = load_top50_eigenvalues(beta)
        plot_one_beta(ax_s, beta, dens_data, ev50)
    except Exception as ex:
        ax_s.text(0.5, 0.5, str(ex), ha='center', va='center',
                  transform=ax_s.transAxes, fontsize=8)

    comp_handles = [
        plt.Line2D([0], [0], color=c, linestyle=ls, linewidth=1.6, label=lbl)
        for lbl, c, ls in zip(COMP_LABELS, COMP_COLORS, COMP_LS)
    ]
    dashed_handle = plt.Line2D([0], [0], color='grey', linestyle='--',
                                linewidth=1.2, alpha=0.7, label='k* per component')
    fig_s.legend(handles=comp_handles + [dashed_handle],
                 loc='lower center', ncol=3, fontsize=FONT_SIZE - 1,
                 bbox_to_anchor=(0.5, -0.02))
    fig_s.tight_layout(rect=[0, 0.12, 1, 1.0])

    out_s = os.path.join(ind_dir, f'density_convection_Nf10000_beta{beta}.pdf')
    fig_s.savefig(out_s, bbox_inches='tight')
    plt.close(fig_s)
    print(f'  beta={beta} → {out_s}')

print('All done.')
