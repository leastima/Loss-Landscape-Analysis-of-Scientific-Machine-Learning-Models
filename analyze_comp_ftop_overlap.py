#!/usr/bin/env python3
"""
analyze_comp_ftop_overlap.py
============================
Post-processing analysis for convection PINN runs already trained by run_paper_analysis.py.

Produces three groups of outputs:

  1. Per-component f_top (k=10 and k=50)
     For each convection run, at every saved checkpoint:
       - Load per-component gradients from model_e*.pt checkpoints
       - Project onto the total-loss Hessian's top-k subspace (stored in snap_e*.npz)
       - f_top(comp, k) = ||P_k grad_comp||^2 / ||grad_comp||^2
     Saved to:
       output/paper_analysis/comp_analysis/ftop_k10/
       output/paper_analysis/comp_analysis/ftop_k50/

  2. Per-component subspace overlap (optional, expensive: --comp-hessian)
     Re-runs Lanczos per loss component at each checkpoint to obtain per-component
     Ritz vectors, then computes subspace overlap across time (same as paper Fig 2
     but per component).  Uses fewer Lanczos steps (COMP_NUM_LANCZOS) for speed.
     Saved to:
       output/paper_analysis/comp_analysis/overlap_k10/
       output/paper_analysis/comp_analysis/overlap_k50/

  3. Hessian density spectrum per loss component  (notebook style)
     Reads existing density4_init.npz / density4_final.npz from each run.
     Plots all 4 components on one figure (before / after) using the
     plot_density_notebook_style.py aesthetic (symlog x-axis, semilogy y-axis).
     Saved to:
       output/paper_analysis/density_by_loss/

Usage
-----
  # Fast: only f_top per component + density plots (no extra Hessian)
  python analyze_comp_ftop_overlap.py

  # Also compute per-component subspace overlap (expensive: ~4x Hessian per checkpoint)
  python analyze_comp_ftop_overlap.py --comp-hessian

  # Limit to specific betas
  python analyze_comp_ftop_overlap.py --betas 50 150

  # Limit to specific seed/init
  python analyze_comp_ftop_overlap.py --seed 1234 --init xavier
"""

import argparse, os, re, sys, json, warnings
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian

# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════
OUT_BASE       = 'output/paper_analysis'
COMP_OUT_BASE  = os.path.join(OUT_BASE, 'comp_analysis')
DENSITY_OUT    = os.path.join(OUT_BASE, 'density_by_loss')

K_LIST         = [10, 50]          # the two k values requested
COMP_NAMES     = ['total', 'pde', 'bc', 'ic']
COMP_LABELS    = {'total': 'Total', 'pde': 'PDE', 'bc': 'BC', 'ic': 'IC'}
COMP_COLORS    = {'total': '#1f77b4', 'pde': '#d62728', 'bc': '#2ca02c', 'ic': '#ff7f0e'}
COMP_LS        = {'total': '-',       'pde': '--',       'bc': '-.',      'ic': ':'}

COMP_LOSS_KEY  = {'total': None, 'pde': 'res', 'bc': 'bc', 'ic': 'ic'}

DEVICE         = 'cpu'
NF             = 10000

# Lanczos for per-component overlap (fewer steps = faster)
COMP_NUM_LANCZOS = 60
COMP_N_RUNS      = 1

# KDE / plot params (match plot_density_notebook_style.py)
SIGMA_SQ    = 5e-5
NUM_GRID    = int(1e5) # match spectral_densities.py (100k grid points for smooth KDE)
Y_CUTOFF    = 1e-10
LINTHRESH   = 1.0
FONT_SIZE   = 11

matplotlib.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})


# ══════════════════════════════════════════════════════════════════════════════
# Directory scanning (same logic as run_paper_analysis._list_run_dirs)
# ══════════════════════════════════════════════════════════════════════════════
def list_convection_runs(betas_filter=None, seed_filter=None, init_filter=None):
    """Return list of (beta, seed, init, out_dir) for convection runs."""
    runs = []
    if not os.path.isdir(OUT_BASE):
        return runs
    for name in os.listdir(OUT_BASE):
        path = os.path.join(OUT_BASE, name)
        if not os.path.isdir(path):
            continue
        # Legacy: beta_50.0
        m = re.match(r'^beta_(\d+\.?\d*)$', name)
        if m:
            beta = float(m.group(1))
            runs.append((beta, 1234, 'xavier', path))
            continue
        # New: convection_beta_50.0_seed1234_xavier
        m = re.match(r'^convection_beta_(\d+\.?\d*)_seed(\d+)_(\w+)$', name)
        if m:
            beta = float(m.group(1))
            seed = int(m.group(2))
            init = m.group(3)
            runs.append((beta, seed, init, path))

    # apply filters
    if betas_filter:
        runs = [r for r in runs if r[0] in betas_filter]
    if seed_filter is not None:
        runs = [r for r in runs if r[1] == seed_filter]
    if init_filter is not None:
        runs = [r for r in runs if r[2] == init_filter]
    runs.sort(key=lambda r: (r[0], r[1], r[2]))
    # De-duplicate: prefer new-style dirs over legacy beta_* for the same (beta, seed, init)
    seen = {}
    for (beta, seed, init, path) in runs:
        key = (beta, seed, init)
        if key not in seen:
            seen[key] = (beta, seed, init, path)
        else:
            # prefer the non-legacy directory (longer/more descriptive name)
            _, _, _, existing_path = seen[key]
            if os.path.basename(existing_path).startswith('beta_'):
                seen[key] = (beta, seed, init, path)
    runs = sorted(seen.values(), key=lambda r: (r[0], r[1], r[2]))
    return runs


def run_stem(beta, seed, init):
    return f'convection_beta{beta:.0f}_seed{seed}_{init}'


# ══════════════════════════════════════════════════════════════════════════════
# Snapshot / model loading
# ══════════════════════════════════════════════════════════════════════════════
def list_snap_epochs(out_dir):
    epochs = []
    for fname in sorted(os.listdir(out_dir)):
        m = re.match(r'^snap_e(\d{4})\.npz$', fname)
        if m:
            epochs.append(int(m.group(1)))
    return sorted(epochs)


def load_snap(out_dir, epoch):
    f = os.path.join(out_dir, f'snap_e{epoch:04d}.npz')
    if not os.path.exists(f):
        return None
    d = dict(np.load(f, allow_pickle=True))
    d['epoch'] = int(d['epoch'])
    return d


def load_model(out_dir, epoch, device=DEVICE):
    f = os.path.join(out_dir, f'model_e{epoch:04d}.pt')
    if not os.path.exists(f):
        return None
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(device)
    model.load_state_dict(torch.load(f, map_location=device))
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Per-component gradient
# ══════════════════════════════════════════════════════════════════════════════
def comp_gradients(model, x, t, loss_func, device=DEVICE):
    """
    Returns dict: comp -> 1-D numpy gradient vector.
    'total' = grad of (lr+lb+li), 'pde' = grad of lr, 'bc' = grad of lb, 'ic' = grad of li.
    """
    grads = {}
    for comp in COMP_NAMES:
        model.zero_grad()
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        xf = (xr, x[1], x[2], x[3])
        tf = (tr, t[1], t[2], t[3])
        out = predict(xf, tf, model)
        lr, lb, li = loss_func(xf, tf, out)
        if comp == 'total':
            loss_val = lr + lb + li
        elif comp == 'pde':
            loss_val = lr
        elif comp == 'bc':
            loss_val = lb
        elif comp == 'ic':
            loss_val = li
        loss_val.backward()
        g = np.concatenate([
            p.grad.detach().cpu().numpy().flatten()
            if p.grad is not None
            else np.zeros(p.numel(), dtype=np.float32)
            for p in model.parameters()
        ])
        grads[comp] = g
    model.zero_grad()
    return grads


# ══════════════════════════════════════════════════════════════════════════════
# f_top using total Hessian's subspace
# ══════════════════════════════════════════════════════════════════════════════
def compute_ftop_from_subspace(g, Q, k):
    """
    f_top(g, k) = ||P_k g||^2 / ||g||^2
    Q: (num_params, num_ritz) column-orthonormal matrix (total Hessian Ritz vecs)
    """
    gn2 = float(np.dot(g, g))
    if gn2 < 1e-30:
        return np.nan
    projs = Q[:, :k].T @ g          # (k,)
    proj_sq = float(np.dot(projs, projs))
    return min(proj_sq / gn2, 1.0)


# ══════════════════════════════════════════════════════════════════════════════
# KDE density (identical to plot_density_notebook_style.py)
# ══════════════════════════════════════════════════════════════════════════════
def generate_density(eigenvalues, weights,
                     num_grid_points=NUM_GRID,
                     sigma_squared=SIGMA_SQ,
                     boundary_margin=1e-3):
    eigenvalues = np.array(eigenvalues).real.astype(np.float64)
    weights     = np.array(weights).real.astype(np.float64)
    if eigenvalues.ndim == 1:
        eigenvalues = eigenvalues.reshape(1, -1)
        weights     = weights.reshape(1, -1)

    num_runs, num_eigvals = eigenvalues.shape
    lambda_max  = np.mean(np.max(eigenvalues, axis=1)) + boundary_margin
    lambda_min  = np.mean(np.min(eigenvalues, axis=1)) - boundary_margin
    grid_points = np.linspace(lambda_min, lambda_max, num=num_grid_points)
    grid_length = (lambda_max - lambda_min) / (num_grid_points - 1)
    sigma       = sigma_squared * max(1.0, (lambda_max - lambda_min))

    densities = np.zeros((num_runs, num_grid_points), dtype=np.float64)
    for i in range(num_runs):
        diff  = grid_points[:, None] - eigenvalues[i, None, :]
        gauss = np.exp(-(diff ** 2) / (2.0 * sigma)) / np.sqrt(2.0 * np.pi * sigma)
        densities[i, :] = np.sum(gauss * weights[i, None, :], axis=1)

    densities = np.mean(densities, axis=0)
    total = np.sum(densities) * grid_length
    if total > 0:
        densities /= total
    densities = np.maximum(densities, Y_CUTOFF)
    return densities, grid_points


def setup_density_ax(ax):
    ax.set_xscale('symlog', linthresh=LINTHRESH)
    ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=LINTHRESH))
    ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=LINTHRESH))
    ax.set_ylim(bottom=Y_CUTOFF)
    ax.grid(True, which='both', alpha=0.2)
    ax.axvline(0, color='black', linewidth=0.6, alpha=0.4)
    ax.set_xlabel('Eigenvalue', fontsize=FONT_SIZE - 1)
    ax.set_ylabel('Density', fontsize=FONT_SIZE - 1)


# ══════════════════════════════════════════════════════════════════════════════
# Subspace overlap helpers
# ══════════════════════════════════════════════════════════════════════════════
def subspace_overlap(Q1, Q2, k):
    """Grassmann overlap: ||Q1[:,:k].T @ Q2[:,:k]||_F^2 / k"""
    A1 = Q1[:, :k];  A2 = Q2[:, :k]
    if A1.shape[1] < k or A2.shape[1] < k:
        return np.nan
    sv = np.linalg.svd(A1.T @ A2, compute_uv=False)
    return float(np.sum(sv**2) / k)


# ══════════════════════════════════════════════════════════════════════════════
# Per-component Lanczos (for overlap analysis, expensive)
# ══════════════════════════════════════════════════════════════════════════════
def comp_ritz_vectors(model, x, t, loss_func, device=DEVICE):
    """
    Returns dict: comp -> (ritz_eigs, Q)  where Q is (num_params, COMP_NUM_LANCZOS).
    Runs Lanczos+Ritz for each loss component's Hessian.
    """
    from src.pyhessian import hessian as hessian_cls
    results = {}
    for comp in COMP_NAMES:
        lc = COMP_LOSS_KEY[comp]
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        xf = (xr, x[1], x[2], x[3])
        tf = (tr, t[1], t[2], t[3])
        h_obj = hessian_cls(model, predict, loss_func, data=(xf, tf),
                            loss_comp=lc, device=device)
        el, wl, eigs_list, vecs_list = h_obj.lanczos_with_ritz(
            num_iter=COMP_NUM_LANCZOS, num_run=COMP_N_RUNS)
        ritz_eigs = np.asarray(eigs_list[0]).real
        ritz_vecs = np.asarray(vecs_list[0]).real
        Q, _ = np.linalg.qr(ritz_vecs, mode='reduced')
        results[comp] = (ritz_eigs, Q)
        print(f'      [{comp}] done', flush=True)
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 1: Per-component f_top vs training step
# ══════════════════════════════════════════════════════════════════════════════
def analyze_ftop_per_comp(out_dir, beta, seed, init, setup_pde_fn):
    """
    Returns dict: comp -> { epoch: f_top(k) for k in K_LIST }
    Uses total-Hessian Ritz vectors (from snapshots) + per-component gradients.
    """
    stem     = run_stem(beta, seed, init)
    epochs   = list_snap_epochs(out_dir)
    if not epochs:
        print(f'  [ftop] no snapshots in {out_dir}', flush=True)
        return None

    x, t, loss_func = setup_pde_fn()

    results = {comp: {k: [] for k in K_LIST} for comp in COMP_NAMES}
    epoch_list = []

    for ep in epochs:
        snap = load_snap(out_dir, ep)
        if snap is None:
            continue
        model = load_model(out_dir, ep)
        if model is None:
            # epoch 0 model might not have been saved; skip
            continue

        Q = np.asarray(snap['ritz_vecs_qr'])          # (num_params, num_ritz)
        grads = comp_gradients(model, x, t, loss_func)

        epoch_list.append(ep)
        for comp in COMP_NAMES:
            g = grads[comp]
            for k in K_LIST:
                kk = min(k, Q.shape[1])
                results[comp][k].append(compute_ftop_from_subspace(g, Q, kk))

        print(f'  [ftop] {stem} ep={ep} done', flush=True)

    return epoch_list, results


def plot_ftop_per_comp(epoch_list, results, beta, seed, init, k, out_dir_k):
    """
    4-component f_top figure, each component has 2 subplots (full + early zoom).
    Layout: 4 rows × 2 cols.
    """
    os.makedirs(out_dir_k, exist_ok=True)
    stem = run_stem(beta, seed, init)
    steps = np.array(epoch_list)

    # Early phase cutoff: first 10% of total steps (at least 5 points if possible)
    max_epoch  = int(steps[-1]) if len(steps) else 1
    early_cut  = max(steps[min(4, len(steps)-1)], max_epoch // 10)
    early_mask = steps <= early_cut

    fig, axes = plt.subplots(4, 2, figsize=(11, 14))

    for row, comp in enumerate(COMP_NAMES):
        vals = np.array(results[comp][k])
        color = COMP_COLORS[comp]

        for col, (mask, row_label) in enumerate([
            (np.ones(len(steps), bool), 'Full'),
            (early_mask,               'Early phase'),
        ]):
            ax = axes[row][col]
            ax.plot(steps[mask], vals[mask[:len(vals)]],
                    'o-', color=color, lw=1.8, ms=4 if col == 0 else 6)
            ax.set_ylim(0, 1.05)
            ax.set_xlabel('Training step (epoch)')
            ax.set_ylabel(r'$f_{\mathrm{top}}$')
            ax.set_title(f'{COMP_LABELS[comp]}  k={k}  ({row_label})')
            ax.grid(True, alpha=0.3)
            ax.axhline(1.0, ls='--', color='grey', lw=0.8, alpha=0.6)

    fig.suptitle(
        r'Per-component $f_{\mathrm{top}}$(k=%d) — Convection $\beta=%s$ (seed=%s, %s)' % (
            k, beta, seed, init), y=1.005)
    plt.tight_layout()
    fname = os.path.join(out_dir_k, f'ftop_k{k}_{stem}.pdf')
    fig.savefig(fname, bbox_inches='tight')
    plt.close(fig)
    print(f'  [ftop] saved → {fname}', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 2: Per-component subspace overlap vs training step (expensive)
# ══════════════════════════════════════════════════════════════════════════════
def analyze_overlap_per_comp(out_dir, beta, seed, init, setup_pde_fn, k):
    """
    For each loss component, compute Ritz vectors at every checkpoint and
    then compute subspace overlap across time (paper Fig 2 style per component).
    Returns dict: comp -> (epoch_list, Q_list)
    """
    stem   = run_stem(beta, seed, init)
    epochs = list_snap_epochs(out_dir)
    if not epochs:
        return None

    x, t, loss_func = setup_pde_fn()

    Q_by_comp = {comp: [] for comp in COMP_NAMES}
    epoch_list = []

    for ep in epochs:
        model = load_model(out_dir, ep)
        if model is None:
            continue
        print(f'  [overlap] {stem} ep={ep} — computing per-comp Ritz...', flush=True)
        comp_ritz = comp_ritz_vectors(model, x, t, loss_func)
        epoch_list.append(ep)
        for comp in COMP_NAMES:
            _, Q = comp_ritz[comp]
            Q_by_comp[comp].append(Q)

    return epoch_list, Q_by_comp


def compute_cross_overlap_series(epoch_list, Q_by_comp, k):
    """
    Compute cross-component overlap at every checkpoint.
    Returns dict: 'compA_vs_compB' -> np.array of overlap values (len = len(epoch_list)).
    """
    n = len(epoch_list)
    ov_by_pair = {}
    for compA, compB in CROSS_PAIRS:
        vals = []
        for i in range(n):
            QA = Q_by_comp[compA][i]
            QB = Q_by_comp[compB][i]
            kk = min(k, QA.shape[1], QB.shape[1])
            vals.append(subspace_overlap(QA, QB, kk))
        ov_by_pair[f'{compA}_vs_{compB}'] = np.array(vals)
    return ov_by_pair


def plot_overlap_per_comp(epoch_list, Q_by_comp, beta, seed, init, k, out_dir_k):
    """
    2×2 figure: one subplot per component, each shows overlap(t1, t2) vs t2
    for several t1 values (paper Fig 2 style, per component).
    """
    os.makedirs(out_dir_k, exist_ok=True)
    stem = run_stem(beta, seed, init)
    n = len(epoch_list)
    if n < 3:
        return

    # choose t1 indices: 0, 1/4, 1/2 of the range
    t1_indices = [0]
    if n >= 4:
        t1_indices = [0, n // 4, n // 2]
    t1_indices = [i for i in t1_indices if i < n - 1]
    steps = np.array(epoch_list)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()

    for ax, comp in zip(axes, COMP_NAMES):
        Q_list = Q_by_comp[comp]
        color = COMP_COLORS[comp]
        prop_cycle = plt.rcParams['axes.prop_cycle'].by_key()['color']

        for ti_idx, i in enumerate(t1_indices):
            t2_steps, ov_vals = [], []
            for j in range(i + 1, n):
                kk = min(k, Q_list[i].shape[1], Q_list[j].shape[1])
                ov_vals.append(subspace_overlap(Q_list[i], Q_list[j], kk))
                t2_steps.append(steps[j])
            c = prop_cycle[ti_idx % len(prop_cycle)]
            ax.plot(t2_steps, ov_vals, 'o-', color=c, lw=1.5, ms=3,
                    label=r'$t_1=%d$' % steps[i])

        ax.set_ylim(0, 1.05)
        ax.set_xlabel(r'$t_2$ (training step)')
        ax.set_ylabel('Overlap')
        ax.set_title(f'{COMP_LABELS[comp]} loss  top-{k}')
        ax.legend(fontsize=FONT_SIZE - 2)
        ax.grid(True, alpha=0.3)

    fig.suptitle(
        r'Per-component subspace overlap (k=%d) — Convection $\beta=%s$ (seed=%s, %s)' % (
            k, beta, seed, init))
    plt.tight_layout()
    fname = os.path.join(out_dir_k, f'overlap_k{k}_{stem}.pdf')
    fig.savefig(fname, bbox_inches='tight')
    plt.close(fig)
    print(f'  [overlap] saved → {fname}', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 3: Hessian density per loss component (notebook style, before/after)
# ══════════════════════════════════════════════════════════════════════════════
def plot_density_by_loss(out_dir, beta, seed, init):
    """
    For one convection run, plot 4-component Hessian density (before + after training)
    using the notebook/plot_density_notebook_style.py aesthetic.

    Layout: 2 rows × 2 cols  (Total / PDE / BC / IC),
    each subplot: 'before' (blue solid) and 'after' (orange dashed).
    """
    os.makedirs(DENSITY_OUT, exist_ok=True)
    stem = run_stem(beta, seed, init)

    d_init  = load_density4_file(out_dir, 'init')
    d_final = load_density4_file(out_dir, 'final')

    if d_init is None and d_final is None:
        print(f'  [density] no density4 files found in {out_dir}', flush=True)
        return

    curve_styles = {
        'before': dict(color='tab:blue',   linestyle='solid',  linewidth=1.8, label='Before'),
        'after':  dict(color='tab:orange', linestyle='dashed', linewidth=1.8, label='After'),
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()

    for ax, comp in zip(axes, COMP_NAMES):
        plotted = False
        for which, style_key, dfile in [('init', 'before', d_init),
                                        ('final', 'after',  d_final)]:
            if dfile is None:
                continue
            e = dfile.get(f'e_{comp}')
            w = dfile.get(f'w_{comp}')
            if e is None or w is None:
                continue
            e = np.asarray(e, dtype=float)
            w = np.asarray(w, dtype=float)
            if e.ndim == 1:
                e = e.reshape(1, -1); w = w.reshape(1, -1)

            dens, grid = generate_density(e, w)
            plot_dens = np.where(dens >= Y_CUTOFF, dens, np.nan)
            ax.semilogy(grid, plot_dens, **curve_styles[style_key])
            plotted = True

        if not plotted:
            ax.text(0.5, 0.5, 'No data', ha='center', va='center',
                    transform=ax.transAxes)

        setup_density_ax(ax)
        ax.set_title(f'{COMP_LABELS[comp]} loss')

    # legend
    handles = [plt.Line2D([0], [0], **curve_styles['before']),
               plt.Line2D([0], [0], **curve_styles['after'])]
    fig.legend(handles=handles, labels=['Before Training', 'After Training'],
               loc='lower center', bbox_to_anchor=(0.5, -0.01), ncol=2,
               fontsize=FONT_SIZE)
    fig.suptitle(
        r'Hessian density by loss component — Convection $\beta=%s$ (seed=%s, %s)' % (
            beta, seed, init), y=0.98)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])

    fname = os.path.join(DENSITY_OUT, f'density_by_loss_{stem}.pdf')
    fig.savefig(fname, bbox_inches='tight')
    plt.close(fig)
    print(f'  [density] saved → {fname}', flush=True)


def load_density4_file(out_dir, which):
    f = os.path.join(out_dir, f'density4_{which}.npz')
    if os.path.exists(f):
        return dict(np.load(f, allow_pickle=True))
    return None


# Also plot a multi-beta combined figure (all betas in one grid, one component per color)
def plot_density_combined(runs):
    """
    One row per run. Each row: 4 subplots (before) vs (after) for each component.
    Actually: one subplot per run, all 4 components on the same axes (like plot_density_notebook_style).
    """
    valid = [(b, s, i, d) for (b, s, i, d) in runs
             if load_density4_file(d, 'final') is not None]
    if not valid:
        return

    n = len(valid)
    # Group by (seed, init): one combined figure per config
    configs = sorted(set((s, i) for _, s, i, _ in valid))
    for (seed, init) in configs:
        subset = [(b, d) for (b, s, i, d) in valid if s == seed and i == init]
        if not subset:
            continue
        subset.sort(key=lambda x: x[0])
        nb = len(subset)
        fig, axes = plt.subplots(1, nb, figsize=(5 * nb, 4), squeeze=False)
        axes = axes.flatten()

        for ax, (beta, od) in zip(axes, subset):
            d_final = load_density4_file(od, 'final')
            if d_final is None:
                ax.set_title(f'β={beta} (no data)')
                continue
            for comp in COMP_NAMES:
                e = d_final.get(f'e_{comp}')
                w = d_final.get(f'w_{comp}')
                if e is None:
                    continue
                e = np.asarray(e, dtype=float)
                w = np.asarray(w, dtype=float)
                if e.ndim == 1:
                    e = e.reshape(1, -1); w = w.reshape(1, -1)
                dens, grid = generate_density(e, w)
                plot_dens = np.where(dens >= Y_CUTOFF, dens, np.nan)
                ax.semilogy(grid, plot_dens,
                            color=COMP_COLORS[comp], linestyle=COMP_LS[comp],
                            linewidth=1.6, label=COMP_LABELS[comp])
            setup_density_ax(ax)
            ax.set_title(rf'$\beta={beta}$')

        # legend on first ax
        handles = [plt.Line2D([0], [0], color=COMP_COLORS[c],
                               linestyle=COMP_LS[c], linewidth=1.6,
                               label=COMP_LABELS[c]) for c in COMP_NAMES]
        fig.legend(handles=handles, loc='lower center', ncol=4,
                   bbox_to_anchor=(0.5, -0.01), fontsize=FONT_SIZE)
        fig.suptitle(
            f'Hessian density (after training) — Convection, seed={seed}, init={init}')
        fig.tight_layout(rect=[0, 0.08, 1, 1.0])
        fname = os.path.join(DENSITY_OUT, f'density_combined_seed{seed}_{init}.pdf')
        fig.savefig(fname, bbox_inches='tight')
        plt.close(fig)
        print(f'  [density] combined saved → {fname}', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Analysis 3 (extra): Cross-component subspace overlap vs training step
# ══════════════════════════════════════════════════════════════════════════════
# All 6 ordered pairs among the 4 loss components
CROSS_PAIRS = [
    ('total', 'pde'),
    ('total', 'bc'),
    ('total', 'ic'),
    ('pde',   'bc'),
    ('pde',   'ic'),
    ('bc',    'ic'),
]
# Each pair gets a unique color
PAIR_COLORS = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728', '#9467bd', '#8c564b']


def plot_cross_overlap(epoch_list, Q_by_comp, beta, seed, init, k, out_dir_k):
    """
    Cross-component subspace overlap vs training step.

    For each checkpoint t, compute overlap(comp_A top-k subspace, comp_B top-k subspace)
    for all 6 pairs.  This reveals whether different loss components share the same
    'important' parameter directions during training.

    Layout: 1 figure per run, 1 line per component pair.
    Also saves a combined multi-beta summary per seed/init config.
    """
    os.makedirs(out_dir_k, exist_ok=True)
    stem  = run_stem(beta, seed, init)
    steps = np.array(epoch_list)
    n     = len(steps)
    if n < 2:
        return

    # ── per-run figure ────────────────────────────────────────────────────────
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    ax_full, ax_early = axes

    # Early-phase cutoff
    max_epoch  = int(steps[-1]) if n else 1
    early_cut  = max(steps[min(4, n-1)], max_epoch // 10)
    early_mask = steps <= early_cut

    for (compA, compB), color in zip(CROSS_PAIRS, PAIR_COLORS):
        ov_vals = []
        for i in range(n):
            QA = Q_by_comp[compA][i]
            QB = Q_by_comp[compB][i]
            kk = min(k, QA.shape[1], QB.shape[1])
            ov_vals.append(subspace_overlap(QA, QB, kk))
        ov_vals = np.array(ov_vals)
        label = f'{COMP_LABELS[compA]} vs {COMP_LABELS[compB]}'

        ax_full.plot(steps, ov_vals, 'o-', color=color,
                     lw=1.6, ms=4, label=label)
        ax_early.plot(steps[early_mask], ov_vals[early_mask], 'o-', color=color,
                      lw=1.6, ms=5, label=label)

    for ax, title_sfx in [(ax_full, 'Full training'), (ax_early, 'Early phase')]:
        ax.set_ylim(0, 1.05)
        ax.set_xlabel('Training step (epoch)')
        ax.set_ylabel('Subspace overlap')
        ax.set_title(f'Cross-component overlap  k={k}  ({title_sfx})')
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=FONT_SIZE - 2)

    fig.suptitle(
        r'Convection $\beta=%s$ (seed=%s, %s) — cross-component top-%d subspace overlap' % (
            beta, seed, init, k))
    plt.tight_layout()
    fname = os.path.join(out_dir_k, f'cross_overlap_k{k}_{stem}.pdf')
    fig.savefig(fname, bbox_inches='tight')
    plt.close(fig)
    print(f'  [cross_overlap] saved → {fname}', flush=True)


def plot_cross_overlap_multi_beta(all_run_data, k, out_dir_k):
    """
    Summary figure: one subplot per component pair, x=training step,
    one line per beta value.  Groups by (seed, init) config.
    all_run_data: list of (beta, seed, init, steps_arr, ov_by_pair_dict)
    """
    if not all_run_data:
        return
    configs = sorted({(s, i) for _, s, i, _, _ in all_run_data})
    for (seed, init) in configs:
        subset = [(b, st, ov) for (b, s, i, st, ov) in all_run_data
                  if s == seed and i == init]
        if not subset:
            continue
        subset.sort(key=lambda x: x[0])

        n_pairs = len(CROSS_PAIRS)
        ncols   = 3
        nrows   = (n_pairs + ncols - 1) // ncols    # = 2
        fig, axes = plt.subplots(nrows, ncols, figsize=(5 * ncols, 4 * nrows),
                                 squeeze=False)
        axes = axes.flatten()

        beta_colors = plt.cm.viridis(np.linspace(0.1, 0.9, len(subset)))

        for ax_idx, ((compA, compB), ax) in enumerate(zip(CROSS_PAIRS, axes)):
            pair_key = f'{compA}_vs_{compB}'
            for (beta, steps, ov_by_pair), color in zip(subset, beta_colors):
                ov = ov_by_pair[pair_key]
                ax.plot(steps, ov, 'o-', color=color, lw=1.4, ms=3,
                        label=r'$\beta=%s$' % beta)
            ax.set_ylim(0, 1.05)
            ax.set_xlabel('Epoch')
            ax.set_ylabel('Overlap')
            ax.set_title(f'{COMP_LABELS[compA]} vs {COMP_LABELS[compB]}')
            ax.grid(True, alpha=0.3)
            if ax_idx == 0:
                ax.legend(fontsize=FONT_SIZE - 3)

        # hide any unused subplots
        for ax in axes[n_pairs:]:
            ax.set_visible(False)

        fig.suptitle(
            f'Cross-component top-{k} overlap — seed={seed}, init={init}')
        plt.tight_layout()
        fname = os.path.join(out_dir_k,
                             f'cross_overlap_k{k}_summary_seed{seed}_{init}.pdf')
        fig.savefig(fname, bbox_inches='tight')
        plt.close(fig)
        print(f'  [cross_overlap] summary saved → {fname}', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# PDE setup helper
# ══════════════════════════════════════════════════════════════════════════════
def make_pde_setup(beta, seed):
    """Returns a callable that sets up x, t, loss_func for convection beta."""
    def _setup():
        set_random_seed(seed)
        x_range, t_range, loss_func, _, _ = get_pde(
            'convection', json.dumps({'beta': float(beta)}), 'mse')
        x, t, _ = get_data(x_range, t_range, 257, 101,
                            random=True, num_res_samples=NF, device=DEVICE)
        return x, t, loss_func
    return _setup


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
import json

def main():
    parser = argparse.ArgumentParser(
        description='Per-component f_top, overlap, density analysis',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples
--------
  # Everything in one shot (recommended):
  python analyze_comp_ftop_overlap.py --all

  # Fast only (no Hessian recomputation):
  python analyze_comp_ftop_overlap.py

  # Only cross-component + temporal overlap (skip f_top and density):
  python analyze_comp_ftop_overlap.py --comp-hessian --ftop-only

  # Filter to specific betas / configs:
  python analyze_comp_ftop_overlap.py --all --betas 50 150 --seed 1234 --init xavier
""")
    parser.add_argument('--betas', type=float, nargs='+', default=None,
                        help='Filter: only these convection betas (default: all found)')
    parser.add_argument('--seed', type=int, default=None,
                        help='Filter: only this seed')
    parser.add_argument('--init', default=None,
                        help='Filter: only this init (xavier or kaiming)')
    parser.add_argument('--comp-hessian', action='store_true',
                        help='Compute per-component Hessian Ritz for temporal + cross overlap '
                             '(expensive: ~4x Hessian per checkpoint)')
    parser.add_argument('--all', dest='run_all', action='store_true',
                        help='Run everything: density + f_top (early zoom) + '
                             'per-component overlap + cross-component overlap + '
                             'regenerate paper_fig1/2/3 (implies --comp-hessian)')
    parser.add_argument('--density-only', action='store_true',
                        help='Only generate density plots (skip f_top and overlap)')
    parser.add_argument('--ftop-only', action='store_true',
                        help='Only compute f_top (skip overlap and density)')
    args = parser.parse_args()

    # --all implies --comp-hessian
    if args.run_all:
        args.comp_hessian = True

    runs = list_convection_runs(
        betas_filter=set(args.betas) if args.betas else None,
        seed_filter=args.seed,
        init_filter=args.init,
    )
    if not runs:
        print('No convection runs found in', OUT_BASE)
        return

    print(f'Found {len(runs)} convection run(s):')
    for (beta, seed, init, od) in runs:
        print(f'  β={beta}  seed={seed}  {init}  →  {od}')
    print()

    # ── Density plots (fast, from existing density4 files) ─────────────────
    if not args.ftop_only:
        print('=== Density by loss component ===')
        for (beta, seed, init, od) in runs:
            plot_density_by_loss(od, beta, seed, init)
        plot_density_combined(runs)
        print()

    if args.density_only:
        print('Done (density only).')
        return

    # ── f_top per component ────────────────────────────────────────────────
    print('=== Per-component f_top ===')
    ftop_k_dirs = {k: os.path.join(COMP_OUT_BASE, f'ftop_k{k}') for k in K_LIST}

    for (beta, seed, init, od) in runs:
        stem = run_stem(beta, seed, init)
        setup_fn = make_pde_setup(beta, seed)
        print(f'\n[{stem}]', flush=True)
        ret = analyze_ftop_per_comp(od, beta, seed, init, setup_fn)
        if ret is None:
            continue
        epoch_list, results = ret
        for k in K_LIST:
            plot_ftop_per_comp(epoch_list, results, beta, seed, init, k, ftop_k_dirs[k])

    print()

    # ── Per-component & cross-component overlap (expensive, optional) ────────
    if args.comp_hessian:
        print('=== Per-component & cross-component overlap (--comp-hessian) ===')
        overlap_k_dirs      = {k: os.path.join(COMP_OUT_BASE, f'overlap_k{k}')
                               for k in K_LIST}
        cross_overlap_k_dirs = {k: os.path.join(COMP_OUT_BASE, f'cross_overlap_k{k}')
                                for k in K_LIST}

        # Accumulate data for multi-beta summary
        all_cross_data = {k: [] for k in K_LIST}  # k -> list of (beta, seed, init, steps, ov_by_pair)

        for (beta, seed, init, od) in runs:
            stem = run_stem(beta, seed, init)
            setup_fn = make_pde_setup(beta, seed)
            print(f'\n[{stem}]', flush=True)
            ret = analyze_overlap_per_comp(od, beta, seed, init, setup_fn, k=max(K_LIST))
            if ret is None:
                continue
            epoch_list, Q_by_comp = ret

            for k in K_LIST:
                # (a) per-component temporal overlap (paper Fig 2 style)
                plot_overlap_per_comp(epoch_list, Q_by_comp, beta, seed, init, k,
                                      overlap_k_dirs[k])
                # (b) cross-component overlap vs training step (new analysis)
                ov_by_pair = compute_cross_overlap_series(epoch_list, Q_by_comp, k)
                plot_cross_overlap(epoch_list, Q_by_comp, beta, seed, init, k,
                                   cross_overlap_k_dirs[k])
                all_cross_data[k].append(
                    (beta, seed, init, np.array(epoch_list), ov_by_pair))

        # Multi-beta summary figure per k
        for k in K_LIST:
            plot_cross_overlap_multi_beta(
                all_cross_data[k], k, cross_overlap_k_dirs[k])
    else:
        print('Skipping per-component & cross-component overlap '
              '(pass --comp-hessian to enable).', flush=True)

    # ── Re-generate paper_fig1/2/3 (with early-transition t1 points) ─────────
    if args.run_all:
        _regen_paper_figs(args)

    print('\nAll done.')
    print(f'  f_top         → {COMP_OUT_BASE}/ftop_k{{10,50}}/')
    if args.comp_hessian:
        print(f'  overlap       → {COMP_OUT_BASE}/overlap_k{{10,50}}/')
        print(f'  cross_overlap → {COMP_OUT_BASE}/cross_overlap_k{{10,50}}/')
    print(f'  density       → {DENSITY_OUT}/')
    if args.run_all:
        print(f'  paper figs    → {os.path.join(OUT_BASE, "figs")}/')


def _regen_paper_figs(args):
    """Re-run run_paper_analysis.py --plot-only (with optional beta/seed/init filter)."""
    import subprocess, sys
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          'run_paper_analysis.py')
    cmd = [sys.executable, '-u', script, '--plot-only']
    print(f'\n=== Regenerating paper_fig1/2/3 via run_paper_analysis.py --plot-only ===',
          flush=True)
    result = subprocess.run(cmd, check=False)
    if result.returncode != 0:
        print('  WARNING: run_paper_analysis.py exited with non-zero code '
              f'({result.returncode})', flush=True)
    else:
        print('  paper figs done.', flush=True)


if __name__ == '__main__':
    main()
