#!/usr/bin/env python3
"""
compute_ftop_comprehensive.py
==============================
Four figure types for the top-k subspace analysis (epoch 0-300):

  (B) g_comp  → Q_total  :  per-component gradient in TOTAL Hessian subspace
  (A) g_comp  → Q_comp   :  per-component gradient in its OWN Hessian subspace
  (C) g_total → Q_comp   :  total gradient in each COMPONENT Hessian subspace
  (D) log loss per component vs epoch

Formula (identical to Gur-Ari et al. 2018, eq. 2):
  f_top(g, Q_k, k) = ‖Q_k[:,:k]ᵀ g‖² / ‖g‖²
  where Q_k are column-orthonormal top-k Hessian Ritz vectors.

Q_total is loaded directly from pre-saved snap_e*.npz (no extra Lanczos).
Q_comp  is computed via Lanczos on the fly and **cached** to disk so repeated
runs are fast.

Config
------
  K_VALUES  = [10, 20, 50]
  MAX_EPOCH = 300
  BETAS     = [5, 10, 20, 30, 40, 50, 70, 150]   (convection only)
  SEEDS     = [0, 1, 2]
  NF        = 10000

Output
------
  output/ftop_comprehensive/B_comp_total/   – (B) PDFs and CSVs
  output/ftop_comprehensive/A_own/          – (A) PDFs and CSVs
  output/ftop_comprehensive/C_total_comp/   – (C) PDFs and CSVs
  output/ftop_comprehensive/D_loss/         – (D) PDFs
  output/ftop_comprehensive/cache/          – cached Q_comp npz files

Usage
-----
  python compute_ftop_comprehensive.py                 # all runs
  python compute_ftop_comprehensive.py --beta 30 --seed 0
  python compute_ftop_comprehensive.py --no-own        # skip expensive A/C
  python compute_ftop_comprehensive.py --overview      # per-k overview plots
"""

import argparse
import csv
import json
import os
import re
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict

# ─── pyhessian (lazy) ─────────────────────────────────────────────────────────
_pyhessian_cache = {}
def _get_hessian_cls():
    if 'hessian' not in _pyhessian_cache:
        import torch
        sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), 'src'))
        from pyhessian import hessian as HessianCls
        _pyhessian_cache['hessian'] = HessianCls
        _pyhessian_cache['torch'] = torch
    return _pyhessian_cache['hessian'], _pyhessian_cache['torch']

# ─── Config ───────────────────────────────────────────────────────────────────
OUT_BASE  = 'output/ftop_dense'      # dense-checkpoint training output
OUT_ROOT  = 'output/ftop_k'          # analysis output (4-panel figures)
CACHE_DIR = os.path.join(OUT_ROOT, 'cache')

K_VALUES        = [10, 20, 50]
MAX_EPOCH       = 300
BETAS_WANT      = [5, 10, 20, 30, 40, 50, 70, 150]
SEEDS_WANT      = [0, 1, 2]
NF              = 10000
DEVICE          = 'cpu'
DATA_SEED       = 0
NUM_LAYERS      = 4
NUM_NEURONS     = 50
COMP_NUM_LANCZOS = 60   # Lanczos iters for per-component Ritz vectors

COMP_NAMES  = ['total', 'pde', 'bc', 'ic']
COMP_LABELS = {'total': 'Total', 'pde': 'PDE', 'bc': 'BC', 'ic': 'IC'}
COMP_COLORS = {'total': '#1f77b4', 'pde': '#d62728', 'bc': '#2ca02c', 'ic': '#ff7f0e'}
COMP_LS     = {'total': '-',       'pde': '--',      'bc': '-.',      'ic': ':'}
COMP_LW     = {'total': 2.0,       'pde': 1.6,       'bc': 1.6,       'ic': 1.6}

FONT_SIZE = 11
matplotlib.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})


# ══════════════════════════════════════════════════════════════════════════════
# Directory / file helpers
# ══════════════════════════════════════════════════════════════════════════════
def list_all_runs():
    runs = []
    if not os.path.isdir(OUT_BASE):
        return runs
    for name in sorted(os.listdir(OUT_BASE)):
        path = os.path.join(OUT_BASE, name)
        if not os.path.isdir(path):
            continue
        m = re.match(r'^convection_beta_([\d.]+)_seed(\d+)_(\w+)$', name)
        if m:
            runs.append(('convection', float(m.group(1)),
                         int(m.group(2)), m.group(3), path))
    return runs


def run_stem(pde, param, seed, init):
    return f'{pde}_beta{param:.0f}_seed{seed}_{init}'


def list_snap_epochs(out_dir, max_epoch=MAX_EPOCH):
    epochs = []
    for fname in sorted(os.listdir(out_dir)):
        m = re.match(r'^snap_e(\d{4})\.npz$', fname)
        if m:
            ep = int(m.group(1))
            if ep <= max_epoch:
                epochs.append(ep)
    return sorted(epochs)


def load_snap(out_dir, epoch):
    f = os.path.join(out_dir, f'snap_e{epoch:04d}.npz')
    if not os.path.exists(f):
        return None
    return dict(np.load(f, allow_pickle=True))


def load_model(out_dir, epoch):
    best, best_ep = None, None
    for fname in sorted(os.listdir(out_dir)):
        m = re.match(r'^model_e(\d{4})\.pt$', fname)
        if not m:
            continue
        ep = int(m.group(1))
        if best_ep is None or abs(ep - epoch) < abs(best_ep - epoch):
            best_ep, best = ep, os.path.join(out_dir, fname)
    if best is None:
        return None
    _, torch = _get_hessian_cls()
    model = PINN(in_dim=2, hidden_dim=NUM_NEURONS, out_dim=1,
                 num_layer=NUM_LAYERS).to(DEVICE)
    model.load_state_dict(torch.load(best, map_location=DEVICE))
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# PDE / data setup
# ══════════════════════════════════════════════════════════════════════════════
def setup_data(pde_type, param_value):
    pk = 'beta' if pde_type == 'convection' else 'rho'
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps({pk: float(param_value)}), 'mse')
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)
    return x, t, loss_func


# ══════════════════════════════════════════════════════════════════════════════
# f_top
# ══════════════════════════════════════════════════════════════════════════════
def ftop(g, Q, k):
    """f_top = ‖Q[:,:k]ᵀ g‖² / ‖g‖²  (Gur-Ari et al. 2018 eq. 2)"""
    n2 = float(np.dot(g, g))
    if n2 < 1e-30:
        return np.nan
    k_eff = min(k, Q.shape[1])
    p = Q[:, :k_eff].T @ g.astype(np.float64)
    return float(min(np.dot(p, p) / n2, 1.0))


# ══════════════════════════════════════════════════════════════════════════════
# Per-component gradients
# ══════════════════════════════════════════════════════════════════════════════
def comp_gradients(model, x, t, loss_func):
    grads = {}
    for comp in COMP_NAMES:
        model.zero_grad()
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        xf = (xr, x[1], x[2], x[3])
        tf = (tr, t[1], t[2], t[3])
        out = predict(xf, tf, model)
        lr, lb, li = loss_func(xf, tf, out)
        if   comp == 'total': lv = lr + lb + li
        elif comp == 'pde':   lv = lr
        elif comp == 'bc':    lv = lb
        elif comp == 'ic':    lv = li
        lv.backward()
        g = np.concatenate([
            p.grad.detach().cpu().numpy().flatten()
            if p.grad is not None else np.zeros(p.numel(), dtype=np.float32)
            for p in model.parameters()
        ])
        grads[comp] = g.astype(np.float64)
    model.zero_grad()
    return grads


# ══════════════════════════════════════════════════════════════════════════════
# Per-component Ritz vectors (with disk cache)
# ══════════════════════════════════════════════════════════════════════════════
COMP_LOSS_KEY = {'total': None, 'pde': 'res', 'bc': 'bc', 'ic': 'ic'}

def q_cache_path(stem, epoch, comp):
    return os.path.join(CACHE_DIR, f'{stem}_e{epoch:04d}_{comp}_Q.npz')


def compute_q_comp(model, x, t, loss_func, comp, num_lanczos=COMP_NUM_LANCZOS):
    HessianCls, _ = _get_hessian_cls()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    h = HessianCls(model, predict, loss_func,
                   data=(xf, tf), device=DEVICE,
                   loss_comp=COMP_LOSS_KEY[comp])
    _, _, _, vecs_list = h.lanczos_with_ritz(num_iter=num_lanczos, num_run=1)
    Q, _ = np.linalg.qr(vecs_list[0], mode='reduced')
    return Q.astype(np.float64)


def get_q_comp(model, x, t, loss_func, comp, stem, epoch, force=False):
    """Return Q_comp; load from cache if available, otherwise compute & cache."""
    os.makedirs(CACHE_DIR, exist_ok=True)
    cpath = q_cache_path(stem, epoch, comp)
    if not force and os.path.exists(cpath):
        return np.load(cpath)['Q']
    print(f'      Lanczos [{comp}] epoch={epoch} …', flush=True)
    Q = compute_q_comp(model, x, t, loss_func, comp)
    np.savez_compressed(cpath, Q=Q)
    return Q


# ══════════════════════════════════════════════════════════════════════════════
# Main per-run analysis
# ══════════════════════════════════════════════════════════════════════════════
def analyze_run(pde, param, seed, init, out_dir, compute_own=True):
    """
    Returns dict with keys:
      epochs, loss_total/pde/bc/ic,
      B_{comp}_k{k}   (g_comp on Q_total),
      A_{comp}_k{k}   (g_comp on Q_comp)   [if compute_own]
      C_{comp}_k{k}   (g_total on Q_comp)  [if compute_own]
    """
    snap_epochs = list_snap_epochs(out_dir)
    if not snap_epochs:
        print(f'  [SKIP] no snaps ≤{MAX_EPOCH} in {out_dir}')
        return None

    stem = run_stem(pde, param, seed, init)
    print(f'\n  {stem}: {len(snap_epochs)} snaps  ({snap_epochs[0]}…{snap_epochs[-1]})')

    x, t, loss_func = setup_data(pde, param)

    rec = {
        'epochs': [],
        **{f'loss_{c}': [] for c in COMP_NAMES},
        **{f'B_{c}_k{k}': [] for c in COMP_NAMES for k in K_VALUES},
    }
    if compute_own:
        rec.update({f'A_{c}_k{k}': [] for c in COMP_NAMES for k in K_VALUES})
        rec.update({f'C_{c}_k{k}': [] for c in COMP_NAMES for k in K_VALUES})

    for epoch in snap_epochs:
        snap = load_snap(out_dir, epoch)
        if snap is None:
            continue
        losses_arr = snap['losses']          # [total, pde, bc, ic]
        Q_total    = snap['ritz_vecs_qr']   # (n_params, n_ritz) orthonormal

        model = load_model(out_dir, epoch)
        if model is None:
            print(f'    [WARN] no model near epoch {epoch}, skip')
            continue

        print(f'    epoch {epoch:3d}: gradients …', end='', flush=True)
        grads = comp_gradients(model, x, t, loss_func)

        # (B) g_comp on Q_total
        for c in COMP_NAMES:
            for k in K_VALUES:
                rec[f'B_{c}_k{k}'].append(ftop(grads[c], Q_total, k))

        # (A) and (C): need Q_comp per component
        if compute_own:
            print(' Lanczos …', end='', flush=True)
            for c in COMP_NAMES:
                Q_c = get_q_comp(model, x, t, loss_func, c, stem, epoch)
                for k in K_VALUES:
                    rec[f'A_{c}_k{k}'].append(ftop(grads[c],       Q_c, k))
                    rec[f'C_{c}_k{k}'].append(ftop(grads['total'],  Q_c, k))
        print(' done')

        rec['epochs'].append(epoch)
        for i, c in enumerate(COMP_NAMES):
            rec[f'loss_{c}'].append(float(losses_arr[i]))

        del model

    for key in rec:
        rec[key] = np.array(rec[key])
    return rec


# ══════════════════════════════════════════════════════════════════════════════
# Plotting — combined 4-panel figure
# ══════════════════════════════════════════════════════════════════════════════
PANEL_TITLES = {
    'B': 'g_comp → Q_total  (component grad in total subspace)',
    'A': 'g_comp → Q_comp  (component grad in own subspace)',
    'C': 'g_total → Q_comp  (total grad in component subspace)',
    'D': 'Per-component loss',
}


def _draw_ftop_ax(ax, rec, fig_prefix, k):
    """Draw 4 f_top curves (total/pde/bc/ic) on ax."""
    epochs = rec['epochs']
    for c in COMP_NAMES:
        key = f'{fig_prefix}_{c}_k{k}'
        if key not in rec:
            continue
        ax.plot(epochs, rec[key],
                color=COMP_COLORS[c], ls=COMP_LS[c], lw=COMP_LW[c],
                label=COMP_LABELS[c])
    ax.set_xlabel('Epoch', fontsize=9)
    ax.set_ylabel(f'$f_{{\\rm top}}$  k={k}', fontsize=9)
    ax.set_title(PANEL_TITLES[fig_prefix], fontsize=9)
    ax.set_ylim(-0.05, 1.05)
    ax.legend(fontsize=7, loc='best', ncol=2)
    ax.grid(True, alpha=0.3)


def _draw_loss_ax(ax, rec):
    """Draw log-scale loss curves on ax."""
    epochs = rec['epochs']
    for c in COMP_NAMES:
        ax.semilogy(epochs, rec[f'loss_{c}'],
                    color=COMP_COLORS[c], ls=COMP_LS[c], lw=COMP_LW[c],
                    label=COMP_LABELS[c])
    ax.set_xlabel('Epoch', fontsize=9)
    ax.set_ylabel('Loss', fontsize=9)
    ax.set_title(PANEL_TITLES['D'], fontsize=9)
    ax.legend(fontsize=7, loc='best', ncol=2)
    ax.grid(True, alpha=0.3)


def plot_combined(rec, k, title, out_dir, stem, compute_own=True):
    """
    One combined 2×2 figure per (stem, k):
      [A] g_comp→Q_comp   [B] g_comp→Q_total
      [C] g_total→Q_comp  [D] log loss
    Saves to out_dir/{stem}_k{k}.pdf
    """
    os.makedirs(out_dir, exist_ok=True)

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    fig.suptitle(title, fontsize=FONT_SIZE + 1)

    if compute_own:
        _draw_ftop_ax(axes[0, 0], rec, 'A', k)
    else:
        axes[0, 0].set_visible(False)

    _draw_ftop_ax(axes[0, 1], rec, 'B', k)

    if compute_own:
        _draw_ftop_ax(axes[1, 0], rec, 'C', k)
    else:
        axes[1, 0].set_visible(False)

    _draw_loss_ax(axes[1, 1], rec)

    plt.tight_layout()
    pdf = os.path.join(out_dir, f'{stem}_k{k}.pdf')
    fig.savefig(pdf, bbox_inches='tight')
    plt.close(fig)
    return pdf


def save_csv(rec, stem, k, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, f'{stem}_k{k}.csv')
    epochs = rec['epochs']
    prefixes = ['B'] + (['A', 'C'] if f'A_total_k{k}' in rec else [])
    with open(path, 'w', newline='') as f:
        writer = csv.writer(f)
        header = ['epoch']
        for pfx in prefixes:
            header += [f'{pfx}_{c}' for c in COMP_NAMES]
        header += [f'loss_{c}' for c in COMP_NAMES]
        writer.writerow(header)
        for i, ep in enumerate(epochs):
            row = [ep]
            for pfx in prefixes:
                row += [rec.get(f'{pfx}_{c}_k{k}', [np.nan] * len(epochs))[i]
                        for c in COMP_NAMES]
            row += [rec[f'loss_{c}'][i] for c in COMP_NAMES]
            writer.writerow(row)


# ══════════════════════════════════════════════════════════════════════════════
# Overview: per-k, all betas (mean ± std over seeds)
# ══════════════════════════════════════════════════════════════════════════════
def plot_overview(all_records, fig_prefix, title_prefix, k, out_dir):
    """
    Grid: rows = betas, 1 column.
    Each cell: 4 component f_top curves (mean over seeds, shaded ± std).
    """
    betas = sorted(set(b for (b, s) in all_records))
    n_beta = len(betas)
    fig, axes = plt.subplots(n_beta, 1, figsize=(7, 2.8 * n_beta), sharex=False)
    if n_beta == 1:
        axes = [axes]

    for ax, beta in zip(axes, betas):
        seed_recs = [all_records[(beta, s)] for s in SEEDS_WANT
                     if (beta, s) in all_records and all_records[(beta, s)] is not None]
        if not seed_recs:
            ax.set_title(f'β={beta:.0f} – no data')
            continue

        # align by epochs (use first seed's epochs)
        epochs = seed_recs[0]['epochs']
        for c in COMP_NAMES:
            key = f'{fig_prefix}_{c}_k{k}'
            if key not in seed_recs[0]:
                continue
            vals_all = []
            for sr in seed_recs:
                if len(sr['epochs']) == len(epochs):
                    vals_all.append(sr[key])
            if not vals_all:
                continue
            vals_all = np.array(vals_all)
            mean = vals_all.mean(0)
            std  = vals_all.std(0)
            ax.plot(epochs, mean, color=COMP_COLORS[c], ls=COMP_LS[c],
                    lw=COMP_LW[c], label=COMP_LABELS[c])
            ax.fill_between(epochs, mean - std, mean + std,
                            color=COMP_COLORS[c], alpha=0.15)

        ax.set_title(f'β={beta:.0f}', fontsize=FONT_SIZE)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(f'$f_{{top}}$ k={k}')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=7, loc='best', ncol=2)
        ax.grid(True, alpha=0.3)

    fig.suptitle(f'{title_prefix}  k={k}', fontsize=FONT_SIZE + 1, y=1.01)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, f'overview_{fig_prefix}_k{k}.pdf')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'  [PLOT] {out}')


def plot_loss_overview(all_records, out_dir):
    betas = sorted(set(b for (b, s) in all_records))
    n_beta = len(betas)
    fig, axes = plt.subplots(n_beta, 1, figsize=(7, 2.8 * n_beta), sharex=False)
    if n_beta == 1:
        axes = [axes]

    for ax, beta in zip(axes, betas):
        seed_recs = [all_records[(beta, s)] for s in SEEDS_WANT
                     if (beta, s) in all_records and all_records[(beta, s)] is not None]
        if not seed_recs:
            ax.set_title(f'β={beta:.0f} – no data')
            continue
        epochs = seed_recs[0]['epochs']
        for c in COMP_NAMES:
            vals_all = [sr[f'loss_{c}'] for sr in seed_recs
                        if len(sr['epochs']) == len(epochs)]
            if not vals_all:
                continue
            vals_all = np.array(vals_all)
            mean = vals_all.mean(0)
            std  = vals_all.std(0)
            ax.semilogy(epochs, mean, color=COMP_COLORS[c], ls=COMP_LS[c],
                        lw=COMP_LW[c], label=COMP_LABELS[c])
            ax.fill_between(epochs, np.maximum(mean - std, 1e-10),
                            mean + std, color=COMP_COLORS[c], alpha=0.15)
        ax.set_title(f'β={beta:.0f}', fontsize=FONT_SIZE)
        ax.set_xlabel('Epoch')
        ax.set_ylabel('Loss (log)')
        ax.legend(fontsize=7, loc='best', ncol=2)
        ax.grid(True, alpha=0.3)

    fig.suptitle('Per-component loss (mean ± std over seeds)', fontsize=FONT_SIZE + 1, y=1.01)
    plt.tight_layout()
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, 'overview_loss.pdf')
    fig.savefig(out, bbox_inches='tight')
    plt.close(fig)
    print(f'  [PLOT] {out}')


# ══════════════════════════════════════════════════════════════════════════════
# Main
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--beta',       type=float, default=None,
                        help='Only run this beta value')
    parser.add_argument('--seed',       type=int,   default=None)
    parser.add_argument('--pde',        type=str,   default=None)
    parser.add_argument('--param',      type=float, default=None)
    parser.add_argument('--init',       type=str,   default=None)
    parser.add_argument('--k',          type=int,   default=None,
                        help='Override K_VALUES with a single value')
    parser.add_argument('--out-base',   type=str,   default=None,
                        help='Override OUT_BASE source directory')
    parser.add_argument('--no-own',     action='store_true',
                        help='Skip per-component Ritz (figs A and C) — much faster')
    parser.add_argument('--overview-only', action='store_true',
                        help='Skip per-run plots; only generate overview figures')
    parser.add_argument('--force-lanczos', action='store_true',
                        help='Recompute Ritz vectors even if cache exists')
    args = parser.parse_args()

    if args.out_base:
        global OUT_BASE
        OUT_BASE = args.out_base
    if args.k is not None:
        global K_VALUES
        K_VALUES = [args.k]
    if args.beta is not None and args.param is None:
        args.param = args.beta
    if args.pde is not None and args.param is not None and args.seed is not None:
        args.beta = args.param

    compute_own = not args.no_own

    all_runs = list_all_runs()
    # filter
    if args.beta is not None or args.param is not None:
        want = args.param if args.param is not None else args.beta
        all_runs = [r for r in all_runs if r[1] == want]
    else:
        all_runs = [r for r in all_runs if r[1] in BETAS_WANT]
    if args.seed is not None:
        all_runs = [r for r in all_runs if r[2] == args.seed]
    else:
        all_runs = [r for r in all_runs if r[2] in SEEDS_WANT]
    if args.init is not None:
        all_runs = [r for r in all_runs if r[3] == args.init]

    print(f'Processing {len(all_runs)} runs  (compute_own={compute_own})\n')

    # ── per-run analysis ──────────────────────────────────────────────────────
    all_records = {}     # (beta, seed) -> rec

    for pde, param, seed, init, out_dir in all_runs:
        stem = run_stem(pde, param, seed, init)
        print(f'[RUN] {stem}')

        rec = analyze_run(pde, param, seed, init, out_dir,
                          compute_own=compute_own)
        all_records[(param, seed)] = rec
        if rec is None:
            continue

        if args.overview_only:
            continue

        # ── per-run combined 4-panel plots (one PDF per k) ────────────────────
        for k in K_VALUES:
            title_str = f'β={param:.0f}  seed={seed}  k={k}'
            pdf = plot_combined(rec, k, title_str, OUT_ROOT, stem,
                                compute_own=compute_own)
            print(f'    [PLOT] {pdf}')
            save_csv(rec, stem, k, OUT_ROOT)

    # ── overview plots (mean ± std over seeds) ────────────────────────────────
    print('\n[OVERVIEW PLOTS]')
    overview_dir = os.path.join(OUT_ROOT, 'overview')
    for fig_key, title in [('B', 'g_comp → Q_total'),
                            ('A', 'g_comp → Q_own'),
                            ('C', 'g_total → Q_comp')]:
        if fig_key in ('A', 'C') and not compute_own:
            continue
        for k in K_VALUES:
            plot_overview(all_records, fig_key, title, k,
                          os.path.join(overview_dir, fig_key))

    plot_loss_overview(all_records, os.path.join(overview_dir, 'D_loss'))

    print('\nDone.')


if __name__ == '__main__':
    main()
