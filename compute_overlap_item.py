#!/usr/bin/env python3
"""
compute_overlap_item.py
=======================
Three-panel per-step analysis of component-wise Hessian subspaces.

At every training checkpoint, for each loss component (total/pde/bc/ic):
  1. Compute top-k Ritz vectors  Q_i   of component i's Hessian
  2. Compute gradient             g_i   of component i's loss
  3. Compute gradient             g_tot of total loss

Then produce one figure with three side-by-side panels:

  (a) Cross-component subspace overlap  [left]
      For each pair (i,j): overlap(Q_i, Q_j) = (1/k)||Q_i^T Q_j||_F^2
      Shows whether different loss terms share the same loss landscape.

  (b) Per-component f_top with own subspace  [middle]
      For each component i: f_top_ii = ||Q_i[:,:k]^T g_i||^2 / ||g_i||^2
      Shows how well each component's gradient aligns with its own Hessian.

  (c) Total gradient in each component's subspace  [right]
      For each component i: f_top_i_tot = ||Q_i[:,:k]^T g_tot||^2 / ||g_tot||^2
      Shows how much of the true update step each component's subspace can explain.

For 'total': reuses ritz_vecs_qr from snap_e*.npz  (no extra Lanczos).
For pde/bc/ic: loads model checkpoint + runs Lanczos (COMP_NUM_LANCZOS steps).

Output (one file per k):
  output/overlap_item_10/<run>_overlap_item_k10.pdf / .csv
  output/overlap_item_50/<run>_overlap_item_k50.pdf / .csv

Usage
-----
  python compute_overlap_item.py
  python compute_overlap_item.py --pde convection --param 30 --seed 0 --init original
  python compute_overlap_item.py --k 10          # only k=10
"""

import argparse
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

# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════
OUT_BASE         = 'output/ftop_dense'
OUT_DIRS         = {10: 'output/overlap_item_10', 20: 'output/overlap_item_20',
                    50: 'output/overlap_item_50', 100: 'output/overlap_item_100'}

K_VALUES         = [10, 20, 50]
COMP_NUM_LANCZOS = 110   # supports k up to 100 with margin
DATA_SEED        = 0
NF               = 10000
DEVICE           = 'cpu'

COMP_NAMES  = ['total', 'pde', 'bc', 'ic']
COMP_LABELS = {'total': 'Total', 'pde': 'PDE', 'bc': 'BC', 'ic': 'IC'}
COMP_COLORS = {'total': '#1f77b4', 'pde': '#d62728', 'bc': '#2ca02c', 'ic': '#ff7f0e'}
COMP_LS     = {'total': '-',       'pde': '--',       'bc': '-.',      'ic': ':'}
COMP_LW     = {'total': 2.0,       'pde': 1.6,        'bc': 1.6,       'ic': 1.6}
COMP_LOSS_KEY = {'total': None, 'pde': 'res', 'bc': 'bc', 'ic': 'ic'}

# All 6 pairs for cross-component overlap
PAIRS = [('total', 'pde'), ('total', 'bc'), ('total', 'ic'),
         ('pde', 'bc'),    ('pde', 'ic'),   ('bc', 'ic')]
PAIR_COLORS = ['#9467bd', '#8c564b', '#e377c2',
               '#7f7f7f', '#bcbd22', '#17becf']
PAIR_LS     = ['-', '--', '-.', '-', '--', '-.']

FONT_SIZE = 11
matplotlib.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})


# ══════════════════════════════════════════════════════════════════════════════
# Directory scanning
# ══════════════════════════════════════════════════════════════════════════════
def list_all_runs():
    runs = []
    if not os.path.isdir(OUT_BASE):
        return runs
    for name in sorted(os.listdir(OUT_BASE)):
        path = os.path.join(OUT_BASE, name)
        if not os.path.isdir(path):
            continue
        m = re.match(
            r'^convection_beta_(\d+\.?\d*)_nf(\d+)_seed(\d+)_(\w+)$', name)
        if m:
            runs.append(('convection', float(m.group(1)),
                         int(m.group(3)), m.group(4), path))
            continue
        m = re.match(r'^convection_beta_(\d+\.?\d*)_seed(\d+)_(\w+)$', name)
        if m:
            runs.append(('convection', float(m.group(1)),
                         int(m.group(2)), m.group(3), path))
            continue
        m = re.match(r'^reaction_rho_(\d+\.?\d*)_seed(\d+)_(\w+)$', name)
        if m:
            runs.append(('reaction', float(m.group(1)),
                         int(m.group(2)), m.group(3), path))
            continue
        m = re.match(r'^beta_(\d+\.?\d*)$', name)
        if m:
            runs.append(('convection', float(m.group(1)), 1234, 'xavier', path))
    return runs


def _pde_param_key(pde_type):
    if pde_type == 'convection':
        return 'beta'
    if pde_type == 'wave':
        return 'c'
    return 'rho'


def _pde_folder_prefix(pde_type, param):
    if pde_type == 'convection':
        return f'convection_beta_{float(param)}'
    if pde_type == 'wave':
        return f'wave_c_{float(param)}'
    return f'reaction_rho_{float(param)}'


def run_stem(pde_type, param, seed, init, num_res=None, hidden_dim=None,
             num_layers=None, method=None, w_gpinn=None):
    pk = _pde_param_key(pde_type)
    arch = ''
    if hidden_dim is not None or num_layers is not None:
        w = int(hidden_dim) if hidden_dim is not None else 50
        d = int(num_layers) if num_layers is not None else 4
        arch = f'_w{w}_d{d}'
    if method == 'gpinn':
        if w_gpinn is not None:
            method_sfx = f'_gpinn_wg{float(w_gpinn):.0e}'
        else:
            method_sfx = '_gpinn'
    else:
        method_sfx = f'_{method}' if (method and method != 'lbfgs') else ''
    if num_res is not None:
        return f'{pde_type}_{pk}{param:.0f}_nf{int(num_res)}{arch}_seed{seed}_{init}{method_sfx}'
    return f'{pde_type}_{pk}{param:.0f}{arch}_seed{seed}_{init}{method_sfx}'


# ══════════════════════════════════════════════════════════════════════════════
# Lazy heavy imports
# ══════════════════════════════════════════════════════════════════════════════
def _imports():
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.models import PINN
    from src.train_utils import get_pde, get_data, set_random_seed, predict
    from src.pyhessian import hessian
    return torch, PINN, get_pde, get_data, set_random_seed, predict, hessian


# ══════════════════════════════════════════════════════════════════════════════
# Data / model setup
# ══════════════════════════════════════════════════════════════════════════════
WAVE_BETA_FIXED = 2   # matches run_paper_analysis.py

def setup_data(pde_type, param_value, num_res_override=None, gpinn=False):
    _, _, get_pde, get_data, set_random_seed, _, _ = _imports()
    pk = _pde_param_key(pde_type)
    _params = {pk: float(param_value)}
    if pde_type == 'wave':
        _params['beta'] = WAVE_BETA_FIXED
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps(_params), 'mse', gpinn=gpinn)
    set_random_seed(DATA_SEED)
    nr = int(NF if num_res_override is None else num_res_override)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=nr, device=DEVICE)
    return x, t, loss_func


def _load_model_cfg(out_dir):
    """Read model_config.json from run dir; fall back to defaults."""
    cfg_path = os.path.join(out_dir, 'model_config.json')
    if os.path.exists(cfg_path):
        with open(cfg_path) as _f:
            cfg = json.load(_f)
        return int(cfg.get('hidden_dim', 50)), int(cfg.get('num_layer', 4))
    return 50, 4


def load_model_nearest(out_dir, epoch):
    torch, PINN, *_ = _imports()
    best, best_ep = None, None
    for fname in os.listdir(out_dir):
        m = re.match(r'^model_e(\d{4})\.pt$', fname)
        if not m:
            continue
        ep = int(m.group(1))
        if best_ep is None or abs(ep - epoch) < abs(best_ep - epoch):
            best_ep, best = ep, os.path.join(out_dir, fname)
    if best is None:
        return None
    hidden_dim, num_layer = _load_model_cfg(out_dir)
    model = PINN(in_dim=2, hidden_dim=hidden_dim, out_dim=1, num_layer=num_layer).to(DEVICE)
    model.load_state_dict(torch.load(best, map_location=DEVICE))
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Per-epoch computation
# ══════════════════════════════════════════════════════════════════════════════
def _ritz_for_comp(model, x, t, loss_func, comp, num_lanczos):
    """Return QR-orthonormalised Ritz vectors for one loss component."""
    _, _, _, _, _, predict, hessian = _imports()
    loss_comp = COMP_LOSS_KEY[comp]
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    h_obj = hessian(model, predict, loss_func, data=(xf, tf),
                    device=DEVICE, loss_comp=loss_comp)
    _, _, _, vecs_list = h_obj.lanczos_with_ritz(
        num_iter=num_lanczos, num_run=1)
    Q, _ = np.linalg.qr(vecs_list[0], mode='reduced')
    return Q


def _grad_for_comp(model, x, t, loss_func, comp):
    """Return flat numpy gradient vector for one loss component."""
    _, _, _, _, _, predict, _ = _imports()
    model.zero_grad()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    out = predict(xf, tf, model)
    lr, lb, li = loss_func(xf, tf, out)
    loss_val = {'total': lr + lb + li, 'pde': lr, 'bc': lb, 'ic': li}[comp]
    loss_val.backward()
    g = np.concatenate([
        p.grad.detach().cpu().numpy().flatten()
        if p.grad is not None else np.zeros(p.numel(), dtype=np.float32)
        for p in model.parameters()
    ])
    model.zero_grad()
    return g


def subspace_overlap(Q1, Q2, k):
    A = Q1[:, :k].astype(np.float64).T @ Q2[:, :k].astype(np.float64)
    return float(np.sum(A ** 2)) / k


def ftop(g, Q, k):
    gn2 = float(np.dot(g.astype(np.float64), g.astype(np.float64)))
    if gn2 < 1e-30:
        return np.nan
    p = Q[:, :k].astype(np.float64).T @ g.astype(np.float64)
    return float(min(np.dot(p, p) / gn2, 1.0))


# ══════════════════════════════════════════════════════════════════════════════
# Main per-run analysis
# ══════════════════════════════════════════════════════════════════════════════
def list_snap_epochs(out_dir):
    return sorted(
        int(re.match(r'^snap_e(\d{4})\.npz$', f).group(1))
        for f in os.listdir(out_dir)
        if re.match(r'^snap_e(\d{4})\.npz$', f)
    )


def num_res_from_run_dir(out_dir):
    name = os.path.basename(out_dir.rstrip(os.sep))
    m = re.search(r'_nf(\d+)_', name)
    return int(m.group(1)) if m else None


def analyze_run(
    out_dir,
    pde_type,
    param_value,
    k_values,
    num_res_override=None,
    last_epoch_only: bool = False,
    gpinn: bool = False,
):
    """
    Returns records dict keyed by k:
      epochs            : (T,)
      pair_overlap_{i}_{j}  : (T,)   for each pair (i,j)
      ftop_own_{c}          : (T,)   component c gradient in c's own subspace
      ftop_tot_{c}          : (T,)   total gradient in component c's subspace
    """
    all_epochs = list_snap_epochs(out_dir)
    if not all_epochs:
        return None
    if last_epoch_only:
        all_epochs = [all_epochs[-1]]

    nr = num_res_override if num_res_override is not None else num_res_from_run_dir(out_dir)
    print(f'  Setting up data ... (num_res={nr or NF})', flush=True)
    x, t, loss_func = setup_data(pde_type, param_value, num_res_override=nr, gpinn=gpinn)

    records = {k: {
        'epochs': [],
        **{f'pair_{c1}_{c2}': [] for (c1, c2) in PAIRS},
        **{f'ftop_own_{c}':   [] for c in COMP_NAMES},
        **{f'ftop_tot_{c}':   [] for c in COMP_NAMES},
        'loss_total': [], 'loss_pde': [], 'loss_bc': [], 'loss_ic': [],
    } for k in k_values}

    for epoch in all_epochs:
        print(f'  epoch {epoch:4d}: Lanczos + gradients ...', flush=True)
        model = load_model_nearest(out_dir, epoch)
        if model is None:
            print(f'    [WARN] no checkpoint near epoch {epoch}', flush=True)
            continue

        # ── Ritz vectors ───────────────────────────────────────────────────
        Q = {}
        # total: reuse full snapshot if present; light snaps have no ritz_vecs_qr
        snap_f = os.path.join(out_dir, f'snap_e{epoch:04d}.npz')
        Q_total = None
        if os.path.exists(snap_f):
            z = np.load(snap_f, allow_pickle=True)
            if 'ritz_vecs_qr' in z.files:
                Q_total = np.asarray(z['ritz_vecs_qr'])
        if Q_total is None:
            Q_total = _ritz_for_comp(
                model, x, t, loss_func, 'total', COMP_NUM_LANCZOS)
        Q['total'] = Q_total

        for comp in ['pde', 'bc', 'ic']:
            Q[comp] = _ritz_for_comp(
                model, x, t, loss_func, comp, COMP_NUM_LANCZOS)

        # ── Gradients ──────────────────────────────────────────────────────
        g = {}
        for comp in COMP_NAMES:
            g[comp] = _grad_for_comp(model, x, t, loss_func, comp)
        del model

        # Collect losses from snap file
        snap_f = os.path.join(out_dir, f'snap_e{epoch:04d}.npz')
        snap_losses = None
        if os.path.exists(snap_f):
            L = np.load(snap_f, allow_pickle=True)['losses']
            if L is not None and len(L) >= 4:
                snap_losses = L

        n_ritz = min(Q['total'].shape[1],
                     Q['pde'].shape[1],
                     Q['bc'].shape[1],
                     Q['ic'].shape[1])

        for k in k_values:
            k_eff = min(k, n_ritz)
            records[k]['epochs'].append(epoch)
            if snap_losses is not None:
                records[k]['loss_total'].append(float(snap_losses[0]))
                records[k]['loss_pde'].append(float(snap_losses[1]))
                records[k]['loss_bc'].append(float(snap_losses[2]))
                records[k]['loss_ic'].append(float(snap_losses[3]))
            else:
                for lk in ['loss_total', 'loss_pde', 'loss_bc', 'loss_ic']:
                    records[k][lk].append(np.nan)

            # cross-component overlap
            for (c1, c2) in PAIRS:
                records[k][f'pair_{c1}_{c2}'].append(
                    subspace_overlap(Q[c1], Q[c2], k_eff))

            # f_top: each component with its own subspace
            for c in COMP_NAMES:
                k_c = min(k, Q[c].shape[1])
                records[k][f'ftop_own_{c}'].append(ftop(g[c], Q[c], k_c))

            # f_top: total gradient in each component's subspace
            for c in COMP_NAMES:
                k_c = min(k, Q[c].shape[1])
                records[k][f'ftop_tot_{c}'].append(ftop(g['total'], Q[c], k_c))

    for k in k_values:
        for key in records[k]:
            records[k][key] = np.array(records[k][key])

    return records


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════
LOSS_COLORS = {'total': '#1f77b4', 'pde': '#d62728', 'bc': '#2ca02c', 'ic': '#ff7f0e'}
LOSS_LS     = {'total': '-', 'pde': '--', 'bc': '-.', 'ic': ':'}


def plot_two_panels(records_k, k, title, out_pdf):
    epochs = records_k['epochs']
    max_ep = epochs[-1] if len(epochs) > 0 else 1000

    fig, (ax_pair, ax_tot, ax_loss) = plt.subplots(1, 3, figsize=(15, 4))

    # ── (a) cross-component subspace overlap ──────────────────────────────
    for idx, (c1, c2) in enumerate(PAIRS):
        vals = records_k[f'pair_{c1}_{c2}']
        ax_pair.plot(epochs, vals,
                     label=f'{COMP_LABELS[c1]}–{COMP_LABELS[c2]}',
                     color=PAIR_COLORS[idx],
                     linestyle=PAIR_LS[idx],
                     linewidth=1.6)
    ax_pair.set_xlabel('Epoch')
    ax_pair.set_ylabel('Subspace overlap')
    ax_pair.set_ylim(-0.05, 1.05)
    ax_pair.set_xlim(0, max_ep)
    ax_pair.set_title(f'(a) Cross-component overlap  (k={k})')
    ax_pair.legend(fontsize=FONT_SIZE - 3, loc='upper right', ncol=2)
    ax_pair.grid(True, alpha=0.3)

    # ── (b) total gradient in each component's subspace ───────────────────
    for c in COMP_NAMES:
        vals = records_k[f'ftop_tot_{c}']
        ax_tot.plot(epochs, vals,
                    label=COMP_LABELS[c],
                    color=COMP_COLORS[c],
                    linestyle=COMP_LS[c],
                    linewidth=COMP_LW[c])
    ax_tot.set_xlabel('Epoch')
    ax_tot.set_ylabel(r'$f_{\rm top}$')
    ax_tot.set_ylim(-0.05, 1.05)
    ax_tot.set_xlim(0, max_ep)
    ax_tot.set_title(f'(b) $f_{{\\rm top}}$: total grad in component subspace  (k={k})')
    ax_tot.legend(fontsize=FONT_SIZE - 2, loc='lower right')
    ax_tot.grid(True, alpha=0.3)

    # ── (c) per-component log loss ────────────────────────────────────────
    for name in ['total', 'pde', 'bc', 'ic']:
        vals = np.array(records_k.get(f'loss_{name}', []))
        if len(vals) == 0:
            continue
        ax_loss.semilogy(epochs, vals,
                         color=LOSS_COLORS[name],
                         linestyle=LOSS_LS[name],
                         linewidth=1.8,
                         label=name.upper() if name != 'total' else 'Total')
    ax_loss.set_xlabel('Epoch')
    ax_loss.set_ylabel('Loss (log scale)')
    ax_loss.set_title('(c) Per-component loss')
    ax_loss.legend(fontsize=FONT_SIZE - 2, loc='upper right', ncol=2)
    ax_loss.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=FONT_SIZE + 1, y=1.01)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


def save_csv(records_k, k, out_csv):
    import csv
    epochs = records_k['epochs']
    cols = ([f'pair_{c1}_{c2}' for (c1, c2) in PAIRS] +
            [f'ftop_own_{c}' for c in COMP_NAMES] +
            [f'ftop_tot_{c}' for c in COMP_NAMES])
    header = ['epoch'] + cols
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = __import__('csv').writer(f)
        w.writerow(header)
        for i, ep in enumerate(epochs):
            w.writerow([ep] + [records_k[c][i] for c in cols])
    print(f'  Saved → {out_csv}')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    global OUT_BASE

    parser = argparse.ArgumentParser(
        description='Per-step cross-component subspace overlap + f_top',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--pde',    default=None, choices=['convection', 'reaction', 'wave'])
    parser.add_argument('--param',  type=float,   default=None)
    parser.add_argument('--seed',   type=int,     default=None)
    parser.add_argument('--init',   default=None, choices=['xavier', 'kaiming', 'original'])
    parser.add_argument('--k',       type=int, nargs='+', default=None)
    parser.add_argument('--no-csv',  action='store_true')
    parser.add_argument('--out-base', type=str, default=None,
                        help='Source run directory (default: output/ftop_dense)')
    parser.add_argument('--num-res', type=int, default=None,
                        help='Collocation count (must match training). '
                             'Required for convection_beta_*_nf*_seed* run folders when using explicit --pde.')
    parser.add_argument('--hidden-dim', type=int, default=None,
                        help='Model width used in training (for path construction). '
                             'If set, adds _w{W}_d{D} to folder name when constructing path.')
    parser.add_argument('--method', choices=['lbfgs', 'alm', 'cl', 'gpinn', 'soap'], default=None,
                        help='Training method suffix (alm/cl appended to run dir name)')
    parser.add_argument('--w-gpinn', type=float, default=None,
                        help='gPINN weight; must match training folder _wg… suffix when method=gpinn')
    parser.add_argument('--num-layers', type=int, default=None,
                        help='Model depth used in training (for path construction).')
    parser.add_argument(
        '--last-epoch-only',
        action='store_true',
        help='Only analyze the last available snapshot (one Lanczos pass per k; '
             'for end-of-training overlap).',
    )
    args = parser.parse_args()

    if args.out_base:
        OUT_BASE = args.out_base

    k_values = args.k if args.k else K_VALUES

    if (args.pde and args.param is not None
            and args.seed is not None and args.init is not None):
        pk = _pde_param_key(args.pde)
        arch = ''
        if args.hidden_dim is not None or args.num_layers is not None:
            w = args.hidden_dim if args.hidden_dim is not None else 50
            d = args.num_layers if args.num_layers is not None else 4
            arch = f'_w{w}_d{d}'
        if args.method == 'gpinn':
            if getattr(args, 'w_gpinn', None) is not None:
                _method_sfx = f'_gpinn_wg{float(args.w_gpinn):.0e}'
            else:
                _method_sfx = '_gpinn'
        else:
            _method_sfx = (f'_{args.method}'
                           if (args.method and args.method != 'lbfgs') else '')
        if args.num_res is not None:
            od = os.path.join(
                OUT_BASE,
                f'{args.pde}_{pk}_{float(args.param)}_nf{int(args.num_res)}{arch}'
                f'_seed{args.seed}_{args.init}{_method_sfx}')
        else:
            od = os.path.join(OUT_BASE,
                              f'{args.pde}_{pk}_{float(args.param)}{arch}'
                              f'_seed{args.seed}_{args.init}{_method_sfx}')
        runs = [(args.pde, float(args.param), args.seed, args.init, od)]
    else:
        runs = list_all_runs()
        if args.pde:
            runs = [r for r in runs if r[0] == args.pde]
        if args.param is not None:
            runs = [r for r in runs if r[1] == float(args.param)]
        if args.seed is not None:
            runs = [r for r in runs if r[2] == args.seed]
        if args.init is not None:
            runs = [r for r in runs if r[3] == args.init]

    if not runs:
        print('No matching runs found.')
        return

    print(f'Found {len(runs)} run(s)  |  k = {k_values}')

    for (pde_type, param, seed, init, od) in runs:
        nr = args.num_res if (args.pde and args.param is not None
                              and args.seed is not None and args.init is not None
                              and args.num_res is not None) else num_res_from_run_dir(od)
        stem_str = run_stem(pde_type, param, seed, init, num_res=nr,
                            hidden_dim=getattr(args, 'hidden_dim', None),
                            num_layers=getattr(args, 'num_layers', None),
                            method=getattr(args, 'method', None),
                            w_gpinn=getattr(args, 'w_gpinn', None))
        label    = (f'Convection β={param:.0f}' if pde_type == 'convection'
                    else f'Wave c={param:.0f}' if pde_type == 'wave'
                    else f'Reaction ρ={param:.0f}')
        title    = f'{label}  (seed={seed}, {init})'
        print(f'\n[{stem_str}]  dir: {od}')

        if not os.path.isdir(od):
            print(f'  [SKIP] not found')
            continue

        _gpinn_flag = (getattr(args, 'method', None) == 'gpinn')
        records = analyze_run(
            od,
            pde_type,
            param,
            k_values,
            num_res_override=nr,
            last_epoch_only=args.last_epoch_only,
            gpinn=_gpinn_flag,
        )
        if records is None:
            continue

        for k in k_values:
            out_dir = OUT_DIRS[k] if k in OUT_DIRS else f'output/overlap_item_{k}'
            out_pdf = os.path.join(out_dir, f'{stem_str}_overlap_item_k{k}.pdf')
            plot_two_panels(records[k], k, title, out_pdf)
            if not args.no_csv:
                out_csv = os.path.join(out_dir, f'{stem_str}_overlap_item_k{k}.csv')
                save_csv(records[k], k, out_csv)

    print('\nDone.')


if __name__ == '__main__':
    main()
