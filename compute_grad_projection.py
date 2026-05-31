#!/usr/bin/env python3
"""
compute_grad_projection.py
==========================
For each training step, find the single Ritz vector of each loss component's
Hessian that has the highest alignment with the total gradient.  Plot the
corresponding rank as a function of training epoch — one line per component.

Metric
------
  best_rank(comp, t) = argmax_i  c_i²(comp, t)  + 1      (1-indexed)

  where  c_i²(comp, t) = |v_i^comp(t) · g_total(t)|² / ‖g_total(t)‖²

  v_i^comp : i-th Ritz vector of component comp's Hessian (sorted by
             eigenvalue magnitude, descending).

Visualisation
-------------
  Single panel:
    x-axis : training epoch
    y-axis : rank (integer, 1 = largest-eigenvalue direction)
    4 lines: Total / PDE / BC / IC Hessian subspaces

  Low y-value → g_total is most aligned with the dominant (large-eigenvalue)
  direction of that component's Hessian.
  High y-value → alignment only shows up far down the spectrum.

Modes
-----
  (default)    : all 4 components; pde/bc/ic Lanczos run at every checkpoint.
  --total-only : fast – loads ritz_vecs_qr from snap_e*.npz; skips Lanczos.

Output
------
  output/grad_projection/<run>_best_rank.pdf
  output/grad_projection/<run>_best_rank.csv

Usage
-----
  python compute_grad_projection.py
  python compute_grad_projection.py --pde convection --param 30 --seed 0 --init original
  python compute_grad_projection.py --total-only
  python compute_grad_projection.py --k-max 20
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

# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════
OUT_BASE         = 'output/paper_analysis'
OUT_DIR          = 'output/grad_projection'

K_MAX_DEFAULT    = 50
COMP_NUM_LANCZOS = 60
DATA_SEED        = 0
NF               = 10000
DEVICE           = 'cpu'

COMP_NAMES    = ['total', 'pde', 'bc', 'ic']
COMP_LABELS   = {'total': 'Total', 'pde': 'PDE', 'bc': 'BC', 'ic': 'IC'}
COMP_COLORS   = {'total': '#333333', 'pde': '#e41a1c',
                 'bc':    '#377eb8', 'ic':  '#4daf4a'}
COMP_MARKERS  = {'total': 'o', 'pde': 's', 'bc': '^', 'ic': 'D'}
COMP_LOSS_KEY = {'total': None, 'pde': 'res', 'bc': 'bc', 'ic': 'ic'}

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


def run_stem(pde_type, param, seed, init):
    pk = 'beta' if pde_type == 'convection' else 'rho'
    return f'{pde_type}_{pk}{param:.0f}_seed{seed}_{init}'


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
# Data / model helpers
# ══════════════════════════════════════════════════════════════════════════════
def setup_data(pde_type, param_value):
    _, _, get_pde, get_data, set_random_seed, _, _ = _imports()
    pk = 'beta' if pde_type == 'convection' else 'rho'
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps({pk: float(param_value)}), 'mse')
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)
    return x, t, loss_func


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
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)
    model.load_state_dict(torch.load(best, map_location=DEVICE))
    model.eval()
    return model


def list_snap_epochs(out_dir):
    return sorted(
        int(re.match(r'^snap_e(\d{4})\.npz$', f).group(1))
        for f in os.listdir(out_dir)
        if re.match(r'^snap_e(\d{4})\.npz$', f)
    )


# ══════════════════════════════════════════════════════════════════════════════
# Core computation helpers
# ══════════════════════════════════════════════════════════════════════════════
def _flat_grad(model):
    return np.concatenate([
        p.grad.detach().cpu().numpy().flatten()
        if p.grad is not None else np.zeros(p.numel(), dtype=np.float32)
        for p in model.parameters()
    ]).astype(np.float64)


def get_total_grad(model, x, t, loss_func):
    """Return flat numpy gradient of the total loss."""
    _, _, _, _, _, predict, _ = _imports()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    model.zero_grad()
    out = predict(xf, tf, model)
    lr, lb, li = loss_func(xf, tf, out)
    (lr + lb + li).backward()
    g = _flat_grad(model)
    model.zero_grad()
    return g


def get_comp_ritz(model, x, t, loss_func, comp, num_lanczos):
    """QR-orthonormalised Ritz vectors (columns) for loss component comp."""
    _, _, _, _, _, predict, hessian = _imports()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    h_obj = hessian(model, predict, loss_func, data=(xf, tf),
                    device=DEVICE, loss_comp=COMP_LOSS_KEY[comp])
    _, _, _, vecs_list = h_obj.lanczos_with_ritz(num_iter=num_lanczos, num_run=1)
    Q, _ = np.linalg.qr(vecs_list[0], mode='reduced')
    return Q.astype(np.float64)


def best_rank_and_val(g_total, Q, k_max):
    """
    For each of the first k_max columns of Q, compute
      c_i² = (Q[:,i] · g_total)² / ‖g_total‖²
    Return (best_rank_1indexed, c_best, c2_array).
    """
    gn2 = np.dot(g_total, g_total)
    if gn2 < 1e-30:
        return None, np.nan, None
    k_eff = min(k_max, Q.shape[1])
    projs = Q[:, :k_eff].T @ g_total          # (k_eff,)
    c2    = projs ** 2 / gn2                  # (k_eff,)
    best  = int(np.argmax(c2))
    return best + 1, float(c2[best]), c2      # 1-indexed rank, value, full array


# ══════════════════════════════════════════════════════════════════════════════
# Main analysis
# ══════════════════════════════════════════════════════════════════════════════
def analyze_run(out_dir, pde_type, param_value, k_max, total_only=False):
    """
    Returns dict with:
      epochs      : (T,) int array
      best_rank   : dict comp -> (T,) int array   (1-indexed)
      best_val    : dict comp -> (T,) float array  (c_i²* at best rank)
    """
    all_epochs = list_snap_epochs(out_dir)
    if not all_epochs:
        return None

    comps = ['total'] if total_only else COMP_NAMES

    print(f'  Setting up data ...', flush=True)
    x, t, loss_func = setup_data(pde_type, param_value)

    epochs_list = []
    best_rank = {c: [] for c in comps}
    best_val  = {c: [] for c in comps}

    for epoch in all_epochs:
        print(f'  epoch {epoch:4d} ...', flush=True)
        model = load_model_nearest(out_dir, epoch)
        if model is None:
            continue

        g_total = get_total_grad(model, x, t, loss_func)

        # Ritz vectors per component
        Q = {}
        snap_f = os.path.join(out_dir, f'snap_e{epoch:04d}.npz')
        if os.path.exists(snap_f):
            Q['total'] = np.load(snap_f, allow_pickle=True)[
                'ritz_vecs_qr'].astype(np.float64)
        else:
            Q['total'] = get_comp_ritz(model, x, t, loss_func,
                                       'total', COMP_NUM_LANCZOS)
        if not total_only:
            for comp in ['pde', 'bc', 'ic']:
                Q[comp] = get_comp_ritz(model, x, t, loss_func,
                                        comp, COMP_NUM_LANCZOS)
        del model

        epochs_list.append(epoch)
        for comp in comps:
            br, bv, _ = best_rank_and_val(g_total, Q[comp], k_max)
            best_rank[comp].append(br if br is not None else np.nan)
            best_val[comp].append(bv)

    return {
        'epochs':    np.array(epochs_list),
        'best_rank': {c: np.array(best_rank[c]) for c in comps},
        'best_val':  {c: np.array(best_val[c])  for c in comps},
    }


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════
def plot_best_rank(result, comps, title, out_pdf):
    """
    Two-panel figure:
      Left  — best rank vs epoch  (lower = dominant direction aligned)
      Right — c_i²* at best rank vs epoch  (higher = stronger alignment)
    """
    epochs    = result['epochs']
    best_rank = result['best_rank']
    best_val  = result['best_val']

    fig, (ax_rank, ax_val) = plt.subplots(1, 2, figsize=(11, 4))

    for comp in comps:
        kw = dict(color=COMP_COLORS[comp],
                  marker=COMP_MARKERS[comp],
                  markersize=4, linewidth=1.5,
                  label=COMP_LABELS[comp])
        ax_rank.plot(epochs, best_rank[comp], **kw)
        ax_val.semilogy(epochs, np.maximum(best_val[comp], 1e-9), **kw)

    ax_rank.set_xlabel('Epoch')
    ax_rank.set_ylabel('Rank of best-aligned Ritz vector')
    ax_rank.set_title('Most-aligned rank  $i^* = \\mathrm{argmax}_i\\, c_i^2$')
    ax_rank.set_xlim(epochs[0], epochs[-1])
    ax_rank.yaxis.set_major_locator(plt.MaxNLocator(integer=True))
    ax_rank.grid(True, alpha=0.3)
    ax_rank.legend(fontsize=FONT_SIZE - 1)

    ax_val.set_xlabel('Epoch')
    ax_val.set_ylabel('$c_{i^*}^2$  (alignment strength at best rank)')
    ax_val.set_title('Alignment strength at $i^*$')
    ax_val.set_xlim(epochs[0], epochs[-1])
    ax_val.grid(True, which='both', alpha=0.3)
    ax_val.legend(fontsize=FONT_SIZE - 1)

    fig.suptitle(title, fontsize=FONT_SIZE + 1)
    fig.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


def save_csv(result, comps, out_csv):
    epochs    = result['epochs']
    best_rank = result['best_rank']
    best_val  = result['best_val']
    header    = ['epoch']
    for comp in comps:
        header += [f'best_rank_{comp}', f'best_val_{comp}']
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for t_idx, ep in enumerate(epochs):
            row = [int(ep)]
            for comp in comps:
                row += [best_rank[comp][t_idx], best_val[comp][t_idx]]
            w.writerow(row)
    print(f'  Saved → {out_csv}')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Best-aligned Ritz vector rank vs training step',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--pde',        default=None,
                        choices=['convection', 'reaction'])
    parser.add_argument('--param',      type=float, default=None)
    parser.add_argument('--seed',       type=int,   default=None)
    parser.add_argument('--init',       default=None,
                        choices=['xavier', 'kaiming', 'original'])
    parser.add_argument('--k-max',      type=int, default=K_MAX_DEFAULT,
                        help=f'Number of Ritz vectors to search (default {K_MAX_DEFAULT})')
    parser.add_argument('--total-only', action='store_true',
                        help='Fast mode: total Hessian only (no pde/bc/ic Lanczos)')
    parser.add_argument('--no-csv',     action='store_true')
    args = parser.parse_args()

    if (args.pde and args.param is not None
            and args.seed is not None and args.init is not None):
        pk = 'beta' if args.pde == 'convection' else 'rho'
        od = os.path.join(OUT_BASE,
                          f'{args.pde}_{pk}_{float(args.param)}'
                          f'_seed{args.seed}_{args.init}')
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

    comps = ['total'] if args.total_only else COMP_NAMES
    print(f'Found {len(runs)} run(s)  |  k_max={args.k_max}'
          f'  |  components={comps}')

    for (pde_type, param, seed, init, od) in runs:
        stem_str = run_stem(pde_type, param, seed, init)
        label    = (f'Convection β={param:.0f}' if pde_type == 'convection'
                    else f'Reaction ρ={param:.0f}')
        title    = f'{label}  (seed={seed}, {init})'
        print(f'\n[{stem_str}]  dir: {od}')

        if not os.path.isdir(od):
            print(f'  [SKIP] not found')
            continue

        result = analyze_run(od, pde_type, param, args.k_max,
                             total_only=args.total_only)
        if result is None:
            continue

        mode    = 'total' if args.total_only else 'all'
        out_pdf = os.path.join(OUT_DIR, f'{stem_str}_best_rank_{mode}.pdf')
        plot_best_rank(result, comps, title, out_pdf)

        if not args.no_csv:
            out_csv = os.path.join(OUT_DIR, f'{stem_str}_best_rank_{mode}.csv')
            save_csv(result, comps, out_csv)

    print('\nDone.')


if __name__ == '__main__':
    main()
