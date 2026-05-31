#!/usr/bin/env python3
"""
compute_ftop_update_comp.py  (Step 10 — update-direction version of Step 4)
===========================================================================
Step 4 asks: "how much of each component's gradient lives in the top-k
subspace of the TOTAL Hessian?" → 4 curves (g_total/pde/bc/ic → Q_total).

Step 10 asks the complementary question: "how much of the actual parameter
update Δθ_t lives in each component's Hessian top-k subspace?" → 4 curves
(Δθ → Q_total/pde/bc/ic).

The only change from Step 4 is:
  • The vector being projected is  Δθ_t  (actual L-BFGS update, from
    update_vectors.npz) instead of the instantaneous gradient g_comp.
  • We project onto all four component subspaces (instead of only Q_total).
  • x-axis remains epoch (snapshot epochs), same as Step 4.

At each snapshot epoch the nearest recorded step in update_vectors.npz is
used to obtain Δθ.

Requires update_vectors.npz in the run directory:
    python run_paper_analysis.py --log-updates ...

Output
------
  output/update_ftop_k10/<run>_update_ftop_k10.pdf / .csv
  output/update_ftop_k50/<run>_update_ftop_k50.pdf / .csv

Usage
-----
  python compute_ftop_update_comp.py
  python compute_ftop_update_comp.py --pde convection --param 30 --seed 0 --init original
  python compute_ftop_update_comp.py --k 10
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
OUT_DIRS         = {10: 'output/update_ftop_k10', 50: 'output/update_ftop_k50'}

K_VALUES         = [10, 50]
COMP_NUM_LANCZOS = 60
DATA_SEED        = 0
NF               = 10000
DEVICE           = 'cpu'

COMP_NAMES    = ['total', 'pde', 'bc', 'ic']
COMP_LABELS   = {'total': 'Total', 'pde': 'PDE', 'bc': 'BC', 'ic': 'IC'}
COMP_COLORS   = {'total': '#1f77b4', 'pde': '#d62728', 'bc': '#2ca02c', 'ic': '#ff7f0e'}
COMP_LS       = {'total': '-',       'pde': '--',       'bc': '-.',      'ic': ':'}
COMP_LW       = {'total': 2.0,       'pde': 1.6,        'bc': 1.6,       'ic': 1.6}
COMP_LOSS_KEY = {'total': None, 'pde': 'res', 'bc': 'bc', 'ic': 'ic'}

FONT_SIZE = 11
matplotlib.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})


# ══════════════════════════════════════════════════════════════════════════════
# Directory helpers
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
    return runs


def run_stem(pde_type, param, seed, init):
    pk = 'beta' if pde_type == 'convection' else 'rho'
    return f'{pde_type}_{pk}{param:.0f}_seed{seed}_{init}'


def list_snap_epochs(out_dir):
    return sorted(
        int(re.match(r'^snap_e(\d{4})\.npz$', f).group(1))
        for f in os.listdir(out_dir)
        if re.match(r'^snap_e(\d{4})\.npz$', f)
    )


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
    torch, PINN, *_ = _imports()
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)
    model.load_state_dict(torch.load(best, map_location=DEVICE))
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Core helpers
# ══════════════════════════════════════════════════════════════════════════════
def get_delta_at_epoch(update_data, epoch):
    """Return Δθ from update_vectors.npz nearest to the given snapshot epoch."""
    steps = update_data['steps']
    idx   = int(np.argmin(np.abs(steps - epoch)))
    return update_data['updates'][idx].astype(np.float64), int(steps[idx])


def ritz_for_comp(model, x, t, loss_func, comp, num_lanczos):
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


def ftop(vec, Q, k):
    """f_top(k) = ‖Q[:,:k]ᵀ vec‖² / ‖vec‖²"""
    n2 = float(np.dot(vec, vec))
    if n2 < 1e-30:
        return np.nan
    k_eff = min(k, Q.shape[1])
    p = Q[:, :k_eff].T @ vec
    return float(min(np.dot(p, p) / n2, 1.0))


# ══════════════════════════════════════════════════════════════════════════════
# Main per-run analysis
# ══════════════════════════════════════════════════════════════════════════════
def analyze_run(out_dir, pde_type, param_value, k_values):
    """
    For each snapshot epoch:
      1. Load Δθ from update_vectors.npz (nearest step)
      2. Get Q_comp for each component (total from snap; pde/bc/ic via Lanczos)
      3. Compute f_top(Δθ, Q_comp, k) for each component and each k

    Returns dict keyed by k:
      {'epochs': [...], 'ftop_update_total': [...], 'ftop_update_pde': [...], ...}
    """
    vecs_file = os.path.join(out_dir, 'update_vectors.npz')
    if not os.path.exists(vecs_file):
        print('  [SKIP] update_vectors.npz not found. '
              'Re-train with --log-updates.', flush=True)
        return None

    snap_epochs = list_snap_epochs(out_dir)
    if not snap_epochs:
        print('  [SKIP] no snapshots found.', flush=True)
        return None

    update_data = np.load(vecs_file)

    print('  Setting up data …', flush=True)
    x, t, loss_func = setup_data(pde_type, param_value)

    records = {k: {'epochs': [], **{f'ftop_update_{c}': [] for c in COMP_NAMES}}
               for k in k_values}

    for epoch in snap_epochs:
        delta, matched_step = get_delta_at_epoch(update_data, epoch)
        print(f'  epoch {epoch:4d} (using step {matched_step}) – Lanczos …',
              flush=True)

        model = load_model_nearest(out_dir, epoch)
        if model is None:
            continue

        # Q for each component
        Q = {}
        snap_f = os.path.join(out_dir, f'snap_e{epoch:04d}.npz')
        if os.path.exists(snap_f):
            Q['total'] = np.load(snap_f, allow_pickle=True)['ritz_vecs_qr'].astype(np.float64)
        else:
            Q['total'] = ritz_for_comp(model, x, t, loss_func, 'total', COMP_NUM_LANCZOS)
        for comp in ['pde', 'bc', 'ic']:
            Q[comp] = ritz_for_comp(model, x, t, loss_func, comp, COMP_NUM_LANCZOS)
        del model

        for k in k_values:
            records[k]['epochs'].append(epoch)
            for comp in COMP_NAMES:
                records[k][f'ftop_update_{comp}'].append(ftop(delta, Q[comp], k))

    for k in k_values:
        for key in records[k]:
            records[k][key] = np.array(records[k][key])

    return records


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════
def plot_ftop_update(records_k, k, title, out_pdf):
    """Single-panel figure: f_top(Δθ, Q_comp, k) vs epoch, 4 curves."""
    epochs  = records_k['epochs']
    max_ep  = epochs[-1] if len(epochs) > 0 else 1000

    fig, ax = plt.subplots(figsize=(7, 4))

    for comp in COMP_NAMES:
        vals = records_k[f'ftop_update_{comp}']
        ax.plot(epochs, vals,
                label=f'$Q_{{\\rm {COMP_LABELS[comp]}}}$',
                color=COMP_COLORS[comp],
                linestyle=COMP_LS[comp],
                linewidth=COMP_LW[comp])

    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'$f_{\rm top}(\Delta\theta,\,Q_{\rm comp},\,k)$')
    ax.set_title(
        f'$\\Delta\\theta$ in component Hessian subspace  (k={k})\n'
        r'Fraction of actual update explained by each top-$k$ Hessian subspace')
    ax.set_ylim(-0.05, 1.05)
    ax.set_xlim(0, max_ep)
    ax.legend(fontsize=FONT_SIZE - 1)
    ax.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=FONT_SIZE + 1)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


def save_csv(records_k, k, out_csv):
    epochs = records_k['epochs']
    cols   = [f'ftop_update_{c}' for c in COMP_NAMES]
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch'] + [f'ftop_update_{c}_k{k}' for c in COMP_NAMES])
        for i, ep in enumerate(epochs):
            w.writerow([ep] + [records_k[c][i] for c in cols])
    print(f'  Saved → {out_csv}')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='f_top(Δθ) in each component Hessian subspace vs epoch',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--pde',    default=None, choices=['convection', 'reaction'])
    parser.add_argument('--param',  type=float,   default=None)
    parser.add_argument('--seed',   type=int,     default=None)
    parser.add_argument('--init',   default=None,
                        choices=['xavier', 'kaiming', 'original'])
    parser.add_argument('--k',      type=int,     default=None,
                        help='Single k value (default: both 10 and 50)')
    parser.add_argument('--no-csv', action='store_true')
    args = parser.parse_args()

    k_values = [args.k] if args.k else K_VALUES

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

    print(f'Found {len(runs)} run(s)  |  k={k_values}')

    for (pde_type, param, seed, init, od) in runs:
        stem_str = run_stem(pde_type, param, seed, init)
        label    = (f'Convection β={param:.0f}' if pde_type == 'convection'
                    else f'Reaction ρ={param:.0f}')
        title    = f'{label}  (seed={seed}, {init})'
        print(f'\n[{stem_str}]  dir: {od}')

        if not os.path.isdir(od):
            print(f'  [SKIP] not found')
            continue

        records = analyze_run(od, pde_type, param, k_values)
        if records is None:
            continue

        for k in k_values:
            out_dir = OUT_DIRS.get(k, f'output/update_ftop_k{k}')
            out_pdf = os.path.join(out_dir, f'{stem_str}_update_ftop_k{k}.pdf')
            plot_ftop_update(records[k], k, title, out_pdf)
            if not args.no_csv:
                out_csv = os.path.join(out_dir, f'{stem_str}_update_ftop_k{k}.csv')
                save_csv(records[k], k, out_csv)

    print('\nDone.')


if __name__ == '__main__':
    main()
