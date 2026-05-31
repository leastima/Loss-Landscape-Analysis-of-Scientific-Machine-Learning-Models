#!/usr/bin/env python3
"""
compute_overlap_item_update.py  (Step 11 — update-direction version of Step 6)
===============================================================================
Step 6 (compute_overlap_item.py) produces three panels:
  (a) Pairwise subspace overlap between component Hessian subspaces
  (b) Each component's OWN gradient in its OWN subspace: f_top(g_comp, Q_comp)
  (c) Total gradient in each component's subspace: f_top(g_total, Q_comp)

Step 11 replaces gradients with the actual parameter update Δθ_t:
  (a) Pairwise subspace overlap — UNCHANGED (purely about Hessian geometry)
  (b) Δθ in each component's subspace: f_top(Δθ, Q_comp, k)
      Note: panels (b) and (c) from Step 6 merge into one panel here,
      since Δθ has no per-component decomposition — there is only one
      total update per step, so "own-subspace" vs "total-in-subspace"
      reduces to the same quantity.

x-axis: epoch (same as Step 6). Δθ is obtained from update_vectors.npz
by looking up the nearest logged step to each snapshot epoch.

Requires update_vectors.npz:
    python run_paper_analysis.py --log-updates ...

Output
------
  output/update_overlap_item_10/<run>_update_overlap_item_k10.pdf / .csv
  output/update_overlap_item_50/<run>_update_overlap_item_k50.pdf / .csv

Usage
-----
  python compute_overlap_item_update.py
  python compute_overlap_item_update.py --pde convection --param 30 --seed 0 --init original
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
OUT_DIRS         = {10: 'output/update_overlap_item_10',
                    50: 'output/update_overlap_item_50'}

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

PAIRS = [('total', 'pde'), ('total', 'bc'), ('total', 'ic'),
         ('pde', 'bc'),    ('pde', 'ic'),   ('bc', 'ic')]
PAIR_COLORS = ['#9467bd', '#8c564b', '#e377c2',
               '#7f7f7f', '#bcbd22', '#17becf']
PAIR_LS     = ['-', '--', '-.', '-', '--', '-.']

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
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)
    model.load_state_dict(torch.load(best, map_location=DEVICE))
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Core helpers
# ══════════════════════════════════════════════════════════════════════════════
def get_delta_at_epoch(update_data, epoch):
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


def subspace_overlap(Q1, Q2, k):
    A = Q1[:, :k].astype(np.float64).T @ Q2[:, :k].astype(np.float64)
    return float(np.sum(A ** 2)) / k


def ftop(vec, Q, k):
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
    Returns dict keyed by k:
      epochs             : (T,)
      pair_{c1}_{c2}     : (T,)   pairwise Hessian subspace overlap (unchanged)
      ftop_update_{comp} : (T,)   f_top(Δθ, Q_comp, k) for each component
    """
    vecs_file = os.path.join(out_dir, 'update_vectors.npz')
    if not os.path.exists(vecs_file):
        print('  [SKIP] update_vectors.npz not found. '
              'Re-train with --log-updates.', flush=True)
        return None

    snap_epochs = list_snap_epochs(out_dir)
    if not snap_epochs:
        return None

    update_data = np.load(vecs_file)

    print('  Setting up data …', flush=True)
    x, t, loss_func = setup_data(pde_type, param_value)

    records = {k: {
        'epochs': [],
        **{f'pair_{c1}_{c2}': [] for (c1, c2) in PAIRS},
        **{f'ftop_update_{c}': [] for c in COMP_NAMES},
    } for k in k_values}

    for epoch in snap_epochs:
        delta, matched_step = get_delta_at_epoch(update_data, epoch)
        print(f'  epoch {epoch:4d} (step {matched_step}) – Lanczos …', flush=True)

        model = load_model_nearest(out_dir, epoch)
        if model is None:
            continue

        Q = {}
        snap_f = os.path.join(out_dir, f'snap_e{epoch:04d}.npz')
        if os.path.exists(snap_f):
            Q['total'] = np.load(snap_f, allow_pickle=True)['ritz_vecs_qr'].astype(np.float64)
        else:
            Q['total'] = ritz_for_comp(model, x, t, loss_func, 'total', COMP_NUM_LANCZOS)
        for comp in ['pde', 'bc', 'ic']:
            Q[comp] = ritz_for_comp(model, x, t, loss_func, comp, COMP_NUM_LANCZOS)
        del model

        n_ritz = min(q.shape[1] for q in Q.values())

        for k in k_values:
            k_eff = min(k, n_ritz)
            records[k]['epochs'].append(epoch)
            for (c1, c2) in PAIRS:
                records[k][f'pair_{c1}_{c2}'].append(
                    subspace_overlap(Q[c1], Q[c2], k_eff))
            for comp in COMP_NAMES:
                records[k][f'ftop_update_{comp}'].append(
                    ftop(delta, Q[comp], min(k, Q[comp].shape[1])))

    for k in k_values:
        for key in records[k]:
            records[k][key] = np.array(records[k][key])

    return records


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════
def plot_two_panels(records_k, k, title, out_pdf):
    """
    Two-panel figure (panels (b) and (c) from Step 6 merge since Δθ is total):
      Left  (a): Pairwise Hessian subspace overlap  — same as Step 6 panel (a)
      Right (b): f_top(Δθ, Q_comp, k) for each component
    """
    epochs = records_k['epochs']
    max_ep = epochs[-1] if len(epochs) > 0 else 1000

    fig, (ax_pair, ax_ftop) = plt.subplots(1, 2, figsize=(12, 4))

    # ── (a) pairwise subspace overlap ─────────────────────────────────────
    for idx, (c1, c2) in enumerate(PAIRS):
        vals = records_k[f'pair_{c1}_{c2}']
        ax_pair.plot(epochs, vals,
                     label=f'{COMP_LABELS[c1]}–{COMP_LABELS[c2]}',
                     color=PAIR_COLORS[idx], linestyle=PAIR_LS[idx],
                     linewidth=1.6)
    ax_pair.set_xlabel('Epoch')
    ax_pair.set_ylabel('Subspace overlap')
    ax_pair.set_ylim(-0.05, 1.05)
    ax_pair.set_xlim(0, max_ep)
    ax_pair.set_title(f'(a) Cross-component subspace overlap  (k={k})')
    ax_pair.legend(fontsize=FONT_SIZE - 3, loc='lower right', ncol=2)
    ax_pair.grid(True, alpha=0.3)

    # ── (b) Δθ in each component's subspace ───────────────────────────────
    for comp in COMP_NAMES:
        vals = records_k[f'ftop_update_{comp}']
        ax_ftop.plot(epochs, vals,
                     label=f'$Q_{{\\rm {COMP_LABELS[comp]}}}$',
                     color=COMP_COLORS[comp],
                     linestyle=COMP_LS[comp],
                     linewidth=COMP_LW[comp])
    ax_ftop.set_xlabel('Epoch')
    ax_ftop.set_ylabel(r'$f_{\rm top}(\Delta\theta,\,Q_{\rm comp},\,k)$')
    ax_ftop.set_ylim(-0.05, 1.05)
    ax_ftop.set_xlim(0, max_ep)
    ax_ftop.set_title(
        f'(b) $\\Delta\\theta$ in component Hessian subspace  (k={k})\n'
        r'[panels (b)+(c) of Step 6 merge: only one $\Delta\theta$]')
    ax_ftop.legend(fontsize=FONT_SIZE - 2, loc='lower right')
    ax_ftop.grid(True, alpha=0.3)

    fig.suptitle(title, fontsize=FONT_SIZE + 1, y=1.01)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


def save_csv(records_k, k, out_csv):
    epochs = records_k['epochs']
    pair_cols  = [f'pair_{c1}_{c2}' for (c1, c2) in PAIRS]
    ftop_cols  = [f'ftop_update_{c}' for c in COMP_NAMES]
    header = ['epoch'] + pair_cols + ftop_cols
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, ep in enumerate(epochs):
            w.writerow([ep] + [records_k[c][i] for c in pair_cols + ftop_cols])
    print(f'  Saved → {out_csv}')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Update-direction version of Step 6 (overlap_item)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--pde',    default=None, choices=['convection', 'reaction'])
    parser.add_argument('--param',  type=float,   default=None)
    parser.add_argument('--seed',   type=int,     default=None)
    parser.add_argument('--init',   default=None,
                        choices=['xavier', 'kaiming', 'original'])
    parser.add_argument('--k',      type=int,     default=None)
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
        if args.pde:   runs = [r for r in runs if r[0] == args.pde]
        if args.param is not None: runs = [r for r in runs if r[1] == float(args.param)]
        if args.seed is not None:  runs = [r for r in runs if r[2] == args.seed]
        if args.init is not None:  runs = [r for r in runs if r[3] == args.init]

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
            print('  [SKIP] not found')
            continue

        records = analyze_run(od, pde_type, param, k_values)
        if records is None:
            continue

        for k in k_values:
            out_dir = OUT_DIRS.get(k, f'output/update_overlap_item_{k}')
            out_pdf = os.path.join(out_dir,
                                   f'{stem_str}_update_overlap_item_k{k}.pdf')
            plot_two_panels(records[k], k, title, out_pdf)
            if not args.no_csv:
                out_csv = os.path.join(out_dir,
                                       f'{stem_str}_update_overlap_item_k{k}.csv')
                save_csv(records[k], k, out_csv)

    print('\nDone.')


if __name__ == '__main__':
    main()
