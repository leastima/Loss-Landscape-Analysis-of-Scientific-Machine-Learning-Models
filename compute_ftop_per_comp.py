#!/usr/bin/env python3
"""
compute_ftop_per_comp.py
========================
Compute f_top for all 4 loss components (total, pde, bc, ic) at every
training snapshot, mimicking Figure 1 of Gur-Ari et al. (2018):
  "Gradient Descent Happens in a Tiny Subspace"

Definition
----------
  f_top(comp, k) = ||P_k  g_comp||^2 / ||g_comp||^2

where:
  - g_comp  = gradient of the component's loss w.r.t. model parameters
  - P_k     = orthogonal projector onto top-k Ritz vectors of the TOTAL Hessian
              (loaded from pre-saved snap_e*.npz; no extra Lanczos needed)

Outputs
-------
  For each run:
    output/ftop_k_10/<run_stem>_ftop_k10.pdf   – Figure 1 style (k=10)
    output/ftop_k_50/<run_stem>_ftop_k50.pdf   – Figure 1 style (k=50)

  Optional CSV (for further analysis):
    output/ftop_k_10/<run_stem>_ftop_k10.csv
    output/ftop_k_50/<run_stem>_ftop_k50.csv

Usage
-----
  # All found runs
  python compute_ftop_per_comp.py

  # Specific run
  python compute_ftop_per_comp.py --pde convection --param 30 --seed 0 --init original

  # Specific run, k=10 only
  python compute_ftop_per_comp.py --pde convection --param 30 --seed 0 --init original --k 10

  # Skip CSV output
  python compute_ftop_per_comp.py --no-csv
"""

import argparse
import json
import os
import re
import sys
import warnings

import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict

# ══════════════════════════════════════════════════════════════════════════════
# Config (must match run_paper_analysis.py)
# ══════════════════════════════════════════════════════════════════════════════
OUT_BASE  = 'output/paper_analysis'
OUT_K10   = 'output/ftop_k_10'
OUT_K50   = 'output/ftop_k_50'
K_VALUES  = [10, 50]          # compute f_top for both

DEVICE    = 'cpu'
DATA_SEED = 0    # matches run_paper_analysis.py's DATA_SEED
NF        = 10000

COMP_NAMES  = ['total', 'pde', 'bc', 'ic']
COMP_LABELS = {'total': 'Total', 'pde': 'PDE', 'bc': 'BC', 'ic': 'IC'}
COMP_COLORS = {'total': '#1f77b4', 'pde': '#d62728', 'bc': '#2ca02c', 'ic': '#ff7f0e'}
COMP_LS     = {'total': '-',       'pde': '--',       'bc': '-.',      'ic': ':'}
COMP_LW     = {'total': 2.0,       'pde': 1.6,        'bc': 1.6,       'ic': 1.6}

FONT_SIZE   = 11
matplotlib.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})


# ══════════════════════════════════════════════════════════════════════════════
# Directory scanning
# ══════════════════════════════════════════════════════════════════════════════
def list_all_runs():
    """
    Scan output/paper_analysis/ and return list of:
        (pde_type, param_value, seed, init, out_dir)
    Handles both convection and reaction directories.
    """
    runs = []
    if not os.path.isdir(OUT_BASE):
        return runs
    for name in sorted(os.listdir(OUT_BASE)):
        path = os.path.join(OUT_BASE, name)
        if not os.path.isdir(path):
            continue
        # convection_beta_30.0_seed0_original
        m = re.match(r'^convection_beta_(\d+\.?\d*)_seed(\d+)_(\w+)$', name)
        if m:
            runs.append(('convection', float(m.group(1)),
                         int(m.group(2)), m.group(3), path))
            continue
        # reaction_rho_5.0_seed1234_xavier
        m = re.match(r'^reaction_rho_(\d+\.?\d*)_seed(\d+)_(\w+)$', name)
        if m:
            runs.append(('reaction', float(m.group(1)),
                         int(m.group(2)), m.group(3), path))
            continue
        # legacy: beta_50.0
        m = re.match(r'^beta_(\d+\.?\d*)$', name)
        if m:
            runs.append(('convection', float(m.group(1)), 1234, 'xavier', path))
    return runs


def run_stem(pde_type, param, seed, init):
    if pde_type == 'convection':
        return f'convection_beta{param:.0f}_seed{seed}_{init}'
    return f'reaction_rho{param:.0f}_seed{seed}_{init}'


# ══════════════════════════════════════════════════════════════════════════════
# PDE / data setup
# ══════════════════════════════════════════════════════════════════════════════
def setup_data(pde_type, param_value):
    """
    Reconstruct training data using DATA_SEED (matches run_paper_analysis.py).
    Returns (x, t, loss_func).
    """
    pk = 'beta' if pde_type == 'convection' else 'rho'
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps({pk: float(param_value)}), 'mse')
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)
    return x, t, loss_func


# ══════════════════════════════════════════════════════════════════════════════
# Snapshot / model helpers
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
    return dict(np.load(f, allow_pickle=True))


def load_model(out_dir, epoch):
    """Find the nearest saved model checkpoint to `epoch`."""
    # Find best match
    best, best_epoch = None, None
    for fname in sorted(os.listdir(out_dir)):
        m = re.match(r'^model_e(\d{4})\.pt$', fname)
        if not m:
            continue
        ep = int(m.group(1))
        if best_epoch is None or abs(ep - epoch) < abs(best_epoch - epoch):
            best_epoch = ep
            best = os.path.join(out_dir, fname)
    if best is None:
        return None
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)
    model.load_state_dict(torch.load(best, map_location=DEVICE))
    model.eval()
    return model


# ══════════════════════════════════════════════════════════════════════════════
# Per-component gradient
# ══════════════════════════════════════════════════════════════════════════════
def comp_gradients(model, x, t, loss_func):
    """
    Returns dict: comp -> flat numpy gradient vector (full param dimension).
    Uses zeros for any parameters that don't receive gradient for a component.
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
# f_top computation
# ══════════════════════════════════════════════════════════════════════════════
def compute_ftop(g, Q, k):
    """
    f_top(k) = ||Q[:, :k].T @ g||^2 / ||g||^2
    Q: (n_params, n_ritz) column-orthonormal (total Hessian Ritz vecs, QR'd)
    """
    gn2 = float(np.dot(g, g))
    if gn2 < 1e-30:
        return np.nan
    projs    = Q[:, :k].T @ g          # (k,)
    proj_sq  = float(np.dot(projs, projs))
    return float(min(proj_sq / gn2, 1.0))


# ══════════════════════════════════════════════════════════════════════════════
# Main analysis per run
# ══════════════════════════════════════════════════════════════════════════════
def analyze_run(pde_type, param_value, seed, init, out_dir, k_values=None):
    """
    For each snapshot, compute per-component f_top(k) for all k in k_values.
    Returns dict with keys:
        epochs, losses_<comp>, ftop_<comp>_k<k>
    """
    if k_values is None:
        k_values = K_VALUES

    snap_epochs = list_snap_epochs(out_dir)
    if not snap_epochs:
        print(f'  [WARN] No snapshots found in {out_dir}')
        return None

    print(f'  Setting up data (pde={pde_type}, param={param_value}) ...', flush=True)
    x, t, loss_func = setup_data(pde_type, param_value)

    records = {
        'epochs': [],
        **{f'loss_{c}': [] for c in COMP_NAMES},
        **{f'ftop_{c}_k{k}': [] for c in COMP_NAMES for k in k_values},
    }

    for epoch in snap_epochs:
        snap = load_snap(out_dir, epoch)
        if snap is None:
            continue
        Q = snap['ritz_vecs_qr']       # (n_params, n_ritz)
        losses_arr = snap['losses']    # [total, pde, bc, ic]

        model = load_model(out_dir, epoch)
        if model is None:
            print(f'  [WARN] No model checkpoint near epoch {epoch}, skipping')
            continue

        print(f'    epoch {epoch:4d}: computing gradients ...', flush=True)
        grads = comp_gradients(model, x, t, loss_func)
        del model   # free memory

        records['epochs'].append(epoch)
        for i, c in enumerate(COMP_NAMES):
            records[f'loss_{c}'].append(float(losses_arr[i]))
            g = grads[c]
            for k in k_values:
                if Q.shape[1] < k:
                    ft = np.nan
                else:
                    ft = compute_ftop(g, Q, k)
                records[f'ftop_{c}_k{k}'].append(ft)

    for key in records:
        records[key] = np.array(records[key])
    return records


# ══════════════════════════════════════════════════════════════════════════════
# Plotting (Figure 1 style)
# ══════════════════════════════════════════════════════════════════════════════
def plot_ftop_fig1_style(records, k, title, out_pdf):
    """
    Two-panel figure:
      (a) f_top for all 4 components vs epoch
      (b) loss for all 4 components vs epoch

    This matches the spirit of Fig 1 from Gur-Ari et al. (2018).
    """
    epochs = records['epochs']
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    # ── (a) f_top ─────────────────────────────────────────────────────────────
    ax = axes[0]
    for c in COMP_NAMES:
        key = f'ftop_{c}_k{k}'
        if key not in records:
            continue
        vals = records[key]
        ax.plot(epochs, vals,
                label=COMP_LABELS[c],
                color=COMP_COLORS[c],
                linestyle=COMP_LS[c],
                linewidth=COMP_LW[c])
    ax.set_xlabel('Epoch')
    ax.set_ylabel(rf'$f_{{\rm top}}$ (k={k})')
    ax.set_ylim(0, 1.05)
    ax.set_xlim(0, epochs[-1] if len(epochs) > 0 else 1)
    ax.legend(fontsize=FONT_SIZE - 1, loc='lower right')
    ax.set_title(f'(a) Fraction in top-{k} subspace')
    ax.grid(True, alpha=0.3)

    # ── (b) loss ───────────────────────────────────────────────────────────────
    ax = axes[1]
    for c in COMP_NAMES:
        key = f'loss_{c}'
        vals = records[key]
        ax.plot(epochs, vals,
                label=COMP_LABELS[c],
                color=COMP_COLORS[c],
                linestyle=COMP_LS[c],
                linewidth=COMP_LW[c])
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Loss')
    ax.set_yscale('log')
    ax.set_xlim(0, epochs[-1] if len(epochs) > 0 else 1)
    ax.legend(fontsize=FONT_SIZE - 1, loc='upper right')
    ax.set_title('(b) Loss by component')
    ax.grid(True, alpha=0.3, which='both')

    fig.suptitle(title, fontsize=FONT_SIZE + 1, y=1.02)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


def save_csv(records, k, out_csv):
    """Save f_top and loss data for a given k to CSV."""
    import csv
    epochs = records['epochs']
    header = ['epoch'] + [f'loss_{c}' for c in COMP_NAMES] + \
             [f'ftop_{c}_k{k}' for c in COMP_NAMES]
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, ep in enumerate(epochs):
            row = [ep]
            for c in COMP_NAMES:
                row.append(records[f'loss_{c}'][i])
            for c in COMP_NAMES:
                row.append(records[f'ftop_{c}_k{k}'][i])
            w.writerow(row)
    print(f'  Saved → {out_csv}')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Per-component f_top (Figure 1 style) for PINN runs',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--pde',    default=None, choices=['convection', 'reaction'],
                        help='PDE type (default: all found)')
    parser.add_argument('--param',  type=float, default=None,
                        help='Param value: beta (convection) or rho (reaction)')
    parser.add_argument('--seed',   type=int,   default=None)
    parser.add_argument('--init',   default=None, choices=['xavier', 'kaiming', 'original'])
    parser.add_argument('--k',      type=int, nargs='+', default=None,
                        help='k values for top subspace (default: 10 50)')
    parser.add_argument('--no-csv', action='store_true', help='Skip CSV output')
    args = parser.parse_args()

    k_values = args.k if args.k else K_VALUES

    # Find runs
    if args.pde and args.param is not None:
        # Single run
        if args.seed is not None and args.init is not None:
            pv   = float(args.param)
            pk   = 'beta' if args.pde == 'convection' else 'rho'
            dname = f'{args.pde}_{pk}_{pv}_seed{args.seed}_{args.init}'
            od   = os.path.join(OUT_BASE, dname)
            runs = [(args.pde, pv, args.seed, args.init, od)]
        else:
            # Filter from all found
            all_runs = list_all_runs()
            runs = [r for r in all_runs
                    if r[0] == args.pde and r[1] == float(args.param)]
            if args.seed is not None:
                runs = [r for r in runs if r[2] == args.seed]
            if args.init is not None:
                runs = [r for r in runs if r[3] == args.init]
    else:
        runs = list_all_runs()
        if args.pde:
            runs = [r for r in runs if r[0] == args.pde]
        if args.seed is not None:
            runs = [r for r in runs if r[2] == args.seed]
        if args.init is not None:
            runs = [r for r in runs if r[3] == args.init]

    if not runs:
        print('No matching runs found.')
        return

    print(f'Found {len(runs)} run(s): k values = {k_values}')
    for (pde_type, param, seed, init, od) in runs:
        stem  = run_stem(pde_type, param, seed, init)
        label = (f'Convection β={param:.0f}' if pde_type == 'convection'
                 else f'Reaction ρ={param:.0f}')
        title = f'{label}  (seed={seed}, {init})'
        print(f'\n[{stem}]  dir: {od}')

        if not os.path.isdir(od):
            print(f'  [SKIP] Directory not found: {od}')
            continue

        records = analyze_run(pde_type, param, seed, init, od, k_values=k_values)
        if records is None or len(records['epochs']) == 0:
            print(f'  [SKIP] No data in {od}')
            continue

        for k in k_values:
            out_dir = OUT_K10 if k == 10 else OUT_K50
            out_pdf = os.path.join(out_dir, f'{stem}_ftop_k{k}.pdf')
            plot_ftop_fig1_style(records, k, title, out_pdf)
            if not args.no_csv:
                out_csv = os.path.join(out_dir, f'{stem}_ftop_k{k}.csv')
                save_csv(records, k, out_csv)

    print('\nDone.')


if __name__ == '__main__':
    main()
