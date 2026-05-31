#!/usr/bin/env python3
"""
compute_hessian_distribution.py
================================
Hessian eigenvalue spectrum and distribution at the end of training,
using 1000 Lanczos iterations on the total-loss Hessian.

Produces a single figure with two subplots (saved to output/hessian_distribution/):

  Left  (Fig 4-style) — Eigenvalue spectrum
    x-axis : rank  (1 … 1000, sorted by |eigenvalue| descending)
    y-axis : |eigenvalue|  (log scale)

  Right (Fig 5-style) — Eigenvalue count distribution
    x-axis : log₁₀(|eigenvalue|)
    y-axis : count  (histogram)

Both positive and negative eigenvalues are included (plotted as |λ|).
Negative eigenvalues are shown in a different colour so the sign information
is not lost.

Output
------
  output/hessian_distribution/<run>_hessian_dist.pdf
  output/hessian_distribution/<run>_hessian_dist.csv   (rank, eigenvalue)

Usage
-----
  python compute_hessian_distribution.py
  python compute_hessian_distribution.py --pde convection --param 30 --seed 0 --init original
  python compute_hessian_distribution.py --n-eigs 1000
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
OUT_BASE  = 'output/paper_analysis'
OUT_DIR   = 'output/hessian_distribution'

N_EIGS_DEFAULT = 100    # Lanczos iterations → ~N_EIGS Ritz pairs
DATA_SEED      = 0
NF             = 10000
DEVICE         = 'cpu'

FONT_SIZE = 11
matplotlib.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})

COL_POS = '#2166ac'   # positive eigenvalue colour
COL_NEG = '#d6604d'   # negative eigenvalue colour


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


def find_final_model(out_dir):
    """Return path to the model checkpoint with the highest epoch number."""
    best_ep, best_path = -1, None
    for fname in os.listdir(out_dir):
        m = re.match(r'^model_e(\d{4})\.pt$', fname)
        if m:
            ep = int(m.group(1))
            if ep > best_ep:
                best_ep, best_path = ep, os.path.join(out_dir, fname)
    return best_path, best_ep


# ══════════════════════════════════════════════════════════════════════════════
# Computation
# ══════════════════════════════════════════════════════════════════════════════
def compute_eigenvalues(out_dir, pde_type, param_value, n_eigs):
    """
    Load the final model, run Lanczos with n_eigs iterations on the total
    Hessian, and return the Ritz eigenvalues as a numpy array.
    """
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.models import PINN
    from src.train_utils import get_pde, get_data, set_random_seed, predict
    from src.pyhessian import hessian

    model_path, final_ep = find_final_model(out_dir)
    if model_path is None:
        raise FileNotFoundError(f'No model_e*.pt found in {out_dir}')
    print(f'  Loading model at epoch {final_ep}: {model_path}', flush=True)

    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)
    model.load_state_dict(torch.load(model_path, map_location=DEVICE))
    model.eval()

    pk = 'beta' if pde_type == 'convection' else 'rho'
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps({pk: float(param_value)}), 'mse')
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)

    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])

    print(f'  Running Lanczos ({n_eigs} iterations) ...', flush=True)
    h_obj = hessian(model, predict, loss_func, data=(xf, tf), device=DEVICE)
    _, _, eigs_list, _ = h_obj.lanczos_with_ritz(num_iter=n_eigs, num_run=1)
    eigs = eigs_list[0]   # (n_eigs,) already sorted by magnitude descending

    print(f'  Got {len(eigs)} eigenvalues.  '
          f'Max={eigs[0]:.3g}  Min={eigs[-1]:.3g}', flush=True)
    return eigs, final_ep


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════
def plot_distribution(eigs, title, out_pdf):
    """
    Two-panel figure:
      Left  — eigenvalue spectrum  (rank vs |λ|, log y)
      Right — eigenvalue count distribution  (log₁₀|λ| vs count, histogram)
    """
    pos_mask = eigs >= 0
    neg_mask = ~pos_mask
    abs_eigs = np.abs(eigs)

    # remove zero or near-zero to avoid log issues
    valid = abs_eigs > 0
    abs_eigs_v = abs_eigs[valid]
    pos_mask_v = pos_mask[valid]
    neg_mask_v = neg_mask[valid]
    ranks = np.where(valid)[0] + 1   # 1-indexed ranks of valid eigenvalues

    fig, (ax_spec, ax_hist) = plt.subplots(1, 2, figsize=(11, 4.5))

    # ── Left: spectrum ────────────────────────────────────────────────────────
    if pos_mask_v.any():
        ax_spec.semilogy(ranks[pos_mask_v], abs_eigs_v[pos_mask_v],
                         '.', color=COL_POS, markersize=3, alpha=0.7,
                         label=f'Positive  (n={pos_mask_v.sum()})')
    if neg_mask_v.any():
        ax_spec.semilogy(ranks[neg_mask_v], abs_eigs_v[neg_mask_v],
                         '.', color=COL_NEG, markersize=3, alpha=0.7,
                         label=f'Negative  (n={neg_mask_v.sum()})')
    ax_spec.set_xlabel('Rank')
    ax_spec.set_ylabel('$|\\lambda|$')
    ax_spec.set_title('Eigenvalue spectrum')
    ax_spec.set_xlim(0, len(eigs) + 1)
    ax_spec.legend(fontsize=FONT_SIZE - 2)
    ax_spec.grid(True, which='both', alpha=0.25)

    # ── Right: distribution histogram ────────────────────────────────────────
    log_abs = np.log10(abs_eigs_v)
    bins = np.linspace(log_abs.min() - 0.1, log_abs.max() + 0.1, 40)

    if pos_mask_v.any():
        ax_hist.hist(log_abs[pos_mask_v], bins=bins,
                     color=COL_POS, alpha=0.75, label='Positive')
    if neg_mask_v.any():
        ax_hist.hist(log_abs[neg_mask_v], bins=bins,
                     color=COL_NEG, alpha=0.75, label='Negative')
    ax_hist.set_xlabel(r'$\log_{10}|\lambda|$')
    ax_hist.set_ylabel('Count')
    ax_hist.set_title('Eigenvalue distribution')
    ax_hist.legend(fontsize=FONT_SIZE - 2)
    ax_hist.grid(True, alpha=0.25)

    fig.suptitle(title, fontsize=FONT_SIZE + 1)
    fig.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


def save_csv(eigs, out_csv):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['rank', 'eigenvalue', 'abs_eigenvalue', 'sign'])
        for i, ev in enumerate(eigs):
            w.writerow([i + 1, float(ev), abs(float(ev)),
                        'positive' if ev >= 0 else 'negative'])
    print(f'  Saved → {out_csv}')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Hessian eigenvalue spectrum & distribution (end of training)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--pde',    default=None, choices=['convection', 'reaction'])
    parser.add_argument('--param',  type=float,   default=None)
    parser.add_argument('--seed',   type=int,     default=None)
    parser.add_argument('--init',   default=None,
                        choices=['xavier', 'kaiming', 'original'])
    parser.add_argument('--n-eigs', type=int,     default=N_EIGS_DEFAULT,
                        help=f'Number of Lanczos iterations (default {N_EIGS_DEFAULT})')
    parser.add_argument('--no-csv', action='store_true')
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

    print(f'Found {len(runs)} run(s)  |  n_eigs={args.n_eigs}')

    for (pde_type, param, seed, init, od) in runs:
        stem_str = run_stem(pde_type, param, seed, init)
        label    = (f'Convection β={param:.0f}' if pde_type == 'convection'
                    else f'Reaction ρ={param:.0f}')
        print(f'\n[{stem_str}]  dir: {od}')

        if not os.path.isdir(od):
            print(f'  [SKIP] not found')
            continue

        eigs, final_ep = compute_eigenvalues(od, pde_type, param, args.n_eigs)

        title   = (f'{label}  (seed={seed}, {init})  '
                   f'—  epoch {final_ep}  |  top-{len(eigs)} Ritz eigenvalues')
        out_pdf = os.path.join(OUT_DIR, f'{stem_str}_hessian_dist.pdf')
        plot_distribution(eigs, title, out_pdf)

        if not args.no_csv:
            out_csv = os.path.join(OUT_DIR, f'{stem_str}_hessian_dist.csv')
            save_csv(eigs, out_csv)

    print('\nDone.')


if __name__ == '__main__':
    main()
