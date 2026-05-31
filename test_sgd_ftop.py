#!/usr/bin/env python3
"""
test_sgd_ftop.py
================
Quick standalone test: train convection β=5 with SGD, compute f_top for
each loss component (Total / PDE / BC / IC) projected onto the total
Hessian top-k subspace, plot the result.

Not integrated into the pipeline — just a diagnostic script.

Usage
-----
  python test_sgd_ftop.py
  python test_sgd_ftop.py --beta 10 --lr 5e-4 --epochs 1000 --k 10 50
"""

import argparse
import json
import os
import sys
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian as HessClass

# ── Config ────────────────────────────────────────────────────────────────────
DATA_SEED    = 0
NF           = 10000
DEVICE       = 'cpu'
NUM_LANCZOS  = 60        # Ritz iterations per snapshot
SNAP_EPOCHS  = [0, 25, 50, 75, 100, 150, 200, 300, 400, 500]
FONT_SIZE    = 11

COMP_NAMES  = ['total', 'pde', 'bc', 'ic']
COMP_LABELS = {'total': 'Total', 'pde': 'PDE', 'bc': 'BC', 'ic': 'IC'}
COMP_COLORS = {'total': '#1f77b4', 'pde': '#d62728', 'bc': '#2ca02c', 'ic': '#ff7f0e'}
COMP_LS     = {'total': '-',       'pde': '--',       'bc': '-.',      'ic': ':'}
COMP_LW     = {'total': 2.0,       'pde': 1.6,        'bc': 1.6,       'ic': 1.6}

matplotlib.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})


# ── Helpers ───────────────────────────────────────────────────────────────────
def flat_grad(model):
    return np.concatenate([
        p.grad.detach().cpu().numpy().ravel() if p.grad is not None
        else np.zeros(p.numel(), dtype=np.float32)
        for p in model.parameters()
    ]).astype(np.float64)


def get_component_grad(model, x, t, loss_func, comp):
    """Return flat gradient of one loss component."""
    model.zero_grad()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    out = predict((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), model)
    lr, lb, li = loss_func((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), out)
    loss_val = {'total': lr + lb + li, 'pde': lr, 'bc': lb, 'ic': li}[comp]
    loss_val.backward()
    g = flat_grad(model)
    model.zero_grad()
    return g


def compute_total_hessian_ritz(model, x, t, loss_func, num_lanczos):
    """Return QR-orthonormalised Ritz vectors of total Hessian."""
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    h  = HessClass(model, predict, loss_func,
                   data=((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3])),
                   device=DEVICE)
    _, _, _, vecs_list = h.lanczos_with_ritz(num_iter=num_lanczos, num_run=1)
    Q, _ = np.linalg.qr(vecs_list[0], mode='reduced')
    return Q.astype(np.float64)


def ftop(g, Q, k):
    n2 = float(np.dot(g, g))
    if n2 < 1e-30:
        return np.nan
    k_eff = min(k, Q.shape[1])
    p = Q[:, :k_eff].T @ g
    return float(min(np.dot(p, p) / n2, 1.0))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--beta',   type=float, default=5.0)
    parser.add_argument('--lr',     type=float, default=1e-3)
    parser.add_argument('--epochs', type=int,   default=500)
    parser.add_argument('--k',      type=int, nargs='+', default=[10, 50])
    parser.add_argument('--out',    default='output/test_sgd_ftop.pdf')
    args = parser.parse_args()

    # Determine snapshot epochs (subset of training range)
    snap_eps = [e for e in SNAP_EPOCHS if e <= args.epochs]
    if args.epochs not in snap_eps:
        snap_eps.append(args.epochs)

    print(f'SGD f_top test  |  β={args.beta}  lr={args.lr}  '
          f'epochs={args.epochs}  k={args.k}', flush=True)
    print(f'Snapshots at epochs: {snap_eps}', flush=True)

    # ── Data setup ────────────────────────────────────────────────────────────
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(args.beta)}), 'mse')
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)

    # ── Model + optimizer ─────────────────────────────────────────────────────
    set_random_seed(42)
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr)

    # ── Training + snapshotting ───────────────────────────────────────────────
    # records[k] = {'epochs': [], 'ftop_total': [], 'ftop_pde': [], ...}
    records = {k: {'epochs': [], **{f'ftop_{c}': [] for c in COMP_NAMES},
                   'loss': []}
               for k in args.k}
    loss_curve = []   # (epoch, total_loss)

    snap_set = set(snap_eps)

    for epoch in range(args.epochs + 1):
        # ── One SGD step ──────────────────────────────────────────────────────
        if epoch > 0:
            model.train()
            optimizer.zero_grad()
            out = predict(x, t, model)
            lr_, lb_, li_ = loss_func(x, t, out)
            (lr_ + lb_ + li_).backward()
            optimizer.step()

        # ── Record loss ───────────────────────────────────────────────────────
        if epoch % 10 == 0 or epoch in snap_set:
            model.eval()
            xr = x[0].detach().requires_grad_(True)
            tr = t[0].detach().requires_grad_(True)
            out = predict((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), model)
            lr_, lb_, li_ = loss_func((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), out)
            total_loss = float((lr_ + lb_ + li_).item())
            loss_curve.append((epoch, total_loss))
            if epoch % 50 == 0:
                print(f'  epoch {epoch:4d}  loss={total_loss:.4e}', flush=True)

        # ── Snapshot: Lanczos + gradients ─────────────────────────────────────
        if epoch in snap_set:
            model.eval()
            print(f'  epoch {epoch:4d} – Lanczos + gradients …', flush=True)

            Q = compute_total_hessian_ritz(model, x, t, loss_func, NUM_LANCZOS)
            grads = {c: get_component_grad(model, x, t, loss_func, c)
                     for c in COMP_NAMES}

            for k in args.k:
                records[k]['epochs'].append(epoch)
                records[k]['loss'].append(total_loss)
                for c in COMP_NAMES:
                    records[k][f'ftop_{c}'].append(ftop(grads[c], Q, k))

    # Convert to arrays
    loss_arr = np.array(loss_curve)
    for k in args.k:
        for key in records[k]:
            records[k][key] = np.array(records[k][key])

    # ── Plotting ──────────────────────────────────────────────────────────────
    n_k = len(args.k)
    fig, axes = plt.subplots(2, n_k, figsize=(6 * n_k, 8))
    if n_k == 1:
        axes = axes.reshape(2, 1)

    for col, k in enumerate(args.k):
        ax_f  = axes[0, col]
        ax_l  = axes[1, col]
        rec   = records[k]
        epochs_arr = rec['epochs']

        # f_top curves
        for c in COMP_NAMES:
            ax_f.plot(epochs_arr, rec[f'ftop_{c}'],
                      label=COMP_LABELS[c],
                      color=COMP_COLORS[c],
                      linestyle=COMP_LS[c],
                      linewidth=COMP_LW[c],
                      marker='o', markersize=4)
        ax_f.set_xlabel('Epoch')
        ax_f.set_ylabel(r'$f_{\rm top}$')
        ax_f.set_title(
            f'f_top(g_comp → Q_total,  k={k})\n'
            f'SGD  lr={args.lr}  β={args.beta}')
        ax_f.set_ylim(-0.05, 1.05)
        ax_f.set_xlim(0, args.epochs)
        ax_f.legend(fontsize=FONT_SIZE - 1)
        ax_f.grid(True, alpha=0.3)

        # Loss curve
        ax_l.semilogy(loss_arr[:, 0], loss_arr[:, 1],
                      color='#333333', linewidth=1.5)
        ax_l.set_xlabel('Epoch')
        ax_l.set_ylabel('Total loss (log scale)')
        ax_l.set_title('Training loss')
        ax_l.set_xlim(0, args.epochs)
        ax_l.grid(True, which='both', alpha=0.3)

    fig.suptitle(
        f'Convection  β={args.beta}  |  SGD  lr={args.lr}  |  {args.epochs} epochs',
        fontsize=FONT_SIZE + 1)
    fig.tight_layout()
    os.makedirs(os.path.dirname(args.out) or '.', exist_ok=True)
    fig.savefig(args.out, bbox_inches='tight')
    plt.close(fig)
    print(f'\nSaved → {args.out}')


if __name__ == '__main__':
    main()
