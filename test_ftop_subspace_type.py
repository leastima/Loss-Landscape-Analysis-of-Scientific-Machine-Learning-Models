#!/usr/bin/env python3
"""
test_ftop_subspace_type.py
==========================
Diagnostic: compare three ways to evaluate f_top for the TOTAL gradient,
using only the TOTAL loss Hessian (like Gur-Ari Figure 1):

  (A) Q(t)   – Hessian subspace at the CURRENT epoch (our default)
  (B) Q(0)   – Hessian subspace fixed at epoch 0
  (C) Q(T)   – Hessian subspace fixed at the FINAL epoch

If the decreasing trend we see is an artefact of the subspace evolving,
curve (C) should rise from low→high (matching Gur-Ari style).

Output: output/test_ftop_subspace_type.pdf
"""

import json, os, sys, warnings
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
BETA        = 5.0
LR          = 1e-3
EPOCHS      = 500
K_VALUES    = [10, 50]
NUM_LANCZOS = 60
DATA_SEED   = 0
NF          = 10000
DEVICE      = 'cpu'
SNAP_EPOCHS = [0, 25, 50, 75, 100, 150, 200, 300, 400, 500]
OUT         = 'output/test_ftop_subspace_type.pdf'

matplotlib.rcParams.update({'font.size': 11, 'font.family': 'serif'})


# ── Helpers ───────────────────────────────────────────────────────────────────
def flat_grad(model, x, t, loss_func, comp='total'):
    model.zero_grad()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    out = predict((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), model)
    lr_, lb_, li_ = loss_func((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), out)
    loss = {'total': lr_ + lb_ + li_, 'pde': lr_, 'bc': lb_, 'ic': li_}[comp]
    loss.backward()
    g = np.concatenate([
        p.grad.detach().cpu().numpy().ravel() if p.grad is not None
        else np.zeros(p.numel())
        for p in model.parameters()
    ]).astype(np.float64)
    model.zero_grad()
    return g


def ritz_Q(model, x, t, loss_func):
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    h  = HessClass(model, predict, loss_func,
                   data=((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3])),
                   device=DEVICE)
    _, _, _, vecs_list = h.lanczos_with_ritz(num_iter=NUM_LANCZOS, num_run=1)
    Q, _ = np.linalg.qr(vecs_list[0], mode='reduced')
    return Q.astype(np.float64)


def ftop(g, Q, k):
    n2 = np.dot(g, g)
    if n2 < 1e-30:
        return np.nan
    p = Q[:, :min(k, Q.shape[1])].T @ g
    return float(min(np.dot(p, p) / n2, 1.0))


# ── Training ──────────────────────────────────────────────────────────────────
def run():
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': BETA}), 'mse')
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)

    set_random_seed(42)
    model = PINN(2, 50, 1, 4).to(DEVICE)
    optimizer = torch.optim.SGD(model.parameters(), lr=LR)

    snap_set = set(SNAP_EPOCHS)

    # First pass: train, collect (Q_t, g_t) at each snapshot
    snapshots = {}   # epoch → {'Q': ndarray, 'g': ndarray, 'loss': float}
    loss_curve = []

    for epoch in range(EPOCHS + 1):
        if epoch > 0:
            model.train()
            optimizer.zero_grad()
            out = predict(x, t, model)
            lr_, lb_, li_ = loss_func(x, t, out)
            (lr_ + lb_ + li_).backward()
            optimizer.step()

        if epoch % 10 == 0 or epoch in snap_set:
            model.eval()
            xr = x[0].detach().requires_grad_(True)
            tr = t[0].detach().requires_grad_(True)
            out = predict((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), model)
            lr_, lb_, li_ = loss_func(
                (xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), out)
            total_loss = float((lr_ + lb_ + li_).item())
            loss_curve.append((epoch, total_loss))
            if epoch % 50 == 0:
                print(f'  epoch {epoch:4d}  loss={total_loss:.4e}', flush=True)

        if epoch in snap_set:
            model.eval()
            print(f'  epoch {epoch:4d} – Lanczos …', flush=True)
            Q_t = ritz_Q(model, x, t, loss_func)
            g_t = flat_grad(model, x, t, loss_func, comp='total')
            snapshots[epoch] = {'Q': Q_t, 'g': g_t, 'loss': total_loss}

    # Extract Q(0) and Q(T)
    ep_sorted = sorted(snapshots.keys())
    Q_init  = snapshots[ep_sorted[0]]['Q']
    Q_final = snapshots[ep_sorted[-1]]['Q']
    print(f'\nQ_init from epoch {ep_sorted[0]}, '
          f'Q_final from epoch {ep_sorted[-1]}', flush=True)

    # ── Compute all three f_top variants ─────────────────────────────────────
    loss_arr = np.array(loss_curve)
    results  = {k: {t: [] for t in ['current', 'fixed_init', 'fixed_final']}
                for k in K_VALUES}
    epochs_plot = ep_sorted

    for ep in epochs_plot:
        snap = snapshots[ep]
        g    = snap['g']
        Q_t  = snap['Q']
        for k in K_VALUES:
            results[k]['current'].append(ftop(g, Q_t,    k))
            results[k]['fixed_init'].append(ftop(g, Q_init,  k))
            results[k]['fixed_final'].append(ftop(g, Q_final, k))

    for k in K_VALUES:
        for key in results[k]:
            results[k][key] = np.array(results[k][key])

    # ── Subspace overlap: Q(t) vs Q(init) and Q(t) vs Q(final) ──────────────
    def subspace_overlap(Qa, Qb, k):
        ka = min(k, Qa.shape[1])
        kb = min(k, Qb.shape[1])
        M  = Qa[:, :ka].T @ Qb[:, :kb]
        sv = np.linalg.svd(M, compute_uv=False)
        return float(np.sum(sv**2) / k)

    overlaps = {k: {'vs_init': [], 'vs_final': []} for k in K_VALUES}
    for ep in epochs_plot:
        Q_t = snapshots[ep]['Q']
        for k in K_VALUES:
            overlaps[k]['vs_init'].append(subspace_overlap(Q_t, Q_init,  k))
            overlaps[k]['vs_final'].append(subspace_overlap(Q_t, Q_final, k))
    for k in K_VALUES:
        for key in overlaps[k]:
            overlaps[k][key] = np.array(overlaps[k][key])

    # ── Plot ─────────────────────────────────────────────────────────────────
    n_k  = len(K_VALUES)
    fig, axes = plt.subplots(3, n_k, figsize=(6 * n_k, 12))
    if n_k == 1:
        axes = axes.reshape(3, 1)

    style = {
        'current':     dict(color='#1f77b4', ls='-',  lw=2.0,
                            label='Q(t)  current', marker='o', ms=4),
        'fixed_init':  dict(color='#d62728', ls='--', lw=1.8,
                            label='Q(0)  fixed init', marker='s', ms=4),
        'fixed_final': dict(color='#2ca02c', ls='-.',  lw=1.8,
                            label='Q(T)  fixed final', marker='^', ms=4),
    }

    for col, k in enumerate(K_VALUES):
        ep_arr = np.array(epochs_plot)

        # Row 0: f_top for three subspace choices
        ax = axes[0, col]
        for variant, st in style.items():
            ax.plot(ep_arr, results[k][variant], **st)
        ax.set_xlabel('Epoch')
        ax.set_ylabel(r'$f_{\rm top}(g_{\rm total})$')
        ax.set_title(f'f_top  k={k}  (subspace choice comparison)')
        ax.set_ylim(-0.05, 1.05)
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)

        # Row 1: subspace overlap over time
        ax2 = axes[1, col]
        ax2.plot(ep_arr, overlaps[k]['vs_init'],
                 color='#d62728', ls='--', lw=1.8, marker='s', ms=4,
                 label='overlap(Q(t), Q(0))')
        ax2.plot(ep_arr, overlaps[k]['vs_final'],
                 color='#2ca02c', ls='-.', lw=1.8, marker='^', ms=4,
                 label='overlap(Q(t), Q(T))')
        ax2.set_xlabel('Epoch')
        ax2.set_ylabel('Subspace overlap')
        ax2.set_title(f'Hessian subspace drift  k={k}')
        ax2.set_ylim(-0.05, 1.05)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3)

        # Row 2: training loss
        ax3 = axes[2, col]
        ax3.semilogy(loss_arr[:, 0], loss_arr[:, 1],
                     color='#333333', lw=1.5)
        ax3.set_xlabel('Epoch')
        ax3.set_ylabel('Total loss (log scale)')
        ax3.set_title('Training loss (SGD)')
        ax3.grid(True, which='both', alpha=0.3)

    fig.suptitle(
        f'Convection β={BETA}  |  SGD lr={LR}  |  {EPOCHS} epochs\n'
        f'Comparing f_top with current vs fixed Hessian subspace',
        fontsize=12)
    fig.tight_layout()
    os.makedirs(os.path.dirname(OUT) or '.', exist_ok=True)
    fig.savefig(OUT, bbox_inches='tight')
    plt.close(fig)
    print(f'\nSaved → {OUT}')


if __name__ == '__main__':
    run()
