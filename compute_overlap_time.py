#!/usr/bin/env python3
"""
compute_overlap_time.py
=======================
Temporal subspace overlap (Figure 2 of Gur-Ari et al., 2018):

  overlap(V_top^(t1), V_top^(t2)) = (1/k) * ||Q1[:,:k]^T Q2[:,:k]||_F^2

Default (fast): total Hessian only, using pre-saved ritz_vecs_qr in snap_e*.npz.

With --per-comp (slow): also compute per-component (pde / bc / ic) overlap by
loading model checkpoints and re-running Lanczos for each loss component.

Outputs (one file per k per component)
-------
  output/overlap_time_k10/<run>_overlap_k10_total.pdf / .csv
  output/overlap_time_k50/<run>_overlap_k50_total.pdf / .csv
  (with --per-comp also pde / bc / ic variants)

Each PDF: two panels side-by-side
  (a) overlap vs absolute t2
  (b) overlap vs relative t2 - t1

Usage
-----
  # Total only (fast, reads snapshots)
  python compute_overlap_time.py
  python compute_overlap_time.py --pde convection --param 30 --seed 0 --init original

  # All 4 components (slow: re-runs Lanczos for pde/bc/ic at every checkpoint)
  python compute_overlap_time.py --per-comp

  # Custom t1 / k
  python compute_overlap_time.py --t1 0 100 500 --k 10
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
OUT_BASE  = 'output/ftop_dense'
OUT_K10   = 'output/overlap_time_k10'
OUT_K20   = 'output/overlap_time_k20'
OUT_K50   = 'output/overlap_time_k50'
OUT_K100  = 'output/overlap_time_k100'

T1_TARGETS       = [0, 30, 100, 200, 300]
K_VALUES         = [10, 20, 50]
COMP_NUM_LANCZOS = 60    # Lanczos steps for pde/bc/ic (fewer = faster)
DATA_SEED        = 0
NF               = 10000
DEVICE           = 'cpu'

COMP_NAMES  = ['total', 'pde', 'bc', 'ic']
COMP_LABELS = {'total': 'Total', 'pde': 'PDE', 'bc': 'BC', 'ic': 'IC'}
COMP_COLORS = {'total': '#1f77b4', 'pde': '#d62728', 'bc': '#2ca02c', 'ic': '#ff7f0e'}
COMP_LOSS_KEY = {'total': None, 'pde': 'res', 'bc': 'bc', 'ic': 'ic'}

# Curve styles for t1 reference lines (5 entries for up to 5 reference epochs)
T1_COLORS = ['#1f77b4', '#d62728', '#2ca02c', '#ff7f0e', '#9467bd']
T1_LS     = ['-', '--', '-.', ':', (0, (3, 1, 1, 1))]
T1_LW     = [2.0, 1.6, 1.6, 1.6, 1.6]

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
# Snapshot / model helpers
# ══════════════════════════════════════════════════════════════════════════════
def list_snap_epochs(out_dir):
    return sorted(
        int(re.match(r'^snap_e(\d{4})\.npz$', f).group(1))
        for f in os.listdir(out_dir)
        if re.match(r'^snap_e(\d{4})\.npz$', f)
    )


def load_ritz_vecs(out_dir, epoch):
    """Load ritz_vecs_qr (QR-orthonormalised) from snap_e{epoch}.npz."""
    f = os.path.join(out_dir, f'snap_e{epoch:04d}.npz')
    if not os.path.exists(f):
        return None
    return np.load(f, allow_pickle=True)['ritz_vecs_qr']


def nearest_epoch(target, epoch_list):
    return min(epoch_list, key=lambda e: abs(e - target))


# ══════════════════════════════════════════════════════════════════════════════
# Overlap computation
# ══════════════════════════════════════════════════════════════════════════════
def subspace_overlap(Q1, Q2, k):
    """overlap = (1/k) * ||Q1[:,:k]^T Q2[:,:k]||_F^2  ∈ [0,1]"""
    A = Q1[:, :k].astype(np.float64).T @ Q2[:, :k].astype(np.float64)
    return float(np.sum(A ** 2)) / k


# ══════════════════════════════════════════════════════════════════════════════
# TOTAL-only analysis (fast: reads snap_e*.npz)
# ══════════════════════════════════════════════════════════════════════════════
def load_losses(out_dir, epoch):
    """Return [total, pde, bc, ic] losses from snap file, or None."""
    f = os.path.join(out_dir, f'snap_e{epoch:04d}.npz')
    if not os.path.exists(f):
        return None
    return np.load(f, allow_pickle=True)['losses']  # shape (4,)


def analyze_total(out_dir, t1_targets, k_values):
    all_epochs = list_snap_epochs(out_dir)
    if not all_epochs:
        return None

    t1_epochs = list(dict.fromkeys(
        nearest_epoch(t, all_epochs) for t in t1_targets))
    print(f'  [total] t1 epochs: {t1_epochs}', flush=True)

    Q_all = {ep: load_ritz_vecs(out_dir, ep)
             for ep in all_epochs}
    Q_all = {ep: Q for ep, Q in Q_all.items() if Q is not None}
    epochs_t2 = sorted(Q_all)

    overlaps = {k: {t1: [] for t1 in t1_epochs} for k in k_values}
    for t2 in epochs_t2:
        Q2 = Q_all[t2]
        for k in k_values:
            for t1 in t1_epochs:
                Q1 = Q_all.get(t1)
                if Q1 is None:
                    overlaps[k][t1].append(np.nan)
                else:
                    k_eff = min(k, Q1.shape[1], Q2.shape[1])
                    overlaps[k][t1].append(subspace_overlap(Q1, Q2, k_eff))

    for k in k_values:
        for t1 in t1_epochs:
            overlaps[k][t1] = np.array(overlaps[k][t1])

    # Collect per-component losses from snap files
    loss_names = ['total', 'pde', 'bc', 'ic']
    losses = {name: [] for name in loss_names}
    for ep in epochs_t2:
        L = load_losses(out_dir, ep)
        if L is not None and len(L) >= 4:
            for i, name in enumerate(loss_names):
                losses[name].append(float(L[i]))
        else:
            for name in loss_names:
                losses[name].append(np.nan)
    losses = {name: np.array(v) for name, v in losses.items()}

    return {'epochs_t2': np.array(epochs_t2),
            't1_epochs': t1_epochs,
            'overlaps':  overlaps,
            'losses':    losses}


# ══════════════════════════════════════════════════════════════════════════════
# PER-COMPONENT analysis (slow: re-runs Lanczos for pde/bc/ic)
# ══════════════════════════════════════════════════════════════════════════════
def _lazy_import():
    """Defer heavy imports so the fast path doesn't pay the cost."""
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.models import PINN
    from src.train_utils import get_pde, get_data, set_random_seed, predict
    from src.pyhessian import hessian
    return torch, PINN, get_pde, get_data, set_random_seed, predict, hessian


def setup_data(pde_type, param_value):
    _, _, get_pde, get_data, set_random_seed, _, _ = _lazy_import()
    pk = 'beta' if pde_type == 'convection' else 'rho'
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps({pk: float(param_value)}), 'mse')
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)
    return x, t, loss_func


def load_model_checkpoint(out_dir, epoch):
    """Find nearest model_e*.pt and load it."""
    torch, PINN, *_ = _lazy_import()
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


def comp_ritz(model, x, t, loss_func, comp, num_lanczos):
    """
    Run Lanczos for one loss component and return QR-orthonormalised Ritz vecs.
    comp: 'total' | 'pde' | 'bc' | 'ic'
    """
    torch, _, _, _, _, predict, hessian = _lazy_import()
    loss_comp = COMP_LOSS_KEY[comp]   # None → total
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    h_obj = hessian(model, predict, loss_func, data=(xf, tf),
                    device=DEVICE, loss_component=loss_comp)
    _, _, eigs_list, vecs_list = h_obj.lanczos_with_ritz(
        num_iter=num_lanczos, num_run=1)
    Q, _ = np.linalg.qr(vecs_list[0], mode='reduced')
    return Q


def analyze_per_comp(out_dir, pde_type, param_value, t1_targets, k_values,
                     num_lanczos=COMP_NUM_LANCZOS):
    """
    For each of pde/bc/ic, run Lanczos at every snapshot epoch and compute
    temporal subspace overlap.  'total' is handled by analyze_total().

    Returns dict: comp -> result_dict (same structure as analyze_total output)
    """
    all_epochs = list_snap_epochs(out_dir)
    if not all_epochs:
        return {}

    t1_epochs = list(dict.fromkeys(
        nearest_epoch(t, all_epochs) for t in t1_targets))

    print(f'  Setting up data ...', flush=True)
    x, t, loss_func = setup_data(pde_type, param_value)

    results = {}
    for comp in ['pde', 'bc', 'ic']:
        print(f'  [{comp}] computing Ritz vectors at {len(all_epochs)} epochs '
              f'(Lanczos={num_lanczos}) ...', flush=True)
        Q_all = {}
        for ep in all_epochs:
            model = load_model_checkpoint(out_dir, ep)
            if model is None:
                continue
            print(f'    epoch {ep:4d}', flush=True)
            Q_all[ep] = comp_ritz(model, x, t, loss_func, comp, num_lanczos)
            del model

        epochs_t2 = sorted(Q_all)
        overlaps  = {k: {t1: [] for t1 in t1_epochs} for k in k_values}
        for t2 in epochs_t2:
            Q2 = Q_all[t2]
            for k in k_values:
                for t1 in t1_epochs:
                    Q1 = Q_all.get(t1)
                    if Q1 is None:
                        overlaps[k][t1].append(np.nan)
                    else:
                        k_eff = min(k, Q1.shape[1], Q2.shape[1])
                        overlaps[k][t1].append(subspace_overlap(Q1, Q2, k_eff))

        for k in k_values:
            for t1 in t1_epochs:
                overlaps[k][t1] = np.array(overlaps[k][t1])

        results[comp] = {'epochs_t2': np.array(epochs_t2),
                         't1_epochs': t1_epochs,
                         'overlaps':  overlaps}
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════
LOSS_COLORS = {'total': '#1f77b4', 'pde': '#d62728', 'bc': '#2ca02c', 'ic': '#ff7f0e'}
LOSS_LS     = {'total': '-', 'pde': '--', 'bc': '-.', 'ic': ':'}


def plot_overlap_one(result, k, comp_label, title, out_pdf):
    """
    Two-panel figure:
      (a) Subspace overlap vs t2 - t1  (relative)
      (b) Per-component log loss vs epoch  (for reference)
    """
    epochs_t2 = result['epochs_t2']
    t1_epochs = result['t1_epochs']
    overlaps  = result['overlaps']
    losses    = result.get('losses', {})
    max_ep    = epochs_t2[-1] if len(epochs_t2) > 0 else 1000

    fig, (ax_ov, ax_loss) = plt.subplots(1, 2, figsize=(11, 4))

    # ── (a) overlap ────────────────────────────────────────────────────────────
    for idx, t1 in enumerate(t1_epochs):
        ov_arr   = overlaps[k][t1]
        color    = T1_COLORS[idx % len(T1_COLORS)]
        ls       = T1_LS[idx % len(T1_LS)]
        lw       = T1_LW[idx % len(T1_LW)]
        label    = f'$t_1$ = {t1}'
        rel_mask = epochs_t2 >= t1
        ax_ov.plot(epochs_t2[rel_mask] - t1, ov_arr[rel_mask],
                   label=label, color=color, linestyle=ls, linewidth=lw)

    ax_ov.set_xlabel('$t_2 - t_1$  (epochs since $t_1$)')
    ax_ov.set_ylabel('Subspace overlap')
    ax_ov.set_ylim(-0.05, 1.05)
    ax_ov.set_xlim(0, max_ep)
    ax_ov.set_title(f'(a) Temporal overlap — {comp_label}, k={k}')
    ax_ov.legend(fontsize=FONT_SIZE - 2, loc='upper right')
    ax_ov.grid(True, alpha=0.3)

    # ── (b) log loss ───────────────────────────────────────────────────────────
    if losses:
        for name in ['total', 'pde', 'bc', 'ic']:
            vals = losses.get(name)
            if vals is None:
                continue
            ax_loss.semilogy(epochs_t2, vals,
                             color=LOSS_COLORS[name],
                             linestyle=LOSS_LS[name],
                             linewidth=1.8,
                             label=name.upper() if name != 'total' else 'Total')
        ax_loss.set_xlabel('Epoch')
        ax_loss.set_ylabel('Loss (log scale)')
        ax_loss.set_title('(b) Per-component loss')
        ax_loss.legend(fontsize=FONT_SIZE - 2, loc='upper right', ncol=2)
        ax_loss.grid(True, alpha=0.3)
    else:
        ax_loss.set_visible(False)

    fig.suptitle(title, fontsize=FONT_SIZE + 1, y=1.01)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


def save_csv_one(result, k, out_csv):
    import csv
    epochs_t2 = result['epochs_t2']
    t1_epochs = result['t1_epochs']
    overlaps  = result['overlaps']
    header = ['epoch_t2'] + [f'overlap_t1{t1}' for t1 in t1_epochs]
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(header)
        for i, t2 in enumerate(epochs_t2):
            w.writerow([t2] + [overlaps[k][t1][i] for t1 in t1_epochs])
    print(f'  Saved → {out_csv}')


# ══════════════════════════════════════════════════════════════════════════════
# Save / plot helpers
# ══════════════════════════════════════════════════════════════════════════════
def output_dir_for_k(k):
    return {10: OUT_K10, 20: OUT_K20, 50: OUT_K50, 100: OUT_K100}.get(
        k, f'output/overlap_time_k{k}')


def save_results(stem_str, comp, result, k_values, no_csv):
    comp_label = COMP_LABELS[comp]
    for k in k_values:
        out_dir  = output_dir_for_k(k)
        out_pdf  = os.path.join(out_dir, f'{stem_str}_overlap_k{k}_{comp}.pdf')
        # title is set by caller; pass comp_label through plot fn
        plot_overlap_one(result, k, comp_label, _current_title, out_pdf)
        if not no_csv:
            out_csv = os.path.join(out_dir, f'{stem_str}_overlap_k{k}_{comp}.csv')
            save_csv_one(result, k, out_csv)


# use a module-level variable so we don't have to thread title everywhere
_current_title = ''


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    global _current_title, OUT_BASE

    parser = argparse.ArgumentParser(
        description='Temporal subspace overlap (Figure 2 style)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--pde',       default=None, choices=['convection', 'reaction'])
    parser.add_argument('--param',     type=float,   default=None)
    parser.add_argument('--seed',      type=int,     default=None)
    parser.add_argument('--init',      default=None, choices=['xavier', 'kaiming', 'original'])
    parser.add_argument('--t1',        type=int, nargs='+', default=None,
                        help=f'Reference epochs (default: {T1_TARGETS})')
    parser.add_argument('--k',         type=int, nargs='+', default=None,
                        help=f'k values (default: {K_VALUES})')
    parser.add_argument('--per-comp',  action='store_true',
                        help='Also compute per-component (pde/bc/ic) overlap '
                             '(slow: re-runs Lanczos at every checkpoint)')
    parser.add_argument('--no-csv',    action='store_true')
    parser.add_argument('--out-base',  type=str, default=None,
                        help='Source run directory (default: output/ftop_dense)')
    args = parser.parse_args()

    if args.out_base:
        OUT_BASE = args.out_base

    t1_targets = args.t1 if args.t1 else T1_TARGETS
    k_values   = args.k  if args.k  else K_VALUES

    # ── find runs ─────────────────────────────────────────────────────────────
    if (args.pde and args.param is not None
            and args.seed is not None and args.init is not None):
        pk  = 'beta' if args.pde == 'convection' else 'rho'
        od  = os.path.join(OUT_BASE,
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

    print(f'Found {len(runs)} run(s) | t1={t1_targets} | k={k_values}'
          f'{" | per-comp" if args.per_comp else ""}')

    for (pde_type, param, seed, init, od) in runs:
        stem_str = run_stem(pde_type, param, seed, init)
        label    = (f'Convection β={param:.0f}' if pde_type == 'convection'
                    else f'Reaction ρ={param:.0f}')
        _current_title = f'{label}  (seed={seed}, {init})'
        print(f'\n[{stem_str}]')

        if not os.path.isdir(od):
            print(f'  [SKIP] not found: {od}')
            continue

        # ── total (fast) ──────────────────────────────────────────────────────
        print(f'  [total] loading snapshots ...', flush=True)
        res_total = analyze_total(od, t1_targets, k_values)
        if res_total:
            save_results(stem_str, 'total', res_total, k_values, args.no_csv)

        # ── per-component (slow) ──────────────────────────────────────────────
        if args.per_comp:
            comp_results = analyze_per_comp(
                od, pde_type, param, t1_targets, k_values)
            for comp, res in comp_results.items():
                save_results(stem_str, comp, res, k_values, args.no_csv)

    print('\nDone.')


if __name__ == '__main__':
    main()
