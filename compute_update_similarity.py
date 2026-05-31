#!/usr/bin/env python3
"""
compute_update_similarity.py
=============================
Cosine similarity between the gradient direction and the actual parameter
update direction at each consecutive pair of checkpoints.

  sim(t) = cos( g_t ,  −Δθ_t )
         = g_t · (θ_t − θ_{t+1}) / ( ‖g_t‖ · ‖θ_t − θ_{t+1}‖ )

where
  g_t = ∇_θ L_total(θ_t)         — recomputed from checkpoint at epoch t
  Δθ_t = θ_{t+1} − θ_t           — parameter change to next checkpoint

Interpretation
--------------
  sim = 1   : update is exactly in the gradient-descent direction (e.g. GD).
  sim < 1   : optimizer uses curvature / momentum to deviate from −∇L.
              For L-BFGS this reflects H_approx⁻¹ g ≠ g.
  sim ≈ 0   : update nearly orthogonal to gradient (rare but informative).
  sim < 0   : update goes uphill in gradient direction (unusual).

Output
------
  output/update_similarity/<run>_update_sim.pdf
  output/update_similarity/<run>_update_sim.csv

Usage
-----
  python compute_update_similarity.py
  python compute_update_similarity.py --pde convection --param 30 --seed 0 --init original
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
OUT_DIR   = 'output/update_similarity'
DATA_SEED = 0
NF        = 10000
DEVICE    = 'cpu'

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


def list_model_epochs(out_dir):
    """Return sorted list of epochs for which model_e*.pt files exist."""
    epochs = []
    for fname in os.listdir(out_dir):
        m = re.match(r'^model_e(\d{4})\.pt$', fname)
        if m:
            epochs.append(int(m.group(1)))
    return sorted(epochs)


# ══════════════════════════════════════════════════════════════════════════════
# Model / data helpers
# ══════════════════════════════════════════════════════════════════════════════
def _imports():
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.models import PINN
    from src.train_utils import get_pde, get_data, set_random_seed, predict
    return torch, PINN, get_pde, get_data, set_random_seed, predict


def setup_data(pde_type, param_value):
    _, _, get_pde, get_data, set_random_seed, _ = _imports()
    pk = 'beta' if pde_type == 'convection' else 'rho'
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps({pk: float(param_value)}), 'mse')
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)
    return x, t, loss_func


def load_params_flat(out_dir, epoch):
    """Load model checkpoint at given epoch; return flat numpy parameter vector."""
    torch, PINN, *_ = _imports()
    path = os.path.join(out_dir, f'model_e{epoch:04d}.pt')
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    return np.concatenate([p.detach().cpu().numpy().flatten()
                           for p in model.parameters()]).astype(np.float64)


def compute_gradient(out_dir, epoch, x, t, loss_func):
    """Compute flat total-loss gradient at checkpoint epoch."""
    torch, PINN, _, _, _, predict = _imports()
    path = os.path.join(out_dir, f'model_e{epoch:04d}.pt')
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)
    model.load_state_dict(torch.load(path, map_location=DEVICE))
    model.eval()

    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    model.zero_grad()
    out = predict(xf, tf, model)
    lr, lb, li = loss_func(xf, tf, out)
    (lr + lb + li).backward()
    g = np.concatenate([
        p.grad.detach().cpu().numpy().flatten()
        if p.grad is not None else np.zeros(p.numel(), dtype=np.float32)
        for p in model.parameters()
    ]).astype(np.float64)
    return g


def cosine_sim(a, b):
    """Cosine similarity between two vectors; returns NaN if either is zero."""
    na, nb = np.linalg.norm(a), np.linalg.norm(b)
    if na < 1e-30 or nb < 1e-30:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


# ══════════════════════════════════════════════════════════════════════════════
# Per-step analysis (from update_sim_steps.npz logged during training)
# ══════════════════════════════════════════════════════════════════════════════
def load_per_step_log(out_dir):
    """Load update_sim_steps.npz; return dict or None if not found."""
    path = os.path.join(out_dir, 'update_sim_steps.npz')
    if not os.path.exists(path):
        return None
    d = np.load(path)
    return {
        'mid_epochs':   d['step'].astype(np.float64),
        'sim':          d['cos_sim'].astype(np.float64),
        'grad_norm':    d['grad_norm'].astype(np.float64),
        'update_norm':  d['update_norm'].astype(np.float64),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Checkpoint-level analysis (default)
# ══════════════════════════════════════════════════════════════════════════════
def analyze_run(out_dir, pde_type, param_value):
    """
    For each consecutive pair of checkpoints (t, t+1):
      - compute g_t  = ∇L(θ_t)
      - compute Δθ_t = θ_{t+1} − θ_t
      - record sim(t) = cos(g_t, −Δθ_t)

    Returns dict with:
      mid_epochs : (T-1,) epoch at which gradient was evaluated (= t in pair)
      sim        : (T-1,) cosine similarity values
      grad_norm  : (T-1,) ‖g_t‖
      update_norm: (T-1,) ‖Δθ_t‖
    """
    all_epochs = list_model_epochs(out_dir)
    if len(all_epochs) < 2:
        print('  Not enough checkpoints, skipping.')
        return None

    print(f'  Setting up data …', flush=True)
    x, t, loss_func = setup_data(pde_type, param_value)

    mid_epochs, sims, gnorms, unorms = [], [], [], []

    # pre-load first parameter vector
    theta_prev = load_params_flat(out_dir, all_epochs[0])

    for ep_t, ep_next in zip(all_epochs, all_epochs[1:]):
        print(f'  pair ({ep_t:4d} → {ep_next:4d}) …', flush=True)

        g_t       = compute_gradient(out_dir, ep_t, x, t, loss_func)
        theta_cur = load_params_flat(out_dir, ep_next)
        delta     = theta_cur - theta_prev          # Δθ = θ_{t+1} − θ_t
        neg_delta = -delta                          # descent direction

        sim   = cosine_sim(g_t, neg_delta)
        mid_epochs.append(ep_t)
        sims.append(sim)
        gnorms.append(float(np.linalg.norm(g_t)))
        unorms.append(float(np.linalg.norm(delta)))

        theta_prev = theta_cur

    return {
        'mid_epochs':   np.array(mid_epochs),
        'sim':          np.array(sims),
        'grad_norm':    np.array(gnorms),
        'update_norm':  np.array(unorms),
    }


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════
def plot_similarity(result, title, out_pdf):
    """
    Three-panel figure:
      Left   — cosine similarity vs epoch
      Middle — gradient norm vs epoch (log)
      Right  — update (‖Δθ‖) norm vs epoch (log)
    """
    ep  = result['mid_epochs']
    sim = result['sim']
    gn  = result['grad_norm']
    un  = result['update_norm']

    fig, axes = plt.subplots(1, 3, figsize=(13, 4))

    # — cosine similarity —
    ax = axes[0]
    ax.plot(ep, sim, color='#2166ac', linewidth=1.5, marker='o', markersize=3)
    ax.axhline(1.0, color='gray', linewidth=0.8, linestyle='--',
               label='GD baseline (sim = 1)')
    ax.axhline(0.0, color='lightgray', linewidth=0.8, linestyle=':')
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'$\cos(g_t,\; -\Delta\theta_t)$')
    ax.set_title('Gradient–update similarity')
    ax.set_ylim(-0.1, 1.05)
    ax.set_xlim(ep[0], ep[-1])
    ax.legend(fontsize=FONT_SIZE - 2)
    ax.grid(True, alpha=0.3)

    # — gradient norm —
    ax = axes[1]
    ax.semilogy(ep, np.maximum(gn, 1e-12), color='#d6604d',
                linewidth=1.5, marker='o', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'$\|g_t\|$')
    ax.set_title('Gradient norm')
    ax.set_xlim(ep[0], ep[-1])
    ax.grid(True, which='both', alpha=0.25)

    # — update norm —
    ax = axes[2]
    ax.semilogy(ep, np.maximum(un, 1e-12), color='#4dac26',
                linewidth=1.5, marker='o', markersize=3)
    ax.set_xlabel('Epoch')
    ax.set_ylabel(r'$\|\Delta\theta_t\|$')
    ax.set_title('Parameter update norm')
    ax.set_xlim(ep[0], ep[-1])
    ax.grid(True, which='both', alpha=0.25)

    fig.suptitle(title, fontsize=FONT_SIZE + 1)
    fig.tight_layout()

    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


def save_csv(result, out_csv):
    os.makedirs(OUT_DIR, exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch_t', 'cos_sim', 'grad_norm', 'update_norm'])
        for ep, s, gn, un in zip(result['mid_epochs'], result['sim'],
                                  result['grad_norm'], result['update_norm']):
            w.writerow([int(ep), s, gn, un])
    print(f'  Saved → {out_csv}')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Gradient vs parameter-update cosine similarity over training',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--pde',    default=None, choices=['convection', 'reaction'])
    parser.add_argument('--param',  type=float,   default=None)
    parser.add_argument('--seed',   type=int,     default=None)
    parser.add_argument('--init',   default=None,
                        choices=['xavier', 'kaiming', 'original'])
    parser.add_argument('--per-step', action='store_true',
                        help='Use per-step log (update_sim_steps.npz) recorded during training. '
                             'Requires --log-update-sim was passed to run_paper_analysis.py.')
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

    print(f'Found {len(runs)} run(s)')

    for (pde_type, param, seed, init, od) in runs:
        stem_str = run_stem(pde_type, param, seed, init)
        label    = (f'Convection β={param:.0f}' if pde_type == 'convection'
                    else f'Reaction ρ={param:.0f}')
        title    = f'{label}  (seed={seed}, {init})'
        print(f'\n[{stem_str}]  dir: {od}')

        if not os.path.isdir(od):
            print(f'  [SKIP] not found')
            continue

        if args.per_step:
            result = load_per_step_log(od)
            if result is None:
                print(f'  [SKIP] update_sim_steps.npz not found in {od}')
                print(f'         Re-train with: run_paper_analysis.py --log-update-sim')
                continue
            suffix = 'per_step'
            print(f'  Loaded {len(result["sim"])} per-step records.')
        else:
            result = analyze_run(od, pde_type, param)
            if result is None:
                continue
            suffix = 'ckpt'

        out_pdf = os.path.join(OUT_DIR, f'{stem_str}_update_sim_{suffix}.pdf')
        plot_similarity(result, title, out_pdf)

        if not args.no_csv:
            out_csv = os.path.join(OUT_DIR, f'{stem_str}_update_sim_{suffix}.csv')
            save_csv(result, out_csv)

    print('\nDone.')


if __name__ == '__main__':
    main()
