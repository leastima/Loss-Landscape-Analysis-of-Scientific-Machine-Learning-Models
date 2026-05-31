#!/usr/bin/env python3
"""
optimizer_sim_comparison.py
===========================
Train the same PINN for N epochs with three optimizers (SGD, Adam, L-BFGS)
and plot the cosine similarity between the gradient direction and the actual
parameter update direction on a single figure.

  sim(t) = cos( g_t ,  -Δθ_t )
         = ( g_t · (-Δθ_t) ) / ( ‖g_t‖ · ‖Δθ_t‖ )

For vanilla SGD:  Δθ = -lr·g  →  sim = 1 exactly.
For Adam:         Δθ ∝ m̂/(√v̂+ε)  →  sim < 1 (adaptive rescaling).
For L-BFGS:       Δθ ≈ H⁻¹·g    →  sim deviates based on Hessian curvature.

Output
------
  output/optimizer_sim_comparison.pdf

Usage
-----
  python optimizer_sim_comparison.py                     # default 200 steps
  python optimizer_sim_comparison.py --n-steps 100
  python optimizer_sim_comparison.py --pde reaction --param 5
  python optimizer_sim_comparison.py --no-smooth
"""

import argparse
import json
import os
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
OUT_FILE  = 'output/optimizer_sim_comparison.pdf'
DATA_SEED = 0
NF        = 10000
DEVICE    = 'cpu'
FONT_SIZE = 11
matplotlib.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})


# ══════════════════════════════════════════════════════════════════════════════
# Heavy imports (lazy)
# ══════════════════════════════════════════════════════════════════════════════
def _imports():
    import torch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from src.models import PINN
    from src.train_utils import get_pde, get_data, set_random_seed, predict
    return torch, PINN, get_pde, get_data, set_random_seed, predict


# ══════════════════════════════════════════════════════════════════════════════
# Helpers
# ══════════════════════════════════════════════════════════════════════════════
def flat_params(model):
    return np.concatenate([p.detach().cpu().numpy().ravel()
                           for p in model.parameters()])


def flat_grad(model):
    return np.concatenate([
        p.grad.detach().cpu().numpy().ravel() if p.grad is not None
        else np.zeros(p.numel(), dtype=np.float32)
        for p in model.parameters()
    ])


def cosine_sim(g, delta):
    gn = np.linalg.norm(g)
    dn = np.linalg.norm(delta)
    if gn < 1e-30 or dn < 1e-30:
        return np.nan
    return float(np.dot(g, -delta) / (gn * dn))


def smooth(arr, window=5):
    if len(arr) < window:
        return arr
    kernel = np.ones(window) / window
    return np.convolve(np.where(np.isnan(arr), 0.0, arr), kernel, mode='valid')


# ══════════════════════════════════════════════════════════════════════════════
# Training loop
# ══════════════════════════════════════════════════════════════════════════════
def run_optimizer(opt_name, make_opt_fn, pde_type, param_value, n_steps):
    """Train for n_steps and return (steps, sims, grad_norms, update_norms)."""
    torch, PINN, get_pde, get_data, set_random_seed, predict = _imports()

    pk = 'beta' if pde_type == 'convection' else 'rho'
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps({pk: float(param_value)}), 'mse')

    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)

    set_random_seed(42)   # same init for all optimizers
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)
    opt   = make_opt_fn(model.parameters())

    steps_log, sim_log, gn_log, un_log = [], [], [], []

    for step in range(n_steps):
        theta_before = flat_params(model)
        first = [True]; g_ref = [None]

        def closure():
            opt.zero_grad()
            out = predict(x, t, model)
            lr_, lb_, li_ = loss_func(x, t, out)
            (lr_ + lb_ + li_).backward()
            if first[0]:
                g_ref[0] = flat_grad(model).copy()
                first[0] = False
            return lr_ + lb_ + li_

        opt.step(closure)

        delta = flat_params(model) - theta_before
        g     = g_ref[0]
        if g is None:
            continue

        gn  = float(np.linalg.norm(g))
        un  = float(np.linalg.norm(delta))
        sim = cosine_sim(g, delta)

        steps_log.append(step)
        sim_log.append(sim)
        gn_log.append(gn)
        un_log.append(un)

        if (step + 1) % 20 == 0:
            print(f'  [{opt_name}] step {step+1:4d}/{n_steps}  '
                  f'sim={sim:.4f}  ‖g‖={gn:.3e}  ‖Δθ‖={un:.3e}', flush=True)

    return (np.array(steps_log),
            np.array(sim_log),
            np.array(gn_log),
            np.array(un_log))


# ══════════════════════════════════════════════════════════════════════════════
# Plotting
# ══════════════════════════════════════════════════════════════════════════════
def plot_comparison(results, title, out_pdf, smooth_window=5, show_smooth=True):
    """
    Three-panel figure:
      (a) Cosine similarity  sim(t)        — main comparison panel
      (b) Gradient norm      ‖g_t‖
      (c) Update norm        ‖Δθ_t‖
    """
    opt_styles = {
        'SGD':    {'color': '#2166ac', 'ls': '-',  'lw': 2.0},
        'Adam':   {'color': '#d6604d', 'ls': '--', 'lw': 1.8},
        'L-BFGS': {'color': '#4dac26', 'ls': '-.',  'lw': 1.8},
    }

    fig, axes = plt.subplots(1, 3, figsize=(14, 4))
    ax_sim, ax_gn, ax_un = axes

    for opt_name, (steps, sims, gns, uns) in results.items():
        st = opt_styles[opt_name]
        kw = dict(color=st['color'], linestyle=st['ls'], linewidth=st['lw'])

        # raw dots (semi-transparent)
        ax_sim.plot(steps, sims, '.', color=st['color'], markersize=2, alpha=0.35)
        ax_gn.semilogy(steps, np.maximum(gns, 1e-12), '.', color=st['color'],
                       markersize=2, alpha=0.35)
        ax_un.semilogy(steps, np.maximum(uns, 1e-12), '.', color=st['color'],
                       markersize=2, alpha=0.35)

        # smoothed line
        if show_smooth and len(steps) >= smooth_window:
            sm_sims = smooth(sims, smooth_window)
            sm_gns  = smooth(gns,  smooth_window)
            sm_uns  = smooth(uns,  smooth_window)
            sm_steps = steps[smooth_window - 1:]
            ax_sim.plot(sm_steps, sm_sims, label=opt_name, **kw)
            ax_gn.semilogy(sm_steps, np.maximum(sm_gns, 1e-12), label=opt_name, **kw)
            ax_un.semilogy(sm_steps, np.maximum(sm_uns, 1e-12), label=opt_name, **kw)
        else:
            ax_sim.plot(steps, sims, label=opt_name, **kw)
            ax_gn.semilogy(steps, np.maximum(gns, 1e-12), label=opt_name, **kw)
            ax_un.semilogy(steps, np.maximum(uns, 1e-12), label=opt_name, **kw)

    # cosmetics
    ax_sim.axhline(1.0, color='gray', linestyle=':', linewidth=1, alpha=0.6,
                   label='sim = 1 (SGD exact)')
    ax_sim.axhline(0.0, color='lightgray', linestyle=':', linewidth=0.8)
    ax_sim.set_xlabel('Training step')
    ax_sim.set_ylabel(r'$\cos(g_t,\,-\Delta\theta_t)$')
    ax_sim.set_title('(a) Gradient–update cosine similarity')
    ax_sim.set_ylim(-1.1, 1.1)
    ax_sim.legend(fontsize=FONT_SIZE - 1)
    ax_sim.grid(True, alpha=0.25)

    ax_gn.set_xlabel('Training step')
    ax_gn.set_ylabel(r'$\|g_t\|$')
    ax_gn.set_title('(b) Gradient norm')
    ax_gn.legend(fontsize=FONT_SIZE - 1)
    ax_gn.grid(True, which='both', alpha=0.25)

    ax_un.set_xlabel('Training step')
    ax_un.set_ylabel(r'$\|\Delta\theta_t\|$')
    ax_un.set_title('(c) Update norm')
    ax_un.legend(fontsize=FONT_SIZE - 1)
    ax_un.grid(True, which='both', alpha=0.25)

    fig.suptitle(title, fontsize=FONT_SIZE + 1)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_pdf) or '.', exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'\nSaved → {out_pdf}')


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Cosine similarity: grad vs update direction for SGD/Adam/L-BFGS',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--pde',       default='convection',
                        choices=['convection', 'reaction'])
    parser.add_argument('--param',     type=float, default=30.0,
                        help='PDE parameter value (default 30)')
    parser.add_argument('--n-steps',   type=int,   default=200,
                        help='Number of training steps per optimizer (default 200)')
    parser.add_argument('--smooth',    type=int,   default=5,
                        help='Smoothing window size (default 5)')
    parser.add_argument('--no-smooth', action='store_true',
                        help='Disable smoothing, show raw dots only')
    parser.add_argument('--out',       default=OUT_FILE,
                        help=f'Output PDF path (default {OUT_FILE})')
    args = parser.parse_args()

    import torch

    pk    = 'beta' if args.pde == 'convection' else 'rho'
    label = (f'Convection β={args.param:.0f}' if args.pde == 'convection'
             else f'Reaction ρ={args.param:.0f}')
    title = (f'{label}  —  Gradient vs Update direction similarity  '
             f'({args.n_steps} steps)')

    optimizers = {
        'SGD':    lambda p: torch.optim.SGD(p, lr=1e-3),
        'Adam':   lambda p: torch.optim.Adam(p, lr=1e-3),
        'L-BFGS': lambda p: torch.optim.LBFGS(
            p, lr=1.0, max_iter=20, history_size=50,
            line_search_fn='strong_wolfe'),
    }

    results = {}
    for opt_name, make_opt in optimizers.items():
        print(f'\n[{opt_name}] training for {args.n_steps} steps …', flush=True)
        results[opt_name] = run_optimizer(
            opt_name, make_opt, args.pde, args.param, args.n_steps)

    plot_comparison(results, title, args.out,
                    smooth_window=args.smooth,
                    show_smooth=not args.no_smooth)
    print('Done.')


if __name__ == '__main__':
    main()
