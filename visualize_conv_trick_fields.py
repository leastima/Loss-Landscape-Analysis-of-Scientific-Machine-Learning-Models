#!/usr/bin/env python3
"""
Visualize convection u(x,t): exact, prediction, |error| on a regular (x,t) grid
(imshow style similar to common PINN plotting snippets).

Reads ``<cell>/<trick>/model_final.pt`` + ``model_config.json`` (saved by
``run_tricks_with_hessian.py`` after training). If weights are missing, use
``--retrain`` to run a **short** ``run_tricks_with_hessian.py`` pass (large
``--adam-hess-every`` avoids mid-training Hessian probes; step 0 and last
Adam/LBFGS may still record Hessian in that script — see its loop).

Example
-------
    python visualize_conv_trick_fields.py \\
        --cell output/exp_conv_d4_midcurve/convection_beta_30.0_nf5000_w64_d4_seed1 \\
        --tricks fourier_x pikan --nx 257 --nt 101 --retrain
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.models import PINN
from src.tricks import PIKAN, PINNFourier
from src.train_utils import set_random_seed

BETA = 30.0


def _load_model(trick: str, cfg: dict, ckpt: str, device: str):
    w = int(cfg.get('hidden_dim', 64))
    d = int(cfg.get('num_layer', 4))
    seed = int(cfg.get('seed', 1))
    if trick == 'fourier_x':
        set_random_seed(seed)
        m = PINNFourier(
            in_dim=2, hidden_dim=w, num_layer=d,
            mapping_size=64, sigmas=(1.0, 10.0),
            embed_dims=(0,), seed=seed,
        ).to(device)
    elif trick == 'pikan':
        set_random_seed(seed)
        m = PIKAN(in_dim=2, hidden_dim=w, num_layer=d, degree=5).to(device)
    elif trick in ('curriculum', 'mlp'):
        set_random_seed(seed)
        m = PINN(in_dim=2, hidden_dim=w, out_dim=1, num_layer=d).to(device)
    else:
        raise ValueError(trick)
    m.load_state_dict(torch.load(ckpt, map_location=device))
    m.eval()
    return m


def plot_regular_grid(model, trick: str, device: str, nx: int, nt: int, out_dir: str):
    x_range, t_range = [0, 2 * np.pi], [0, 1]
    x1d = np.linspace(x_range[0], x_range[1], nx, dtype=np.float64)
    t1d = np.linspace(t_range[0], t_range[1], nt, dtype=np.float64)
    X, T = np.meshgrid(x1d, t1d, indexing='ij')  # (nx, nt)
    xv = torch.tensor(X.reshape(-1, 1), dtype=torch.float32, device=device)
    tv = torch.tensor(T.reshape(-1, 1), dtype=torch.float32, device=device)
    model.eval()
    with torch.no_grad():
        up = model(xv, tv).detach().cpu().numpy().reshape(nx, nt)
    ue = np.sin(X - BETA * T)
    err = np.abs(up - ue)
    extent = [t_range[0], t_range[1], x_range[0], x_range[1]]
    title = f'{trick}  β={BETA:g}'

    # ``imshow`` rows = vertical = x, columns = horizontal = t (matplotlib
    # convention).  ``ue/up/err`` are (nx, nt) from meshgrid(..., indexing='ij').
    # ``extent=[t0,t1,x0,x1]`` matches the user's snippet: x-axis t, y-axis x.
    # Do **not** transpose — ``arr.T`` would swap x↔t relative to ``extent``.
    def _one(fig_path, arr, cmap, vmin=None, vmax=None):
        fig, ax = plt.subplots(figsize=(9, 5))
        im = ax.imshow(
            arr, origin='lower', aspect='auto', cmap=cmap,
            extent=extent, interpolation='nearest',
            vmin=vmin, vmax=vmax,
        )
        ax.set_xlabel('t', fontsize=14)
        ax.set_ylabel('x', fontsize=14)
        ax.set_title(f'{title} — {os.path.basename(fig_path)}', fontsize=11)
        plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
        fig.tight_layout()
        fig.savefig(fig_path, dpi=160, bbox_inches='tight')
        plt.close(fig)

    os.makedirs(out_dir, exist_ok=True)
    base = os.path.join(out_dir, f'field_{trick}_beta{BETA:g}_nx{nx}_nt{nt}')
    umin, umax = float(ue.min()), float(ue.max())
    _one(base + '_exact.png', ue, 'rainbow')
    _one(base + '_pred.png', up, 'rainbow', vmin=umin, vmax=umax)
    _one(base + '_absdiff.png', err, 'binary')
    print(f'  saved → {base}_*.png', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True)
    ap.add_argument('--tricks', nargs='+', default=['fourier_x', 'pikan'])
    ap.add_argument('--nx', type=int, default=257)
    ap.add_argument('--nt', type=int, default=101)
    ap.add_argument('--device', default='cpu')
    ap.add_argument('--retrain', action='store_true',
                    help='if model_final.pt missing, run a short run_tricks_with_hessian.py')
    args = ap.parse_args()

    cell = os.path.abspath(args.cell)
    for trick in args.tricks:
        sub = os.path.join(cell, trick)
        cfg_path = os.path.join(sub, 'model_config.json')
        ckpt = os.path.join(sub, 'model_final.pt')
        if not os.path.isfile(cfg_path):
            print(f'[skip] no model_config.json: {sub}', flush=True)
            continue
        if not os.path.isfile(ckpt):
            if not args.retrain:
                print(f'[skip] missing {ckpt} — pass --retrain or re-run full training '
                      f'(run_tricks_with_hessian.py now saves model_final.pt).', flush=True)
                continue
            cmd = [
                sys.executable, os.path.join(ROOT, 'run_tricks_with_hessian.py'),
                '--cell', cell, '--tricks', trick,
                '--adam-steps', '4000', '--lbfgs-outer', '15', '--lbfgs-max-iter', '30',
                '--adam-hess-every', '100000', '--lbfgs-hess-every', '100000',
            ]
            print('[retrain]', ' '.join(cmd), flush=True)
            subprocess.check_call(cmd, cwd=ROOT)
        if not os.path.isfile(ckpt):
            print(f'[skip] still no checkpoint after retrain: {ckpt}', flush=True)
            continue
        with open(cfg_path) as f:
            cfg = json.load(f)
        model = _load_model(trick, cfg, ckpt, args.device)
        fig_dir = os.path.join(sub, 'figures')
        plot_regular_grid(model, trick, args.device, args.nx, args.nt, fig_dir)


if __name__ == '__main__':
    main()
