#!/usr/bin/env python3
"""
Heatmaps of **PDE internal overlap** (from ``lbfgs/internal_overlap_summary.json``),
aggregated with ``nanmean`` over seeds — same spirit as other phase plots.

Axes: x = :math:`n_{\\mathrm{f}}`, y = :math:`\\beta` (convection).

Example
-------
  python viz_conv_d4_internal_pde_phase.py
  python viz_conv_d4_internal_pde_phase.py --save /tmp/pde_internal.png
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize

NUM_LAYERS = 4
SEEDS_DEFAULT = [0, 1, 2]


def cell_parent(
    out_root: str,
    beta: float,
    num_res: int,
    width: int,
    depth: int,
    seed: int,
) -> str:
    return os.path.join(
        out_root,
        f'convection_beta_{float(beta)}_nf{int(num_res)}_w{int(width)}'
        f'_d{int(depth)}_seed{int(seed)}',
    )


def load_pde_stats(parent: str, mode: str) -> tuple[float, float] | None:
    sp = os.path.join(parent, mode, 'internal_overlap_summary.json')
    if not os.path.isfile(sp):
        return None
    try:
        with open(sp) as f:
            s = json.load(f)
        pde = s.get('components', {}).get('pde', {})
        if int(pde.get('n_pairs', 0)) < 1:
            return None
        return float(pde['avg']), float(pde['min'])
    except (OSError, json.JSONDecodeError, KeyError, TypeError, ValueError):
        return None


def collect_grid(
    out_root: str,
    betas: list[float],
    nfs: list[int],
    width: int,
    depth: int,
    seeds: list[int],
    mode: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return (avg_grid, min_grid) shape (len(betas), len(nfs))."""
    nb, nnf = len(betas), len(nfs)
    avg_g = np.full((nb, nnf), np.nan, dtype=np.float64)
    min_g = np.full((nb, nnf), np.nan, dtype=np.float64)
    for bi, b in enumerate(betas):
        for ni, nf in enumerate(nfs):
            avs, mins = [], []
            for sd in seeds:
                parent = cell_parent(out_root, b, nf, width, depth, sd)
                row = load_pde_stats(parent, mode)
                if row is None:
                    continue
                avs.append(row[0])
                mins.append(row[1])
            if avs:
                avg_g[bi, ni] = float(np.nanmean(np.asarray(avs, dtype=np.float64)))
                min_g[bi, ni] = float(np.nanmean(np.asarray(mins, dtype=np.float64)))
    return avg_g, min_g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'))
    ap.add_argument('--betas', type=float, nargs='+', default=[10.0, 20.0, 30.0, 50.0])
    ap.add_argument('--nfs', type=int, nargs='+', default=[10, 100, 1000, 10000])
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--depth', type=int, default=NUM_LAYERS)
    ap.add_argument('--seeds', type=str, default='',
                    help='comma-separated (default 0–2)')
    ap.add_argument('--mode', default='lbfgs')
    ap.add_argument('--save', type=str, default='')
    args = ap.parse_args()

    out_root = os.path.abspath(os.path.expanduser(args.out_root))
    seeds = (
        [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
        if (args.seeds or '').strip()
        else list(SEEDS_DEFAULT)
    )
    betas = [float(b) for b in args.betas]
    nfs = [int(n) for n in args.nfs]

    avg_g, min_g = collect_grid(
        out_root, betas, nfs, int(args.width), int(args.depth), seeds, str(args.mode),
    )

    phase_dir = os.path.join(out_root, 'phase_plots')
    if (args.save or '').strip():
        save_path = os.path.abspath(os.path.expanduser(args.save))
    else:
        save_path = os.path.join(
            phase_dir,
            f'phase_internal_pde_w{int(args.width)}_'
            f'seeds{min(seeds)}-{max(seeds)}.png',
        )

    x_labels = [str(n) for n in nfs]
    y_labels = [f'{b:g}' for b in betas]
    seed_note = f'mean over seeds {min(seeds)}–{max(seeds)} (n={len(seeds)})'

    fig, axs = plt.subplots(1, 2, figsize=(11.0, 4.6), squeeze=True)
    for ax, Z, title in zip(
        axs,
        (avg_g, min_g),
        (
            r'PDE internal overlap — mean over pairs',
            r'PDE internal overlap — min over pairs',
        ),
    ):
        stack = Z[np.isfinite(Z)]
        lo = float(np.nanmin(stack)) if stack.size else 0.0
        hi = float(np.nanmax(stack)) if stack.size else 1.0
        if not np.isfinite(lo):
            lo = 0.0
        if not np.isfinite(hi) or hi <= lo:
            hi = lo + 1e-6
        norm = Normalize(lo, hi)
        im = ax.imshow(
            Z,
            origin='lower',
            aspect='auto',
            cmap='magma',
            norm=norm,
            interpolation='nearest',
        )
        ax.set_xticks(range(len(x_labels)))
        ax.set_xticklabels(x_labels, rotation=25, ha='right')
        ax.set_yticks(range(len(y_labels)))
        ax.set_yticklabels(y_labels)
        ax.set_xlabel(r'$n_{\mathrm{f}}$', fontsize=11)
        ax.set_ylabel(r'$\beta$', fontsize=11)
        ax.set_title(title, fontsize=11)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=8)

    fig.suptitle(
        rf'LBFGS: PDE internal overlap (within-point Hessian subspaces), '
        rf'$w={int(args.width)}$, D{int(args.depth)}; {seed_note}',
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.93])
    os.makedirs(os.path.dirname(os.path.abspath(save_path)) or '.', exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    print(f'[viz] saved → {save_path}', flush=True)


if __name__ == '__main__':
    main()
