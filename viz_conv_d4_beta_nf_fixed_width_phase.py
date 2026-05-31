#!/usr/bin/env python3
"""
Phase heatmaps at **fixed hidden width**: x = convection :math:`\\beta`,
y = collocation count :math:`n_{\\mathrm{f}}`, rows = Adam / L-BFGS / SOAP.

End-of-run scalars (same as ``viz_conv_d4_beta_phase.py``): train loss,
test :math:`L^2` rel.\ err., mean / min of the six cross-component overlaps
in ``history.npz`` (last finite Hessian row when present).

Aggregates over seeds with ``nanmean`` (default seeds 0–2).

Default :math:`\\beta` and :math:`n_{\\mathrm{f}}` lists match
``run_conv_d4_train_overlap_curve.py`` / ``viz_conv_d4_beta_phase.py`` (the
``output/exp_conv_d4_curve`` sweep): :math:`\\beta\\in\\{10,20,30,40,50\\}`,
:math:`n_{\\mathrm{f}}\\in\\{10,100,500,2000,5000,10000\\}`.  Override with
``--betas`` / ``--nfs`` for a custom slice.

Example
-------
  python viz_conv_d4_beta_nf_fixed_width_phase.py
  python viz_conv_d4_beta_nf_fixed_width_phase.py --save output/exp_conv_d4_curve/phase_plots/phase_beta_nf_w64.png
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt

from viz_conv_d4_beta_phase import (
    MODES,
    NUM_RES,
    SEEDS_DEFAULT,
    load_end_metrics,
    run_dir,
    _norm_for_metric,
)

# Match run_conv_d4_train_overlap_curve.py BETAS (viz_conv_d4_beta_phase has no BETAS export)
DEFAULT_BETAS = [10.0, 20.0, 30.0, 40.0, 50.0]


def collect_grid_beta_nf(
    out_root: str,
    betas: list[float],
    nfs: list[int],
    width: int,
    seeds: list[int],
) -> dict[str, np.ndarray]:
    """Grids shape (n_nf, n_beta): row index = nf (y-axis), col = beta (x-axis)."""
    nb, nnf = len(betas), len(nfs)
    keys = ('train_loss', 'test_l2re', 'avg_overlap', 'min_overlap')
    out: dict[str, np.ndarray] = {}
    for mode in MODES:
        for k in keys:
            out[f'{mode}__{k}'] = np.full((nnf, nb), np.nan, dtype=np.float64)

    for ni, nf in enumerate(nfs):
        for bi, beta in enumerate(betas):
            for mode in MODES:
                series = {k: [] for k in keys}
                for sd in seeds:
                    hp = os.path.join(
                        run_dir(out_root, beta, width, nf, sd, mode),
                        'history.npz',
                    )
                    m = load_end_metrics(hp)
                    if m is None:
                        continue
                    for k in keys:
                        series[k].append(m[k])
                for k in keys:
                    arr = np.asarray(series[k], dtype=np.float64)
                    if arr.size:
                        out[f'{mode}__{k}'][ni, bi] = float(np.nanmean(arr))
    return out


def plot_phase_beta_x_nf_y(
    grids: dict[str, np.ndarray],
    betas: list[float],
    nfs: list[int],
    width: int,
    seeds: list[int],
    save_path: str,
) -> None:
    metrics = [
        ('train_loss', 'train loss (end)'),
        ('test_l2re', r'test $L^2$ rel. err. (end)'),
        ('avg_overlap', 'avg overlap (6 pairs, end)'),
        ('min_overlap', 'min overlap (6 pairs, end)'),
    ]
    x_labels = [f'{b:g}' for b in betas]
    y_labels = [str(n) for n in nfs]
    seed_note = f'mean over seeds {min(seeds)}–{max(seeds)} (n={len(seeds)})'

    fig, axes = plt.subplots(len(MODES), len(metrics), figsize=(17.0, 9.5), squeeze=False)

    for j, (mkey, mlabel) in enumerate(metrics):
        stacked = np.stack([grids[f'{mode}__{mkey}'] for mode in MODES])
        norm = _norm_for_metric(mkey, stacked)

        for i, mode in enumerate(MODES):
            ax = axes[i][j]
            Z = grids[f'{mode}__{mkey}']
            im = ax.imshow(
                Z,
                origin='lower',
                aspect='auto',
                cmap='viridis',
                norm=norm,
                interpolation='nearest',
            )
            ax.set_xticks(range(len(x_labels)))
            ax.set_xticklabels(x_labels, rotation=35, ha='right')
            ax.set_yticks(range(len(y_labels)))
            ax.set_yticklabels(y_labels)
            if i == 0:
                ax.set_title(mlabel, fontsize=11)
            if j == 0:
                ax.set_ylabel(f'{mode}\n' + r'$n_{\mathrm{f}}$', fontsize=10)
            if i == len(MODES) - 1:
                ax.set_xlabel(r'$\beta$ (convection)', fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=8)

    fig.suptitle(
        rf'Convection PINN (D4): $\beta\times n_{{\mathrm{{f}}}}$ at width={width}, '
        + seed_note + '; end-time metrics',
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(save_path)) or '.', exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    print(f'[viz] saved → {save_path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'))
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--betas', type=float, nargs='*', default=None,
                    help='default: 10 20 30 40 50 (exp_conv_d4_curve sweep)')
    ap.add_argument('--nfs', type=int, nargs='*', default=None,
                    help='default: NUM_RES from viz_conv_d4_beta_phase (10…10000)')
    ap.add_argument('--seeds', type=str, default='',
                    help='comma-separated (default: viz_conv_d4_beta_phase SEEDS_DEFAULT, 0–2)')
    ap.add_argument('--save', type=str, default='')
    args = ap.parse_args()

    out_root = os.path.abspath(os.path.expanduser(args.out_root))
    seeds = (
        [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
        if (args.seeds or '').strip()
        else list(SEEDS_DEFAULT)
    )
    betas = list(args.betas) if args.betas is not None else list(DEFAULT_BETAS)
    nfs = list(args.nfs) if args.nfs is not None else list(NUM_RES)
    width = int(args.width)

    phase_dir = os.path.join(out_root, 'phase_plots')
    if (args.save or '').strip():
        save_path = os.path.abspath(os.path.expanduser(args.save))
    else:
        save_path = os.path.join(
            phase_dir,
            f'phase_beta_nf_w{width}_seeds{min(seeds)}-{max(seeds)}_end_metrics.png',
        )

    grids = collect_grid_beta_nf(out_root, betas, nfs, width, seeds)
    plot_phase_beta_x_nf_y(grids, betas, nfs, width, seeds, save_path)


if __name__ == '__main__':
    main()
