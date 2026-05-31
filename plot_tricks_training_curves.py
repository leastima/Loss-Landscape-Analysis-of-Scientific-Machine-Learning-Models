#!/usr/bin/env python3
"""
plot_tricks_training_curves.py
==============================
Load ``history.npz`` from several trick subfolders under one ``--cell`` parent
(e.g. ``.../convection_beta_50.0_nf5000_w64_d4_seed1``) and plot:

  - train loss
  - test L² relative error
  - mean / max / min of the six cross-component overlaps (``ov_*_*``)

Typical usage after ``run_tricks_with_hessian.py``::

    python plot_tricks_training_curves.py \\
        --cell output/beta50_tricks/convection_beta_50.0_nf5000_w64_d4_seed1 \\
        --out output/beta50_tricks/training_curves.png
"""
from __future__ import annotations

import argparse
import os
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from run_conv_d4_train_overlap_curve import OVERLAP_PAIRS

OV_KEYS = [f'ov_{a}_{b}' for a, b in OVERLAP_PAIRS]


def _overlap_stats(z: np.lib.npyio.NpzFile) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per-row nanmean / nanmax / nanmin across available ``ov_*_*`` columns."""
    n = len(np.asarray(z['step']))
    cols = []
    for k in OV_KEYS:
        if k not in z.files:
            continue
        cols.append(np.asarray(z[k], dtype=np.float64))
    if not cols:
        nan = np.full(n, np.nan)
        return nan, nan, nan
    M = np.stack(cols, axis=1)
    return (
        np.nanmean(M, axis=1),
        np.nanmax(M, axis=1),
        np.nanmin(M, axis=1),
    )


def load_series(cell: str, trick: str) -> tuple[np.ndarray, ...] | None:
    path = os.path.join(cell, trick, 'history.npz')
    if not os.path.isfile(path):
        return None
    z = np.load(path)
    st = np.asarray(z['step'], dtype=np.float64)
    tl = np.asarray(z['train_loss'], dtype=np.float64)
    te = np.asarray(z['test_l2re'], dtype=np.float64)
    av, mx, mn = _overlap_stats(z)
    return st, tl, te, av, mx, mn


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell', required=True, help='Parent dir containing trick subdirs')
    ap.add_argument(
        '--tricks', nargs='+',
        default=['mlp', 'hard_fourier_x', 'fourier_x', 'pikan', 'kan', 'curriculum'],
        help='Subdir names under --cell (``cl`` → curriculum)',
    )
    ap.add_argument('--out', type=str, default='',
                    help='Output PNG path (default: <cell>/training_curves.png)')
    args = ap.parse_args()

    def norm(t: str) -> str:
        t = t.strip().lower()
        return 'curriculum' if t == 'cl' else t

    tricks = [norm(t) for t in args.tricks]
    cell = os.path.abspath(os.path.expanduser(args.cell))
    out = (args.out or '').strip() or os.path.join(cell, 'training_curves.png')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)

    series = {}
    for tr in tricks:
        s = load_series(cell, tr)
        if s is None:
            print(f'[skip] missing {cell}/{tr}/history.npz', flush=True)
        else:
            series[tr] = s

    if not series:
        raise SystemExit(f'No history.npz found under {cell} for tricks={tricks}')

    fig, axes = plt.subplots(5, 1, figsize=(11, 14), sharex=True)
    titles = [
        'train loss',
        r'test $L^2$ relative error',
        'overlap — mean (6 pairs)',
        'overlap — max (6 pairs)',
        'overlap — min (6 pairs)',
    ]

    for tr, (st, tl, te, av, mx, mn) in series.items():
        axes[0].plot(st, tl, lw=1.1, label=tr)
        axes[1].plot(st, te, lw=1.1, label=tr)
        axes[2].plot(st, av, lw=1.1, label=tr)
        axes[3].plot(st, mx, lw=1.1, label=tr)
        axes[4].plot(st, mn, lw=1.1, label=tr)

    for ax, title in zip(axes, titles):
        ax.set_ylabel(title, fontsize=10)
        ax.grid(True, alpha=0.35)
        ax.legend(loc='best', fontsize=8, ncol=2)
    axes[-1].set_xlabel('step (Adam continuous + LBFGS outer index)', fontsize=10)
    fig.suptitle(f'Training curves — {os.path.basename(cell)}', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.98])
    fig.savefig(out, dpi=160)
    print(f'[saved] {out}', flush=True)


if __name__ == '__main__':
    main()
