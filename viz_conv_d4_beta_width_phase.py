#!/usr/bin/env python3
"""
Phase heatmaps: x = PDE coefficient β, y = hidden width; rows = optimizer;
columns = end-time train loss, test L² rel. err., avg / min overlap (6 pairs).

Values aggregate with nanmean over seeds (default seeds 0–2); over n_f use all grid points (default)
or a single --nf.

Example:
  python viz_conv_d4_beta_width_phase.py
  python viz_conv_d4_beta_width_phase.py --nf 2000 --save /tmp/bw.png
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
from matplotlib.colors import LogNorm, Normalize

NUM_LAYERS = 4
BETAS = [10.0, 20.0, 30.0, 40.0, 50.0]
WIDTHS = [4, 16, 32, 64, 128, 256]
NUM_RES = [10, 100, 500, 2000, 5000, 10000]
SEEDS_DEFAULT = [0, 1, 2]
MODES = ['adam', 'lbfgs', 'soap']

OVERLAP_COMPS = ['total', 'pde', 'bc', 'ic']
OVERLAP_PAIRS = [
    (OVERLAP_COMPS[i], OVERLAP_COMPS[j])
    for i in range(len(OVERLAP_COMPS))
    for j in range(i + 1, len(OVERLAP_COMPS))
]
OV_KEYS = [f'ov_{a}_{b}' for a, b in OVERLAP_PAIRS]


def run_dir(out_root: str, beta: float, width: int, num_res: int, seed: int, mode: str) -> str:
    return os.path.join(
        out_root,
        f'convection_beta_{float(beta)}_nf{int(num_res)}_w{int(width)}'
        f'_d{NUM_LAYERS}_seed{int(seed)}',
        str(mode),
    )


def _final_row_index(z: np.lib.npyio.NpzFile) -> int:
    n = int(len(z['train_loss']))
    if n < 1:
        return -1
    if 'ov_total_pde' in z.files:
        for i in range(n - 1, -1, -1):
            if np.isfinite(float(z['ov_total_pde'][i])):
                return i
    return n - 1


def load_end_metrics(path: str) -> dict[str, float] | None:
    if not os.path.isfile(path):
        return None
    try:
        z = np.load(path)
    except Exception:
        return None
    idx = _final_row_index(z)
    if idx < 0:
        return None

    def f1(k: str) -> float:
        if k not in z.files:
            return float('nan')
        return float(np.asarray(z[k][idx], dtype=np.float64).ravel()[0])

    ovs = [f1(k) for k in OV_KEYS]
    avg_ov = float(np.nanmean(np.asarray(ovs, dtype=np.float64)))
    min_ov = float(np.nanmin(np.asarray(ovs, dtype=np.float64)))

    return {
        'train_loss': f1('train_loss'),
        'test_l2re': f1('test_l2re'),
        'avg_overlap': avg_ov,
        'min_overlap': min_ov,
    }


def collect_grid(
    out_root: str,
    betas: list[float],
    widths: list[int],
    nfs: list[int],
    seeds: list[int],
) -> dict[str, np.ndarray]:
    nb, nw = len(betas), len(widths)
    keys = ('train_loss', 'test_l2re', 'avg_overlap', 'min_overlap')
    out: dict[str, np.ndarray] = {}
    for mode in MODES:
        for k in keys:
            out[f'{mode}__{k}'] = np.full((nw, nb), np.nan, dtype=np.float64)

    for bi, beta in enumerate(betas):
        for wi, w in enumerate(widths):
            for mode in MODES:
                series = {k: [] for k in keys}
                for nf in nfs:
                    for sd in seeds:
                        hp = os.path.join(
                            run_dir(out_root, beta, w, nf, sd, mode), 'history.npz'
                        )
                        m = load_end_metrics(hp)
                        if m is None:
                            continue
                        for k in keys:
                            series[k].append(m[k])
                for k in keys:
                    arr = np.asarray(series[k], dtype=np.float64)
                    if arr.size:
                        out[f'{mode}__{k}'][wi, bi] = float(np.nanmean(arr))
    return out


def _norm_for_metric(name: str, stacked: np.ndarray):
    x = stacked[np.isfinite(stacked)]
    if name in ('train_loss', 'test_l2re'):
        xp = x[x > 0]
        if xp.size == 0:
            return Normalize(0.0, 1.0)
        lo, hi = float(np.nanmin(xp)), float(np.nanmax(xp))
        if lo <= 0 or not np.isfinite(lo):
            lo = 1e-16
        if hi <= lo or not np.isfinite(hi):
            hi = lo * 10
        return LogNorm(lo, hi)
    if name.endswith('overlap'):
        lo = float(np.nanmin(x)) if x.size else 0.0
        hi = float(np.nanmax(x)) if x.size else 1.0
        if not np.isfinite(lo):
            lo = 0.0
        if not np.isfinite(hi) or hi <= lo:
            hi = lo + 1e-6
        return Normalize(lo, hi)
    return Normalize(0.0, 1.0)


def plot_phase(
    grids: dict[str, np.ndarray],
    betas: list[float],
    widths: list[int],
    nfs_label: str,
    seeds: list[int],
    save_path: str,
) -> None:
    metrics = [
        ('train_loss', 'train loss (end)'),
        ('test_l2re', r'test $L^2$ rel. err. (end)'),
        ('avg_overlap', 'avg overlap (6 pairs, end)'),
        ('min_overlap', 'min overlap (6 pairs, end)'),
    ]
    fig, axes = plt.subplots(len(MODES), len(metrics), figsize=(14.5, 9.0), squeeze=False)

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
            ax.set_xticks(range(len(betas)))
            ax.set_xticklabels([f'{b:g}' for b in betas], rotation=0)
            ax.set_yticks(range(len(widths)))
            ax.set_yticklabels([str(w) for w in widths])
            if i == 0:
                ax.set_title(mlabel, fontsize=11)
            if j == 0:
                ax.set_ylabel(f'{mode}\nwidth', fontsize=10)
            if i == len(MODES) - 1:
                ax.set_xlabel(r'$\beta$ (convection)', fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=8)

    fig.suptitle(
        rf'Convection PINN (D4): $\beta$ × width, end metrics — '
        f'{nfs_label}, mean over seeds {min(seeds)}–{max(seeds)}',
        fontsize=12,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    os.makedirs(os.path.dirname(os.path.abspath(save_path)) or '.', exist_ok=True)
    fig.savefig(save_path, dpi=160)
    plt.close(fig)
    print(f'[viz] saved → {save_path}', flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--out-root',
        type=str,
        default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'),
    )
    ap.add_argument('--seeds', type=str, default='', help='Comma-separated seeds (default 0–2).')
    ap.add_argument(
        '--nf',
        type=int,
        default=0,
        help='If >0, only this n_f; if 0, nanmean over all NUM_RES in the sweep.',
    )
    ap.add_argument('--save', type=str, default='', help='Output PNG path.')
    args = ap.parse_args()

    out_root = os.path.abspath(os.path.expanduser(args.out_root))
    seeds = (
        [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
        if (args.seeds or '').strip()
        else list(SEEDS_DEFAULT)
    )
    nfs = [int(args.nf)] if int(args.nf) > 0 else list(NUM_RES)
    nfs_label = f'$n_\\mathrm{{f}}={args.nf}$' if int(args.nf) > 0 else r'mean over $n_{\mathrm{f}}\in$' + str(NUM_RES)

    if (args.save or '').strip():
        save_path = os.path.abspath(os.path.expanduser(args.save))
    else:
        tag = f'nf{args.nf}' if int(args.nf) > 0 else 'nf_mean'
        save_path = os.path.join(out_root, 'phase_plots', f'beta_width_phase_{tag}.png')

    grids = collect_grid(out_root, list(BETAS), list(WIDTHS), nfs, seeds)
    plot_phase(grids, list(BETAS), list(WIDTHS), nfs_label, seeds, save_path)


if __name__ == '__main__':
    main()
