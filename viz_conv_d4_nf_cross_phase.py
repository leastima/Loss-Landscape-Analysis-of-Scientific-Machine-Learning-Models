#!/usr/bin/env python3
"""
Two phase-style heatmap families (same metrics as other viz scripts):

1) ``beta_nf``  — x = PDE coefficient β, y = n_f (collocation count).
2) ``width_nf`` — x = hidden width, y = n_f.

Rows: Adam / L-BFGS / SOAP. Columns: train loss, test L² rel. err., avg/min overlap (end).

Scalars nanmean over seeds and over any grid dimension **not** on the axes.
Default seeds for aggregation: 0–2.

Examples:
  python viz_conv_d4_nf_cross_phase.py --kind beta_nf
  python viz_conv_d4_nf_cross_phase.py --kind width_nf
  python viz_conv_d4_nf_cross_phase.py --kind both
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


def collect_beta_nf(out_root: str, seeds: list[int]) -> dict[str, np.ndarray]:
    """Z[nf_idx, beta_idx] for each mode__metric."""
    nb, nnf = len(BETAS), len(NUM_RES)
    keys = ('train_loss', 'test_l2re', 'avg_overlap', 'min_overlap')
    out: dict[str, np.ndarray] = {}
    for mode in MODES:
        for k in keys:
            out[f'{mode}__{k}'] = np.full((nnf, nb), np.nan, dtype=np.float64)

    for bi, beta in enumerate(BETAS):
        for ni, nf in enumerate(NUM_RES):
            for mode in MODES:
                series = {key: [] for key in keys}
                for w in WIDTHS:
                    for sd in seeds:
                        hp = os.path.join(
                            run_dir(out_root, beta, w, nf, sd, mode), 'history.npz'
                        )
                        m = load_end_metrics(hp)
                        if m is None:
                            continue
                        for key in keys:
                            series[key].append(m[key])
                for key in keys:
                    arr = np.asarray(series[key], dtype=np.float64)
                    if arr.size:
                        out[f'{mode}__{key}'][ni, bi] = float(np.nanmean(arr))
    return out


def collect_width_nf(out_root: str, seeds: list[int]) -> dict[str, np.ndarray]:
    """Z[nf_idx, width_idx] for each mode__metric."""
    nw, nnf = len(WIDTHS), len(NUM_RES)
    keys = ('train_loss', 'test_l2re', 'avg_overlap', 'min_overlap')
    out: dict[str, np.ndarray] = {}
    for mode in MODES:
        for k in keys:
            out[f'{mode}__{k}'] = np.full((nnf, nw), np.nan, dtype=np.float64)

    for wi, w in enumerate(WIDTHS):
        for ni, nf in enumerate(NUM_RES):
            for mode in MODES:
                series = {key: [] for key in keys}
                for beta in BETAS:
                    for sd in seeds:
                        hp = os.path.join(
                            run_dir(out_root, beta, w, nf, sd, mode), 'history.npz'
                        )
                        m = load_end_metrics(hp)
                        if m is None:
                            continue
                        for key in keys:
                            series[key].append(m[key])
                for key in keys:
                    arr = np.asarray(series[key], dtype=np.float64)
                    if arr.size:
                        out[f'{mode}__{key}'][ni, wi] = float(np.nanmean(arr))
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


def _plot_panel(
    grids: dict[str, np.ndarray],
    x_labels: list[str],
    y_labels: list[str],
    x_title: str,
    y_title: str,
    suptitle: str,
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
            ax.set_xticks(range(len(x_labels)))
            ax.set_xticklabels(x_labels, rotation=35, ha='right')
            ax.set_yticks(range(len(y_labels)))
            ax.set_yticklabels(y_labels)
            if i == 0:
                ax.set_title(mlabel, fontsize=11)
            if j == 0:
                ax.set_ylabel(f'{mode}\n{y_title}', fontsize=10)
            if i == len(MODES) - 1:
                ax.set_xlabel(x_title, fontsize=10)
            fig.colorbar(im, ax=ax, fraction=0.046, pad=0.02).ax.tick_params(labelsize=8)

    fig.suptitle(suptitle, fontsize=12)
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
    ap.add_argument('--seeds', type=str, default='',
                    help='Comma-separated seeds (default 0–2).')
    ap.add_argument('--kind', choices=('beta_nf', 'width_nf', 'both'), default='both')
    ap.add_argument('--save-beta-nf', type=str, default='')
    ap.add_argument('--save-width-nf', type=str, default='')
    args = ap.parse_args()

    out_root = os.path.abspath(os.path.expanduser(args.out_root))
    seeds = (
        [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
        if (args.seeds or '').strip()
        else list(SEEDS_DEFAULT)
    )
    phase_dir = os.path.join(out_root, 'phase_plots')

    seed_note = f'mean over seeds {min(seeds)}–{max(seeds)}'

    if args.kind in ('beta_nf', 'both'):
        grids = collect_beta_nf(out_root, seeds)
        save = (
            os.path.abspath(os.path.expanduser(args.save_beta_nf))
            if (args.save_beta_nf or '').strip()
            else os.path.join(phase_dir, 'phase_beta_nf.png')
        )
        _plot_panel(
            grids,
            [f'{b:g}' for b in BETAS],
            [str(n) for n in NUM_RES],
            r'$\beta$ (convection)',
            r'$n_{\mathrm{f}}$',
            rf'Convection PINN (D4): $\beta$ × $n_{{\mathrm{{f}}}}$ — {seed_note}; '
            r'mean over width $\in$' + str(WIDTHS),
            save,
        )

    if args.kind in ('width_nf', 'both'):
        grids = collect_width_nf(out_root, seeds)
        save = (
            os.path.abspath(os.path.expanduser(args.save_width_nf))
            if (args.save_width_nf or '').strip()
            else os.path.join(phase_dir, 'phase_width_nf.png')
        )
        _plot_panel(
            grids,
            [str(w) for w in WIDTHS],
            [str(n) for n in NUM_RES],
            'hidden width',
            r'$n_{\mathrm{f}}$',
            rf'Convection PINN (D4): width × $n_{{\mathrm{{f}}}}$ — {seed_note}; '
            rf'mean over $\beta\in$' + str(BETAS),
            save,
        )


if __name__ == '__main__':
    main()
