#!/usr/bin/env python3
"""
plot_wang_alignment_phase.py
=============================
Phase-style heatmaps: β (columns) × hidden_dim (rows) for Wang et al. (2025)
alignment traces saved by run_width_wang_trace.py / --log-wang-alignment.

Scans: output/arch_wang_trace/convection_beta_*_nf*_w*_d*_seed*_original/

Per run (from wang_alignment_trace.npz):
  - A_intra final   : last snapshot
  - A_inter final   : last snapshot (NaN skipped in mean / seed aggregation)
  - A_intra mean    : nanmean over snap epochs (same for inter; epoch 0 inter is NaN)
  - A_inter mean    : nanmean over snap epochs

From run_metrics.npz (same run):
  - train_loss_total : total loss at final snapshot (matches training log)
  - test_l2re        : test-grid relative L2

Multiple seeds for the same (β, w) are averaged (mean).

Usage
-----
  python plot_wang_alignment_phase.py
  python plot_wang_alignment_phase.py --base output/arch_wang_trace
"""

import argparse
import os
import re
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy.ma as ma

ROOT = os.path.dirname(os.path.abspath(__file__))
DIR_RE = re.compile(
    r'convection_beta_([\d.]+)_nf\d+_w(\d+)_d\d+_seed(\d+)_original$')


def parse_run_dir(name):
    m = DIR_RE.match(name)
    if not m:
        return None
    return float(m.group(1)), int(m.group(2)), int(m.group(3))


def load_run_metrics(run_path):
    p = os.path.join(run_path, 'run_metrics.npz')
    if not os.path.exists(p):
        return {'test_l2re': np.nan, 'train_loss_total': np.nan}
    m = np.load(p, allow_pickle=True)
    return {
        'test_l2re': float(m['test_l2_rel_error']),
        'train_loss_total': float(m['train_loss_total']),
    }


def load_wangScalars(run_path):
    p = os.path.join(run_path, 'wang_alignment_trace.npz')
    if not os.path.exists(p):
        return None
    d = np.load(p)
    ain = np.asarray(d['A_intra'], dtype=np.float64)
    aie = np.asarray(d['A_inter'], dtype=np.float64)
    return {
        'A_intra_final': float(ain[-1]),
        'A_inter_final': float(aie[-1]) if np.isfinite(aie[-1]) else float('nan'),
        'A_intra_mean':  float(np.nanmean(ain)),
        'A_inter_mean':  float(np.nanmean(aie)),
    }


def collect(base):
    """Return dict (beta, w) -> list of metric dicts (per seed)."""
    cells = {}
    if not os.path.isdir(base):
        return cells
    for name in os.listdir(base):
        run_path = os.path.join(base, name)
        if not os.path.isdir(run_path):
            continue
        parsed = parse_run_dir(name)
        if parsed is None:
            continue
        beta, w, seed = parsed
        s = load_wangScalars(run_path)
        if s is None:
            continue
        rm = load_run_metrics(run_path)
        s['test_l2re'] = rm['test_l2re']
        s['train_loss_total'] = rm['train_loss_total']
        key = (beta, w)
        cells.setdefault(key, []).append(s)
    return cells


def aggregate(cells):
    """Average over seeds; return betas, widths, matrices."""
    if not cells:
        return None, None, {}
    betas = sorted({k[0] for k in cells})
    widths = sorted({k[1] for k in cells})
    metrics = [
        'A_intra_final', 'A_inter_final',
        'A_intra_mean', 'A_inter_mean',
        'train_loss_total', 'test_l2re',
    ]
    mats = {m: np.full((len(widths), len(betas)), np.nan) for m in metrics}
    for (beta, w), rows in cells.items():
        bi = betas.index(beta)
        wi = widths.index(w)
        for m in metrics:
            vals = [r[m] for r in rows if np.isfinite(r.get(m, np.nan))]
            if vals:
                mats[m][wi, bi] = float(np.mean(vals))
    return betas, widths, mats


def plot_phase(betas, widths, mats, out_pdf, seed_note=''):
    titles = {
        'A_intra_final': r'$\mathcal{A}_{\mathrm{intra}}$ (final epoch)',
        'A_inter_final': r'$\mathcal{A}_{\mathrm{inter}}$ (final epoch)',
        'A_intra_mean':  r'$\mathcal{A}_{\mathrm{intra}}$ (mean over snaps)',
        'A_inter_mean':  r'$\mathcal{A}_{\mathrm{inter}}$ (mean over snaps)',
        'train_loss_total': 'Train loss (total, final snap)',
        'test_l2re':     'Test L2 relative error (final)',
    }
    order = [
        'A_intra_final', 'A_inter_final',
        'A_intra_mean', 'A_inter_mean',
        'train_loss_total', 'test_l2re',
    ]
    lower_better = {'train_loss_total', 'test_l2re'}

    fig, axes = plt.subplots(1, len(order), figsize=(3.4 * len(order), 4.2))
    if len(order) == 1:
        axes = [axes]

    for ax, key in zip(axes, order):
        Z = mats[key]
        Zm = ma.masked_invalid(Z)
        diverging = key not in lower_better
        if diverging:
            vabs = max(np.nanmax(np.abs(Z)), 0.05)
            vmin, vmax = -vabs, vabs
            cmap = 'RdBu_r'
        else:
            vmin = float(np.nanmin(Z)) if np.any(np.isfinite(Z)) else 0
            vmax = float(np.nanmax(Z)) if np.any(np.isfinite(Z)) else 1
            cmap = 'viridis_r'  # dark = better (low error / low loss)

        im = ax.imshow(Zm, aspect='auto', origin='lower', cmap=cmap,
                       vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([str(int(b)) if b == int(b) else str(b) for b in betas])
        ax.set_yticks(range(len(widths)))
        ax.set_yticklabels([str(w) for w in widths])
        ax.set_xlabel('β (convection)')
        ax.set_ylabel('hidden_dim (width)')
        ax.set_title(titles[key], fontsize=10)
        plt.colorbar(im, ax=ax, pad=0.02)
        for wi in range(len(widths)):
            for bi in range(len(betas)):
                v = Z[wi, bi]
                if np.isfinite(v):
                    mid = (vmin + vmax) / 2
                    ax.text(bi, wi, f'{v:.3f}', ha='center', va='center', fontsize=8,
                            color='white' if abs(v - mid) > (vmax - vmin) * 0.28
                            else 'black')

    sub = seed_note + ('\n' if seed_note else '')
    fig.suptitle(
        'Wang et al. (2025) gradient alignment vs train/test — phase plot (β × width)\n'
        f'{sub}'
        'Wang metrics from wang_alignment_trace.npz; loss & L2RE from run_metrics.npz',
        fontsize=10, y=1.03)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_pdf) or '.', exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight', dpi=150)
    fig.savefig(out_pdf.replace('.pdf', '.png'), bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'[PLOT] → {out_pdf} (+ .png)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--base', default=os.path.join(ROOT, 'output', 'arch_wang_trace'))
    args = ap.parse_args()

    cells = collect(args.base)
    if not cells:
        print(f'[ERR] No runs with wang_alignment_trace.npz under {args.base}', flush=True)
        return

    betas, widths, mats = aggregate(cells)
    counts = sorted(len(rows) for rows in cells.values())
    seed_note = (
        f'Mean over seeds per cell (n={counts[0]}' +
        (f'–{counts[-1]}' if counts[0] != counts[-1] else '') +
        ').'
    )
    out = os.path.join(args.base, 'phase_plot_wang_alignment_width.pdf')
    plot_phase(betas, widths, mats, out, seed_note=seed_note)
    print(f'  cells: {len(cells)} (β,w) groups, β={betas}, w={widths}', flush=True)
    print(f'  seeds per cell: min={counts[0]} max={counts[-1]}', flush=True)


if __name__ == '__main__':
    main()
