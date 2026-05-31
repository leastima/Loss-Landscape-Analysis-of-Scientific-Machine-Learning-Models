#!/usr/bin/env python3
"""
Regenerate all existing phase plots WITHOUT Wang metrics.
Reads existing phase_results*.csv files and plots:
  train_loss, test_l2re, Overlap (all-6 avg) k=20/40/60/80/100

Color convention: viridis_r throughout (purple=large, yellow=small).

Usage:
  python plot_nowang.py
"""

import csv, os
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy.ma as ma

ROOT    = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(ROOT, 'output', 'all_phase_plots')
K_VALUES = [20, 40, 60, 80, 100]

# ─────────────────────────────────────────────────────────────────────────────
# Each entry:  (out_filename, csv_path, x_col, y_col, x_label, y_label,
#               ov_col_fmt, title)
#
#  ov_col_fmt: format string with {k} placeholder for overlap column name
# ─────────────────────────────────────────────────────────────────────────────
PLOTS = [
    dict(
        out     = '01_arch_depth_nowang.png',
        csv     = 'output/arch_depth/phase_results_depth.csv',
        x_col   = 'beta',      x_label = 'β',
        y_col   = 'arch_val',  y_label = 'depth',
        ov_col  = 'avg_ov_k{k}',
        title   = 'Convection  β × depth  (Lanczos overlap)',
        transpose = True,   # x=beta, y=depth  (matches original)
    ),
    dict(
        out     = '03_arch_width_nowang.png',
        csv     = 'output/arch_width/phase_results_width.csv',
        x_col   = 'beta',      x_label = 'β',
        y_col   = 'arch_val',  y_label = 'width',
        ov_col  = 'avg_ov_k{k}',
        title   = 'Convection  β × width  (Lanczos overlap)',
        transpose = True,
    ),
    dict(
        out     = '06_convection_beta_width_nowang.png',
        csv     = 'output/exp_convection/phase_results.csv',
        x_col   = 'param',   x_label = 'β',
        y_col   = 'width',   y_label = 'width',
        ov_col  = 'avg_ov_all_k{k}',
        title   = 'Convection  β × width  L-BFGS (Lanczos overlap)',
    ),
    dict(
        out     = '07_reaction_rho_width_nowang.png',
        csv     = 'output/exp_reaction/phase_results.csv',
        x_col   = 'param',   x_label = 'ρ',
        y_col   = 'width',   y_label = 'width',
        ov_col  = 'avg_ov_all_k{k}',
        title   = 'Reaction  ρ × width  L-BFGS (Lanczos overlap)',
    ),
    dict(
        out     = '08_wave_c_width_nowang.png',
        csv     = 'output/exp_wave/phase_results.csv',
        x_col   = 'param',   x_label = 'c',
        y_col   = 'width',   y_label = 'width',
        ov_col  = 'avg_ov_all_k{k}',
        title   = 'Wave  c × width  L-BFGS (Lanczos overlap)',
    ),
    dict(
        out     = '09_convection_beta_numres_lbfgs_nowang.png',
        csv     = 'output/exp_numres/phase_results.csv',
        x_col   = 'beta',    x_label = 'β',
        y_col   = 'y_val',   y_label = 'num_res',
        ov_col  = 'avg_ov_all_k{k}',
        title   = 'Convection  β × num_res  L-BFGS (Lanczos overlap)',
    ),
    dict(
        out     = '10_convection_beta_width_alm_nowang.png',
        csv     = 'output/exp_alm/phase_results.csv',
        x_col   = 'beta',    x_label = 'β',
        y_col   = 'y_val',   y_label = 'width',
        ov_col  = 'avg_ov_all_k{k}',
        title   = 'Convection  β × width  ALM (Lanczos overlap)',
    ),
    dict(
        out     = '11_convection_beta_numres_soap_nowang.png',
        csv     = 'output/exp_soap/phase_results.csv',
        x_col   = 'beta',    x_label = 'β',
        y_col   = 'y_val',   y_label = 'num_res',
        ov_col  = 'avg_ov_all_k{k}',
        title   = 'Convection  β × num_res  SOAP (Lanczos overlap)',
    ),
    dict(
        out     = '10_convection_beta_numres_alm_numres_nowang.png',
        csv     = 'output/exp_alm_numres/phase_results.csv',
        x_col   = 'beta',    x_label = 'β',
        y_col   = 'y_val',   y_label = 'num_res',
        ov_col  = 'avg_ov_all_k{k}',
        title   = 'Convection  β × num_res  ALM (Lanczos overlap)',
    ),
]


# ─────────────────────────────────────────────────────────────────────────────
def load_csv(path):
    rows = []
    with open(path) as f:
        for row in csv.DictReader(f):
            rows.append({k: v for k, v in row.items()})
    return rows


def safe_float(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else np.nan
    except (TypeError, ValueError):
        return np.nan


def build_matrix(rows, x_vals, y_vals, x_col, y_col, metric):
    """Z[yi, xi] = value"""
    Z = np.full((len(y_vals), len(x_vals)), np.nan)
    for r in rows:
        try:
            xv = float(r[x_col])
            yv = float(r[y_col])
        except (KeyError, ValueError):
            continue
        if xv in x_vals and yv in y_vals:
            xi = x_vals.index(xv)
            yi = y_vals.index(yv)
            Z[yi, xi] = safe_float(r.get(metric, np.nan))
    return Z


def plot_one(cfg):
    csv_path = os.path.join(ROOT, cfg['csv'])
    if not os.path.exists(csv_path):
        print(f'  [SKIP] CSV not found: {csv_path}')
        return

    rows = load_csv(csv_path)
    x_col, y_col = cfg['x_col'], cfg['y_col']
    transpose = cfg.get('transpose', False)

    x_vals = sorted({float(r[x_col]) for r in rows if x_col in r})
    y_vals = sorted({float(r[y_col]) for r in rows if y_col in r})

    panels = [
        ('train_loss', 'Train loss'),
        ('test_l2re',  'Test L2 rel. error'),
    ]
    for k in K_VALUES:
        col = cfg['ov_col'].format(k=k)
        panels.append((col, f'Overlap avg  k={k}'))

    ncols = 4
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 4.2, nrows * 3.6))
    axes = np.array(axes).flatten()

    for idx, (metric, title) in enumerate(panels):
        ax = axes[idx]
        Z  = build_matrix(rows, x_vals, y_vals, x_col, y_col, metric)

        if transpose:
            # x-axis = x_vals (beta), y-axis = y_vals (depth/width)
            Zplot     = np.ma.masked_invalid(Z)
            col_lbls  = [str(int(v) if v == int(v) else v) for v in x_vals]
            row_lbls  = [str(int(v) if v == int(v) else v) for v in y_vals]
            ax_xlabel = cfg['x_label']
            ax_ylabel = cfg['y_label']
        else:
            # default: x-axis = x_vals, y-axis = y_vals
            Zplot     = np.ma.masked_invalid(Z)
            col_lbls  = [str(int(v) if v == int(v) else v) for v in x_vals]
            row_lbls  = [str(int(v) if v == int(v) else v) for v in y_vals]
            ax_xlabel = cfg['x_label']
            ax_ylabel = cfg['y_label']

        vmin = float(np.nanmin(Z)) if not np.all(np.isnan(Z)) else 0.0
        vmax = float(np.nanmax(Z)) if not np.all(np.isnan(Z)) else 1.0
        if vmin == vmax:
            vmax = vmin + 1e-6

        im = ax.imshow(Zplot, aspect='auto', origin='lower',
                       cmap='viridis_r', vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(col_lbls)))
        ax.set_xticklabels(col_lbls, fontsize=8)
        ax.set_yticks(range(len(row_lbls)))
        ax.set_yticklabels(row_lbls, fontsize=8)
        ax.set_xlabel(ax_xlabel, fontsize=9)
        ax.set_ylabel(ax_ylabel, fontsize=9)
        ax.set_title(title, fontsize=8.5)
        plt.colorbar(im, ax=ax, pad=0.02)

        mid = (vmin + vmax) / 2
        for yi in range(len(y_vals)):
            for xi in range(len(x_vals)):
                v = Z[yi, xi]
                if np.isfinite(v):
                    ax.text(xi, yi, f'{v:.3f}', ha='center', va='center',
                            fontsize=6, color='white' if v > mid else 'black')

    for idx in range(len(panels), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(cfg['title'], fontsize=10, y=1.01)
    plt.tight_layout()
    out_path = os.path.join(OUT_DIR, cfg['out'])
    os.makedirs(OUT_DIR, exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved → {out_path}')


if __name__ == '__main__':
    for cfg in PLOTS:
        print(f'Plotting {cfg["out"]} ...')
        plot_one(cfg)
    print('Done.')
