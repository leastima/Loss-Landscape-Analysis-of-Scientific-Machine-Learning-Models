#!/usr/bin/env python3
"""
Build two phase-summary figures from ``output/exp_conv_d4_curve`` runs:

1. **3×5 grid** — rows: Adam, L-BFGS, SOAP; cols: train loss, test L²-RE,
   mean overlap (6 pairs), min overlap (6 pairs), ``k_zd_total``.
   Axes: **β** × **width**, fixed **n_res = 10_000**.

2. **Same 3×5** but **width = 64**, vertical axis **n_res**
   (default grid: 10, 100, 500, 2000, 5000, 10000).

Metrics: **last Hessian probe** in ``history.npz``, **mean over available seeds**.

Grid axes match ``run_conv_d4_train_overlap_curve.py`` defaults (dense sweep).

  ./.venv/bin/python plot_conv_d4_phase_summary.py
  ./.venv/bin/python plot_conv_d4_phase_summary.py --root output/exp_conv_d4_curve
"""
from __future__ import annotations

import argparse
import glob
import os
import re
import sys

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from run_conv_d4_train_overlap_curve import OVERLAP_PAIRS  # noqa: E402

RUN_RE = re.compile(
    r'convection_beta_(?P<beta>[\d.]+)_nf(?P<nf>\d+)_w(?P<w>\d+)_d\d+_seed(?P<seed>\d+)$'
)

MODES = ('adam', 'lbfgs', 'soap')
COL_SPECS = (
    ('train_loss', 'train loss'),
    ('test_l2re', r'test $L^2$-RE'),
    ('avg_ov', 'avg overlap (6 pairs)'),
    ('min_ov', 'min overlap (6 pairs)'),
    ('k_zd_total', r'$k_{\mathrm{ZD}}$(total)'),
)

# Must match ``run_conv_d4_train_overlap_curve.BETAS / WIDTHS / NUM_RES`` for consistent axes.
GRID_BETAS = [10.0, 20.0, 30.0, 40.0, 50.0]
GRID_WIDTHS = [4, 16, 32, 64, 128, 256]
GRID_NFS = [10, 100, 500, 2000, 5000, 10000]
NF_SLICE = 10000
WIDTH_SLICE = 64


def _last_hessian_index(z: np.lib.npyio.NpzFile) -> int:
    ov_keys = [f'ov_{a}_{b}' for a, b in OVERLAP_PAIRS]
    n = len(z['train_loss'])
    for i in range(n - 1, -1, -1):
        for k in ov_keys:
            if k not in z.files:
                continue
            if np.isfinite(float(z[k][i])):
                return i
    return n - 1


def _load_row(path: str) -> dict[str, float] | None:
    if not os.path.isfile(path):
        return None
    z = np.load(path)
    i = _last_hessian_index(z)
    ov_vals = []
    for a, b in OVERLAP_PAIRS:
        k = f'ov_{a}_{b}'
        if k not in z.files:
            return None
        v = float(z[k][i])
        if not np.isfinite(v):
            return None
        ov_vals.append(v)
    avg_ov = float(np.mean(ov_vals))
    min_ov = float(np.min(ov_vals))
    return {
        'train_loss': float(z['train_loss'][i]),
        'test_l2re': float(z['test_l2re'][i]),
        'avg_ov': avg_ov,
        'min_ov': min_ov,
        'k_zd_total': float(z['k_zd_total'][i]),
    }


def _gather(
    base: str,
    *,
    nf_fixed: int | None,
    width_fixed: int | None,
) -> dict[tuple[str, float, int, int], list[dict[str, float]]]:
    """Group key: (mode, beta, width, nf) -> list of row dicts (per seed)."""
    pat = os.path.join(base, 'convection_beta_*')
    out: dict[tuple[str, float, int, int], list[dict[str, float]]] = {}
    for setup_dir in sorted(glob.glob(pat)):
        if not os.path.isdir(setup_dir):
            continue
        m = RUN_RE.search(os.path.basename(setup_dir))
        if not m:
            continue
        beta = float(m.group('beta'))
        nf = int(m.group('nf'))
        w = int(m.group('w'))
        if nf_fixed is not None and nf != nf_fixed:
            continue
        if width_fixed is not None and w != width_fixed:
            continue
        for mode in MODES:
            hp = os.path.join(setup_dir, mode, 'history.npz')
            row = _load_row(hp)
            if row is None:
                continue
            key = (mode, beta, w, nf)
            out.setdefault(key, []).append(row)
    return out


def _mean_field(
    grouped: dict[tuple[str, float, int, int], list[dict[str, float]]],
    betas: list[float],
    widths: list[int],
    nfs: list[int],
    mode: str,
    field: str,
) -> np.ndarray:
    Z = np.full((len(betas), len(widths), len(nfs)), np.nan, dtype=np.float64)
    for key, rows in grouped.items():
        m, b, w, nf = key
        if m != mode or not rows:
            continue
        ib = betas.index(b) if b in betas else -1
        iw = widths.index(w) if w in widths else -1
        inf = nfs.index(nf) if nf in nfs else -1
        if ib < 0 or iw < 0 or inf < 0:
            continue
        vals = [r[field] for r in rows]
        Z[ib, iw, inf] = float(np.nanmean(vals))
    return Z


def _format_cell(v: float, field: str) -> str:
    if field in ('train_loss', 'test_l2re'):
        if not np.isfinite(v):
            return ''
        if v == 0:
            return '0'
        if abs(v) >= 1000 or abs(v) < 0.01:
            return f'{v:.2e}'
        return f'{v:.4g}'
    if field in ('avg_ov', 'min_ov'):
        return f'{v:.3f}' if np.isfinite(v) else ''
    if field == 'k_zd_total':
        return f'{v:.1f}' if np.isfinite(v) else ''
    return f'{v:.4g}'


def _text_color_for_cell(v: float, im: matplotlib.image.AxesImage) -> str:
    """Dark heatmap → white text; light heatmap → black text (no bbox)."""
    if not np.isfinite(v):
        return '#1a1a1a'
    norm = im.norm
    cmap = im.cmap
    try:
        t = float(norm(v))
    except (ValueError, TypeError):
        return '#1a1a1a'
    t = max(0.0, min(1.0, t))
    r, g, b, _ = cmap(t)
    # Relative luminance (sRGB, assume cmap already ~linear display)
    lum = 0.2126 * r + 0.7152 * g + 0.0722 * b
    return '#ffffff' if lum < 0.48 else '#1a1a1a'


def _plot_panel(
    ax,
    Z: np.ndarray,
    x_centers: list[float],
    y_centers: list[float],
    xlabel: str,
    ylabel: str,
    title: str,
    log_color: bool,
    field: str,
    cell_fontsize: float,
) -> None:
    """``Z[i,j]`` = value at ``x_centers[i], y_centers[j]`` (β × row axis)."""
    Zm = np.ma.masked_invalid(Z)
    # imshow: row = y (second axis), col = x (first axis)
    img = Zm.T
    cmap = 'viridis_r'
    if log_color:
        positive = Zm[~Zm.mask & (Zm > 0)]
        if positive.size == 0:
            vmin, vmax = 1e-30, 1.0
        else:
            vmin = float(np.nanmin(positive))
            vmax = float(np.nanmax(positive))
            if vmin >= vmax:
                vmax = vmin * 1.01 + 1e-30
        norm = matplotlib.colors.LogNorm(vmin=vmin, vmax=vmax)
        im = ax.imshow(
            img, origin='lower', aspect='auto', cmap=cmap, norm=norm,
            interpolation='nearest',
        )
    else:
        im = ax.imshow(
            img, origin='lower', aspect='auto', cmap=cmap,
            interpolation='nearest',
        )
    ax.set_xticks(range(Z.shape[0]))
    ax.set_xticklabels([str(int(x)) if x == int(x) else str(x) for x in x_centers])
    ax.set_yticks(range(Z.shape[1]))
    ax.set_yticklabels([str(int(y)) if y == int(y) else str(y) for y in y_centers])
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_title(title, fontsize=9)

    # Labels: no bbox; contrast via luminance of colormap at cell value
    for i in range(Z.shape[0]):
        for j in range(Z.shape[1]):
            v = float(Z[i, j])
            if not np.isfinite(v):
                continue
            ax.text(
                i, j, _format_cell(v, field),
                ha='center', va='center', fontsize=cell_fontsize,
                color=_text_color_for_cell(v, im),
            )

    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


def run_figure(
    grouped: dict,
    betas: list[float],
    widths: list[int],
    nfs: list[int],
    *,
    slice_nf_idx: int | None,
    slice_w_idx: int | None,
    suptitle_extra: str,
    out_path: str,
) -> None:
    fig_w = min(34, 7 + 3.4 * len(COL_SPECS))
    fig_h = min(24, 6 + 3.1 * len(MODES))
    fig, axes = plt.subplots(len(MODES), len(COL_SPECS), figsize=(fig_w, fig_h))
    xlabel = r'$\beta$ (convection)'
    if slice_nf_idx is not None:
        nf0 = nfs[slice_nf_idx]
        Zslice = lambda mode, fld: _mean_field(
            grouped, betas, widths, nfs, mode, fld
        )[:, :, slice_nf_idx]
        x_centers = list(betas)
        y_centers = [float(w) for w in widths]
        ylabel = 'width (hidden dim)'
        extra = f'  $n_{{\mathrm{{res}}}}={nf0}$'
    else:
        w0 = widths[slice_w_idx]
        Zslice = lambda mode, fld: _mean_field(
            grouped, betas, widths, nfs, mode, fld
        )[:, slice_w_idx, :]
        x_centers = list(betas)
        y_centers = [float(n) for n in nfs]
        ylabel = r'$n_{\mathrm{res}}$ (collocation samples)'
        extra = f'  width={w0}'

    Z_ref = Zslice(MODES[0], COL_SPECS[0][0])
    cell_fs = float(
        max(4.0, min(7.5, 9.0 - 0.42 * max(Z_ref.shape[0], Z_ref.shape[1])))
    )

    for ri, mode in enumerate(MODES):
        for ci, (field, col_title) in enumerate(COL_SPECS):
            ax = axes[ri, ci]
            Z = Zslice(mode, field)
            log_c = field in ('train_loss', 'test_l2re')
            ttl = f'{mode.upper()} — {col_title}' + extra
            _plot_panel(
                ax, Z, x_centers, y_centers, xlabel, ylabel, ttl, log_c, field,
                cell_fs,
            )
            if ci == 0:
                ax.text(
                    -0.22, 0.5, mode.upper(), transform=ax.transAxes,
                    fontsize=11, fontweight='bold', va='center', ha='right',
                    rotation=90,
                )

    fig.suptitle(
        'PINN convection — phase metrics at final Hessian probe (mean over seeds)\n'
        + suptitle_extra,
        fontsize=11,
        y=1.01,
    )
    fig.tight_layout()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)) or '.', exist_ok=True)
    fig.savefig(out_path, dpi=160, bbox_inches='tight')
    plt.close(fig)
    print(f'[phase_summary] saved → {out_path}', flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--root',
        type=str,
        default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'),
        help='Directory containing convection_beta_* folders.',
    )
    args = ap.parse_args()
    base = os.path.abspath(os.path.expanduser(args.root))
    if not os.path.isdir(base):
        raise SystemExit(f'missing directory: {base}')

    betas = GRID_BETAS
    widths = GRID_WIDTHS
    nfs = GRID_NFS

    g1 = _gather(base, nf_fixed=NF_SLICE, width_fixed=None)
    nf_idx = nfs.index(NF_SLICE)
    run_figure(
        g1, betas, widths, nfs,
        slice_nf_idx=nf_idx,
        slice_w_idx=None,
        suptitle_extra=rf'$n_{{\mathrm{{res}}}}={NF_SLICE}$, axes: $\beta \times$ width',
        out_path=os.path.join(base, 'phase_summary_beta_width_nf10000.png'),
    )

    g2 = _gather(base, nf_fixed=None, width_fixed=WIDTH_SLICE)
    wi = widths.index(WIDTH_SLICE)
    run_figure(
        g2, betas, widths, nfs,
        slice_nf_idx=None,
        slice_w_idx=wi,
        suptitle_extra=rf'width={WIDTH_SLICE}, axes: $\beta \times n_{{\mathrm{{res}}}}$',
        out_path=os.path.join(base, 'phase_summary_beta_numres_w64.png'),
    )


if __name__ == '__main__':
    main()
