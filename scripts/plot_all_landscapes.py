"""Render the 5 loss-landscape panels (PINN x2, FNO x2, CV x1) with one unified
matplotlib style.  Outputs one PNG per panel into ``output_ll/``.

Zoom modes (``--zoom-mode``):
  none   — full grid, no zoom
  crop   — subset original npz grid inside zoom window (no interpolation)
  axis   — full grid, clip view with 3D axis limits (no interpolation)
  cubic  — resample onto a denser zoom window via scipy griddata cubic (legacy)
"""
from __future__ import annotations

import argparse
import os
import sys
from dataclasses import dataclass
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO = os.environ.get(
    'LOSSLANDSCAPE_REPO',
    '/jumbo/yaoqingyang/batman/losslandscape',
)
sys.path.insert(0, SCRIPT_DIR)
from replot_fno_landscape import _render_3d, replot_pinn_pair_from_npz  # noqa: E402

plt.rcParams.update({
    'font.size': 30,
    'axes.titlesize': 30,
    'axes.labelsize': 30,
    'xtick.labelsize': 24,
    'ytick.labelsize': 24,
    'legend.fontsize': 26,
    'figure.titlesize': 30,
    'axes.titleweight': 'normal',
})

ZoomMode = Literal['none', 'crop', 'axis', 'cubic']


@dataclass
class Panel:
    tag: str
    label: str
    npz: str
    out: str
    elev: float = 30.0
    azim: float = 135.0
    pinn_pair: bool = False


PANELS = [
    Panel('a', 'PINN  N_f=100,    beta=5',
          f'{REPO}/opt_for_pinns/loss_landscape/system_convection/N_f_100/beta_5/set_0/3D-N_f_100-beta_5-seed_1234-grid201-loss_landscape.npz',
          'a_PINN_nres100_beta5.png', pinn_pair=True),
    Panel('b', 'PINN  N_f=500, beta=50',
          '/jumbo/yaoqingyang/xiaopengwang/opt_for_pinns/loss_landscape/system_convection/N_f_500/beta_50/set_0/3D-N_f_500-beta_50-seed_1234-grid201-loss_landscape.npz',
          'b_PINN_nres500_beta50_seed1234.png', pinn_pair=True),
    Panel('c', 'FNO   n=256,    K=2.5-5.0',
          f'{REPO}/neuraloperators-TL-scaling/loss_landscape_hessian/expts_eps750/poisson_scale_k2.5_5.0_val1024_1M/landscape_res201_r0.5/bsz128_lr0.001_subsample128/seed2021/loss_landscape_results.npz',
          'c_FNO_n256_K2.5-5.0.png'),
    Panel('d', 'FNO   n=16384,  K=100-200',
          f'{REPO}/neuraloperators-TL-scaling/loss_landscape_hessian/expts_eps75/poisson_scale_k100.0_200.0_val1024_1M/landscape_res201_r0.5/bsz128_lr0.001_subsample2/seed2021/loss_landscape_results.npz',
          'd_FNO_n16384_K100-200.png'),
    Panel('e', 'CV    ResNet-18 / CIFAR-10',
          f'{REPO}/CNN-Hessian/loss-landscape/CIFAR-10/resnet18_bs128/landscape.npz',
          'e_CV_ResNet18.png'),
]

DEFAULT_OUTPUT_DIR = os.path.join(REPO, 'output_ll_test')

_RENDER_KW = dict(
    figsize=(8, 7.2),
    labelsize=24,
    tick_pad=(6, 6, 8),
    labelpad=18,
    box_zoom=1.18,
)


def zoom_window(
    alphas: np.ndarray,
    betas: np.ndarray,
    zoom_factor: float,
) -> tuple[float, float, float, float]:
    """Return (alpha_lo, alpha_hi, beta_lo, beta_hi) for a centered zoom window."""
    if zoom_factor >= 1.0:
        return float(alphas.min()), float(alphas.max()), float(betas.min()), float(betas.max())
    ac = 0.5 * (float(alphas.min()) + float(alphas.max()))
    bc = 0.5 * (float(betas.min()) + float(betas.max()))
    ah = 0.5 * (float(alphas.max()) - float(alphas.min())) * zoom_factor
    bh = 0.5 * (float(betas.max()) - float(betas.min())) * zoom_factor
    return ac - ah, ac + ah, bc - bh, bc + bh


def crop_landscape(
    Z: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    zoom_factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Keep only original grid points inside the zoom window (Z[i,j] ↔ betas[i], alphas[j])."""
    alo, ahi, blo, bhi = zoom_window(alphas, betas, zoom_factor)
    am = (alphas >= alo) & (alphas <= ahi)
    bm = (betas >= blo) & (betas <= bhi)
    if not np.any(am) or not np.any(bm):
        raise ValueError(
            f'crop window empty: alpha [{alo}, {ahi}], beta [{blo}, {bhi}]'
        )
    return Z[np.ix_(bm, am)], alphas[am], betas[bm]


def interpolate_landscape_cubic(
    Z: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    zoom_factor: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Legacy zoom: cubic griddata onto a new linspace grid (same point count)."""
    from scipy.interpolate import griddata

    alo, ahi, blo, bhi = zoom_window(alphas, betas, zoom_factor)
    new_alphas = np.linspace(alo, ahi, len(alphas))
    new_betas = np.linspace(blo, bhi, len(betas))
    alpha_grid, beta_grid = np.meshgrid(alphas, betas)
    new_alpha_grid, new_beta_grid = np.meshgrid(new_alphas, new_betas)
    Z_new = griddata(
        (alpha_grid.ravel(), beta_grid.ravel()),
        Z.ravel(),
        (new_alpha_grid, new_beta_grid),
        method='cubic',
    )
    return Z_new, new_alphas, new_betas


def prepare_landscape(
    Z: np.ndarray,
    alphas: np.ndarray,
    betas: np.ndarray,
    *,
    zoom_factor: float,
    zoom_mode: ZoomMode,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, tuple[float, float] | None, tuple[float, float] | None]:
    """Apply zoom; return (Z, alphas, betas, xlim, ylim) for _render_3d."""
    if zoom_mode == 'none' or zoom_factor >= 1.0:
        return Z, alphas, betas, None, None

    alo, ahi, blo, bhi = zoom_window(alphas, betas, zoom_factor)
    xlim = (alo, ahi)
    ylim = (blo, bhi)

    if zoom_mode == 'crop':
        Z, alphas, betas = crop_landscape(Z, alphas, betas, zoom_factor)
        return Z, alphas, betas, None, None

    if zoom_mode == 'axis':
        return Z, alphas, betas, xlim, ylim

    if zoom_mode == 'cubic':
        Z, alphas, betas = interpolate_landscape_cubic(Z, alphas, betas, zoom_factor)
        return Z, alphas, betas, None, None

    raise ValueError(f'unknown zoom_mode: {zoom_mode}')


def render_panel(
    panel: Panel,
    output_dir: str,
    *,
    zoom_factor: float,
    zoom_mode: ZoomMode,
) -> None:
    if not os.path.isfile(panel.npz):
        raise FileNotFoundError(panel.npz)

    data = np.load(panel.npz, allow_pickle=True)
    Z = np.asarray(data['Z'], dtype=float)
    alphas = np.asarray(data['alphas'], dtype=float)
    betas = np.asarray(data['betas'], dtype=float)

    if panel.pinn_pair and zoom_mode == 'none' and zoom_factor >= 1.0:
        out_path = os.path.join(output_dir, panel.out)
        base, _ = os.path.splitext(out_path)
        replot_pinn_pair_from_npz(
            panel.npz, out_path, f'{base}_xiaopeng_style.png',
            elev=panel.elev, azim=panel.azim,
        )
        print(f'[{panel.tag}] {panel.label:32s}  pinn_pair  -> {out_path}')
        return

    Z, alphas, betas, xlim, ylim = prepare_landscape(
        Z, alphas, betas, zoom_factor=zoom_factor, zoom_mode=zoom_mode,
    )

    out_path = os.path.join(output_dir, panel.out)
    _render_3d(
        Z, alphas, betas, out_path,
        elev=panel.elev, azim=panel.azim,
        xlim=xlim, ylim=ylim,
        **_RENDER_KW,
    )

    zmid = float(Z[Z.shape[0] // 2, Z.shape[1] // 2]) if Z.size else float('nan')
    print(
        f'[{panel.tag}] {panel.label:32s}  '
        f'mode={zoom_mode} zoom={zoom_factor:g}  '
        f'Z={Z.shape}  '
        f'Z[min,mid,max]=[{np.nanmin(Z):.2f}, {zmid:.2f}, {np.nanmax(Z):.2f}]  '
        f'-> {out_path}'
    )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        '--output-dir', default=DEFAULT_OUTPUT_DIR,
        help=f'PNG output directory (default: {DEFAULT_OUTPUT_DIR})',
    )
    ap.add_argument(
        '--zoom-factor', type=float, default=1.0,
        help='Fraction of full ε range to show (centered). 1.0 = no zoom.',
    )
    ap.add_argument(
        '--zoom-mode', choices=('none', 'crop', 'axis', 'cubic'), default='crop',
        help=(
            'none: full grid; crop: subset original points (no interp, default); '
            'axis: full grid + 3D axis clip; cubic: scipy griddata cubic resample'
        ),
    )
    ap.add_argument(
        '--panels', nargs='*', default=None,
        help='Optional panel tags to render (default: all), e.g. a c e',
    )
    args = ap.parse_args()

    zoom_mode: ZoomMode = args.zoom_mode
    if args.zoom_factor >= 1.0:
        zoom_mode = 'none'

    os.makedirs(args.output_dir, exist_ok=True)
    panels = PANELS
    if args.panels:
        tags = {t.lower() for t in args.panels}
        panels = [p for p in PANELS if p.tag.lower() in tags]
        if not panels:
            raise SystemExit(f'no panels matched tags: {args.panels}')

    for panel in panels:
        render_panel(
            panel, args.output_dir,
            zoom_factor=args.zoom_factor,
            zoom_mode=zoom_mode,
        )


if __name__ == '__main__':
    main()
