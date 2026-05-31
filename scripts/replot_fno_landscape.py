"""Re-render an FNO loss landscape (.npz) in the project's standard 3D style.

The .npz files produced by `plot_3D_losslandscape_hessian.py` already contain
``alphas``, ``betas`` and ``Z`` (log10 loss).  This script reuses that data and
renders a 3D surface with the same look-and-feel as the ResNet/PINN landscape
figures (RdYlBu_r, transparent panes, larger fonts, MaxNLocator(5), etc.).
"""
import argparse
import os

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import Normalize
from matplotlib.ticker import FixedLocator, FuncFormatter, MaxNLocator
from mpl_toolkits.mplot3d import Axes3D  # noqa: F401

plt.rcParams.update({
    'font.size': 24,
    'axes.titlesize': 24,
    'axes.labelsize': 24,
    'xtick.labelsize': 18,
    'ytick.labelsize': 18,
    'legend.fontsize': 22,
    'figure.titlesize': 24,
    'axes.titleweight': 'normal',
})


def _format_epsilon_tick(x: float) -> str:
    """Format ε axis ticks for full [-0.5,0.5] or zoomed [-0.05,0.05] windows."""
    if abs(x) < 1e-9:
        return '0'
    ax = abs(x)
    # Zoom window endpoints: 0.050 → 0.05
    if abs(ax - 0.05) < 0.002:
        return f'{x:.2f}'
    # Zoom mid ticks: keep 0.025
    if abs(ax - 0.025) < 0.001:
        return f'{x:.3f}'
    # Full window ±0.5 → 0.50 ; ±0.25 → 0.25
    if abs(ax - 0.5) < 0.02:
        return f'{x:.2f}'
    if abs(ax - 0.25) < 0.02:
        return f'{x:.2f}'
    return f'{x:g}'


def _epsilon_tick_label(x, _pos):
    return _format_epsilon_tick(x)


def _z_tick_label(x, _pos):
    if abs(x) < 1e-9:
        return '0'
    return f'{x:g}'


def _epsilon_axis_ticks_from_range(lo: float, hi: float):
    """Return fixed ε ticks for known landscape ranges, else None."""
    if abs(lo + 0.05) < 0.006 and abs(hi - 0.05) < 0.006:
        return (-0.05, -0.025, 0.0, 0.025, 0.05)
    if abs(lo + 0.5) < 0.02 and abs(hi - 0.5) < 0.02:
        return (-0.5, -0.25, 0.0, 0.25, 0.5)
    return None


def _epsilon_axis_ticks(alphas, betas, xlim=None, ylim=None):
    if xlim is not None and ylim is not None:
        lo = min(float(xlim[0]), float(ylim[0]))
        hi = max(float(xlim[1]), float(ylim[1]))
    else:
        lo = min(float(np.min(alphas)), float(np.min(betas)))
        hi = max(float(np.max(alphas)), float(np.max(betas)))
    return _epsilon_axis_ticks_from_range(lo, hi)


def _apply_epsilon_axis_style(ax, alphas, betas, xlim=None, ylim=None) -> None:
    ticks = _epsilon_axis_ticks(alphas, betas, xlim=xlim, ylim=ylim)
    if ticks is not None:
        loc = FixedLocator(ticks)
        ax.xaxis.set_major_locator(loc)
        ax.yaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(FuncFormatter(_epsilon_tick_label))
        ax.yaxis.set_major_formatter(FuncFormatter(_epsilon_tick_label))
    else:
        loc = MaxNLocator(nbins=5)
        ax.xaxis.set_major_locator(loc)
        ax.yaxis.set_major_locator(loc)
        ax.xaxis.set_major_formatter(FuncFormatter(_epsilon_tick_label))
        ax.yaxis.set_major_formatter(FuncFormatter(_epsilon_tick_label))

    ax.zaxis.set_major_locator(MaxNLocator(nbins=5))
    ax.zaxis.set_major_formatter(FuncFormatter(_z_tick_label))


def _render_3d(Z, alphas, betas, save_path, *,
               cmap='RdYlBu_r', elev=30, azim=135,
               vlow=5, vhigh=95,
               figsize=(7, 6.5),
               labelsize=18,
               axis_labelsize=None,
               tick_pad=(6, 6, 8),
               labelpad=18,
               box_zoom=1.18,
               xlim=None,
               ylim=None):
    """Render a 3D loss-landscape surface in the project's standard style."""
    A, B = np.meshgrid(alphas, betas)

    norm = Normalize(vmin=np.percentile(Z, vlow),
                     vmax=np.percentile(Z, vhigh))

    fig = plt.figure(figsize=figsize)
    ax = fig.add_subplot(111, projection='3d')
    ax.grid(False)

    ax.plot_surface(
        A, B, Z,
        rstride=1, cstride=1,
        cmap=cmap, norm=norm,
        linewidth=0, edgecolor='none', antialiased=True,
        shade=False, alpha=0.95,
    )

    _apply_epsilon_axis_style(ax, alphas, betas, xlim=xlim, ylim=ylim)
    ax.tick_params(axis='x', labelsize=labelsize, pad=tick_pad[0])
    ax.tick_params(axis='y', labelsize=labelsize, pad=tick_pad[1])
    ax.tick_params(axis='z', labelsize=labelsize, pad=tick_pad[2])

    if axis_labelsize is None:
        axis_labelsize = labelsize + 3
    ax.set_xlabel(r'$\varepsilon_1$', labelpad=labelpad, fontsize=axis_labelsize)
    ax.set_ylabel(r'$\varepsilon_2$', labelpad=labelpad, fontsize=axis_labelsize)
    ax.set_zlabel('')

    for pane in (ax.xaxis.pane, ax.yaxis.pane, ax.zaxis.pane):
        pane.set_edgecolor('lightgray')
        pane.set_alpha(0.0)

    ax.view_init(elev=elev, azim=azim)
    if xlim is not None:
        ax.set_xlim(xlim)
    if ylim is not None:
        ax.set_ylim(ylim)
    try:
        ax.set_box_aspect((1, 1, 0.75), zoom=box_zoom)
    except TypeError:
        ax.set_box_aspect((1, 1, 0.75))

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        fig.patch.set_facecolor('white')
        ax.set_facecolor('white')
        plt.savefig(save_path, dpi=300, bbox_inches='tight',
                    facecolor='white', edgecolor='none', transparent=False)
        print(f'[replot_fno_landscape] saved -> {save_path}')

    plt.close(fig)


def _render_3d_xiaopeng(Z, alphas, betas, save_path, *,
                        cmap='RdYlBu_r', elev=30, azim=135,
                        vlow=5, vhigh=95):
    """xiaopengwang opt_for_pinns visualize_landscape.py 3D plot style (from npz)."""
    A, B = np.meshgrid(alphas, betas)
    norm = Normalize(vmin=np.percentile(Z, vlow),
                     vmax=np.percentile(Z, vhigh))

    fig = plt.figure(figsize=(9, 7))
    ax = fig.add_subplot(111, projection='3d')
    ax.grid(False)
    ax.plot_surface(
        A, B, Z,
        rstride=1, cstride=1,
        cmap=cmap, norm=norm,
        linewidth=0, antialiased=True,
        shade=False, alpha=0.95,
    )
    ax.view_init(elev=elev, azim=azim)
    ax.set_xlabel(r'$\varepsilon_1$', fontsize=12)
    ax.set_ylabel(r'$\varepsilon_2$', fontsize=12)

    if save_path is not None:
        os.makedirs(os.path.dirname(os.path.abspath(save_path)), exist_ok=True)
        plt.savefig(save_path, dpi=300, bbox_inches='tight', transparent=True)
        if save_path.endswith('.pdf'):
            png_path = save_path[:-4] + '.png'
            fig.patch.set_facecolor('white')
            ax.set_facecolor('white')
            plt.savefig(
                png_path, dpi=300, bbox_inches='tight',
                facecolor='white', edgecolor='none', transparent=False,
            )
            print(f'[replot_fno_landscape] saved -> {png_path}')
        print(f'[replot_fno_landscape] saved -> {save_path}')

    plt.close(fig)


def replot_pinn_pair_from_npz(
    npz_path: str,
    out_ll_path: str,
    out_xiaopeng_path: str | None = None,
    *,
    elev: float = 30,
    azim: float = 135,
    ll_kw: dict | None = None,
) -> None:
    """Replot output_ll (large fonts) + xiaopeng style (9x7, rstride=1) from one npz."""
    data = np.load(npz_path, allow_pickle=True)
    Z = np.asarray(data['Z'], dtype=float)
    alphas = np.asarray(data['alphas'], dtype=float)
    betas = np.asarray(data['betas'], dtype=float)

    kw = dict(
        figsize=(8, 7.2), labelsize=24,
        tick_pad=(6, 6, 8), labelpad=18, box_zoom=1.18,
    )
    if ll_kw:
        kw.update(ll_kw)

    _render_3d(Z, alphas, betas, out_ll_path, elev=elev, azim=azim, **kw)

    if out_xiaopeng_path is None:
        base, _ = os.path.splitext(out_ll_path)
        out_xiaopeng_path = f'{base}_xiaopeng_style.png'
    xiaopeng_pdf = (
        out_xiaopeng_path.replace('.png', '.pdf')
        if out_xiaopeng_path.endswith('.png')
        else out_xiaopeng_path + '.pdf'
    )
    _render_3d_xiaopeng(Z, alphas, betas, xiaopeng_pdf, elev=elev, azim=azim)


def replot_from_npz(npz_path, save_path=None, *,
                    elev=30, azim=135, cmap='RdYlBu_r',
                    vlow=5, vhigh=95):
    """Re-render a saved 3D loss landscape from `.npz` without recomputing."""
    if save_path is None:
        save_path = os.path.splitext(npz_path)[0] + '_styled.pdf'
    data = np.load(npz_path, allow_pickle=True)
    Z = np.asarray(data['Z'], dtype=float)
    alphas = np.asarray(data['alphas'], dtype=float)
    betas = np.asarray(data['betas'], dtype=float)
    _render_3d(Z, alphas, betas, save_path,
               cmap=cmap, elev=elev, azim=azim,
               vlow=vlow, vhigh=vhigh)


def main():
    parser = argparse.ArgumentParser(
        description='Re-render an FNO loss landscape .npz in the project style.'
    )
    parser.add_argument('--npz', required=True,
                        help='Path to loss_landscape_results.npz')
    parser.add_argument('--out', default=None,
                        help='Output PDF/PNG path (default: <npz>_styled.pdf)')
    parser.add_argument('--elev', type=float, default=30)
    parser.add_argument('--azim', type=float, default=135)
    parser.add_argument('--cmap', default='RdYlBu_r')
    parser.add_argument('--vlow', type=float, default=5,
                        help='Lower percentile for color normalisation')
    parser.add_argument('--vhigh', type=float, default=95,
                        help='Upper percentile for color normalisation')
    args = parser.parse_args()

    replot_from_npz(args.npz, args.out,
                    elev=args.elev, azim=args.azim, cmap=args.cmap,
                    vlow=args.vlow, vhigh=args.vhigh)


if __name__ == '__main__':
    main()
