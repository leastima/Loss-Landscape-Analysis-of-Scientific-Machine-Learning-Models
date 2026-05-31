#!/usr/bin/env python3
"""
Draw Hessian spectral density (before vs after training) for one run.
generate_density() and plot style copied verbatim from spectral_densities.py.

Usage:
    python plot_quick_density.py --pde convection --param 30 --init-seed 0 --init original
    python plot_quick_density.py --dir output/paper_analysis/convection_beta_30.0_seed0_original
"""
import argparse, os, sys
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation

# ── Copied verbatim from spectral_densities.py ───────────────────────────────
def generate_density(eigenvalues, weights, num_grid_points=int(1e5),
                     sigma_squared=1e-5, boundary_margin=1e-3):
    def gaussian(x, x0, variance):
        return np.exp(-(x0 - x)**2 / (2.0 * variance)) / np.sqrt(2 * np.pi * variance)

    eigenvalues = np.array(eigenvalues).real
    weights = np.array(weights).real

    num_runs, num_eigvals = eigenvalues.shape

    lambda_max = np.mean(np.max(eigenvalues, axis=1), axis=0) + boundary_margin
    lambda_min = np.mean(np.min(eigenvalues, axis=1), axis=0) - boundary_margin

    grid_points = np.linspace(lambda_min, lambda_max, num=num_grid_points)
    grid_length = (lambda_max - lambda_min) / (num_grid_points - 1)

    sigma = sigma_squared * max(1, (lambda_max - lambda_min))

    densities = np.zeros((num_runs, num_grid_points), dtype=eigenvalues.dtype)
    for i in range(num_runs):
        for j in range(num_grid_points):
            x = grid_points[j]
            convolutions = gaussian(eigenvalues[i, :], x, sigma)
            densities[i, j] = np.sum(convolutions * weights[i, :])

    densities = np.mean(densities, axis=0)
    densities = densities / (np.sum(densities) * grid_length)

    return densities, grid_points
# ── End verbatim copy ────────────────────────────────────────────────────────


COMP_KEYS   = ['e_total',  'e_pde',  'e_bc',  'e_ic']
COMP_W_KEYS = ['w_total',  'w_pde',  'w_bc',  'w_ic']
COMP_TITLES = ['Total',    'PDE',    'BC',    'IC']


def _xlim(grid, dens_bef, dens_aft, y_cutoff, padding_ratio):
    """xlim logic copied verbatim from spectral_densities.py."""
    xlim_idx_hessian = np.argwhere(dens_bef >= y_cutoff)[[0, -1]]
    xlim_idx_final   = np.argwhere(dens_aft >= y_cutoff)[[0, -1]]

    xlim_lower = min(grid[xlim_idx_hessian[0]], grid[xlim_idx_final[0]])
    xlim_upper = max(grid[xlim_idx_hessian[1]], grid[xlim_idx_final[1]])

    lower_exponent = np.floor(np.log10(np.abs(xlim_lower))) if xlim_lower != 0 else 0
    xlim_lower = -1 * (10 ** (lower_exponent + 1)) if xlim_lower < 0 else 10 ** lower_exponent
    if (xlim_lower <= 0) & (xlim_lower > -0.5):
        xlim_lower = -0.5

    upper_exponent = np.floor(np.log10(np.abs(xlim_upper))) if xlim_upper != 0 else 0
    xlim_upper = np.ceil(xlim_upper / (10 ** upper_exponent)) * (10 ** upper_exponent)
    xlim_upper = xlim_upper * (1 + padding_ratio)
    return float(xlim_lower), float(xlim_upper)


def _setup_ax(ax, grid_bef, dens_bef, grid_aft, dens_aft,
              comp_title, y_cutoff, padding_ratio, fixed_linthresh):
    """Draw one component's before/after density onto ax."""
    line_colors = {'bef': 'tab:blue', 'aft': 'tab:orange'}
    line_styles = {'bef': 'solid',    'aft': 'dashed'}

    ax.semilogy(grid_bef, dens_bef, color=line_colors['bef'],
                linestyle=line_styles['bef'], linewidth=1.5)
    ax.semilogy(grid_aft, dens_aft, color=line_colors['aft'],
                linestyle=line_styles['aft'], linewidth=1.5)

    ax.set_xscale('symlog', linthresh=fixed_linthresh)
    ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=fixed_linthresh))
    ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=fixed_linthresh))

    lo, hi = _xlim(grid_bef, dens_bef, dens_aft, y_cutoff, padding_ratio)
    ax.set_xlim(left=lo, right=hi)
    ax.set_ylim(bottom=y_cutoff, top=1e2)
    ax.set_ylabel('Density')
    ax.set_xlabel('Eigenvalue')
    ax.set_title(comp_title)


def plot(run_dir, suptitle, out_pdf,
         gaussian_variance=5e-5, y_cutoff=1e-10,
         padding_ratio=0.1, fixed_linthresh=1):

    d_init  = np.load(os.path.join(run_dir, 'density4_init.npz'),  allow_pickle=True)
    d_final = np.load(os.path.join(run_dir, 'density4_final.npz'), allow_pickle=True)

    mpl.rcParams.update({'font.size': 10})
    fig, axes = plt.subplots(2, 2, figsize=(12, 8))
    axes = axes.flatten()

    for ax, ek, wk, ctitle in zip(axes, COMP_KEYS, COMP_W_KEYS, COMP_TITLES):
        e_bef = np.array(d_init[ek],  dtype=float)
        w_bef = np.array(d_init[wk],  dtype=float)
        e_aft = np.array(d_final[ek], dtype=float)
        w_aft = np.array(d_final[wk], dtype=float)

        print(f'  [{ctitle}] computing before density …', flush=True)
        dens_bef, grid_bef = generate_density(e_bef, w_bef, sigma_squared=gaussian_variance)
        print(f'  [{ctitle}] computing after density …',  flush=True)
        dens_aft, grid_aft = generate_density(e_aft, w_aft, sigma_squared=gaussian_variance)

        _setup_ax(ax, grid_bef, dens_bef, grid_aft, dens_aft,
                  ctitle, y_cutoff, padding_ratio, fixed_linthresh)

    legend_elements = [
        plt.Line2D([0], [0], color='tab:blue',   linestyle='solid',  label='Before Training'),
        plt.Line2D([0], [0], color='tab:orange', linestyle='dashed', label='After Training'),
    ]
    fig.legend(handles=legend_elements, loc='lower center',
               bbox_to_anchor=(0.5, 0.0), ncol=2, fontsize=11)
    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])

    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'Saved → {out_pdf}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir',       default=None,         help='Direct path to run directory')
    parser.add_argument('--pde',       default='convection', choices=['convection', 'reaction'])
    parser.add_argument('--param',     type=float, default=30)
    parser.add_argument('--init-seed', type=int,   default=0,  help='Model init seed (initial_seed)')
    parser.add_argument('--init',      default='original',   choices=['xavier', 'kaiming', 'original'])
    parser.add_argument('--out',       default=None,         help='Output PDF path')
    args = parser.parse_args()

    if args.dir:
        run_dir = args.dir
    else:
        pv   = float(args.param)
        pkey = 'beta' if args.pde == 'convection' else 'rho'
        run_dir = f'output/paper_analysis/{args.pde}_{pkey}_{pv}_seed{args.init_seed}_{args.init}'

    if not os.path.isdir(run_dir):
        sys.exit(f'Directory not found: {run_dir}\nRun training first.')

    pde_label = f'β={args.param}' if args.pde == 'convection' else f'ρ={args.param}'
    suptitle  = f'{args.pde.capitalize()}  {pde_label}  (init_seed={args.init_seed}, {args.init})'

    # Save to output/hessian_spectrum/, named by run config
    pkey = 'beta' if args.pde == 'convection' else 'rho'
    default_name = f'hessian_spectrum_{args.pde}_{pkey}{args.param}_seed{args.init_seed}_{args.init}.pdf'
    out_pdf = args.out or os.path.join('output/hessian_spectrum', default_name)

    plot(run_dir, suptitle, out_pdf)
