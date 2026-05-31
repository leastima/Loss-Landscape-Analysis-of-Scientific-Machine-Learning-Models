#!/usr/bin/env python3
"""
Phase heatmaps: x = convection :math:`\\beta`, y = hidden **width**;
rows = Adam / L-BFGS / SOAP; columns = same end-time metrics as
``viz_conv_d4_beta_nf_fixed_width_phase.py`` (train loss, test :math:`L^2`
rel.\ err., mean / min of six cross-component overlaps from ``history.npz``).

This mirrors the fixed-slice layout of ``phase_beta_nf_w64_…``: here the
**slice** is :math:`n_{\\mathrm{f}}` — default ``--nf 5000`` (one column of
the sweep).  Pass ``--nf 0`` to ``nanmean`` over all ``NUM_RES`` like
``viz_conv_d4_beta_width_phase.py``.

Default seeds **0–4** (override with ``--seeds``).

Example
-------
  python viz_conv_d4_beta_width_fixed_nf_phase.py
  python viz_conv_d4_beta_width_fixed_nf_phase.py --nf 10000 --seeds 0,1,2,3,4
  python viz_conv_d4_beta_width_fixed_nf_phase.py --nf 0
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from viz_conv_d4_beta_width_phase import (
    BETAS,
    NUM_RES,
    WIDTHS,
    collect_grid,
    plot_phase,
)

# Match phase_beta_nf_w64_seeds0-4 aggregation
SEEDS_DEFAULT_0_4 = [0, 1, 2, 3, 4]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'))
    ap.add_argument(
        '--nf',
        type=int,
        default=5000,
        help='PDE collocation count slice. If 0, nanmean over all NUM_RES.',
    )
    ap.add_argument('--seeds', type=str, default='',
                    help='comma-separated (default 0–4)')
    ap.add_argument('--save', type=str, default='')
    args = ap.parse_args()

    out_root = os.path.abspath(os.path.expanduser(args.out_root))
    seeds = (
        [int(x.strip()) for x in args.seeds.split(',') if x.strip()]
        if (args.seeds or '').strip()
        else list(SEEDS_DEFAULT_0_4)
    )
    nf_arg = int(args.nf)
    nfs = list(NUM_RES) if nf_arg <= 0 else [nf_arg]
    nfs_label = (
        r'mean over $n_{\mathrm{f}}\in$' + str(NUM_RES)
        if nf_arg <= 0
        else rf'$n_{{\mathrm{{f}}}}={nf_arg}$'
    )

    phase_dir = os.path.join(out_root, 'phase_plots')
    if (args.save or '').strip():
        save_path = os.path.abspath(os.path.expanduser(args.save))
    else:
        nf_tag = 'nfmean' if nf_arg <= 0 else f'nf{nf_arg}'
        save_path = os.path.join(
            phase_dir,
            f'phase_beta_width_{nf_tag}_seeds{min(seeds)}-{max(seeds)}_end_metrics.png',
        )

    grids = collect_grid(out_root, list(BETAS), list(WIDTHS), nfs, seeds)
    plot_phase(grids, list(BETAS), list(WIDTHS), nfs_label, seeds, save_path)


if __name__ == '__main__':
    main()
