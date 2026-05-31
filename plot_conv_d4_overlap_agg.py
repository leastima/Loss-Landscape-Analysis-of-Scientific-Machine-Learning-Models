#!/usr/bin/env python3
"""Build ``overlap_agg_avg_max_min.png`` for each ``convection_beta_*`` cell under a root.

Each figure has **3 subplots** (mean / max / min over the 6 overlap pairs). In each
subplot, **Adam**, **L-BFGS**, and **SOAP** are overlaid; **x** is **normalized
progress** in ``[0,1]`` (step/budget from ``model_config.json``).

  ./.venv/bin/python plot_conv_d4_overlap_agg.py
  ./.venv/bin/python plot_conv_d4_overlap_agg.py --root output/exp_conv_d4_curve
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# imports matplotlib + run_conv (numpy only for plot function path)
from run_conv_d4_train_overlap_curve import plot_overlap_agg_setup  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        '--root', type=str,
        default=os.path.join(ROOT, 'output', 'exp_conv_d4_midcurve'),
        help='Directory that contains ``convection_beta_*`` subfolders.',
    )
    args = ap.parse_args()
    base = os.path.abspath(os.path.expanduser(args.root))
    if not os.path.isdir(base):
        raise SystemExit(f'not a directory: {base!r}')
    pat = os.path.join(base, 'convection_beta_*')
    cells = sorted(d for d in glob.glob(pat) if os.path.isdir(d))
    if not cells:
        print(f'[overlap_agg] no convection_beta_* under {base}', flush=True)
        return
    for d in cells:
        print(f'[overlap_agg] {d}', flush=True)
        plot_overlap_agg_setup(d)
    print(f'[overlap_agg] done  ({len(cells)} setup(s))', flush=True)


if __name__ == '__main__':
    main()
