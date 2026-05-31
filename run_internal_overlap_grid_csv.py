#!/usr/bin/env python3
"""Batch internal-overlap (LBFGS end-state) for a (beta × nf) grid; write CSV."""
from __future__ import annotations

import argparse
import csv
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-csv', default=os.path.join(
        ROOT, 'output', 'internal_overlap_w64_seed0_grid.csv'))
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'))
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--depth', type=int, default=4)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--betas', nargs='+', type=float, default=[10.0, 30.0, 50.0])
    ap.add_argument('--nfs', nargs='+', type=int, default=[100, 1000, 10000])
    ap.add_argument('--mode', default='lbfgs')
    ap.add_argument('--components', type=str, nargs='*', default=None,
                    help='optional subset {pde,bc,ic} for internal_overlap_lbfgs.run')
    args = ap.parse_args()

    # Import after sys.path so ``internal_overlap_lbfgs`` resolves.
    from internal_overlap_lbfgs import run

    fieldnames = [
        'beta', 'nf', 'width', 'seed', 'component',
        'N', 'n_pairs', 'k', 'avg', 'min', 'median', 'max',
        't_basis_s', 't_pair_s',
    ]
    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)) or '.', exist_ok=True)
    wrote_header = not os.path.isfile(args.out_csv)

    for beta in args.betas:
        for nf in args.nfs:
            cell = os.path.join(
                args.out_root,
                f'convection_beta_{float(beta)}_nf{int(nf)}_w{int(args.width)}'
                f'_d{int(args.depth)}_seed{int(args.seed)}',
            )
            if not os.path.isdir(cell):
                print(f'[skip] missing cell dir: {cell}', flush=True)
                continue
            print(f'\n{"="*60}\n[run] {cell}\n{"="*60}', flush=True)
            kw = {}
            if args.components:
                kw['components'] = tuple(args.components)
            summary = run(cell, mode=args.mode, **kw)
            meta = summary['components']
            batch_rows = []
            for comp in ('pde', 'bc', 'ic'):
                d = meta[comp]
                batch_rows.append({
                    'beta': beta,
                    'nf': nf,
                    'width': args.width,
                    'seed': args.seed,
                    'component': comp.upper(),
                    'N': d['N'],
                    'n_pairs': d['n_pairs'],
                    'k': d['k'],
                    'avg': d['avg'],
                    'min': d['min'],
                    'median': d['median'],
                    'max': d['max'],
                    't_basis_s': d['t_basis_s'],
                    't_pair_s': d['t_pair_s'],
                })
            with open(args.out_csv, 'a', newline='') as f:
                w = csv.DictWriter(f, fieldnames=fieldnames)
                if wrote_header:
                    w.writeheader()
                    wrote_header = False
                w.writerows(batch_rows)
            print(f'[append] {len(batch_rows)} rows → {args.out_csv}', flush=True)

    print(f'\n[done] CSV: {args.out_csv}', flush=True)


if __name__ == '__main__':
    main()
