#!/usr/bin/env python3
"""
For each (beta, nf, width, depth) cell under ``output/exp_conv_d4_curve/``,
aggregate internal-overlap metrics over multiple seeds.

- Reads ``lbfgs/internal_overlap_summary.json`` when present.
- With ``--compute-missing``, runs ``internal_overlap_lbfgs.run()`` for cells
  that have ``history.npz`` but no summary yet.

For groups where not all seeds finished training (e.g. missing
``history.npz``), averages only over seeds that *do* have summaries;
``n_seeds`` records how many were averaged.

Writes a wide CSV (one row per beta × nf × component) with mean/std of
avg, min, median, max, t_basis_s and mean of k.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from collections import defaultdict

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def cell_dir(out_root: str, beta: float, nf: int, width: int, depth: int, seed: int) -> str:
    return os.path.join(
        out_root,
        f'convection_beta_{float(beta)}_nf{int(nf)}_w{int(width)}'
        f'_d{int(depth)}_seed{int(seed)}',
    )


def summary_path(cell: str, mode: str) -> str:
    return os.path.join(cell, mode, 'internal_overlap_summary.json')


def history_path(cell: str, mode: str) -> str:
    return os.path.join(cell, mode, 'history.npz')


def load_summary(path: str) -> dict:
    with open(path) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'))
    ap.add_argument('--out-csv', default=os.path.join(
        ROOT, 'output', 'internal_overlap_w64_mean_seeds.csv'))
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--depth', type=int, default=4)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument('--betas', nargs='+', type=float, default=[10.0, 30.0, 50.0])
    ap.add_argument('--nfs', nargs='+', type=int, default=[100, 1000, 10000])
    ap.add_argument('--mode', default='lbfgs')
    ap.add_argument('--compute-missing', action='store_true',
                    help='Run internal_overlap_lbfgs.run when history exists but summary missing')
    args = ap.parse_args()

    if args.compute_missing:
        from internal_overlap_lbfgs import run

    # ── optional: fill missing summaries ───────────────────────────────
    for seed in args.seeds:
        for beta in args.betas:
            for nf in args.nfs:
                c = cell_dir(args.out_root, beta, nf, args.width, args.depth, seed)
                sp = summary_path(c, args.mode)
                hp = history_path(c, args.mode)
                if os.path.isfile(sp):
                    continue
                if not os.path.isfile(hp):
                    print(f'[skip compute] no history: {c}', flush=True)
                    continue
                if not args.compute_missing:
                    print(f'[skip] no summary (use --compute-missing): {sp}', flush=True)
                    continue
                print(f'[compute] {c}', flush=True)
                run(c, mode=args.mode)

    # ── collect per (beta, nf, component) ──────────────────────────────
    # keys: (beta, nf, comp) -> list of dicts (one per seed)
    buckets: dict[tuple, list[dict]] = defaultdict(list)

    for seed in args.seeds:
        for beta in args.betas:
            for nf in args.nfs:
                c = cell_dir(args.out_root, beta, nf, args.width, args.depth, seed)
                sp = summary_path(c, args.mode)
                if not os.path.isfile(sp):
                    continue
                summ = load_summary(sp)
                for comp in ('pde', 'bc', 'ic'):
                    buckets[(beta, nf, comp)].append(summ['components'][comp])

    import numpy as np

    rows = []
    for beta in args.betas:
        for nf in args.nfs:
            for comp in ('pde', 'bc', 'ic'):
                key = (beta, nf, comp)
                lst = buckets.get(key, [])
                if not lst:
                    continue
                n = len(lst)
                def mean_std(key_name: str, default: float = 0.0):
                    a = np.array(
                        [float(x.get(key_name, default)) for x in lst],
                        dtype=np.float64)
                    return float(a.mean()), float(a.std(ddof=0)) if n > 1 else 0.0

                avg_m, avg_s = mean_std('avg')
                min_m, min_s = mean_std('min')
                med_m, med_s = mean_std('median')
                max_m, max_s = mean_std('max')
                tb_m, tb_s = mean_std('t_basis_s')
                tp_m, tp_s = mean_std('t_pair_s')
                k_m = float(np.mean([int(x['k']) for x in lst]))
                N = int(lst[0]['N'])  # identical across seeds
                n_pairs = int(lst[0].get('n_pairs', 0))

                rows.append({
                    'beta': beta,
                    'nf': nf,
                    'width': args.width,
                    'seed_list': '+'.join(str(s) for s in args.seeds),
                    'n_seeds': n,
                    'component': comp.upper(),
                    'N': N,
                    'n_pairs': n_pairs,
                    'k_mean': round(k_m, 3),
                    'avg_mean': avg_m,
                    'avg_std': avg_s,
                    'min_mean': min_m,
                    'min_std': min_s,
                    'median_mean': med_m,
                    'median_std': med_s,
                    'max_mean': max_m,
                    'max_std': max_s,
                    't_basis_mean_s': tb_m,
                    't_basis_std_s': tb_s,
                    't_pair_mean_s': tp_m,
                    't_pair_std_s': tp_s,
                })

    os.makedirs(os.path.dirname(os.path.abspath(args.out_csv)) or '.', exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else []
    with open(args.out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f'[done] {len(rows)} rows → {args.out_csv}', flush=True)


if __name__ == '__main__':
    main()
