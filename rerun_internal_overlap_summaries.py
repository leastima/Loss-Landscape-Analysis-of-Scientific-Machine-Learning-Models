#!/usr/bin/env python3
"""
Re-run ``internal_overlap_lbfgs.run()`` for every cell that already has an
``internal_overlap_summary.json`` (e.g. old chain-based results), so outputs
are refreshed to the current definition (all unordered pairs).

Examples
--------
  # dry-run: list cells under the default curve root
  python rerun_internal_overlap_summaries.py --dry-run

  # only w=64, d=4 (matches the midcurve / dense grid layout)
  python rerun_internal_overlap_summaries.py --path-substr w64_d4

  # limit for smoke test
  python rerun_internal_overlap_summaries.py --path-substr w64_d4 --limit 3
"""
from __future__ import annotations

import argparse
import os
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'),
                    help='Search under this directory for .../lbfgs/internal_overlap_summary.json')
    ap.add_argument('--mode', default='lbfgs')
    ap.add_argument('--path-substr', default='',
                    help='If set, only rerun when the summary path contains this substring')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--limit', type=int, default=0,
                    help='If >0, stop after this many cells (for testing)')
    args = ap.parse_args()

    from internal_overlap_lbfgs import run

    hits: list[str] = []
    for dirpath, _, filenames in os.walk(args.root):
        if os.path.basename(dirpath) != 'lbfgs':
            continue
        if 'internal_overlap_summary.json' not in filenames:
            continue
        sp = os.path.join(dirpath, 'internal_overlap_summary.json')
        if args.path_substr and args.path_substr not in sp:
            continue
        cell = os.path.dirname(dirpath)  # .../cell/lbfgs -> cell
        hits.append(cell)

    hits.sort()
    print(f'[found] {len(hits)} cells with internal_overlap_summary.json', flush=True)

    n = 0
    for cell in hits:
        if args.dry_run:
            print(f'  [dry] {cell}', flush=True)
        else:
            print(f'\n{"="*60}\n[run] {cell}\n{"="*60}', flush=True)
            run(cell, mode=args.mode)
        n += 1
        if args.limit and n >= args.limit:
            print(f'[stop] --limit {args.limit}', flush=True)
            break

    if args.dry_run:
        print('[done] dry-run only', flush=True)
    else:
        print(f'\n[done] re-ran {n} cell(s)', flush=True)


if __name__ == '__main__':
    main()
