#!/usr/bin/env python3
"""
Verify convection D4 curve LBFGS cells: ``model_config.json``, ``history.npz``,
``checkpoints/*.pt``, and (optionally) finite end-of-run cross-component
overlaps in ``history.npz`` (``ov_total_pde``, …).

Example
-------
  python verify_conv_lbfgs_cells.py --dry-run
  python verify_conv_lbfgs_cells.py --json-out output/logs/lbfgs_cell_verify.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

NUM_LAYERS = 4


def cell_path(
    out_root: str,
    beta: float,
    num_res: int,
    width: int,
    depth: int,
    seed: int,
    mode: str,
) -> str:
    parent = os.path.join(
        out_root,
        f'convection_beta_{float(beta)}_nf{int(num_res)}_w{int(width)}'
        f'_d{int(depth)}_seed{int(seed)}',
        mode,
    )
    return parent


def check_cell(mode_dir: str, *, require_ov: bool) -> dict:
    cfg = os.path.join(mode_dir, 'model_config.json')
    hist = os.path.join(mode_dir, 'history.npz')
    ck = os.path.join(mode_dir, 'checkpoints')
    row: dict = {
        'mode_dir': mode_dir,
        'has_model_config': os.path.isfile(cfg),
        'has_history': os.path.isfile(hist),
        'n_ckpt': 0,
        'last_ckpt': None,
        'end_ov_ok': None,
        'issues': [],
    }
    if os.path.isdir(ck):
        pts = sorted(p for p in os.listdir(ck) if p.endswith('.pt'))
        row['n_ckpt'] = len(pts)
        row['last_ckpt'] = pts[-1] if pts else None
    if not row['has_model_config']:
        row['issues'].append('missing model_config.json')
    if not row['has_history']:
        row['issues'].append('missing history.npz')
    if row['n_ckpt'] < 1:
        row['issues'].append('no checkpoints/*.pt')

    if require_ov and row['has_history']:
        try:
            z = np.load(hist)
            if 'ov_total_pde' not in z.files:
                row['end_ov_ok'] = False
                row['issues'].append('history has no ov_total_pde')
            else:
                idx = -1
                v = float(np.asarray(z['ov_total_pde'][idx]).ravel()[0])
                row['end_ov_ok'] = np.isfinite(v)
                if not row['end_ov_ok']:
                    row['issues'].append('end ov_total_pde not finite')
        except Exception as e:
            row['end_ov_ok'] = False
            row['issues'].append(f'history read error: {e}')
    elif require_ov:
        row['end_ov_ok'] = False

    row['ok'] = len(row['issues']) == 0
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'))
    ap.add_argument('--betas', type=float, nargs='+', default=[10.0, 20.0, 30.0, 50.0])
    ap.add_argument('--nfs', type=int, nargs='+', default=[10, 100, 1000, 10000])
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--depth', type=int, default=NUM_LAYERS)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2, 3, 4])
    ap.add_argument('--mode', default='lbfgs')
    ap.add_argument(
        '--require-end-overlap',
        action='store_true',
        help='require finite ov_total_pde on last history row',
    )
    ap.add_argument('--json-out', default='', help='write full report JSON here')
    ap.add_argument('--dry-run', action='store_true', help='print grid only')
    args = ap.parse_args()

    out_root = os.path.abspath(os.path.expanduser(args.out_root))
    cells: list[dict] = []
    for b in args.betas:
        for nf in args.nfs:
            for sd in args.seeds:
                md = cell_path(out_root, b, nf, args.width, args.depth, sd, args.mode)
                meta = {'beta': b, 'nf': nf, 'seed': sd, 'width': args.width}
                if args.dry_run:
                    cells.append({**meta, 'mode_dir': md})
                    continue
                r = check_cell(md, require_ov=bool(args.require_end_overlap))
                cells.append({**meta, **r})

    if args.dry_run:
        print(f'[dry-run] would check {len(cells)} cells under {out_root}')
        for c in cells[:8]:
            print(' ', c['mode_dir'])
        if len(cells) > 8:
            print(f'  ... and {len(cells) - 8} more')
        return

    bad = [c for c in cells if not c.get('ok', False)]
    good_n = sum(1 for c in cells if c.get('ok'))
    print(f'[verify] out_root={out_root}  mode={args.mode}')
    print(f'  total={len(cells)}  ok={good_n}  bad={len(bad)}')
    for c in bad[:40]:
        print(
            f"  FAIL β={c['beta']} nf={c['nf']} seed={c['seed']}: "
            + '; '.join(c.get('issues', [])),
        )
    if len(bad) > 40:
        print(f'  ... {len(bad) - 40} more failures omitted')

    if args.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.json_out)) or '.', exist_ok=True)
        with open(args.json_out, 'w') as f:
            json.dump({'out_root': out_root, 'cells': cells}, f, indent=2)
        print(f'[write] {args.json_out}')

    if bad:
        sys.exit(1)


if __name__ == '__main__':
    main()
