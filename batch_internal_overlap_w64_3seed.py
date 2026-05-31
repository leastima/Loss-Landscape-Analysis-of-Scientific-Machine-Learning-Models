#!/usr/bin/env python3
"""
Batch ``internal_overlap_lbfgs.run()`` for a fixed (beta × nf × seed) grid.

Default matches the user request: width=64, depth=4, seeds 0–2,
``output/exp_conv_d4_curve``, betas 10/30/50, n_f 100/1000/10000.

Important options
-----------------
- ``--n-pde-cap`` (default 2000): when a cell's ``num_res`` (=N_pde) is larger
  than this cap, randomly subsample to this many sampling points before the
  all-pairs scan.  This avoids O(N²) blow-ups (e.g. nf=10000 ⇒ 50M pairs +
  11 GB Q-bank); statistically equivalent because Monte-Carlo error on
  avg/min/median scales as 1/√N_pairs.  Pass ``0`` to disable the cap.
- ``--skip-existing-allpairs`` (default ON): skip cells whose
  ``lbfgs/internal_overlap_summary.json`` already contains the all-pairs
  fields (``components.pde.n_pairs``).
- ``--workers N`` (default ``1``): when ``N>1``, run **one cell per process**
  in parallel; each child sets ``OMP_NUM_THREADS=1`` (and MKL/OpenBLAS/NumExpr)
  to avoid oversubscription.
- ``--components …``: forwarded to ``internal_overlap_lbfgs.run`` (e.g.
  ``--components pde`` for PDE internal overlap only).

Intended to be launched with nohup, e.g.::

  OMP_NUM_THREADS=1 PYTHONUNBUFFERED=1 nohup python batch_internal_overlap_w64_3seed.py \\
    > output/logs/internal_overlap_w64_3seed.log 2>&1 &

  python batch_internal_overlap_w64_3seed.py --workers 6 --components pde \\
    --betas 10 20 30 50 --nfs 10 100 1000 10000 --seeds 0 1 2 3 4
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def _mp_run_internal_overlap(payload: dict) -> tuple[str, str | None]:
    """Child entry point: pin BLAS/OpenMP threads, then ``run()`` one cell."""
    import os
    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        os.environ[k] = '1'
    cell_dir = payload['cell_dir']
    try:
        from internal_overlap_lbfgs import run
        kw: dict = {
            'mode': payload['mode'],
            'pair_batch': int(payload['pair_batch']),
        }
        if payload.get('n_pde_max') is not None:
            kw['n_pde_max'] = int(payload['n_pde_max'])
        if payload.get('n_bc_max') is not None:
            kw['n_bc_max'] = int(payload['n_bc_max'])
        if payload.get('n_ic_max') is not None:
            kw['n_ic_max'] = int(payload['n_ic_max'])
        comps = payload.get('components')
        if comps:
            kw['components'] = tuple(comps)
        run(cell_dir, **kw)
        return cell_dir, None
    except Exception as e:
        return cell_dir, repr(e)


def cell_dir(out_root: str, beta: float, nf: int, width: int, depth: int, seed: int) -> str:
    return os.path.join(
        out_root,
        f'convection_beta_{float(beta)}_nf{int(nf)}_w{int(width)}'
        f'_d{int(depth)}_seed{int(seed)}',
    )


def _has_allpairs_summary(cell_path: str, mode: str) -> bool:
    sp = os.path.join(cell_path, mode, 'internal_overlap_summary.json')
    if not os.path.isfile(sp):
        return False
    try:
        with open(sp) as f:
            s = json.load(f)
    except (OSError, json.JSONDecodeError):
        return False
    pde = s.get('components', {}).get('pde', {})
    return 'n_pairs' in pde and 't_pair_s' in pde


def _read_num_res(cell_path: str, mode: str) -> int | None:
    cfg_path = os.path.join(cell_path, mode, 'model_config.json')
    if not os.path.isfile(cfg_path):
        return None
    try:
        with open(cfg_path) as f:
            return int(json.load(f).get('num_res', 0))
    except (OSError, json.JSONDecodeError, ValueError):
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'))
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--depth', type=int, default=4)
    ap.add_argument('--seeds', nargs='+', type=int, default=[0, 1, 2])
    ap.add_argument('--betas', nargs='+', type=float, default=[10.0, 30.0, 50.0])
    ap.add_argument('--nfs', nargs='+', type=int, default=[100, 1000, 10000])
    ap.add_argument('--mode', default='lbfgs')
    ap.add_argument('--n-pde-cap', type=int, default=2000,
                    help='cap N_pde (the # PDE sampling points) at this value; '
                         '0 = no cap')
    ap.add_argument('--pair-batch', type=int, default=128,
                    help='inner blocking for the pair-scan einsum')
    ap.add_argument('--skip-existing-allpairs', dest='skip_existing',
                    action='store_true', default=True,
                    help='skip cells that already have an all-pairs summary')
    ap.add_argument('--no-skip-existing-allpairs', dest='skip_existing',
                    action='store_false')
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--workers', type=int, default=1,
                    help='parallel cells: 1 = sequential in parent; >1 uses '
                         'ProcessPoolExecutor (each child OMP_NUM_THREADS=1)')
    ap.add_argument('--components', type=str, nargs='*', default=None,
                    help='optional subset {pde,bc,ic} passed to internal_overlap')
    args = ap.parse_args()

    from internal_overlap_lbfgs import run

    n_cap = int(args.n_pde_cap) if args.n_pde_cap and args.n_pde_cap > 0 else None

    jobs: list[tuple[str, int | None]] = []
    skipped_done = 0
    for beta in args.betas:
        for nf in args.nfs:
            for seed in args.seeds:
                c = cell_dir(args.out_root, beta, nf, args.width, args.depth, seed)
                hp = os.path.join(c, args.mode, 'history.npz')
                if not os.path.isfile(hp):
                    print(f'[skip] no history: {hp}', flush=True)
                    continue
                if args.skip_existing and _has_allpairs_summary(c, args.mode):
                    skipped_done += 1
                    print(f'[skip-done] all-pairs JSON already present: {c}',
                          flush=True)
                    continue
                # Decide per-cell PDE cap: only cap when this cell actually has
                # more PDE samples than the cap.  Reading num_res from cfg here
                # so the per-cell decision shows in the plan.
                num_res = _read_num_res(c, args.mode)
                if n_cap is not None and num_res is not None and num_res > n_cap:
                    cell_cap = n_cap
                else:
                    cell_cap = None
                jobs.append((c, cell_cap))

    print(f'[plan] {len(jobs)} cells to run  (skipped {skipped_done} already-done)',
          flush=True)
    if args.dry_run:
        for c, cap in jobs:
            tag = f'(N_pde→{cap})' if cap else '(full N_pde)'
            print(f'  {c}  {tag}', flush=True)
        return

    t0 = time.time()
    if int(args.workers) <= 1:
        for idx, (c, cell_cap) in enumerate(jobs, 1):
            tag = f'  N_pde→{cell_cap}' if cell_cap else '  full N_pde'
            print(f'\n{"="*70}\n[{idx}/{len(jobs)}] {c}{tag}\n{"="*70}',
                  flush=True)
            kwargs = dict(mode=args.mode, pair_batch=int(args.pair_batch))
            if cell_cap is not None:
                kwargs['n_pde_max'] = int(cell_cap)
            if args.components:
                kwargs['components'] = tuple(args.components)
            run(c, **kwargs)
    else:
        from concurrent.futures import ProcessPoolExecutor, as_completed

        payloads: list[dict] = []
        for c, cell_cap in jobs:
            pl: dict = {
                'cell_dir': c,
                'mode': args.mode,
                'pair_batch': int(args.pair_batch),
            }
            if cell_cap is not None:
                pl['n_pde_max'] = int(cell_cap)
            if args.components:
                pl['components'] = list(args.components)
            payloads.append(pl)

        print(f'[parallel] workers={int(args.workers)}  jobs={len(payloads)}',
              flush=True)
        bad: list[tuple[str, str]] = []
        with ProcessPoolExecutor(max_workers=int(args.workers)) as ex:
            futs = [ex.submit(_mp_run_internal_overlap, pl) for pl in payloads]
            for fu in as_completed(futs):
                path, err = fu.result()
                if err:
                    bad.append((path, err))
                    print(f'[FAIL] {path}\n  {err}', flush=True)
                else:
                    print(f'[ok] {path}', flush=True)
        if bad:
            print(f'\n[warn] {len(bad)} job(s) failed', flush=True)
            sys.exit(1)

    print(f'\n[done] {len(jobs)} cells in {time.time() - t0:.1f}s wall', flush=True)


if __name__ == '__main__':
    main()
