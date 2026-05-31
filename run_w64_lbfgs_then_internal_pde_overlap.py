#!/usr/bin/env python3
"""
Fill missing w64 LBFGS curve cells, then run **PDE-only** internal overlap in parallel.

Pipeline
--------
1. **Train** any cell under ``out_root`` that lacks ``lbfgs/{model_config.json,history.npz,checkpoints/*.pt}``.
   Each finished run already logs end-of-trajectory **loss breakdown** and the **six**
   cross-component subspace overlaps in ``history.npz`` (no extra overlap pass needed).

2. **Internal overlap** — call ``batch_internal_overlap_w64_3seed.py`` with
   ``--components pde`` and ``--workers`` (default 6) so each process pins
   ``OMP_NUM_THREADS=1``.

Example
-------
  python run_w64_lbfgs_then_internal_pde_overlap.py --dry-run
  python run_w64_lbfgs_then_internal_pde_overlap.py --train-workers 1 --internal-workers 6
  python run_w64_lbfgs_then_internal_pde_overlap.py --skip-train --internal-workers 6
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from batch_internal_overlap_w64_3seed import cell_dir as conv_cell_parent
from verify_conv_lbfgs_cells import check_cell


def _discover_missing(
    out_root: str,
    betas: list[float],
    nfs: list[int],
    width: int,
    depth: int,
    seeds: list[int],
    mode: str,
) -> list[tuple[float, int, int]]:
    missing: list[tuple[float, int, int]] = []
    for b in betas:
        for nf in nfs:
            for sd in seeds:
                parent = conv_cell_parent(out_root, b, nf, width, depth, sd)
                md = os.path.join(parent, mode)
                st = check_cell(md, require_ov=False)
                if not st['ok']:
                    missing.append((float(b), int(nf), int(sd)))
    return missing


def _train_one(job: tuple[str, float, int, int, int]) -> tuple[float, int, int, str | None]:
    """Child process: one ``run_conv_d4_train_overlap_curve --one``."""
    root, beta, width, nf, seed = job
    import os as _os
    import subprocess as _sp
    import sys as _sy

    for k in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS',
              'OPENBLAS_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
        _os.environ.setdefault(k, '1')
    cmd = [
        _sy.executable,
        _os.path.join(root, 'run_conv_d4_train_overlap_curve.py'),
        '--one', f'{beta},{width},{nf},{seed}',
        '--modes', 'lbfgs',
        '--workers', '1',
    ]
    try:
        _sp.run(cmd, cwd=root, check=True)
        return beta, nf, seed, None
    except _sp.CalledProcessError as e:
        return beta, nf, seed, str(e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out-root', default=os.path.join(ROOT, 'output', 'exp_conv_d4_curve'))
    ap.add_argument('--betas', type=float, nargs='+', default=[10.0, 20.0, 30.0, 50.0])
    ap.add_argument('--nfs', type=int, nargs='+', default=[10, 100, 1000, 10000])
    ap.add_argument('--width', type=int, default=64)
    ap.add_argument('--depth', type=int, default=4)
    ap.add_argument('--seeds', type=int, nargs='+', default=[0, 1, 2])
    ap.add_argument('--mode', default='lbfgs')
    ap.add_argument('--skip-train', action='store_true',
                    help='only run PDE internal overlap batch')
    ap.add_argument('--train-workers', type=int, default=1,
                    help='parallel LBFGS training jobs (1 = sequential)')
    ap.add_argument('--internal-workers', type=int, default=6,
                    help='``--workers`` passed to batch_internal_overlap_w64_3seed.py')
    ap.add_argument('--n-pde-cap', type=int, default=2000,
                    help='forwarded to batch script (0 = no cap)')
    ap.add_argument('--no-skip-existing-internal', action='store_true',
                    help='recompute internal overlap even if summary exists')
    ap.add_argument('--dry-run', action='store_true')
    args = ap.parse_args()

    out_root = os.path.abspath(os.path.expanduser(args.out_root))
    betas = [float(b) for b in args.betas]
    nfs = [int(n) for n in args.nfs]
    seeds = [int(s) for s in args.seeds]
    mode = str(args.mode)

    missing = _discover_missing(out_root, betas, nfs, args.width, args.depth, seeds, mode)
    print(f'[scan] out_root={out_root}  missing LBFGS cells={len(missing)}', flush=True)
    for t in missing:
        print(f'  need train  β={t[0]} nf={t[1]} seed={t[2]}', flush=True)

    if args.dry_run:
        print('[dry-run] stop before train / internal batch', flush=True)
        return

    if not args.skip_train and missing:
        tw = max(1, int(args.train_workers))
        jobs = [(ROOT, b, args.width, nf, sd) for b, nf, sd in missing]
        t0 = time.time()
        if tw <= 1:
            for j in jobs:
                b, nf, sd, err = _train_one(j)
                if err:
                    print(f'[train FAIL] β={b} nf={nf} seed={sd}: {err}', flush=True)
                    sys.exit(1)
                print(f'[train ok] β={b} nf={nf} seed={sd}', flush=True)
        else:
            print(f'[train] parallel workers={tw}', flush=True)
            with ProcessPoolExecutor(max_workers=tw) as ex:
                futs = {ex.submit(_train_one, j): j for j in jobs}
                for fu in as_completed(futs):
                    b, nf, sd, err = fu.result()
                    if err:
                        print(f'[train FAIL] β={b} nf={nf} seed={sd}: {err}', flush=True)
                        sys.exit(1)
                    print(f'[train ok] β={b} nf={nf} seed={sd}', flush=True)
        print(f'[train] wall {time.time() - t0:.1f}s', flush=True)

    # Re-scan; fail fast if still missing (unless skip-train and user accepts?)
    still = _discover_missing(out_root, betas, nfs, args.width, args.depth, seeds, mode)
    if still:
        print(f'[error] still missing {len(still)} cell(s) after train:', flush=True)
        for t in still:
            print(f'  β={t[0]} nf={t[1]} seed={t[2]}', flush=True)
        sys.exit(1)

    batch_py = os.path.join(ROOT, 'batch_internal_overlap_w64_3seed.py')
    cmd = [
        sys.executable,
        batch_py,
        '--out-root', out_root,
        '--width', str(args.width),
        '--depth', str(args.depth),
        '--mode', mode,
        '--workers', str(max(1, int(args.internal_workers))),
        '--components', 'pde',
        '--betas', *[str(b) for b in betas],
        '--nfs', *[str(n) for n in nfs],
        '--seeds', *[str(s) for s in seeds],
        '--pair-batch', '128',
    ]
    if int(args.n_pde_cap) > 0:
        cmd.extend(['--n-pde-cap', str(int(args.n_pde_cap))])
    else:
        cmd.extend(['--n-pde-cap', '0'])
    if args.no_skip_existing_internal:
        cmd.append('--no-skip-existing-allpairs')
    print('[internal] ' + ' '.join(cmd), flush=True)
    subprocess.run(cmd, cwd=ROOT, check=True)
    print('[done] internal PDE overlap batch finished', flush=True)


if __name__ == '__main__':
    main()
