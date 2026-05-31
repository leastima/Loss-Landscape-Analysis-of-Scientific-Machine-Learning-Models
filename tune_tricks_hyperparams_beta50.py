#!/usr/bin/env python3
"""
tune_tricks_hyperparams_beta50.py
=================================
At a chosen **β** (default **30**) and **num_res** (default **10_000**), **without
Hessian**, rank:

  - PIKAN ``degree``
  - ``fourier_x`` ``mapping_size`` and Gaussian-FF ``sigmas``

Each candidate runs **Adam** for ``--adam-tune`` steps (default **50_000**), then
**LBFGS** with ``--lbfgs-outer`` outer calls (default **1**) and PyTorch
``max_iter=``\ ``--lbfgs-max-iter`` (default **10_000**).  Override any of these
via CLI.  Winners → ``--out-json``.

Example::

    python tune_tricks_hyperparams_beta50.py --workers 6 --loss-log-every 5000

Then run the full five-method + Hessian job (reads JSON)::

    python run_beta50_tricks_pipeline.py --phase full --workers 6
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import numpy as np

import run_tricks_with_hessian as rtw


def _last_test_l2re(npz_path: str) -> float:
    z = np.load(npz_path)
    te = np.asarray(z['test_l2re'], dtype=np.float64)
    return float(te[-1])


def _thread_env() -> dict:
    e = os.environ.copy()
    for k, v in (
        ('OMP_NUM_THREADS', '1'),
        ('MKL_NUM_THREADS', '1'),
        ('OPENBLAS_NUM_THREADS', '1'),
        ('VECLIB_MAXIMUM_THREADS', '1'),
        ('NUMEXPR_NUM_THREADS', '1'),
    ):
        e[k] = v
    return e


def _run_tricks_subprocess(cmd: list[str]) -> None:
    subprocess.check_call(cmd, cwd=ROOT, env=_thread_env())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--beta', type=float, default=30.0)
    ap.add_argument('--num-res', type=int, default=10_000)
    ap.add_argument('--model-seed', type=int, default=1)
    ap.add_argument('--scratch-root', type=str, default='',
                    help='Parent for per-candidate folders (default: '
                         'output/tricks_tune_beta30_nf10000/tune_scratch)')
    ap.add_argument('--out-json', type=str, default='',
                    help='Where to write best hyperparams (default: '
                         'output/tricks_tune_beta30_nf10000/tune_best.json)')
    ap.add_argument('--adam-tune', type=int, default=50_000,
                    help='Adam steps before LBFGS during tuning.')
    ap.add_argument('--lbfgs-outer', type=int, default=1,
                    help='LBFGS outer rounds during tuning.')
    ap.add_argument('--lbfgs-max-iter', type=int, default=10_000,
                    help='LBFGS max_iter per outer round.')
    ap.add_argument('--loss-log-every', type=int, default=5000,
                    help='History / print cadence during Adam.')
    ap.add_argument('--pikan-degrees', type=str, default='1,2,3,4,5',
                    help='Comma-separated PIKAN degrees to try')
    ap.add_argument('--curriculum-delta', type=float, default=rtw.DEFAULT_CURRICULUM_DELTA)
    ap.add_argument('--quick', action='store_true',
                    help='Tiny PIKAN/Fourier grids; cap Adam to 4000 steps and LBFGS max_iter to 80')
    ap.add_argument('--workers', type=int, default=1,
                    help='Parallel tune jobs (each subprocess uses OMP_NUM_THREADS=1). '
                         'Typical desktop: 4–8.')
    args = ap.parse_args()

    scratch = (args.scratch_root or '').strip() or os.path.join(
        ROOT, 'output', 'tricks_tune_beta30_nf10000', 'tune_scratch')
    scratch = os.path.abspath(os.path.expanduser(scratch))
    out_json = (args.out_json or '').strip() or os.path.join(
        ROOT, 'output', 'tricks_tune_beta30_nf10000', 'tune_best.json')
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    os.makedirs(scratch, exist_ok=True)

    rtw.MODEL_SEED = int(args.model_seed)
    beta = float(args.beta)
    nf = int(args.num_res)
    raw_adam = int(args.adam_tune)
    raw_lb_mi = max(1, int(args.lbfgs_max_iter))
    if args.quick:
        adam_t = min(raw_adam, 4000) if raw_adam > 0 else 0
        lb_mi = min(raw_lb_mi, 80)
    else:
        adam_t = raw_adam
        lb_mi = raw_lb_mi
    lle = max(1, int(args.loss_log_every))
    lb_out = max(0, int(args.lbfgs_outer))

    pikan_degs = [int(x.strip()) for x in args.pikan_degrees.split(',') if x.strip()]
    fourier_grid: list[tuple[int, tuple[float, ...]]] = [
        (4, (0.1, 1.0)),
        (8, (0.1, 1.0)),
        (8, (1.0, 10.0)),
        (12, (0.05, 0.5, 5.0)),
        (6, (0.5, 5.0)),
        (16, (0.1, 1.0, 10.0)),
    ]
    if args.quick:
        pikan_degs = [1, 2, 3]
        fourier_grid = [(4, (0.1, 1.0)), (8, (1.0, 10.0))]

    py = sys.executable
    run_py = os.path.join(ROOT, 'run_tricks_with_hessian.py')
    workers = max(1, int(args.workers))

    print(f'[tune] Adam steps={adam_t}  LBFGS outer={lb_out}  max_iter={lb_mi}  '
          f'(Hessian off)  workers={workers}', flush=True)

    def base_tune_cmd(cell: str) -> list[str]:
        return [
            py, run_py,
            '--beta', str(beta),
            '--num-res', str(nf),
            '--model-seed', str(int(args.model_seed)),
            '--cell', cell,
            '--adam-steps', str(adam_t),
            '--lbfgs-outer', str(lb_out),
            '--lbfgs-max-iter', str(lb_mi),
            '--adam-hess-every', '10000',
            '--lbfgs-hess-every', '1',
            '--loss-log-every', str(lle),
            '--no-hessian',
            '--curriculum-delta', str(float(args.curriculum_delta)),
        ]

    # ── PIKAN grid ──────────────────────────────────────────────────────
    pikan_jobs: list[tuple[int, str, str]] = []  # (deg, tag, npz_path)
    for deg in pikan_degs:
        tag = f'pikan_deg{deg}'
        cell = os.path.join(scratch, tag)
        os.makedirs(cell, exist_ok=True)
        npz_path = os.path.join(cell, 'pikan', 'history.npz')
        pikan_jobs.append((deg, tag, npz_path))

    if workers <= 1:
        best_p: tuple[float, int] | None = None
        for deg, tag, npz_path in pikan_jobs:
            print(f'\n[TUNE PIKAN] degree={deg} → {os.path.join(scratch, tag)}', flush=True)
            npz = rtw.run_trick(
                'pikan', cell_dir=os.path.join(scratch, tag), beta=beta, num_res=nf,
                adam_steps=adam_t, lbfgs_outer=lb_out, lbfgs_max_iter=lb_mi,
                adam_hess_every=10_000, lbfgs_hess_every=1,
                curriculum_delta=float(args.curriculum_delta),
                pikan_degree=deg,
                fourier_mapping_size=4,
                fourier_sigmas=(0.1, 1.0),
                loss_log_every=lle,
                no_hessian=True,
            )
            m = _last_test_l2re(npz)
            print(f'  → last test_l2re={m:.5f}', flush=True)
            if best_p is None or m < best_p[0]:
                best_p = (m, deg)
    else:
        print(f'\n[TUNE PIKAN] parallel workers={workers}  jobs={len(pikan_jobs)}', flush=True)

        def _pikan_task(job: tuple[int, str, str]) -> tuple[int, str, str]:
            deg, tag, _npz = job
            cell = os.path.join(scratch, tag)
            cmd = base_tune_cmd(cell) + ['--tricks', 'pikan', '--pikan-degree', str(deg)]
            print(f'  [start] degree={deg}', flush=True)
            _run_tricks_subprocess(cmd)
            return job

        with ThreadPoolExecutor(max_workers=min(workers, len(pikan_jobs))) as ex:
            list(ex.map(_pikan_task, pikan_jobs))

        best_p = None
        for deg, _tag, npz_path in pikan_jobs:
            m = _last_test_l2re(npz_path)
            print(f'  [done] degree={deg}  last test_l2re={m:.5f}', flush=True)
            if best_p is None or m < best_p[0]:
                best_p = (m, deg)

    assert best_p is not None
    best_deg = best_p[1]
    print(f'\n[BEST PIKAN] degree={best_deg}  last test_l2re={best_p[0]:.5f}', flush=True)

    # ── Fourier grid ────────────────────────────────────────────────────
    fourier_jobs: list[tuple[int, tuple[float, ...], str, str]] = []
    for ms, sigs in fourier_grid:
        sig_tag = '_'.join(str(s).replace('.', 'p') for s in sigs)
        tag = f'ff_ms{ms}_sig{sig_tag}'
        cell = os.path.join(scratch, tag)
        os.makedirs(cell, exist_ok=True)
        npz_path = os.path.join(cell, 'fourier_x', 'history.npz')
        fourier_jobs.append((int(ms), tuple(float(s) for s in sigs), tag, npz_path))

    if workers <= 1:
        best_f: tuple[float, int, tuple[float, ...]] | None = None
        for ms, sigs, tag, npz_path in fourier_jobs:
            print(f'\n[TUNE FOURIER] mapping_size={ms} sigmas={sigs} → {os.path.join(scratch, tag)}',
                  flush=True)
            npz = rtw.run_trick(
                'fourier_x', cell_dir=os.path.join(scratch, tag), beta=beta, num_res=nf,
                adam_steps=adam_t, lbfgs_outer=lb_out, lbfgs_max_iter=lb_mi,
                adam_hess_every=10_000, lbfgs_hess_every=1,
                curriculum_delta=float(args.curriculum_delta),
                pikan_degree=5,
                fourier_mapping_size=int(ms),
                fourier_sigmas=tuple(float(s) for s in sigs),
                loss_log_every=lle,
                no_hessian=True,
            )
            m = _last_test_l2re(npz)
            print(f'  → last test_l2re={m:.5f}', flush=True)
            if best_f is None or m < best_f[0]:
                best_f = (m, int(ms), tuple(float(s) for s in sigs))
    else:
        print(f'\n[TUNE FOURIER] parallel workers={workers}  jobs={len(fourier_jobs)}', flush=True)

        def _fourier_task(job: tuple[int, tuple[float, ...], str, str]) -> None:
            ms, sigs, tag, _npz = job
            cell = os.path.join(scratch, tag)
            sig_str = ','.join(str(s) for s in sigs)
            cmd = base_tune_cmd(cell) + [
                '--tricks', 'fourier_x',
                '--fourier-mapping-size', str(ms),
                '--fourier-sigmas', sig_str,
            ]
            print(f'  [start] ms={ms} σ={sigs}', flush=True)
            _run_tricks_subprocess(cmd)

        with ThreadPoolExecutor(max_workers=min(workers, len(fourier_jobs))) as ex:
            list(ex.map(_fourier_task, fourier_jobs))

        best_f = None
        for ms, sigs, _tag, npz_path in fourier_jobs:
            m = _last_test_l2re(npz_path)
            print(f'  [done] ms={ms} σ={sigs}  last test_l2re={m:.5f}', flush=True)
            if best_f is None or m < best_f[0]:
                best_f = (m, int(ms), tuple(float(s) for s in sigs))

    assert best_f is not None
    best_ms, best_sigs = best_f[1], best_f[2]
    print(f'\n[BEST FOURIER] mapping_size={best_ms} sigmas={best_sigs}  '
          f'last test_l2re={best_f[0]:.5f}', flush=True)

    payload = {
        'beta': beta,
        'num_res': nf,
        'model_seed': int(args.model_seed),
        'adam_tune_steps': adam_t,
        'tune_lbfgs_outer': int(lb_out),
        'tune_lbfgs_max_iter': int(lb_mi),
        'best_pikan_degree': int(best_deg),
        'best_pikan_tune_metric': float(best_p[0]),
        'best_fourier_mapping_size': int(best_ms),
        'best_fourier_sigmas': list(best_sigs),
        'best_fourier_tune_metric': float(best_f[0]),
        'curriculum_delta': float(args.curriculum_delta),
        'tune_workers': int(workers),
    }
    with open(out_json, 'w') as f:
        json.dump(payload, f, indent=2)
    print(f'\n[write] {out_json}', flush=True)


if __name__ == '__main__':
    main()
