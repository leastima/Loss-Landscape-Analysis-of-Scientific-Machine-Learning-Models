#!/usr/bin/env python3
"""
run_beta50_tricks_pipeline.py
=============================
1) ``--phase tune`` — calls ``tune_tricks_hyperparams_beta50.py`` (no Hessian;
   default **β=30**, **nf=10_000**, **50k Adam + 1×LBFGS(max_iter=10k)** per candidate)
   and writes ``tune_best.json`` under ``output/tricks_tune_beta30_nf10000/``.

2) ``--phase full`` — reads that JSON and runs **mlp**, **hard_fourier_x**,
   **fourier_x** (tuned σ / mapping), **pikan** (tuned degree), **kan**
   (B-spline KAN, Liu et al. 2024 style), **curriculum**
   (``cl``) under one ``--cell`` with Hessian / overlap logging.

3) ``--phase plot`` — calls ``plot_tricks_training_curves.py`` on ``--cell``.

4) ``--phase all`` — tune → full → plot (long run).

Example (full only, after you already have ``tune_best.json``)::

    python run_beta50_tricks_pipeline.py --phase full \\
        --cell output/tricks_tune_beta30_nf10000/convection_beta_30.0_nf10000_w64_d4_seed1 \\
        --adam-steps 50000 --adam-hess-every 1000 --lbfgs-outer 200 --lbfgs-hess-every 5 \\
        --workers 6

Background (``nohup``) helper::

    bash scripts/run_beta50_pipeline_nohup.sh   # optional: WORKERS=6 PYTHON=.../python
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed

ROOT = os.path.dirname(os.path.abspath(__file__))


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--phase', choices=('tune', 'full', 'plot', 'all'), default='full')
    ap.add_argument('--beta', type=float, default=30.0)
    ap.add_argument('--num-res', type=int, default=10_000)
    ap.add_argument('--model-seed', type=int, default=1)
    ap.add_argument('--cell', type=str, default='',
                    help='Final experiment parent (default under output/tricks_tune_beta30_nf10000/)')
    ap.add_argument('--tune-json', type=str, default='',
                    help='Path to tune_best.json from --phase tune')
    ap.add_argument('--plot-out', type=str, default='',
                    help='PNG path for --phase plot or all')
    ap.add_argument('--adam-steps', type=int, default=50_000)
    ap.add_argument('--lbfgs-outer', type=int, default=200)
    ap.add_argument('--lbfgs-max-iter', type=int, default=50)
    ap.add_argument('--adam-hess-every', type=int, default=1000)
    ap.add_argument('--lbfgs-hess-every', type=int, default=5)
    ap.add_argument('--curriculum-delta', type=float, default=0.1)
    ap.add_argument('--loss-log-every', type=int, default=5000,
                    help='For --phase full / plot chain (Adam log cadence).')
    ap.add_argument('--tune-adam-steps', type=int, default=50_000,
                    help='--phase tune: Adam steps per candidate (``tune_tricks`` --adam-tune).')
    ap.add_argument('--tune-lbfgs-outer', type=int, default=1,
                    help='--phase tune: LBFGS outer rounds per candidate.')
    ap.add_argument('--tune-lbfgs-max-iter', type=int, default=10_000,
                    help='--phase tune: LBFGS max_iter per outer round.')
    ap.add_argument('--tune-loss-log-every', type=int, default=5000,
                    help='--phase tune: loss history cadence.')
    ap.add_argument('--workers', type=int, default=6,
                    help='Parallel subprocesses for --phase tune (passed to tune script) '
                         'and for --phase full (one trick per worker). Each child uses '
                         'OMP_NUM_THREADS=1 to reduce CPU oversubscription.')
    args = ap.parse_args()

    tune_json = (args.tune_json or '').strip() or os.path.join(
        ROOT, 'output', 'tricks_tune_beta30_nf10000', 'tune_best.json')
    cell = (args.cell or '').strip() or os.path.join(
        ROOT, 'output', 'tricks_tune_beta30_nf10000',
        f'convection_beta_{float(args.beta)}_nf{int(args.num_res)}_w64_d4_seed{int(args.model_seed)}')

    py = sys.executable

    def run_tune():
        cmd = [
            py, os.path.join(ROOT, 'tune_tricks_hyperparams_beta50.py'),
            '--beta', str(args.beta),
            '--num-res', str(args.num_res),
            '--model-seed', str(args.model_seed),
            '--out-json', tune_json,
            '--workers', str(max(1, int(args.workers))),
            '--adam-tune', str(int(args.tune_adam_steps)),
            '--lbfgs-outer', str(int(args.tune_lbfgs_outer)),
            '--lbfgs-max-iter', str(int(args.tune_lbfgs_max_iter)),
            '--loss-log-every', str(int(args.tune_loss_log_every)),
        ]
        print('[run]', ' '.join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=ROOT, env=_thread_env())

    def run_full():
        if not os.path.isfile(tune_json):
            raise SystemExit(f'Missing {tune_json}; run --phase tune first.')
        with open(tune_json) as f:
            cfg = json.load(f)
        deg = int(cfg['best_pikan_degree'])
        ms = int(cfg['best_fourier_mapping_size'])
        sigs = cfg['best_fourier_sigmas']
        sig_str = ','.join(str(float(s)) for s in sigs)

        # One subprocess per trick so each picks its own hyperparams block cleanly:
        base_cmd = [
            py, os.path.join(ROOT, 'run_tricks_with_hessian.py'),
            '--beta', str(args.beta),
            '--num-res', str(args.num_res),
            '--model-seed', str(args.model_seed),
            '--cell', cell,
            '--adam-steps', str(args.adam_steps),
            '--lbfgs-outer', str(args.lbfgs_outer),
            '--lbfgs-max-iter', str(args.lbfgs_max_iter),
            '--adam-hess-every', str(args.adam_hess_every),
            '--lbfgs-hess-every', str(args.lbfgs_hess_every),
            '--curriculum-delta', str(args.curriculum_delta),
            '--loss-log-every', str(args.loss_log_every),
        ]
        tricks_plain = [
            (['mlp'], {}),
            (['hard_fourier_x'], {}),
            (['fourier_x'], {'extra': ['--fourier-mapping-size', str(ms), '--fourier-sigmas', sig_str]}),
            (['pikan'], {'extra': ['--pikan-degree', str(deg)]}),
            (['kan'], {}),
            (['cl'], {}),
        ]
        cmds: list[list[str]] = []
        for names, kw in tricks_plain:
            cmd = base_cmd + ['--tricks'] + names
            cmd += kw.get('extra', [])
            cmds.append(cmd)

        w = max(1, min(int(args.workers), len(cmds)))

        def _launch(c: list[str]) -> None:
            print('[run]', ' '.join(c), flush=True)
            subprocess.check_call(c, cwd=ROOT, env=_thread_env())

        if w <= 1:
            for c in cmds:
                _launch(c)
        else:
            print(f'[full] parallel workers={w}  jobs={len(cmds)}', flush=True)
            with ThreadPoolExecutor(max_workers=w) as ex:
                futs = [ex.submit(_launch, c) for c in cmds]
                for f in as_completed(futs):
                    f.result()

    def run_plot():
        plot_out = (args.plot_out or '').strip() or os.path.join(
            cell, 'training_curves_beta50.png')
        cmd = [
            py, os.path.join(ROOT, 'plot_tricks_training_curves.py'),
            '--cell', cell,
            '--out', plot_out,
            '--tricks', 'mlp', 'hard_fourier_x', 'fourier_x', 'pikan', 'kan', 'curriculum',
        ]
        print('[run]', ' '.join(cmd), flush=True)
        subprocess.check_call(cmd, cwd=ROOT, env=_thread_env())

    if args.phase == 'tune':
        run_tune()
    elif args.phase == 'full':
        run_full()
    elif args.phase == 'plot':
        run_plot()
    elif args.phase == 'all':
        run_tune()
        run_full()
        run_plot()


if __name__ == '__main__':
    main()
