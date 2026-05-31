#!/usr/bin/env python3
"""
run_batch_convection.py
=======================
Runs the full 12-step PINN Hessian analysis pipeline for:

  PDE   : convection
  beta  : 5, 10, 20, 30, 40, 50, 70, 100, 150
  seeds : 0, 1, 2
  init  : original

27 (beta × seed) combinations are processed one at a time.
Already-completed steps are automatically skipped by the pipeline
(every step checks whether its output files already exist).

Step 10/11/12 require per-step gradient/update logging during training
and are enabled here via --log-updates.

Estimated wall-clock time (single CPU, no GPU):
  Training + Hessian analysis per run ≈ 60–90 min
  Total ≈ 27 × 75 min ≈ 34 hours  (steps skip if output exists)

Usage
-----
  python run_batch_convection.py            # full batch
  python run_batch_convection.py --dry-run  # print commands only
  python run_batch_convection.py --skip-train               # skip training
  python run_batch_convection.py --seeds 0                  # only seed 0
  python run_batch_convection.py --betas 30 50 --seeds 0 1  # subset
  python run_batch_convection.py --force                    # re-run all

  # Run specific steps only (pass extra flags to run_pipeline.py):
  python run_batch_convection.py --pipeline-extra '--skip-train --skip-density'
"""

import argparse
import os
import shlex
import subprocess
import sys
from datetime import datetime, timedelta


# ── Default experiment grid ───────────────────────────────────────────────────
DEFAULT_BETAS = [5, 10, 20, 30, 40, 50, 70, 100, 150]
DEFAULT_SEEDS = [0, 1, 2]
PDE           = 'convection'
INIT          = 'original'


# ── Helpers ───────────────────────────────────────────────────────────────────
def ts():
    return datetime.now().strftime('%H:%M:%S')


def fmt_elapsed(seconds):
    return str(timedelta(seconds=int(seconds)))


def run_dir(beta, seed):
    return os.path.join('output', 'paper_analysis',
                        f'convection_beta_{float(beta)}_seed{seed}_{INIT}')


def is_trained(beta, seed):
    rd = run_dir(beta, seed)
    return (os.path.isdir(rd)
            and os.path.exists(os.path.join(rd, 'density4_final.npz')))


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser(
        description='Batch runner: convection PINN pipeline over beta × seed grid',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--betas',  type=float, nargs='+', default=DEFAULT_BETAS,
                        help='Beta values to process')
    parser.add_argument('--seeds',  type=int,   nargs='+', default=DEFAULT_SEEDS,
                        help='Seed values to process')
    parser.add_argument('--skip-train',    action='store_true',
                        help='Skip training step (pass --skip-train to pipeline)')
    parser.add_argument('--no-log-updates', action='store_true',
                        help='Disable --log-updates (skips steps 10/11/12)')
    parser.add_argument('--force',         action='store_true',
                        help='Re-run all steps even if outputs exist')
    parser.add_argument('--dry-run',       action='store_true',
                        help='Print commands without executing')
    parser.add_argument('--pipeline-extra', type=str, default='',
                        help='Extra flags forwarded verbatim to run_pipeline.py '
                             '(quote as a single string, e.g. "--skip-density")')
    args = parser.parse_args()

    betas = args.betas
    seeds = args.seeds
    total = len(betas) * len(seeds)

    print(f'{"="*70}')
    print(f'  Convection batch pipeline  ({len(betas)} betas × {len(seeds)} seeds'
          f' = {total} runs)')
    print(f'  betas : {betas}')
    print(f'  seeds : {seeds}')
    print(f'  init  : {INIT}')
    print(f'  PDE   : {PDE}')
    print(f'{"="*70}\n')

    python   = sys.executable
    extra    = shlex.split(args.pipeline_extra) if args.pipeline_extra else []

    success  = []
    failed   = []
    skipped  = []
    t_batch  = datetime.now()

    run_idx = 0
    for seed in seeds:
        for beta in betas:
            run_idx += 1
            label = f'beta={beta}  seed={seed}'
            print(f'\n{"─"*70}')
            print(f'  [{run_idx}/{total}]  {label}  '
                  f'[{ts()}]')
            print(f'{"─"*70}')

            # Build command
            cmd = [python, 'run_pipeline.py',
                   '--pde',       PDE,
                   '--param',     str(beta),
                   '--init-seed', str(seed),
                   '--init',      INIT]

            if not args.no_log_updates:
                cmd.append('--log-updates')
            if args.skip_train:
                cmd.append('--skip-train')
            if args.force:
                cmd.append('--force')
            cmd.extend(extra)

            print(f'  CMD: {" ".join(cmd)}\n')

            if args.dry_run:
                skipped.append(label)
                continue

            t0  = datetime.now()
            ret = subprocess.run(cmd)
            elapsed = (datetime.now() - t0).total_seconds()

            if ret.returncode == 0:
                success.append(label)
                print(f'\n  ✓  {label}  done in {fmt_elapsed(elapsed)}')
            else:
                failed.append(label)
                print(f'\n  ✗  {label}  FAILED  '
                      f'(returncode={ret.returncode})  '
                      f'elapsed={fmt_elapsed(elapsed)}')
                # Continue with remaining runs despite failure

    # ── Summary ───────────────────────────────────────────────────────────────
    total_elapsed = (datetime.now() - t_batch).total_seconds()
    print(f'\n{"="*70}')
    print(f'  Batch finished  [{ts()}]  '
          f'total elapsed: {fmt_elapsed(total_elapsed)}')
    print(f'  Success : {len(success)}/{total}')
    if failed:
        print(f'  FAILED  : {len(failed)}')
        for f in failed:
            print(f'    - {f}')
    if skipped:
        print(f'  Dry-run (skipped): {len(skipped)}')
    print(f'{"="*70}')

    sys.exit(0 if not failed else 1)


if __name__ == '__main__':
    main()
