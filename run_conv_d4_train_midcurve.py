#!/usr/bin/env python3
"""
Run a few typical convection (d4 MLP) cells with **mid-training** Hessian probes
so ``curve.png`` / ``curve_spectral.png`` show trends for k_ZD, overlaps, λ_max,
stable rank, condition number, etc.

Uses ``run_conv_d4_train_overlap_curve.py`` with ``--mid-hessian`` and writes
under ``output/exp_conv_d4_midcurve/`` by default (does not overwrite the main
``exp_conv_d4_curve`` sweep).

Default cadence (matches user midcurve spec)
---------------------------------------------
- Adam / SOAP: ``--loss-log-every 100`` and ``--hessian-every 100`` (one row
  every 100 steps; Hessian bundle whenever ``step % 100 == 0`` or final step).
- L-BFGS: ``--lbfgs-outer-rounds 400``, ``--lbfgs-max-iter 100``,
  ``--lbfgs-hess-every-outer 1`` (one outer ``LBFGS.step`` per record; Hessian
  every round — **very slow**).

Examples
--------
  ./.venv/bin/python run_conv_d4_train_midcurve.py --dry-run
  ./.venv/bin/python run_conv_d4_train_midcurve.py --hessian-every 500 --loss-log-every 500
  ./.venv/bin/python run_conv_d4_train_midcurve.py --cells '10,16,1000,0'
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
SCRIPT = os.path.join(ROOT, 'run_conv_d4_train_overlap_curve.py')
DEFAULT_OUT = os.path.join(ROOT, 'output', 'exp_conv_d4_midcurve')
# Must match ``NUM_LAYERS`` in ``run_conv_d4_train_overlap_curve.py`` for folder names.
_D4 = 4

# (beta, width, num_res, seed): easy / mid / hard-ish vs the full grid
DEFAULT_CELLS = [
    (10.0, 16, 1000, 0),
    (30.0, 64, 5000, 1),
    (50.0, 256, 10000, 2),
]


def _parse_cells(s: str) -> list[tuple[float, int, int, int]]:
    s = (s or '').strip()
    if not s:
        return list(DEFAULT_CELLS)
    out: list[tuple[float, int, int, int]] = []
    for chunk in s.split(';'):
        chunk = chunk.strip()
        if not chunk:
            continue
        parts = [p.strip() for p in chunk.split(',')]
        if len(parts) != 4:
            raise SystemExit(f'Bad --cells chunk {chunk!r}; want beta,w,nf,seed')
        b = float(parts[0]) if '.' in parts[0] else int(parts[0])
        w, nf, sd = int(parts[1]), int(parts[2]), int(parts[3])
        out.append((float(b), w, nf, sd))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out-root', type=str, default=DEFAULT_OUT)
    ap.add_argument(
        '--hessian-every', type=int, default=100,
        help='Adam/SOAP: full Hessian every N train steps (with --mid-hessian).')
    ap.add_argument(
        '--loss-log-every', type=int, default=100,
        help='Adam/SOAP: log train/test every N steps (default 100).')
    ap.add_argument(
        '--lbfgs-outer-rounds', type=int, default=400,
        help='L-BFGS: number of outer LBFGS.step rounds (epochs).')
    ap.add_argument(
        '--lbfgs-max-iter', type=int, default=100,
        help='L-BFGS: PyTorch max_iter per outer round.')
    ap.add_argument(
        '--lbfgs-hess-every-outer', type=int, default=1,
        help='L-BFGS: Hessian every N outer rounds (1 = every round).')
    ap.add_argument(
        '--soap-steps', type=int, default=10_000,
        help='SOAP trajectory length.')
    ap.add_argument(
        '--cells', type=str, default='',
        help='Semicolon-separated cells "beta,w,nf,seed". Empty → 3 built-ins.')
    args = ap.parse_args()

    py = sys.executable
    if os.path.isfile(os.path.join(ROOT, '.venv', 'bin', 'python')):
        py = os.path.join(ROOT, '.venv', 'bin', 'python')

    out_root = os.path.abspath(os.path.expanduser(args.out_root))
    cells = _parse_cells(args.cells)

    os.makedirs(out_root, exist_ok=True)

    plot_overlap = None
    if not args.dry_run:
        from run_conv_d4_train_overlap_curve import plot_overlap_agg_setup as plot_overlap

    for b, w, nf, sd in cells:
        one = f'{b},{w},{nf},{sd}'
        cmd = [
            py, SCRIPT,
            '--workers', '1',
            '--modes', 'adam,lbfgs,soap',
            '--one', one,
            '--mid-hessian',
            '--hessian-every', str(int(args.hessian_every)),
            '--loss-log-every', str(int(args.loss_log_every)),
            '--lbfgs-outer-rounds', str(int(args.lbfgs_outer_rounds)),
            '--lbfgs-max-iter', str(int(args.lbfgs_max_iter)),
            '--lbfgs-hess-every-outer', str(int(args.lbfgs_hess_every_outer)),
            '--soap-steps', str(int(args.soap_steps)),
            '--out-root', out_root,
        ]
        if args.dry_run:
            cmd.append('--dry-run')
        print('[midcurve]', ' '.join(cmd), flush=True)
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            raise SystemExit(r.returncode)
        if not args.dry_run:
            cell_dir = os.path.join(
                out_root,
                f'convection_beta_{float(b)}_nf{int(nf)}_w{int(w)}'
                f'_d{_D4}_seed{int(sd)}',
            )
            if plot_overlap is not None and os.path.isdir(cell_dir):
                plot_overlap(cell_dir)

    print('[midcurve] done →', out_root, flush=True)


if __name__ == '__main__':
    main()
