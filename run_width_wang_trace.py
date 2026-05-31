#!/usr/bin/env python3
"""
run_width_wang_trace.py
=======================
Sparse **width** sweep with **full-trajectory** Wang et al. (2025) gradient
alignment (arXiv:2502.00604): intra-step A(PDE,BC,IC) and inter-step cosine
of total-loss gradients, logged at every snapshot (no Hessian → low memory).

Grid (edit below to add/remove):
  β ∈ {30, 50}
  hidden_dim ∈ {64, 256}   (fixed num_layers=4)
  seeds ∈ {0, 1, 2}  (phase plots average over seeds in plot_wang_alignment_phase.py)

Uses:
  --light-snapshots --log-wang-alignment --keep-last-only
  so snap npz stay small and overlap_item should **not** be run on these dirs.

Output base: output/arch_wang_trace/

Prerequisite: stop `run_comprehensive.py --mode depth` if running; keep width
comprehensive if desired (this script is independent).

Usage
-----
  python run_width_wang_trace.py              # sequential runs
  python run_width_wang_trace.py --resume     # skip (β,w,seed) dirs that already have
                                              # wang_alignment_trace.npz + run_metrics.npz
  python run_width_wang_trace.py --dry-run    # print commands only
"""

import argparse
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.abspath(__file__))
PY   = os.path.join(ROOT, '.venv', 'bin', 'python3')

# ── Sparse grid (avoid OOM / long jobs) ─────────────────────────────────────
BETAS        = [30, 50]
WIDTHS       = [64, 256]
SEEDS        = [0, 1, 2]
NUM_LAYERS   = 4
NUM_RES      = 10000
TOTAL_EPOCHS = 500
N_SNAPS      = 51          # ~every 10 epochs at 500 max

OUT_BASE     = os.path.join(ROOT, 'output', 'arch_wang_trace')
INIT_TAG     = 'original'


def expected_out_dir(beta, width, seed):
    """Match run_paper_analysis._out_dir for convection + nf + arch suffix."""
    pv = float(beta)
    arch = f'_w{int(width)}_d{int(NUM_LAYERS)}'
    return os.path.join(
        OUT_BASE,
        f'convection_beta_{pv}_nf{int(NUM_RES)}{arch}_seed{int(seed)}_{INIT_TAG}',
    )


def wang_job_complete(od):
    return (
        os.path.isfile(os.path.join(od, 'wang_alignment_trace.npz'))
        and os.path.isfile(os.path.join(od, 'run_metrics.npz'))
    )


def build_cmd(beta, width, seed):
    return [
        PY, os.path.join(ROOT, 'run_paper_analysis.py'),
        '--pde', 'convection',
        '--param', str(float(beta)),
        '--seed', str(seed),
        '--init', 'original',
        '--total-epochs', str(TOTAL_EPOCHS),
        '--n-snaps', str(N_SNAPS),
        '--num-res', str(NUM_RES),
        '--hidden-dim', str(width),
        '--num-layers', str(NUM_LAYERS),
        '--out-base', OUT_BASE,
        '--skip-density4',
        '--keep-last-only',
        '--light-snapshots',
        '--log-wang-alignment',
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument(
        '--resume',
        action='store_true',
        help='Skip jobs whose output dir already has wang_alignment_trace.npz and run_metrics.npz',
    )
    args = ap.parse_args()
    os.makedirs(OUT_BASE, exist_ok=True)

    jobs = [(b, w, s) for b in BETAS for w in WIDTHS for s in SEEDS]
    print(f'[wang-trace] {len(jobs)} run(s) planned → {OUT_BASE}', flush=True)

    for beta, width, seed in jobs:
        cmd = build_cmd(beta, width, seed)
        tag = f'β={beta} w={width} seed={seed}'
        od = expected_out_dir(beta, width, seed)
        if args.resume and wang_job_complete(od):
            print(f'[SKIP] {tag}  (complete → {od})', flush=True)
            continue
        if args.dry_run:
            print('  ', ' '.join(cmd))
            continue
        print(f'\n[RUN] {tag}', flush=True)
        r = subprocess.run(cmd, cwd=ROOT)
        if r.returncode != 0:
            print(f'[FAIL] {tag} rc={r.returncode}', flush=True)
            sys.exit(r.returncode)

    if args.dry_run:
        print('\n[wang-trace] dry-run finished (no training, no plot).', flush=True)
        return

    print('\n[wang-trace] all done.', flush=True)
    print('  Per run: wang_alignment_trace.npz, wang_alignment_trace_*.pdf, '
          'training_summary_*.pdf', flush=True)

    plot_py = os.path.join(ROOT, 'plot_wang_alignment_phase.py')
    if os.path.isfile(plot_py):
        print('\n[wang-trace] regenerating phase plot…', flush=True)
        subprocess.run([PY, plot_py, '--base', OUT_BASE], cwd=ROOT, check=False)

if __name__ == '__main__':
    main()
