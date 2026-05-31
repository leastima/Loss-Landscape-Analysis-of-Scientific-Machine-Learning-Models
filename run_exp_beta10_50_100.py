#!/usr/bin/env python3
"""
run_exp_beta10_50_100.py
========================
Three PDE experiments (convection / reaction / wave), each with:
  width ∈ {16, 64, 256, 512}  |  seed ∈ {0,1,2}  |  depth = 4  |  L-BFGS 500 ep

PDE-specific parameters (difficulty axis):
  convection  β ∈ {10, 50, 100}   (parameter key: beta)
  reaction    ρ ∈ {2,  6,  10}    (parameter key: rho)
  wave        c ∈ {2,  6,  10}    (wave speed; exact: sin(πx)cos(cπt))

Training flags:
  --light-snapshots  : no Hessian/Lanczos during training (cheap)
  --log-wang-alignment: Wang A_intra / A_inter computed at each snap epoch
  --keep-last-only   : delete intermediate snaps after training; Wang trace kept

Overlap (compute_overlap_item --last-epoch-only): final model, k ∈ {20,40,60,80,100}
  avg_ov_all_k{k}   : mean of all 6 pairs
  avg_ov_bc_k{k}    : mean of pde-bc, pde-ic, bc-ic only

Wang metrics (from wang_alignment_trace.npz, NO intermediate checkpoints):
  wang_intra_last / wang_inter_last : value at last snapshot epoch
  wang_intra_mean / wang_inter_mean : training-trajectory mean (NaN-safe)

Output:
  output/exp_convection/  → phase_plot.pdf / .png
  output/exp_reaction/    → phase_plot.pdf / .png
  output/exp_wave/        → phase_plot.pdf / .png

The three PDEs run SEQUENTIALLY (convection → reaction → wave).

CLI:
  python run_exp_beta10_50_100.py              # full pipeline, all three PDEs
  python run_exp_beta10_50_100.py --pde convection   # single PDE
  python run_exp_beta10_50_100.py --plot-only        # reload CSVs and replot
  python run_exp_beta10_50_100.py --overlap-only     # run missing overlap only
  python run_exp_beta10_50_100.py --aggregate-only   # rebuild CSVs + replot
  python run_exp_beta10_50_100.py --dry-run          # print commands only
"""

import argparse
import csv
import json
import os
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import numpy.ma as ma

warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════
ROOT        = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(ROOT, '.venv', 'bin', 'python3')

# Per-PDE difficulty axis
PDE_CONFIGS = {
    'convection': {
        'param_key': 'beta',
        'params':    [10, 30, 50, 100],
        'label':     'β',
        'out_base':  os.path.join(ROOT, 'output', 'exp_convection'),
    },
    'reaction': {
        'param_key': 'rho',
        'params':    [2, 4, 6, 10],
        'label':     'ρ',
        'out_base':  os.path.join(ROOT, 'output', 'exp_reaction'),
    },
    'wave': {
        'param_key': 'c',
        'params':    [2, 4, 6, 10],
        'label':     'c',
        'out_base':  os.path.join(ROOT, 'output', 'exp_wave'),
    },
}

WIDTHS       = [16, 64, 256, 512]
SEEDS        = [0, 1, 2]
NUM_LAYERS   = 4
NUM_RES      = 10000
TOTAL_EPOCHS = 500
N_SNAPS      = 101
K_VALUES     = [20, 40, 60, 80, 100]

PAIRS_ALL = [('total', 'pde'), ('total', 'bc'), ('total', 'ic'),
             ('pde',   'bc'),  ('pde',  'ic'),  ('bc',   'ic')]
PAIRS_BC  = [('pde', 'bc'), ('pde', 'ic'), ('bc', 'ic')]

OVERLAP_OUT_BASE = os.path.join(ROOT, 'output', 'overlap_item_{k}')

IMPORT_LOCK      = threading.Lock()
IMPORT_HOLD_SECS = 14

# ══════════════════════════════════════════════════════════════════════════════
# Path helpers (per-PDE)
# ══════════════════════════════════════════════════════════════════════════════
def _arch_str(width):
    return f'_w{width}_d{NUM_LAYERS}'


def run_dir(pde, param, width, seed):
    cfg     = PDE_CONFIGS[pde]
    pk      = cfg['param_key']
    out_base = cfg['out_base']
    arch    = _arch_str(width)
    return os.path.join(
        out_base,
        f'{pde}_{pk}_{float(param)}_nf{NUM_RES}{arch}_seed{seed}_original')


def stem(pde, param, width, seed):
    cfg  = PDE_CONFIGS[pde]
    pk   = cfg['param_key']
    arch = _arch_str(width)
    return f'{pde}_{pk}{float(param):.0f}_nf{NUM_RES}{arch}_seed{seed}_original'


def overlap_csv_path(pde, param, width, seed, k):
    out_dir = OVERLAP_OUT_BASE.format(k=k)
    return os.path.join(out_dir, f'{stem(pde, param, width, seed)}_overlap_item_k{k}.csv')


def snap_epochs_list():
    return [int(round(TOTAL_EPOCHS * i / (N_SNAPS - 1))) for i in range(N_SNAPS)]


# ══════════════════════════════════════════════════════════════════════════════
# Completion checks
# ══════════════════════════════════════════════════════════════════════════════
def train_done(pde, param, width, seed):
    od      = run_dir(pde, param, width, seed)
    last_ep = snap_epochs_list()[-1]
    return (os.path.exists(os.path.join(od, f'snap_e{last_ep:04d}.npz')) and
            os.path.exists(os.path.join(od, 'run_metrics.npz')) and
            os.path.exists(os.path.join(od, 'wang_alignment_trace.npz')))


def overlap_done(pde, param, width, seed):
    return all(os.path.exists(overlap_csv_path(pde, param, width, seed, k))
               for k in K_VALUES)


# ══════════════════════════════════════════════════════════════════════════════
# Subprocess runners
# ══════════════════════════════════════════════════════════════════════════════
def run_one_train(pde, param, width, seed, dry_run=False):
    cfg = PDE_CONFIGS[pde]
    cmd = [
        VENV_PYTHON, os.path.join(ROOT, 'run_paper_analysis.py'),
        '--pde', pde,
        '--param', str(float(param)),
        '--seed', str(seed),
        '--init', 'original',
        '--total-epochs', str(TOTAL_EPOCHS),
        '--n-snaps', str(N_SNAPS),
        '--num-res', str(NUM_RES),
        '--hidden-dim', str(width),
        '--num-layers', str(NUM_LAYERS),
        '--out-base', cfg['out_base'],
        '--skip-density4',
        '--light-snapshots',
        '--log-wang-alignment',
        '--keep-last-only',
    ]
    tag = f'[train {pde} p={param} w={width} s={seed}]'
    if dry_run:
        print(f'{tag} DRY-RUN: {" ".join(cmd)}', flush=True)
        return True
    print(f'{tag} START', flush=True)
    with IMPORT_LOCK:
        proc = subprocess.Popen(
            cmd, cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(IMPORT_HOLD_SECS)
    stdout, _ = proc.communicate()
    if proc.returncode != 0:
        print(f'{tag} FAILED (rc={proc.returncode})\n{stdout[-3000:]}', flush=True)
        return False
    print(f'{tag} DONE', flush=True)
    return True


def run_one_overlap(pde, param, width, seed, dry_run=False):
    cfg = PDE_CONFIGS[pde]
    cmd = [
        VENV_PYTHON, os.path.join(ROOT, 'compute_overlap_item.py'),
        '--pde', pde,
        '--param', str(float(param)),
        '--seed', str(seed),
        '--init', 'original',
        '--num-res', str(NUM_RES),
        '--hidden-dim', str(width),
        '--num-layers', str(NUM_LAYERS),
        '--out-base', cfg['out_base'],
        '--last-epoch-only',
        '--k', *[str(k) for k in K_VALUES],
    ]
    tag = f'[overlap {pde} p={param} w={width} s={seed}]'
    if dry_run:
        print(f'{tag} DRY-RUN: {" ".join(cmd)}', flush=True)
        return True
    print(f'{tag} START', flush=True)
    proc = subprocess.run(
        cmd, cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if proc.returncode != 0:
        print(f'{tag} FAILED (rc={proc.returncode})\n{proc.stdout[-3000:]}', flush=True)
        return False
    print(f'{tag} DONE', flush=True)
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Metric extraction
# ══════════════════════════════════════════════════════════════════════════════
def _load_overlap_csv(csv_path):
    if not os.path.exists(csv_path):
        return None
    try:
        with open(csv_path, newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None
        last = rows[-1]
        result = {}
        for (c1, c2) in PAIRS_ALL:
            key = f'pair_{c1}_{c2}'
            val = last.get(key)
            result[key] = float(val) if val not in (None, '') else np.nan
        return result
    except Exception as e:
        print(f'  [WARN] {csv_path}: {e}', flush=True)
        return None


def _load_wang_trace(od):
    nan4 = {k: np.nan for k in
            ['wang_intra_last', 'wang_intra_mean', 'wang_inter_last', 'wang_inter_mean']}
    p = os.path.join(od, 'wang_alignment_trace.npz')
    if not os.path.exists(p):
        return nan4
    try:
        z = np.load(p, allow_pickle=True)
        A_intra = np.asarray(z['A_intra'], dtype=np.float64)
        A_inter = np.asarray(z['A_inter'], dtype=np.float64)

        def _last(arr):
            fin = arr[np.isfinite(arr)]
            return float(fin[-1]) if len(fin) else np.nan

        def _mean(arr):
            fin = arr[np.isfinite(arr)]
            return float(np.mean(fin)) if len(fin) else np.nan

        return {
            'wang_intra_last': _last(A_intra),
            'wang_intra_mean': _mean(A_intra),
            'wang_inter_last': _last(A_inter),
            'wang_inter_mean': _mean(A_inter),
        }
    except Exception as e:
        print(f'  [WARN] wang trace {p}: {e}', flush=True)
        return nan4


def metrics_for_seed(pde, param, width, seed):
    od = run_dir(pde, param, width, seed)
    mf = os.path.join(od, 'run_metrics.npz')
    if not os.path.exists(mf):
        return None

    m = np.load(mf, allow_pickle=True)
    result = {
        'train_loss': float(m['train_loss_total']),
        'test_l2re':  float(m['test_l2_rel_error']),
    }
    for k in K_VALUES:
        ov = _load_overlap_csv(overlap_csv_path(pde, param, width, seed, k))
        if ov is None:
            return None
        all_vals = [ov[f'pair_{c1}_{c2}'] for (c1, c2) in PAIRS_ALL]
        bc_vals  = [ov[f'pair_{c1}_{c2}'] for (c1, c2) in PAIRS_BC]
        result[f'avg_ov_all_k{k}'] = float(np.nanmean(all_vals))
        result[f'avg_ov_bc_k{k}']  = float(np.nanmean(bc_vals))
        for (c1, c2) in PAIRS_ALL:
            result[f'pair_{c1}_{c2}_k{k}'] = ov[f'pair_{c1}_{c2}']
    result.update(_load_wang_trace(od))
    return result


def rebuild_results_table(pde):
    cfg    = PDE_CONFIGS[pde]
    params = cfg['params']
    rows   = []
    for param in params:
        for width in WIDTHS:
            seed_metrics = []
            for seed in SEEDS:
                m = metrics_for_seed(pde, param, width, seed)
                if m is not None:
                    seed_metrics.append(m)
            if not seed_metrics:
                continue
            agg = {'param': param, 'width': width, 'n_seeds': len(seed_metrics)}
            keys = list(seed_metrics[0].keys())
            for k in keys:
                vals = [sm[k] for sm in seed_metrics
                        if isinstance(sm.get(k), (int, float)) and np.isfinite(float(sm[k]))]
                agg[k] = float(np.mean(vals)) if vals else np.nan
            rows.append(agg)
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# CSV I/O
# ══════════════════════════════════════════════════════════════════════════════
def results_csv_path(pde):
    return os.path.join(PDE_CONFIGS[pde]['out_base'], 'phase_results.csv')


def write_results_csv(rows, pde):
    if not rows:
        print(f'[CSV:{pde}] No rows to write.', flush=True)
        return
    path = results_csv_path(pde)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    keys = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'[CSV:{pde}] Written → {path}', flush=True)


def load_results_csv(pde):
    path = results_csv_path(pde)
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            d = {}
            for k, v in row.items():
                try:
                    d[k] = float(v)
                except (ValueError, TypeError):
                    d[k] = v
            rows.append(d)
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# Phase plot (one per PDE)
# ══════════════════════════════════════════════════════════════════════════════
def _matrix(rows, metric, params):
    Z = np.full((len(params), len(WIDTHS)), np.nan)
    for row in rows:
        try:
            pi = params.index(int(float(row['param'])))
            wi = WIDTHS.index(int(float(row['width'])))
        except ValueError:
            continue
        v = row.get(metric, np.nan)
        try:
            fv = float(v)
            Z[pi, wi] = fv if np.isfinite(fv) else np.nan
        except (TypeError, ValueError):
            pass
    return Z


def plot_phase_figure(rows, pde, out_path):
    cfg    = PDE_CONFIGS[pde]
    params = cfg['params']
    plabel = cfg['label']

    base_panels = [
        ('train_loss',       'Train loss (final)'),
        ('test_l2re',        'Test L2 rel. error (final)'),
        ('wang_intra_last',  'Wang A_intra  (last epoch)'),
        ('wang_intra_mean',  'Wang A_intra  (traj. mean)'),
        ('wang_inter_last',  'Wang A_inter  (last epoch)'),
        ('wang_inter_mean',  'Wang A_inter  (traj. mean)'),
    ]
    ov_panels = []
    for k in K_VALUES:
        ov_panels.append((f'avg_ov_all_k{k}', f'Overlap all-6  k={k} (last)'))
        ov_panels.append((f'avg_ov_bc_k{k}',  f'Overlap pde-bc-ic  k={k} (last)'))

    panels = base_panels + ov_panels
    ncols  = 4
    nrows  = int(np.ceil(len(panels) / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.2, nrows * 3.6))
    axes = np.array(axes).flatten()

    for idx, (metric, title) in enumerate(panels):
        ax = axes[idx]
        Z  = _matrix(rows, metric, params)   # (n_params, n_widths)
        Zp = Z.T                              # (n_widths, n_params) → rows=width, cols=param
        Zm = ma.masked_invalid(Zp)

        vmin = float(np.nanmin(Zp)) if not np.all(np.isnan(Zp)) else 0.0
        vmax = float(np.nanmax(Zp)) if not np.all(np.isnan(Zp)) else 1.0
        if vmin == vmax:
            vmax = vmin + 1e-6

        is_wang  = metric.startswith('wang')
        is_error = ('loss' in metric or 'l2' in metric)
        cmap = 'RdBu_r' if is_wang else ('viridis_r' if is_error else 'viridis')

        im = ax.imshow(Zm, aspect='auto', origin='lower',
                       cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(params)))
        ax.set_xticklabels([str(p) for p in params])
        ax.set_yticks(range(len(WIDTHS)))
        ax.set_yticklabels([str(w) for w in WIDTHS])
        ax.set_xlabel(plabel, fontsize=9)
        ax.set_ylabel('hidden_dim', fontsize=9)
        ax.set_title(title, fontsize=8.5)
        plt.colorbar(im, ax=ax, pad=0.02)

        mid = (vmin + vmax) / 2
        for wi in range(len(WIDTHS)):
            for pi in range(len(params)):
                val = Zp[wi, pi]
                if np.isfinite(val):
                    ax.text(pi, wi, f'{val:.3f}', ha='center', va='center',
                            fontsize=6.5,
                            color='white' if (val > mid and not is_wang) else 'black')

    for idx in range(len(panels), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        f'{pde.capitalize()} — phase plot  {plabel}∈{params}  width∈{WIDTHS}  seeds={SEEDS}\n'
        f'(L-BFGS {TOTAL_EPOCHS} ep, light-snaps + Wang trace; overlap: last epoch)',
        fontsize=10, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'[PLOT:{pde}] Saved → {out_path}', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Per-PDE pipeline
# ══════════════════════════════════════════════════════════════════════════════
def run_pde_pipeline(pde, overlap_only=False, dry_run=False):
    cfg    = PDE_CONFIGS[pde]
    params = cfg['params']
    os.makedirs(cfg['out_base'], exist_ok=True)

    print(f'\n{"="*60}', flush=True)
    print(f'  PDE: {pde.upper()}  params={params}  widths={WIDTHS}  seeds={SEEDS}', flush=True)
    print(f'{"="*60}', flush=True)

    # ── Step 1: Train ──────────────────────────────────────────────────────────
    if not overlap_only:
        train_jobs = [
            (pde, param, width, seed)
            for param in params
            for width in WIDTHS
            for seed  in SEEDS
            if not train_done(pde, param, width, seed)
        ]
        if train_jobs:
            print(f'\n[TRAIN:{pde}] {len(train_jobs)} run(s) to train', flush=True)

            def _train_cell(param, width):
                for seed in SEEDS:
                    if not train_done(pde, param, width, seed):
                        run_one_train(pde, param, width, seed, dry_run=dry_run)

            with ThreadPoolExecutor(max_workers=6) as pool:
                futs = {
                    pool.submit(_train_cell, param, width): (param, width)
                    for param in params for width in WIDTHS
                }
                for fut in as_completed(futs):
                    p, w = futs[fut]
                    try:
                        fut.result()
                    except Exception as e:
                        print(f'  [ERR] p={p} w={w}: {e}', flush=True)
        else:
            print(f'[TRAIN:{pde}] All runs already done.', flush=True)

    # ── Step 2: Overlap ────────────────────────────────────────────────────────
    ov_jobs = [
        (pde, param, width, seed)
        for param in params
        for width in WIDTHS
        for seed  in SEEDS
        if train_done(pde, param, width, seed) and not overlap_done(pde, param, width, seed)
    ]
    if ov_jobs:
        print(f'\n[OVERLAP:{pde}] {len(ov_jobs)} run(s) to process', flush=True)
        with ThreadPoolExecutor(max_workers=6) as pool:
            futs = {
                pool.submit(run_one_overlap, pd, pm, w, s, dry_run): (pm, w, s)
                for (pd, pm, w, s) in ov_jobs
            }
            for fut in as_completed(futs):
                pm, w, s = futs[fut]
                try:
                    fut.result()
                except Exception as e:
                    print(f'  [ERR] p={pm} w={w} s={s}: {e}', flush=True)
    else:
        print(f'[OVERLAP:{pde}] All CSVs already present.', flush=True)

    # ── Step 3: Aggregate + Plot ───────────────────────────────────────────────
    if not dry_run:
        print(f'\n[AGGREGATE:{pde}] rebuilding results table…', flush=True)
        rows = rebuild_results_table(pde)
        write_results_csv(rows, pde)
        print(f'  {len(rows)} cells with complete data.', flush=True)
        for ext in ('pdf', 'png'):
            plot_phase_figure(rows, pde,
                              os.path.join(cfg['out_base'], f'phase_plot.{ext}'))


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
ALL_PDES = ['convection', 'reaction', 'wave']


def main():
    parser = argparse.ArgumentParser(
        description='3-PDE phase experiment (convection / reaction / wave)',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__)
    parser.add_argument('--pde', choices=ALL_PDES + ['all'], default='all',
                        help='Which PDE to run (default: all, sequential)')
    parser.add_argument('--plot-only',      action='store_true',
                        help='Reload CSVs and replot only')
    parser.add_argument('--aggregate-only', action='store_true',
                        help='Rebuild CSVs from disk data, then replot')
    parser.add_argument('--overlap-only',   action='store_true',
                        help='Run missing overlap CSVs only, then aggregate+plot')
    parser.add_argument('--dry-run',        action='store_true',
                        help='Print subprocess commands without executing')
    args = parser.parse_args()

    pdes_to_run = ALL_PDES if args.pde == 'all' else [args.pde]

    for pde in pdes_to_run:
        cfg = PDE_CONFIGS[pde]

        if args.plot_only:
            rows = load_results_csv(pde)
            if not rows:
                print(f'[ERR:{pde}] No CSV at {results_csv_path(pde)}', flush=True)
                continue
            for ext in ('pdf', 'png'):
                plot_phase_figure(rows, pde,
                                  os.path.join(cfg['out_base'], f'phase_plot.{ext}'))

        elif args.aggregate_only:
            rows = rebuild_results_table(pde)
            write_results_csv(rows, pde)
            for ext in ('pdf', 'png'):
                plot_phase_figure(rows, pde,
                                  os.path.join(cfg['out_base'], f'phase_plot.{ext}'))

        elif args.overlap_only:
            run_pde_pipeline(pde, overlap_only=True, dry_run=args.dry_run)
            rows = rebuild_results_table(pde)
            write_results_csv(rows, pde)
            for ext in ('pdf', 'png'):
                plot_phase_figure(rows, pde,
                                  os.path.join(cfg['out_base'], f'phase_plot.{ext}'))

        else:
            run_pde_pipeline(pde, overlap_only=False, dry_run=args.dry_run)

    print('\n[ALL DONE]', flush=True)


if __name__ == '__main__':
    main()
