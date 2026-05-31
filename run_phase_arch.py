#!/usr/bin/env python3
"""
run_phase_arch.py
=================
Phase plot experiments studying the effect of model width and depth.

Two modes (--mode):
  width : sweep hidden_dim ∈ {4, 16, 64, 128, 256, 512}, fixed num_layers=4
  depth : sweep num_layers ∈ {2, 4, 8, 16},              fixed hidden_dim=64

Fixed settings:
  β ∈ {30, 50}, num_res=10000, seeds=[0,1,2] (sequential per cell),
  500 L-BFGS epochs, 101 snapshots (every 5 ep), k=[20,40,60,80,100]

Metrics collected per run:
  - train_loss_total      (final epoch, from run_metrics.npz)
  - test_l2_rel_error     (from run_metrics.npz)
  - avg_ov_k{k}          : mean of 6 pair overlaps on the **final** model only (CSV)
  - pair_{c1}_{c2}_k{k}  : same, per pair (compute_overlap_item --last-epoch-only)

Phase plots:
  x-axis = β, y-axis = width or depth
  Panels: train_loss, test_error, avg_overlap per k

CLI
---
  python run_phase_arch.py --mode width              # full pipeline
  python run_phase_arch.py --mode depth
  python run_phase_arch.py --mode width --plot-only  # reload CSV and plot
  python run_phase_arch.py --mode width --aggregate-only
  python run_phase_arch.py --mode width --overlap-only  # run missing overlap CSVs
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

BETAS       = [30, 50]
NUM_RES     = 10000
SEEDS       = [0, 1, 2]
K_VALUES    = [20, 40, 60, 80, 100]
TOTAL_EPOCHS = 500
N_SNAPS      = 101          # snapshots every 5 epochs (0,5,10,...,500)

# Arch sweep axes
WIDTH_ARCH_VALUES  = [4, 16, 64, 128, 256, 512]   # hidden_dim values
DEPTH_ARCH_VALUES  = [2, 4, 8, 16]                # num_layers values
FIXED_NUM_LAYERS   = 4                             # fixed for width experiment
FIXED_HIDDEN_DIM   = 64                            # fixed for depth experiment

# Output directories
OUT_BASE_WIDTH  = os.path.join(ROOT, 'output', 'arch_width')
OUT_BASE_DEPTH  = os.path.join(ROOT, 'output', 'arch_depth')
# compute_overlap_item.py writes to output/overlap_item_{k}/ (standard location)
OVERLAP_OUT_BASE = os.path.join(ROOT, 'output', 'overlap_item_{k}')

# Serialise torch-import phase to avoid OSError in parallel subprocesses
IMPORT_LOCK      = threading.Lock()
IMPORT_HOLD_SECS = 14   # seconds to hold lock while subprocess bootstraps

# ══════════════════════════════════════════════════════════════════════════════
# Path helpers
# ══════════════════════════════════════════════════════════════════════════════
def _arch_str(mode, arch_val):
    """Returns e.g. '_w64_d4' or '_w64_d8'."""
    if mode == 'width':
        return f'_w{arch_val}_d{FIXED_NUM_LAYERS}'
    else:
        return f'_w{FIXED_HIDDEN_DIM}_d{arch_val}'


def run_dir(mode, beta, arch_val, seed):
    base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
    arch = _arch_str(mode, arch_val)
    return os.path.join(
        base,
        f'convection_beta_{float(beta)}_nf{NUM_RES}{arch}_seed{seed}_original')


def stem(mode, beta, arch_val, seed):
    arch = _arch_str(mode, arch_val)
    return f'convection_beta{float(beta):.0f}_nf{NUM_RES}{arch}_seed{seed}_original'


def overlap_csv_path(mode, beta, arch_val, seed, k):
    out_dir = OVERLAP_OUT_BASE.format(k=k)
    return os.path.join(out_dir,
                        f'{stem(mode, beta, arch_val, seed)}_overlap_item_k{k}.csv')


# ══════════════════════════════════════════════════════════════════════════════
# Completion checks
# ══════════════════════════════════════════════════════════════════════════════
def snap_epochs():
    return [int(round(TOTAL_EPOCHS * i / (N_SNAPS - 1))) for i in range(N_SNAPS)]


def train_done(mode, beta, arch_val, seed):
    od = run_dir(mode, beta, arch_val, seed)
    # With --keep-last-only, only the final snap remains; overlap uses that only.
    last_ep = snap_epochs()[-1]
    last_snap = os.path.join(od, f'snap_e{last_ep:04d}.npz')
    metrics   = os.path.join(od, 'run_metrics.npz')
    return os.path.exists(last_snap) and os.path.exists(metrics)


def overlap_done(mode, beta, arch_val, seed):
    return all(
        os.path.exists(overlap_csv_path(mode, beta, arch_val, seed, k))
        for k in K_VALUES)


# ══════════════════════════════════════════════════════════════════════════════
# Subprocess runners
# ══════════════════════════════════════════════════════════════════════════════
def run_one_train(mode, beta, arch_val, seed):
    base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
    hd  = arch_val          if mode == 'width' else FIXED_HIDDEN_DIM
    nl  = FIXED_NUM_LAYERS  if mode == 'width' else arch_val

    cmd = [
        VENV_PYTHON, os.path.join(ROOT, 'run_paper_analysis.py'),
        '--pde', 'convection',
        '--param', str(float(beta)),
        '--seed', str(seed),
        '--init', 'original',
        '--total-epochs', str(TOTAL_EPOCHS),
        '--n-snaps', str(N_SNAPS),
        '--num-res', str(NUM_RES),
        '--hidden-dim', str(hd),
        '--num-layers', str(nl),
        '--out-base', base,
        '--skip-density4',
        '--keep-last-only',
    ]
    tag = f'[train β={beta} arch={arch_val} seed={seed}]'
    print(f'{tag} START', flush=True)

    with IMPORT_LOCK:
        proc = subprocess.Popen(
            cmd, cwd=ROOT,
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        time.sleep(IMPORT_HOLD_SECS)

    stdout, _ = proc.communicate()
    if proc.returncode != 0:
        print(f'{tag} FAILED (rc={proc.returncode})\n{stdout[-2000:]}', flush=True)
        return False
    print(f'{tag} DONE', flush=True)
    return True


def run_one_overlap(mode, beta, arch_val, seed):
    base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
    hd   = arch_val          if mode == 'width' else FIXED_HIDDEN_DIM
    nl   = FIXED_NUM_LAYERS  if mode == 'width' else arch_val

    cmd = [
        VENV_PYTHON, os.path.join(ROOT, 'compute_overlap_item.py'),
        '--pde', 'convection',
        '--param', str(float(beta)),
        '--seed', str(seed),
        '--init', 'original',
        '--num-res', str(NUM_RES),
        '--hidden-dim', str(hd),
        '--num-layers', str(nl),
        '--out-base', base,
        '--last-epoch-only',
        '--k', *[str(k) for k in K_VALUES],
    ]

    tag = f'[overlap β={beta} arch={arch_val} seed={seed}]'
    print(f'{tag} START', flush=True)

    proc = subprocess.run(
        cmd, cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
        text=True)

    if proc.returncode != 0:
        print(f'{tag} FAILED (rc={proc.returncode})\n{proc.stdout[-2000:]}', flush=True)
        return False
    print(f'{tag} DONE', flush=True)
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Metric extraction
# ══════════════════════════════════════════════════════════════════════════════
PAIRS = [('total', 'pde'), ('total', 'bc'), ('total', 'ic'),
         ('pde', 'bc'),    ('pde', 'ic'),   ('bc', 'ic')]


def overlap_at_last_epoch(csv_path):
    """
    Load overlap CSV, find the LAST epoch row, return dict:
      pair_{c1}_{c2} -> float for each of the 6 pairs
    Returns None if file is missing or malformed.
    """
    if not os.path.exists(csv_path):
        return None
    try:
        with open(csv_path, newline='') as f:
            rows = list(csv.DictReader(f))
        if not rows:
            return None
        last = rows[-1]
        result = {}
        for (c1, c2) in PAIRS:
            key = f'pair_{c1}_{c2}'
            val = last.get(key, None)
            result[key] = float(val) if val is not None and val != '' else np.nan
        return result
    except Exception as e:
        print(f'  [WARN] reading {csv_path}: {e}', flush=True)
        return None


def metrics_for_seed(mode, beta, arch_val, seed):
    """
    Collect all metrics for one (beta, arch_val, seed) run.
    Returns dict or None if any required data is missing.
    """
    od = run_dir(mode, beta, arch_val, seed)
    metrics_file = os.path.join(od, 'run_metrics.npz')
    if not os.path.exists(metrics_file):
        return None

    m = np.load(metrics_file, allow_pickle=True)
    result = {
        'train_loss':     float(m['train_loss_total']),
        'test_l2re':      float(m['test_l2_rel_error']),
    }

    for k in K_VALUES:
        csv_path = overlap_csv_path(mode, beta, arch_val, seed, k)
        ov = overlap_at_last_epoch(csv_path)
        if ov is None:
            return None
        pair_vals = [ov[f'pair_{c1}_{c2}'] for (c1, c2) in PAIRS]
        result[f'avg_ov_k{k}']   = float(np.nanmean(pair_vals))
        result[f'std_ov_k{k}']   = float(np.nanstd(pair_vals))
        for (c1, c2) in PAIRS:
            result[f'pair_{c1}_{c2}_k{k}'] = ov[f'pair_{c1}_{c2}']

    return result


def rebuild_results_table(mode):
    """
    Collect metrics for all (beta, arch_val) cells, average over seeds.
    Returns list of dicts: [{'beta':..., 'arch_val':..., 'train_loss':..., ...}]
    """
    arch_values = WIDTH_ARCH_VALUES if mode == 'width' else DEPTH_ARCH_VALUES
    rows = []
    for beta in BETAS:
        for arch_val in arch_values:
            seed_metrics = []
            for seed in SEEDS:
                m = metrics_for_seed(mode, beta, arch_val, seed)
                if m is not None:
                    seed_metrics.append(m)

            if not seed_metrics:
                continue

            agg = {'beta': beta, 'arch_val': arch_val,
                   'n_seeds': len(seed_metrics)}
            keys = [k for k in seed_metrics[0] if k not in ('beta', 'arch_val', 'n_seeds')]
            for k in keys:
                vals = [sm[k] for sm in seed_metrics if not np.isnan(sm.get(k, np.nan))]
                agg[k] = float(np.mean(vals)) if vals else np.nan
            rows.append(agg)
    return rows


# ══════════════════════════════════════════════════════════════════════════════
# CSV I/O
# ══════════════════════════════════════════════════════════════════════════════
def results_csv_path(mode):
    base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
    return os.path.join(base, f'phase_results_{mode}.csv')


def write_results_csv(rows, mode):
    if not rows:
        print('[CSV] No rows to write.', flush=True)
        return
    base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
    os.makedirs(base, exist_ok=True)
    path = results_csv_path(mode)
    keys = list(rows[0].keys())
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)
    print(f'[CSV] Written → {path}', flush=True)


def load_results_csv(mode):
    path = results_csv_path(mode)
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
# Phase plot
# ══════════════════════════════════════════════════════════════════════════════
def _matrix(rows, metric, betas, arch_values):
    """Build (n_beta, n_arch) array for `metric`, NaN where data is missing."""
    Z = np.full((len(betas), len(arch_values)), np.nan)
    for row in rows:
        bi = betas.index(int(row['beta']))        if int(row['beta']) in betas        else None
        ai = arch_values.index(int(row['arch_val'])) if int(row['arch_val']) in arch_values else None
        if bi is None or ai is None:
            continue
        Z[bi, ai] = row.get(metric, np.nan)
    return Z


def plot_phase_figure(rows, mode, out_path):
    arch_values = WIDTH_ARCH_VALUES if mode == 'width' else DEPTH_ARCH_VALUES
    y_label = 'hidden_dim (width)' if mode == 'width' else 'num_layers (depth)'

    # Panels: train_loss, test_error, avg_ov for each k
    metrics = ['train_loss', 'test_l2re'] + [f'avg_ov_k{k}' for k in K_VALUES]
    titles  = (['Training loss', 'Test L2 rel. error'] +
                [f'Avg overlap  k={k}' for k in K_VALUES])

    ncols  = 4
    nrows  = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                             figsize=(ncols * 4, nrows * 3.5))
    axes = np.array(axes).flatten()

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx]
        Z = _matrix(rows, metric, BETAS, arch_values)
        # x-axis = β (cols), y-axis = arch (rows) → transpose
        Zp = Z.T                              # (n_arch, n_beta)
        Zm = ma.masked_invalid(Zp)

        im = ax.imshow(Zm, aspect='auto', origin='lower',
                       cmap='viridis_r',
                       vmin=float(np.nanmin(Zp)) if not np.all(np.isnan(Zp)) else 0,
                       vmax=float(np.nanmax(Zp)) if not np.all(np.isnan(Zp)) else 1)
        ax.set_xticks(range(len(BETAS)))
        ax.set_xticklabels([str(b) for b in BETAS])
        ax.set_yticks(range(len(arch_values)))
        ax.set_yticklabels([str(v) for v in arch_values])
        ax.set_xlabel('β')
        ax.set_ylabel(y_label)
        ax.set_title(title, fontsize=10)
        plt.colorbar(im, ax=ax, pad=0.02)

        # Annotate cells with values
        for ai, av in enumerate(arch_values):
            for bi, b in enumerate(BETAS):
                val = Zp[ai, bi]
                if not np.isnan(val):
                    ax.text(bi, ai, f'{val:.3f}', ha='center', va='center',
                            fontsize=7,
                            color='white' if val > (np.nanmin(Zp) + np.nanmax(Zp)) / 2 else 'black')

    # Hide unused axes
    for idx in range(len(metrics), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(f'Phase plot — {mode} sweep  (β∈{BETAS}, num_res={NUM_RES}, seeds={SEEDS})',
                 fontsize=12, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'[PLOT] Saved → {out_path}', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline runner
# ══════════════════════════════════════════════════════════════════════════════
def run_pipeline(mode, overlap_only=False):
    arch_values = WIDTH_ARCH_VALUES if mode == 'width' else DEPTH_ARCH_VALUES
    base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
    os.makedirs(base, exist_ok=True)

    # ── Step 1: Train missing runs (sequential per seed within each cell) ─────
    if not overlap_only:
        train_jobs = [
            (mode, beta, arch_val, seed)
            for beta in BETAS
            for arch_val in arch_values
            for seed in SEEDS
            if not train_done(mode, beta, arch_val, seed)
        ]
        if train_jobs:
            print(f'\n[TRAIN] {len(train_jobs)} run(s) to train', flush=True)
            # Parallelise across (beta, arch) cells but sequential within seeds
            # Group by (beta, arch) and flatten in seed-order
            def _train_cell(beta, arch_val):
                for seed in SEEDS:
                    if not train_done(mode, beta, arch_val, seed):
                        run_one_train(mode, beta, arch_val, seed)

            with ThreadPoolExecutor(max_workers=4) as pool:
                futs = {
                    pool.submit(_train_cell, beta, arch_val): (beta, arch_val)
                    for beta in BETAS for arch_val in arch_values
                }
                for fut in as_completed(futs):
                    beta, arch_val = futs[fut]
                    try:
                        fut.result()
                    except Exception as e:
                        print(f'  [ERR] β={beta} arch={arch_val}: {e}', flush=True)
        else:
            print('[TRAIN] All runs already complete.', flush=True)

    # ── Step 2: Compute overlap CSVs ──────────────────────────────────────────
    overlap_jobs = [
        (mode, beta, arch_val, seed)
        for beta in BETAS
        for arch_val in arch_values
        for seed in SEEDS
        if train_done(mode, beta, arch_val, seed)
        and not overlap_done(mode, beta, arch_val, seed)
    ]
    if overlap_jobs:
        print(f'\n[OVERLAP] {len(overlap_jobs)} run(s) to process', flush=True)
        with ThreadPoolExecutor(max_workers=2) as pool:
            futs = {
                pool.submit(run_one_overlap, mode, b, av, s): (b, av, s)
                for (_, b, av, s) in overlap_jobs
            }
            for fut in as_completed(futs):
                b, av, s = futs[fut]
                try:
                    fut.result()
                except Exception as e:
                    print(f'  [ERR] β={b} arch={av} seed={s}: {e}', flush=True)
    else:
        print('[OVERLAP] All CSVs already present.', flush=True)

    # ── Step 3: Aggregate ─────────────────────────────────────────────────────
    print('\n[AGGREGATE] rebuilding results table...', flush=True)
    rows = rebuild_results_table(mode)
    write_results_csv(rows, mode)
    print(f'  {len(rows)} cells with complete data.', flush=True)

    # ── Step 4: Plot ──────────────────────────────────────────────────────────
    out_path = os.path.join(base, f'phase_plot_{mode}.pdf')
    plot_phase_figure(rows, mode, out_path)
    png_path = out_path.replace('.pdf', '.png')
    plot_phase_figure(rows, mode, png_path)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(description='Arch phase plot pipeline')
    parser.add_argument('--mode', choices=['width', 'depth'], required=True,
                        help='Sweep mode: width (vary hidden_dim) or depth (vary num_layers)')
    parser.add_argument('--plot-only', action='store_true',
                        help='Load phase_results CSV and replot')
    parser.add_argument('--aggregate-only', action='store_true',
                        help='Rebuild CSV from disk data, then plot')
    parser.add_argument('--overlap-only', action='store_true',
                        help='Run missing overlap CSVs (for runs where training is done), then aggregate+plot')
    args = parser.parse_args()

    mode = args.mode

    if args.plot_only:
        rows = load_results_csv(mode)
        if not rows:
            print(f'[ERR] No CSV found: {results_csv_path(mode)}', flush=True)
            sys.exit(1)
        base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
        out_path = os.path.join(base, f'phase_plot_{mode}.pdf')
        plot_phase_figure(rows, mode, out_path)
        plot_phase_figure(rows, mode, out_path.replace('.pdf', '.png'))

    elif args.aggregate_only:
        rows = rebuild_results_table(mode)
        write_results_csv(rows, mode)
        base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
        out_path = os.path.join(base, f'phase_plot_{mode}.pdf')
        plot_phase_figure(rows, mode, out_path)
        plot_phase_figure(rows, mode, out_path.replace('.pdf', '.png'))

    elif args.overlap_only:
        run_pipeline(mode, overlap_only=True)

    else:
        run_pipeline(mode, overlap_only=False)


if __name__ == '__main__':
    main()
