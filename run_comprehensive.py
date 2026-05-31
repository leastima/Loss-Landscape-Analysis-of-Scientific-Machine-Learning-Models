#!/usr/bin/env python3
"""
run_comprehensive.py
====================
Comprehensive experiment sweeping β, model width AND depth jointly to study
the relationship between performance (test L2 error) and Hessian subspace
overlap.

Grid:
  β          ∈ {10, 20, 30, 40, 50, 60}
  width (d=4): hidden_dim ∈ {4, 16, 32, 64, 128, 256, 512}
  depth (w=64): num_layers ∈ {2, 4, 6, 8, 12, 16}
  seeds       = [0, 1, 2, 3, 4]

Output directories reuse arch_width / arch_depth so existing runs (β=30,50
seeds 0-2) are automatically detected as done and skipped.

Key output:
  output/arch_width/phase_results_width_comprehensive.csv
  output/arch_depth/phase_results_depth_comprehensive.csv
  output/comprehensive_scatter.pdf / .png
    — scatter plot of (test_l2re, avg_ov_k80) for every (β, arch, seed) triple,
      coloured by β and shaped by experiment (width vs depth).

CLI
---
  python run_comprehensive.py            # full pipeline (train + overlap + plot)
  python run_comprehensive.py --plot-only
  python run_comprehensive.py --aggregate-only
  python run_comprehensive.py --overlap-only
  python run_comprehensive.py --mode width    # only width experiment
  python run_comprehensive.py --mode depth    # only depth experiment
"""

import argparse
import csv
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
import matplotlib.cm as cm
import numpy as np
import numpy.ma as ma

warnings.filterwarnings('ignore')

# ══════════════════════════════════════════════════════════════════════════════
# Configuration
# ══════════════════════════════════════════════════════════════════════════════
ROOT        = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(ROOT, '.venv', 'bin', 'python3')

BETAS        = [10, 20, 30, 40, 50, 60]
NUM_RES      = 10000
SEEDS        = [0, 1, 2, 3, 4]
K_VALUES     = [20, 40, 60, 80, 100]
TOTAL_EPOCHS = 500
N_SNAPS      = 101

WIDTH_VALS       = [4, 16, 32, 64, 128, 256, 512]
DEPTH_VALS       = [2, 4, 6, 8, 12, 16]
FIXED_NUM_LAYERS = 4
FIXED_HIDDEN_DIM = 64

OUT_BASE_WIDTH  = os.path.join(ROOT, 'output', 'arch_width')
OUT_BASE_DEPTH  = os.path.join(ROOT, 'output', 'arch_depth')
OVERLAP_OUT_BASE = os.path.join(ROOT, 'output', 'overlap_item_{k}')

IMPORT_LOCK      = threading.Lock()
IMPORT_HOLD_SECS = 14

PAIRS = [('total', 'pde'), ('total', 'bc'), ('total', 'ic'),
         ('pde',   'bc'),  ('pde',  'ic'),  ('bc',   'ic')]

# ══════════════════════════════════════════════════════════════════════════════
# Path helpers  (same naming as run_phase_arch.py → existing runs reused)
# ══════════════════════════════════════════════════════════════════════════════
def _arch_str(mode, arch_val):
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
    od       = run_dir(mode, beta, arch_val, seed)
    last_ep  = snap_epochs()[-1]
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
    hd   = arch_val          if mode == 'width' else FIXED_HIDDEN_DIM
    nl   = FIXED_NUM_LAYERS  if mode == 'width' else arch_val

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
    tag = f'[train β={beta} {mode}={arch_val} seed={seed}]'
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
        '--k', *[str(k) for k in K_VALUES],
    ]
    tag = f'[overlap β={beta} {mode}={arch_val} seed={seed}]'
    print(f'{tag} START', flush=True)

    proc = subprocess.run(
        cmd, cwd=ROOT,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

    if proc.returncode != 0:
        print(f'{tag} FAILED (rc={proc.returncode})\n{proc.stdout[-2000:]}', flush=True)
        return False
    print(f'{tag} DONE', flush=True)
    return True


# ══════════════════════════════════════════════════════════════════════════════
# Metric extraction
# ══════════════════════════════════════════════════════════════════════════════
def overlap_at_last_epoch(csv_path):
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
    od = run_dir(mode, beta, arch_val, seed)
    metrics_file = os.path.join(od, 'run_metrics.npz')
    if not os.path.exists(metrics_file):
        return None

    m = np.load(metrics_file, allow_pickle=True)
    result = {
        'train_loss': float(m['train_loss_total']),
        'test_l2re':  float(m['test_l2_rel_error']),
    }

    for k in K_VALUES:
        csv_path = overlap_csv_path(mode, beta, arch_val, seed, k)
        ov = overlap_at_last_epoch(csv_path)
        if ov is None:
            return None
        pair_vals = [ov[f'pair_{c1}_{c2}'] for (c1, c2) in PAIRS]
        result[f'avg_ov_k{k}'] = float(np.nanmean(pair_vals))
        result[f'std_ov_k{k}'] = float(np.nanstd(pair_vals))
        for (c1, c2) in PAIRS:
            result[f'pair_{c1}_{c2}_k{k}'] = ov[f'pair_{c1}_{c2}']

    return result


def collect_all_seed_rows(mode):
    """Return one row per (beta, arch_val, seed) — no averaging yet."""
    arch_values = WIDTH_VALS if mode == 'width' else DEPTH_VALS
    rows = []
    for beta in BETAS:
        for arch_val in arch_values:
            for seed in SEEDS:
                m = metrics_for_seed(mode, beta, arch_val, seed)
                if m is not None:
                    rows.append({
                        'mode': mode,
                        'beta': beta,
                        'arch_val': arch_val,
                        'seed': seed,
                        **m,
                    })
    return rows


def rebuild_results_table(mode):
    """Average over seeds for phase plots."""
    arch_values = WIDTH_VALS if mode == 'width' else DEPTH_VALS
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
            agg = {'beta': beta, 'arch_val': arch_val, 'n_seeds': len(seed_metrics)}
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
    return os.path.join(base, f'phase_results_{mode}_comprehensive.csv')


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
# Phase plot (β × arch heatmap, same as run_phase_arch.py)
# ══════════════════════════════════════════════════════════════════════════════
def _matrix(rows, metric, betas, arch_values):
    Z = np.full((len(betas), len(arch_values)), np.nan)
    for row in rows:
        try:
            bi = betas.index(int(float(row['beta'])))
            ai = arch_values.index(int(float(row['arch_val'])))
        except ValueError:
            continue
        Z[bi, ai] = row.get(metric, np.nan)
    return Z


def plot_phase_figure(rows, mode, out_path):
    arch_values = WIDTH_VALS if mode == 'width' else DEPTH_VALS
    y_label = 'hidden_dim (width)' if mode == 'width' else 'num_layers (depth)'

    metrics = ['train_loss', 'test_l2re'] + [f'avg_ov_k{k}' for k in K_VALUES]
    titles  = (['Training loss', 'Test L2 rel. error'] +
                [f'Avg overlap  k={k}' for k in K_VALUES])

    ncols = 4
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(ncols * 4, nrows * 3.5))
    axes = np.array(axes).flatten()

    for idx, (metric, title) in enumerate(zip(metrics, titles)):
        ax = axes[idx]
        Z  = _matrix(rows, metric, BETAS, arch_values)
        Zp = Z.T
        Zm = ma.masked_invalid(Zp)

        vmin = float(np.nanmin(Zp)) if not np.all(np.isnan(Zp)) else 0
        vmax = float(np.nanmax(Zp)) if not np.all(np.isnan(Zp)) else 1
        im = ax.imshow(Zm, aspect='auto', origin='lower',
                       cmap='viridis_r', vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(BETAS)))
        ax.set_xticklabels([str(b) for b in BETAS])
        ax.set_yticks(range(len(arch_values)))
        ax.set_yticklabels([str(v) for v in arch_values])
        ax.set_xlabel('β'); ax.set_ylabel(y_label)
        ax.set_title(title, fontsize=10)
        plt.colorbar(im, ax=ax, pad=0.02)

        for ai, _ in enumerate(arch_values):
            for bi, _ in enumerate(BETAS):
                val = Zp[ai, bi]
                if not np.isnan(val):
                    ax.text(bi, ai, f'{val:.3f}', ha='center', va='center',
                            fontsize=6,
                            color='white' if val > (vmin + vmax) / 2 else 'black')

    for idx in range(len(metrics), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        f'Phase plot — {mode}  β∈{BETAS}  num_res={NUM_RES}  seeds={SEEDS}',
        fontsize=11, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'[PLOT] Saved → {out_path}', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Scatter plot: test_l2re vs avg_ov_k{k}
# ══════════════════════════════════════════════════════════════════════════════
def plot_scatter(width_rows, depth_rows, out_path, k_scatter=80):
    """
    Scatter of (test_l2re, avg_ov_k{k}) per individual seed-run.
    Colour = β, marker = mode (width circle / depth triangle).
    Also shows per-(beta,arch) mean as larger symbol.
    """
    all_rows = width_rows + depth_rows
    if not all_rows:
        print('[SCATTER] No data.', flush=True)
        return

    beta_set  = sorted(set(int(r['beta'])     for r in all_rows))
    cmap      = cm.get_cmap('plasma', len(beta_set))
    beta_color = {b: cmap(i) for i, b in enumerate(beta_set)}

    marker_map = {'width': 'o', 'depth': '^'}

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))

    for ax_idx, (ax, log_x) in enumerate(zip(axes, [False, True])):
        for row in all_rows:
            beta  = int(row['beta'])
            mode  = row['mode']
            x     = row['test_l2re']
            y     = row.get(f'avg_ov_k{k_scatter}', np.nan)
            if np.isnan(x) or np.isnan(y):
                continue
            ax.scatter(x, y,
                       color=beta_color[beta],
                       marker=marker_map[mode],
                       s=30, alpha=0.55, linewidths=0)

        ax.set_ylabel(f'avg_ov_k{k_scatter}', fontsize=10)
        ax.set_xlabel('Test L2 relative error' + (' (log)' if log_x else ''),
                      fontsize=10)
        if log_x:
            ax.set_xscale('log')
        ax.set_ylim(0, 1.05)
        ax.grid(True, alpha=0.3)
        ax.set_title(f'k={k_scatter}  {"log-x" if log_x else "linear-x"}', fontsize=10)

    # Legend: β colours
    from matplotlib.lines import Line2D
    handles  = [Line2D([0],[0], marker='s', color='w',
                        markerfacecolor=beta_color[b], markersize=9,
                        label=f'β={b}') for b in beta_set]
    handles += [Line2D([0],[0], marker='o', color='gray', markersize=8,
                        linestyle='', label='width exp'),
                Line2D([0],[0], marker='^', color='gray', markersize=8,
                        linestyle='', label='depth exp')]
    axes[1].legend(handles=handles, fontsize=8, loc='upper left',
                   bbox_to_anchor=(1.01, 1))

    fig.suptitle(
        f'Test error vs Hessian overlap (k={k_scatter})\n'
        f'each point = one seed-run  |  β∈{BETAS}  seeds={SEEDS}',
        fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'[SCATTER] Saved → {out_path}', flush=True)


def plot_scatter_all_k(width_rows, depth_rows, out_base):
    """One scatter panel per k value, arranged in a grid."""
    all_rows = width_rows + depth_rows
    if not all_rows:
        return

    beta_set   = sorted(set(int(r['beta'])  for r in all_rows))
    cmap       = cm.get_cmap('plasma', len(beta_set))
    beta_color = {b: cmap(i) for i, b in enumerate(beta_set)}
    marker_map = {'width': 'o', 'depth': '^'}

    fig, axes = plt.subplots(1, len(K_VALUES), figsize=(4 * len(K_VALUES), 4.5))

    for ax, k in zip(axes, K_VALUES):
        for row in all_rows:
            beta = int(row['beta'])
            mode = row['mode']
            x    = row['test_l2re']
            y    = row.get(f'avg_ov_k{k}', np.nan)
            if np.isnan(x) or np.isnan(y):
                continue
            ax.scatter(x, y, color=beta_color[beta],
                       marker=marker_map[mode],
                       s=25, alpha=0.55, linewidths=0)
        ax.set_xscale('log')
        ax.set_ylim(0, 1.05)
        ax.set_xlabel('Test L2 error (log)', fontsize=9)
        ax.set_ylabel(f'avg_ov_k{k}', fontsize=9)
        ax.set_title(f'k={k}', fontsize=10)
        ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D
    handles  = [Line2D([0],[0], marker='s', color='w',
                        markerfacecolor=beta_color[b], markersize=8,
                        label=f'β={b}') for b in beta_set]
    handles += [Line2D([0],[0], marker='o', color='gray', markersize=7,
                        linestyle='', label='width'),
                Line2D([0],[0], marker='^', color='gray', markersize=7,
                        linestyle='', label='depth')]
    axes[-1].legend(handles=handles, fontsize=7, loc='upper left',
                    bbox_to_anchor=(1.01, 1))

    fig.suptitle('Test error vs Hessian overlap across all k values', fontsize=11)
    plt.tight_layout()
    for ext in ('pdf', 'png'):
        p = f'{out_base}_all_k.{ext}'
        fig.savefig(p, bbox_inches='tight', dpi=150)
        print(f'[SCATTER] Saved → {p}', flush=True)
    plt.close(fig)


# ══════════════════════════════════════════════════════════════════════════════
# Pipeline runner for one mode
# ══════════════════════════════════════════════════════════════════════════════
def run_pipeline(mode, overlap_only=False):
    arch_values = WIDTH_VALS if mode == 'width' else DEPTH_VALS
    base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
    os.makedirs(base, exist_ok=True)

    # ── Step 1: Train missing runs ─────────────────────────────────────────
    if not overlap_only:
        train_jobs = [
            (mode, beta, arch_val, seed)
            for beta in BETAS
            for arch_val in arch_values
            for seed in SEEDS
            if not train_done(mode, beta, arch_val, seed)
        ]
        if train_jobs:
            print(f'\n[TRAIN] {len(train_jobs)} run(s) to train for mode={mode}',
                  flush=True)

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
            print(f'[TRAIN] All {mode} runs already complete.', flush=True)

    # ── Step 2: Compute overlap CSVs ─────────────────────────────────────
    overlap_jobs = [
        (mode, beta, arch_val, seed)
        for beta in BETAS
        for arch_val in arch_values
        for seed in SEEDS
        if train_done(mode, beta, arch_val, seed)
           and not overlap_done(mode, beta, arch_val, seed)
    ]
    if overlap_jobs:
        print(f'\n[OVERLAP] {len(overlap_jobs)} run(s) to process for mode={mode}',
              flush=True)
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
        print(f'[OVERLAP] All {mode} CSVs already present.', flush=True)

    # ── Step 3: Aggregate and phase plot ─────────────────────────────────
    print(f'\n[AGGREGATE] mode={mode}...', flush=True)
    rows = rebuild_results_table(mode)
    write_results_csv(rows, mode)
    print(f'  {len(rows)} cells with complete data.', flush=True)

    out_base = os.path.join(base, f'phase_plot_{mode}_comprehensive')
    for ext in ('pdf', 'png'):
        plot_phase_figure(rows, mode, f'{out_base}.{ext}')

    return collect_all_seed_rows(mode)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def main():
    parser = argparse.ArgumentParser(
        description='Comprehensive β × arch sweep with scatter plot analysis')
    parser.add_argument('--mode', choices=['width', 'depth', 'both'],
                        default='both',
                        help='Which experiment to run (default: both)')
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--aggregate-only', action='store_true')
    parser.add_argument('--overlap-only', action='store_true')
    args = parser.parse_args()

    modes = (['width', 'depth'] if args.mode == 'both'
             else [args.mode])

    scatter_out_base = os.path.join(ROOT, 'output', 'comprehensive_scatter')

    if args.plot_only:
        width_rows = collect_all_seed_rows('width') if 'width' in modes else []
        depth_rows = collect_all_seed_rows('depth') if 'depth' in modes else []
        for mode in modes:
            base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
            rows = load_results_csv(mode)
            if rows:
                out_base = os.path.join(base, f'phase_plot_{mode}_comprehensive')
                for ext in ('pdf', 'png'):
                    plot_phase_figure(rows, mode, f'{out_base}.{ext}')
        plot_scatter(width_rows, depth_rows,
                     scatter_out_base + '.pdf')
        plot_scatter(width_rows, depth_rows,
                     scatter_out_base + '.png')
        plot_scatter_all_k(width_rows, depth_rows, scatter_out_base)
        return

    if args.aggregate_only:
        width_rows = []
        depth_rows = []
        for mode in modes:
            base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
            rows = rebuild_results_table(mode)
            write_results_csv(rows, mode)
            out_base = os.path.join(base, f'phase_plot_{mode}_comprehensive')
            for ext in ('pdf', 'png'):
                plot_phase_figure(rows, mode, f'{out_base}.{ext}')
            if mode == 'width':
                width_rows = collect_all_seed_rows('width')
            else:
                depth_rows = collect_all_seed_rows('depth')
        plot_scatter(width_rows, depth_rows, scatter_out_base + '.pdf')
        plot_scatter(width_rows, depth_rows, scatter_out_base + '.png')
        plot_scatter_all_k(width_rows, depth_rows, scatter_out_base)
        return

    # Full pipeline
    width_rows = []
    depth_rows = []
    for mode in modes:
        seed_rows = run_pipeline(mode, overlap_only=args.overlap_only)
        if mode == 'width':
            width_rows = seed_rows
        else:
            depth_rows = seed_rows

    # Global scatter plot combining both experiments
    print('\n[SCATTER] generating performance vs overlap plots...', flush=True)
    for ext in ('pdf', 'png'):
        plot_scatter(width_rows, depth_rows, f'{scatter_out_base}.{ext}')
    plot_scatter_all_k(width_rows, depth_rows, scatter_out_base)


if __name__ == '__main__':
    main()
