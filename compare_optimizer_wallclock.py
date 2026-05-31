#!/usr/bin/env python3
"""
compare_optimizer_wallclock.py
==============================
Compare SGD / Adam / L-BFGS on convection PDE across multiple β values.
Runs multiple seeds and reports mean ± std.

  Quantitative metrics
  --------------------
  Relative thresholds (fraction of L_0):
    t_50, t_10, t_1  : seconds to reach 50% / 10% / 1% of initial loss

  Absolute thresholds (loss magnitude):
    t_1e-1, t_1e-2, t_1e-3, t_1e-4  : seconds to reach loss < threshold

  loss_final : final loss at end of budget
  n_steps    : optimizer steps taken

Outputs
-------
  output/optimizer_wallclock/wallclock_beta<β>_seed<s>.pdf  — per-seed curves
  output/optimizer_wallclock/wallclock_beta<β>_mean.pdf     — mean ± std across seeds
  output/optimizer_wallclock/metrics_summary.csv            — all seeds + mean/std
  output/optimizer_wallclock/metrics_summary.pdf            — bar charts (mean ± std)

Usage
-----
  python compare_optimizer_wallclock.py
  python compare_optimizer_wallclock.py --betas 10 50 --budget 60 --seeds 0 1 2
"""

import argparse
import json
import os
import sys
import time
import warnings
warnings.filterwarnings('ignore')
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import torch

from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict

# ── Config ────────────────────────────────────────────────────────────────────
OUT_DIR       = 'output/optimizer_wallclock'
DATA_SEED     = 0
NF            = 10000
DEVICE        = 'cpu'

BETAS_DEFAULT = [10, 30, 50, 100, 150]
SEEDS_DEFAULT = [0, 1, 2]
TIME_BUDGET   = 120   # seconds per (optimizer, beta, seed)

# Relative thresholds (fraction of L_0)
REL_THRESHOLDS  = [0.50, 0.10, 0.01]
REL_KEYS        = ['t_50pct', 't_10pct', 't_1pct']
REL_LABELS      = ['t  50% of L₀', 't  10% of L₀', 't   1% of L₀']

# Absolute thresholds
ABS_THRESHOLDS  = [1e-1, 1e-2, 1e-3, 1e-4]
ABS_KEYS        = ['t_1e-1', 't_1e-2', 't_1e-3', 't_1e-4']
ABS_LABELS      = ['t  L<1e-1', 't  L<1e-2', 't  L<1e-3', 't  L<1e-4']

ALL_METRIC_KEYS = REL_KEYS + ABS_KEYS + ['loss_final', 'n_steps']

OPT_NAMES  = ['SGD', 'Adam', 'L-BFGS']
OPT_COLORS = {'SGD': '#d62728', 'Adam': '#2ca02c', 'L-BFGS': '#1f77b4'}
OPT_LS     = {'SGD': '--',      'Adam': '-.',       'L-BFGS': '-'}
OPT_LW     = {'SGD': 1.6,       'Adam': 1.6,        'L-BFGS': 2.0}

matplotlib.rcParams.update({'font.size': 11, 'font.family': 'serif'})


# ── Helpers ───────────────────────────────────────────────────────────────────
def make_optimizer(name, model):
    if name == 'SGD':
        return torch.optim.SGD(model.parameters(), lr=1e-3)
    if name == 'Adam':
        return torch.optim.Adam(model.parameters(), lr=1e-3)
    if name == 'L-BFGS':
        return torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=20,
                                  history_size=50,
                                  line_search_fn='strong_wolfe')
    raise ValueError(name)


def time_to_abs(times, losses, threshold):
    """First wall-clock time where loss <= threshold, else NaN."""
    for t, l in zip(times, losses):
        if l <= threshold:
            return t
    return float('nan')


def compute_metrics(times, losses, n_steps):
    L0 = losses[0]
    m  = {'n_steps': n_steps, 'loss_final': float(losses[-1])}
    for key, frac in zip(REL_KEYS, REL_THRESHOLDS):
        m[key] = time_to_abs(times, losses, frac * L0)
    for key, thr in zip(ABS_KEYS, ABS_THRESHOLDS):
        m[key] = time_to_abs(times, losses, thr)
    return m


# ── Single run ────────────────────────────────────────────────────────────────
def run_optimizer(opt_name, x, t, loss_func, budget_sec, model_seed):
    set_random_seed(model_seed)
    model = PINN(2, 50, 1, 4).to(DEVICE)
    opt   = make_optimizer(opt_name, model)

    times, losses = [], []
    t0    = time.perf_counter()
    step  = 0

    while True:
        elapsed = time.perf_counter() - t0
        if elapsed >= budget_sec:
            break

        xr  = x[0].detach().requires_grad_(True)
        tr  = t[0].detach().requires_grad_(True)
        out = predict((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), model)
        lr_, lb_, li_ = loss_func(
            (xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), out)
        loss_val = float((lr_ + lb_ + li_).item())
        times.append(time.perf_counter() - t0)
        losses.append(loss_val)

        def closure():
            opt.zero_grad()
            out2 = predict(x, t, model)
            lr2, lb2, li2 = loss_func(x, t, out2)
            (lr2 + lb2 + li2).backward()
            return lr2 + lb2 + li2

        opt.step(closure)
        step += 1

        if step % 200 == 0:
            print(f'    {opt_name:6s}  step={step:5d}  t={elapsed:6.1f}s  '
                  f'loss={loss_val:.4e}', flush=True)

    # final loss
    xr  = x[0].detach().requires_grad_(True)
    tr  = t[0].detach().requires_grad_(True)
    out = predict((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), model)
    lr_, lb_, li_ = loss_func(
        (xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3]), out)
    loss_val = float((lr_ + lb_ + li_).item())
    times.append(time.perf_counter() - t0)
    losses.append(loss_val)

    print(f'    {opt_name:6s}  DONE  steps={step}  '
          f'loss={loss_val:.4e}  t={times[-1]:.1f}s', flush=True)
    return np.array(times), np.array(losses), step


# ── Per (beta, seed) ──────────────────────────────────────────────────────────
def run_one(beta, seed, budget_sec):
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(beta)}), 'mse')
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)

    result = {}
    for opt_name in OPT_NAMES:
        print(f'\n  [{opt_name}]  seed={seed}', flush=True)
        times, losses, n_steps = run_optimizer(
            opt_name, x, t, loss_func, budget_sec, model_seed=seed)
        result[opt_name] = {
            'times':   times,
            'losses':  losses,
            'metrics': compute_metrics(times, losses, n_steps),
        }
    return result


# ── Plotting ──────────────────────────────────────────────────────────────────
def plot_single_seed(beta, seed, result, out_pdf):
    fig, ax = plt.subplots(figsize=(7, 4))
    for opt in OPT_NAMES:
        r = result[opt]
        ax.semilogy(r['times'], r['losses'],
                    label=f"{opt} ({r['metrics']['n_steps']} steps)",
                    color=OPT_COLORS[opt], linestyle=OPT_LS[opt],
                    linewidth=OPT_LW[opt])
    ax.set_xlabel('Wall-clock time (s)')
    ax.set_ylabel('Total loss (log scale)')
    ax.set_title(f'Convection  β={beta}  seed={seed}')
    ax.legend(fontsize=10)
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


def plot_mean_seed(beta, seeds_results, out_pdf):
    """Mean ± std curve across seeds using interpolation on a common time grid."""
    fig, ax = plt.subplots(figsize=(7, 4))

    # common time grid: 500 points from 0 to budget
    t_grid = np.linspace(0, args.budget, 500)

    for opt in OPT_NAMES:
        interp_losses = []
        for seed, result in seeds_results.items():
            r = result[opt]
            # interpolate (log space for stability)
            log_l = np.log(np.clip(r['losses'], 1e-12, None))
            interp = np.interp(t_grid, r['times'], log_l)
            interp_losses.append(np.exp(interp))

        arr  = np.array(interp_losses)   # (n_seeds, 500)
        mean = arr.mean(axis=0)
        std  = arr.std(axis=0)

        n_steps_mean = np.mean([seeds_results[s][opt]['metrics']['n_steps']
                                for s in seeds_results])
        ax.semilogy(t_grid, mean,
                    label=f'{opt} (~{n_steps_mean:.0f} steps/seed)',
                    color=OPT_COLORS[opt], linestyle=OPT_LS[opt],
                    linewidth=OPT_LW[opt])
        ax.fill_between(t_grid,
                        np.clip(mean - std, 1e-12, None),
                        mean + std,
                        color=OPT_COLORS[opt], alpha=0.15)

    ax.set_xlabel('Wall-clock time (s)')
    ax.set_ylabel('Total loss (log scale)')
    ax.set_title(f'Convection  β={beta}  mean±std  ({len(seeds_results)} seeds)')
    ax.legend(fontsize=10)
    ax.grid(True, which='both', alpha=0.3)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


def plot_summary_bars(all_mean_std, out_pdf):
    betas      = sorted(all_mean_std.keys())
    metric_keys   = REL_KEYS + ABS_KEYS
    metric_labels = REL_LABELS + ABS_LABELS
    n_opt    = len(OPT_NAMES)
    n_metric = len(metric_keys)
    n_cols   = 4
    n_rows   = (n_metric + n_cols - 1) // n_cols

    fig, axes = plt.subplots(n_rows, n_cols,
                             figsize=(5 * n_cols, 4.5 * n_rows))
    axes = axes.flatten()

    x_pos = np.arange(len(betas))
    width = 0.25

    for mi, (mk, ml) in enumerate(zip(metric_keys, metric_labels)):
        ax = axes[mi]
        for i, opt in enumerate(OPT_NAMES):
            means = [all_mean_std[b][opt][mk]['mean'] for b in betas]
            stds  = [all_mean_std[b][opt][mk]['std']  for b in betas]
            bars  = ax.bar(x_pos + (i - 1) * width, means, width,
                           yerr=stds, capsize=3,
                           label=opt, color=OPT_COLORS[opt], alpha=0.85)
            for j, v in enumerate(means):
                if np.isnan(v):
                    ax.text(x_pos[j] + (i - 1) * width, 0.5,
                            'N/A', ha='center', va='bottom',
                            fontsize=7, color='gray')
        ax.set_xticks(x_pos)
        ax.set_xticklabels([f'β={b}' for b in betas], rotation=30)
        ax.set_ylabel('Time (s)')
        ax.set_title(ml, fontsize=10)
        ax.legend(fontsize=8)
        ax.grid(True, axis='y', alpha=0.3)

    for ax in axes[n_metric:]:
        ax.set_visible(False)

    fig.suptitle('Optimizer wall-clock comparison  (mean ± std across seeds)',
                 fontsize=13)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_pdf), exist_ok=True)
    fig.savefig(out_pdf, bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved → {out_pdf}')


# ── CSV ───────────────────────────────────────────────────────────────────────
def save_csv(all_raw, all_mean_std, out_csv):
    import csv
    rows = []
    betas = sorted(all_raw.keys())
    for beta in betas:
        for opt in OPT_NAMES:
            # per-seed rows
            for seed, result in all_raw[beta].items():
                m = result[opt]['metrics']
                row = {'beta': beta, 'optimizer': opt, 'seed': seed,
                       'type': 'raw'}
                for k in ALL_METRIC_KEYS:
                    row[k] = m.get(k, float('nan'))
                rows.append(row)
            # mean row
            row = {'beta': beta, 'optimizer': opt, 'seed': 'mean', 'type': 'mean'}
            for k in ALL_METRIC_KEYS:
                row[k] = all_mean_std[beta][opt][k]['mean']
            rows.append(row)
            # std row
            row = {'beta': beta, 'optimizer': opt, 'seed': 'std', 'type': 'std'}
            for k in ALL_METRIC_KEYS:
                row[k] = all_mean_std[beta][opt][k]['std']
            rows.append(row)

    fields = ['beta', 'optimizer', 'seed', 'type'] + ALL_METRIC_KEYS
    os.makedirs(os.path.dirname(out_csv), exist_ok=True)
    with open(out_csv, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    print(f'  Saved → {out_csv}')


def print_table(beta, all_mean_std):
    print(f'\n  Metrics  β={beta}  (mean ± std):')
    hdr = (f'  {"Opt":6s}  {"steps":>8}'
           f'  {"L_final":>9}'
           f'  {"t_50%":>8}  {"t_10%":>8}  {"t_1%":>8}'
           f'  {"t<1e-1":>8}  {"t<1e-2":>8}  {"t<1e-3":>8}  {"t<1e-4":>8}')
    print(hdr)

    def fmt(v, s):
        if np.isnan(v): return '     N/A'
        return f'{v:6.1f}±{s:.1f}'

    for opt in OPT_NAMES:
        ms = all_mean_std[beta][opt]
        def g(k): return ms[k]['mean'], ms[k]['std']
        print(
            f'  {opt:6s}'
            f'  {ms["n_steps"]["mean"]:>5.0f}±{ms["n_steps"]["std"]:.0f}'
            f'  {ms["loss_final"]["mean"]:9.3e}'
            f'  {fmt(*g("t_50pct"))}'
            f'  {fmt(*g("t_10pct"))}'
            f'  {fmt(*g("t_1pct"))}'
            f'  {fmt(*g("t_1e-1"))}'
            f'  {fmt(*g("t_1e-2"))}'
            f'  {fmt(*g("t_1e-3"))}'
            f'  {fmt(*g("t_1e-4"))}'
        )


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    global args
    parser = argparse.ArgumentParser()
    parser.add_argument('--betas',  type=float, nargs='+', default=BETAS_DEFAULT)
    parser.add_argument('--seeds',  type=int,   nargs='+', default=SEEDS_DEFAULT)
    parser.add_argument('--budget', type=float, default=TIME_BUDGET)
    args = parser.parse_args()

    os.makedirs(OUT_DIR, exist_ok=True)

    all_raw      = {}   # all_raw[beta][seed][opt] = {times, losses, metrics}
    all_mean_std = {}   # all_mean_std[beta][opt][metric_key] = {mean, std}

    for beta in args.betas:
        print(f'\n{"="*60}  β={beta}', flush=True)
        all_raw[beta] = {}

        for seed in args.seeds:
            print(f'\n  --- seed={seed} ---', flush=True)
            result = run_one(beta, seed, args.budget)
            all_raw[beta][seed] = result

            # per-seed plot
            out_pdf = os.path.join(OUT_DIR,
                                   f'wallclock_beta{int(beta)}_seed{seed}.pdf')
            plot_single_seed(beta, seed, result, out_pdf)

        # aggregate mean ± std across seeds
        all_mean_std[beta] = {}
        for opt in OPT_NAMES:
            all_mean_std[beta][opt] = {}
            for k in ALL_METRIC_KEYS:
                vals = [all_raw[beta][s][opt]['metrics'].get(k, float('nan'))
                        for s in args.seeds]
                vals_arr = np.array(vals, dtype=float)
                all_mean_std[beta][opt][k] = {
                    'mean': float(np.nanmean(vals_arr)),
                    'std':  float(np.nanstd(vals_arr)),
                }

        # mean ± std curve plot
        out_pdf = os.path.join(OUT_DIR, f'wallclock_beta{int(beta)}_mean.pdf')
        plot_mean_seed(beta, all_raw[beta], out_pdf)

        print_table(beta, all_mean_std)

    plot_summary_bars(all_mean_std,
                      os.path.join(OUT_DIR, 'metrics_summary.pdf'))
    save_csv(all_raw, all_mean_std,
             os.path.join(OUT_DIR, 'metrics_summary.csv'))
    print('\nDone.')


if __name__ == '__main__':
    main()
