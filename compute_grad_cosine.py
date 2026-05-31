#!/usr/bin/env python3
"""
compute_grad_cosine.py
======================
Compute pairwise gradient cosine similarities between PINN loss components
(PDE / BC / IC) at the final training checkpoint, then produce phase plots
analogous to the Hessian-overlap phase plots.

Motivation
----------
Our Hessian subspace overlap metric reflects "shared curvature directions"
between components, which is dominated by the network's parameter count.
Gradient cosine similarity (PCGrad, Yu et al. 2020, NeurIPS) more directly
measures whether different loss terms are pulling parameters in conflicting
directions at a given step:

  cos(g_a, g_b) = (g_a · g_b) / (||g_a|| * ||g_b||)

  > 0  : cooperative  (same direction)
  < 0  : conflicting  (opposing directions)
  = 0  : orthogonal   (independent)

We compute all 3 pairwise similarities: (pde,bc), (pde,ic), (bc,ic),
plus their average, at the **final training epoch** of each run.

Usage
-----
  python compute_grad_cosine.py               # run everything + plot
  python compute_grad_cosine.py --plot-only   # just re-plot from CSV
"""

import argparse
import csv
import os
import sys
import warnings
warnings.filterwarnings('ignore')

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy.ma as ma

ROOT        = os.path.dirname(os.path.abspath(__file__))
VENV_PYTHON = os.path.join(ROOT, '.venv', 'bin', 'python3')

# ── Experiment config (must match run_phase_arch.py) ─────────────────────────
BETAS_ORIG   = [30, 50]             # already-done simple experiment
NUM_RES      = 10000
SEEDS        = [0, 1, 2]           # original 3 seeds
TOTAL_EPOCHS = 500
FIXED_NUM_LAYERS = 4
FIXED_HIDDEN_DIM = 64

WIDTH_VALS = [4, 16, 64, 128, 256, 512]
DEPTH_VALS = [2, 4, 8, 16]

OUT_BASE_WIDTH = os.path.join(ROOT, 'output', 'arch_width')
OUT_BASE_DEPTH = os.path.join(ROOT, 'output', 'arch_depth')
OUT_CSV_WIDTH  = os.path.join(OUT_BASE_WIDTH, 'grad_cosine_width.csv')
OUT_CSV_DEPTH  = os.path.join(OUT_BASE_DEPTH, 'grad_cosine_depth.csv')

PAIRS = [('pde', 'bc'), ('pde', 'ic'), ('bc', 'ic')]

# ── Path helpers ──────────────────────────────────────────────────────────────
def run_dir(mode, beta, arch_val, seed):
    base = OUT_BASE_WIDTH if mode == 'width' else OUT_BASE_DEPTH
    arch = (f'_w{arch_val}_d{FIXED_NUM_LAYERS}' if mode == 'width'
            else f'_w{FIXED_HIDDEN_DIM}_d{arch_val}')
    return os.path.join(
        base,
        f'convection_beta_{float(beta)}_nf{NUM_RES}{arch}_seed{seed}_original')


def model_path(mode, beta, arch_val, seed):
    return os.path.join(run_dir(mode, beta, arch_val, seed),
                        f'model_e{TOTAL_EPOCHS:04d}.pt')


# ── Lazy imports (same pattern as compute_overlap_item.py) ───────────────────
def _imports():
    import torch
    sys.path.insert(0, ROOT)
    from src.models      import PINN
    from src.train_utils import get_pde, get_data, set_random_seed, predict
    return torch, PINN, get_pde, get_data, set_random_seed, predict


DATA_SEED = 0
DEVICE    = 'cpu'
NF        = NUM_RES


def _setup_data(pde_type, param_value, num_res=None):
    """Mirrors setup_data from compute_overlap_item.py."""
    import json
    _, _, get_pde, get_data, set_random_seed, _ = _imports()
    pk = 'beta' if pde_type == 'convection' else 'rho'
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps({pk: float(param_value)}), 'mse')
    set_random_seed(DATA_SEED)
    nr = int(NF if num_res is None else num_res)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                       random=True, num_res_samples=nr, device=DEVICE)
    return x, t, loss_func


def _grad_for_comp(model, x, t, loss_func, comp):
    """Mirrors _grad_for_comp from compute_overlap_item.py."""
    _, _, _, _, _, predict = _imports()
    model.zero_grad()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    out = predict(xf, tf, model)
    lr, lb, li = loss_func(xf, tf, out)
    loss_val = {'pde': lr, 'bc': lb, 'ic': li}[comp]
    loss_val.backward()
    g = np.concatenate([
        p.grad.detach().cpu().numpy().flatten()
        if p.grad is not None else np.zeros(p.numel(), dtype=np.float32)
        for p in model.parameters()
    ])
    model.zero_grad()
    return g.astype(np.float64)


def cosine(a, b):
    na = np.linalg.norm(a)
    nb = np.linalg.norm(b)
    if na < 1e-30 or nb < 1e-30:
        return np.nan
    return float(np.dot(a, b) / (na * nb))


def compute_one_run(mode, beta, arch_val, seed):
    """
    Load final checkpoint, compute gradient cosine similarities.
    Returns dict or None.
    """
    mp = model_path(mode, beta, arch_val, seed)
    if not os.path.exists(mp):
        return None

    try:
        torch, PINN, *_ = _imports()
        hd = arch_val          if mode == 'width' else FIXED_HIDDEN_DIM
        nl = FIXED_NUM_LAYERS  if mode == 'width' else arch_val

        model = PINN(in_dim=2, hidden_dim=hd, out_dim=1, num_layer=nl).to(DEVICE)
        model.load_state_dict(torch.load(mp, map_location=DEVICE))

        x, t, loss_func = _setup_data('convection', float(beta), NUM_RES)

        grads = {c: _grad_for_comp(model, x, t, loss_func, c)
                 for c in ['pde', 'bc', 'ic']}

        result = {}
        for c1, c2 in PAIRS:
            result[f'cos_{c1}_{c2}'] = cosine(grads[c1], grads[c2])

        vals = [result[f'cos_{c1}_{c2}'] for c1, c2 in PAIRS]
        result['avg_cos'] = float(np.nanmean(vals))

        for c in ['pde', 'bc', 'ic']:
            result[f'gnorm_{c}'] = float(np.linalg.norm(grads[c]))

        return result

    except Exception as e:
        print(f'  [WARN] {mode} β={beta} arch={arch_val} seed={seed}: {e}', flush=True)
        return None


# ── Collect and aggregate ─────────────────────────────────────────────────────
def collect_mode(mode, betas, arch_vals, seeds):
    """Compute per-seed rows and aggregate over seeds."""
    agg_rows = []
    for beta in betas:
        for av in arch_vals:
            seed_results = []
            for seed in seeds:
                tag = f'{mode} β={beta} arch={av} seed={seed}'
                print(f'  [{tag}] ...', end=' ', flush=True)
                r = compute_one_run(mode, beta, av, seed)
                if r is not None:
                    seed_results.append(r)
                    print('OK', flush=True)
                else:
                    print('skip', flush=True)

            if not seed_results:
                continue

            row = {'beta': beta, 'arch_val': av, 'n_seeds': len(seed_results)}
            for key in seed_results[0]:
                vals = [sr[key] for sr in seed_results if not np.isnan(sr.get(key, np.nan))]
                row[key] = float(np.mean(vals)) if vals else np.nan
            agg_rows.append(row)

    return agg_rows


def write_csv(rows, path):
    if not rows:
        return
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader(); w.writerows(rows)
    print(f'[CSV] → {path}', flush=True)


def load_csv(path):
    if not os.path.exists(path):
        return []
    rows = []
    with open(path, newline='') as f:
        for row in csv.DictReader(f):
            d = {}
            for k, v in row.items():
                try:    d[k] = float(v)
                except: d[k] = v
            rows.append(d)
    return rows


# ── Phase plot ────────────────────────────────────────────────────────────────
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


def plot_phase(rows, mode, betas, arch_values, out_path):
    y_label = 'hidden_dim (width)' if mode == 'width' else 'num_layers (depth)'

    metrics = ['avg_cos',
               'cos_pde_bc', 'cos_pde_ic', 'cos_bc_ic',
               'gnorm_pde',  'gnorm_bc',   'gnorm_ic']
    titles  = ['Avg gradient cosine sim.',
               'cos(pde, bc)',  'cos(pde, ic)',  'cos(bc, ic)',
               '||grad_pde||', '||grad_bc||',  '||grad_ic||']

    # Use diverging colormap for cosine (−1…+1), sequential for norms
    cmaps = ['RdBu', 'RdBu', 'RdBu', 'RdBu',
             'viridis_r', 'viridis_r', 'viridis_r']
    # cosine range: −1 to +1 centred at 0
    vnorm = [True, True, True, True, False, False, False]

    ncols = 4
    nrows = int(np.ceil(len(metrics) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4, nrows * 3.5))
    axes = np.array(axes).flatten()

    for idx, (metric, title, cmap_name, div) in enumerate(
            zip(metrics, titles, cmaps, vnorm)):
        ax = axes[idx]
        Z  = _matrix(rows, metric, betas, arch_values)
        Zp = Z.T
        Zm = ma.masked_invalid(Zp)

        if div:
            vabs = max(abs(np.nanmin(Zp)), abs(np.nanmax(Zp)), 0.01)
            vmin, vmax = -vabs, vabs
        else:
            vmin = float(np.nanmin(Zp)) if not np.all(np.isnan(Zp)) else 0
            vmax = float(np.nanmax(Zp)) if not np.all(np.isnan(Zp)) else 1

        im = ax.imshow(Zm, aspect='auto', origin='lower',
                       cmap=cmap_name, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(len(betas)))
        ax.set_xticklabels([str(b) for b in betas])
        ax.set_yticks(range(len(arch_values)))
        ax.set_yticklabels([str(v) for v in arch_values])
        ax.set_xlabel('β'); ax.set_ylabel(y_label)
        ax.set_title(title, fontsize=10)
        plt.colorbar(im, ax=ax, pad=0.02)

        for ai in range(len(arch_values)):
            for bi in range(len(betas)):
                val = Zp[ai, bi]
                if not np.isnan(val):
                    ax.text(bi, ai, f'{val:.3f}', ha='center', va='center',
                            fontsize=7,
                            color='white' if abs(val - (vmin+vmax)/2) > (vmax-vmin)*0.3
                            else 'black')

    for idx in range(len(metrics), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(
        f'Gradient cosine similarity — {mode} sweep\n'
        f'β∈{betas}  seeds={seeds_label(mode)}  final epoch={TOTAL_EPOCHS}',
        fontsize=11, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'[PLOT] → {out_path}', flush=True)


def seeds_label(mode):
    return SEEDS


# ── Comparison plot: cosine sim vs Hessian overlap ───────────────────────────
def plot_cosine_vs_overlap(cos_rows_w, cos_rows_d, out_path):
    """
    Scatter: x = avg_ov_k80 (Hessian overlap), y = avg_cos (gradient cosine sim)
    Shows whether the two metrics agree.
    """
    import pandas as pd

    def merge(cos_rows, phase_csv, mode):
        if not cos_rows or not os.path.exists(phase_csv):
            return []
        df_ov = pd.read_csv(phase_csv)
        merged = []
        for row in cos_rows:
            match = df_ov[(df_ov['beta'] == row['beta']) &
                          (df_ov['arch_val'] == row['arch_val'])]
            if match.empty: continue
            merged.append({
                'mode': mode,
                'beta': row['beta'],
                'arch_val': row['arch_val'],
                'avg_cos': row.get('avg_cos', np.nan),
                'avg_ov_k80': float(match.iloc[0]['avg_ov_k80']),
                'test_l2re':  float(match.iloc[0]['test_l2re']),
            })
        return merged

    pts = (merge(cos_rows_w, os.path.join(OUT_BASE_WIDTH, 'phase_results_width.csv'), 'width') +
           merge(cos_rows_d, os.path.join(OUT_BASE_DEPTH, 'phase_results_depth.csv'), 'depth'))
    if not pts:
        print('[COMPARE] no merged data', flush=True)
        return

    import matplotlib.cm as cm
    betas_seen = sorted(set(p['beta'] for p in pts))
    cmap = cm.get_cmap('plasma', len(betas_seen))
    beta_color = {b: cmap(i) for i, b in enumerate(betas_seen)}
    marker_map = {'width': 'o', 'depth': '^'}

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # Left: overlap vs cosine sim
    ax = axes[0]
    for p in pts:
        ax.scatter(p['avg_ov_k80'], p['avg_cos'],
                   color=beta_color[p['beta']],
                   marker=marker_map[p['mode']],
                   s=60, alpha=0.75, linewidths=0)
    ax.axhline(0, color='gray', lw=0.8, ls='--')
    ax.set_xlabel('Hessian overlap (avg_ov_k80)', fontsize=10)
    ax.set_ylabel('Gradient cosine similarity (avg)', fontsize=10)
    ax.set_title('Hessian overlap vs gradient cosine sim', fontsize=10)
    ax.grid(True, alpha=0.3)

    # Right: test error vs cosine sim
    ax = axes[1]
    for p in pts:
        ax.scatter(p['test_l2re'], p['avg_cos'],
                   color=beta_color[p['beta']],
                   marker=marker_map[p['mode']],
                   s=60, alpha=0.75, linewidths=0)
    ax.axhline(0, color='gray', lw=0.8, ls='--')
    ax.set_xscale('log')
    ax.set_xlabel('Test L2 error (log)', fontsize=10)
    ax.set_ylabel('Gradient cosine similarity (avg)', fontsize=10)
    ax.set_title('Test error vs gradient cosine sim', fontsize=10)
    ax.grid(True, alpha=0.3)

    from matplotlib.lines import Line2D
    handles = [Line2D([0],[0], marker='s', color='w',
                      markerfacecolor=beta_color[b], markersize=9,
                      label=f'β={b}') for b in betas_seen]
    handles += [Line2D([0],[0], marker='o', color='gray', markersize=8,
                       linestyle='', label='width'),
                Line2D([0],[0], marker='^', color='gray', markersize=8,
                       linestyle='', label='depth')]
    axes[1].legend(handles=handles, fontsize=8, loc='upper left',
                   bbox_to_anchor=(1.01, 1))

    fig.suptitle('Gradient conflict (cosine sim) vs Hessian overlap & test error', fontsize=11)
    plt.tight_layout()
    fig.savefig(out_path, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'[COMPARE] → {out_path}', flush=True)


# ── Entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()

    if args.plot_only:
        rows_w = load_csv(OUT_CSV_WIDTH)
        rows_d = load_csv(OUT_CSV_DEPTH)
    else:
        print('\n=== WIDTH experiment ===', flush=True)
        rows_w = collect_mode('width', BETAS_ORIG, WIDTH_VALS, SEEDS)
        write_csv(rows_w, OUT_CSV_WIDTH)

        print('\n=== DEPTH experiment ===', flush=True)
        rows_d = collect_mode('depth', BETAS_ORIG, DEPTH_VALS, SEEDS)
        write_csv(rows_d, OUT_CSV_DEPTH)

    # Phase plots
    plot_phase(rows_w, 'width', BETAS_ORIG, WIDTH_VALS,
               os.path.join(OUT_BASE_WIDTH, 'grad_cosine_phase_width.pdf'))
    plot_phase(rows_w, 'width', BETAS_ORIG, WIDTH_VALS,
               os.path.join(OUT_BASE_WIDTH, 'grad_cosine_phase_width.png'))
    plot_phase(rows_d, 'depth', BETAS_ORIG, DEPTH_VALS,
               os.path.join(OUT_BASE_DEPTH, 'grad_cosine_phase_depth.pdf'))
    plot_phase(rows_d, 'depth', BETAS_ORIG, DEPTH_VALS,
               os.path.join(OUT_BASE_DEPTH, 'grad_cosine_phase_depth.png'))

    # Comparison: cosine sim vs Hessian overlap
    plot_cosine_vs_overlap(
        rows_w, rows_d,
        os.path.join(ROOT, 'output', 'grad_cosine_vs_hessian_overlap.pdf'))
    plot_cosine_vs_overlap(
        rows_w, rows_d,
        os.path.join(ROOT, 'output', 'grad_cosine_vs_hessian_overlap.png'))


if __name__ == '__main__':
    main()
