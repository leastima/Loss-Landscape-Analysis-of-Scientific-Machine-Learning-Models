#!/usr/bin/env python3
"""
compute_all_pi_overlaps.py
==========================
Recompute Hessian subspace overlap for ALL experiments using
pyhessian.eigenvalues() (power iteration) + QR orthonormalisation,
then regenerate every phase plot.

Usage:
  python compute_all_pi_overlaps.py                    # all experiments
  python compute_all_pi_overlaps.py --exp arch_depth   # one experiment
  python compute_all_pi_overlaps.py --workers 6        # parallel workers
  python compute_all_pi_overlaps.py --plot-only        # regenerate plots only
"""

import argparse
import csv
import glob
import json
import os
import re
import sys
import threading
import warnings
warnings.filterwarnings('ignore')
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

OUT_DIR  = os.path.join(ROOT, 'output', 'all_phase_plots')
K_VALUES = [20, 40, 60, 80, 100]
MAX_ITER = 100
DEVICE   = 'cpu'
DATA_SEED = 0

PAIRS = [('total','pde'), ('total','bc'), ('total','ic'),
         ('pde','bc'),    ('pde','ic'),   ('bc','ic')]
COMP_LOSS_KEY = {'total': None, 'pde': 'res', 'bc': 'bc', 'ic': 'ic'}

# ─────────────────────────────────────────────────────────────────────────────
# Experiment configurations
# run_re groups: (1)=pde_param  (2)=x_val  (3)=seed
# ─────────────────────────────────────────────────────────────────────────────
EXP_CONFIGS = {
    'arch_depth': {
        'run_dir':         os.path.join(ROOT, 'output', 'arch_depth'),
        'run_re':          r'^convection_beta_([\d.]+)_nf\d+_w64_d(\d+)_seed(\d+)_original$',
        'pde_type':        'convection',
        'pde_param_key':   'beta',
        'pde_fixed':       {},
        'num_res_from_x':  False,
        'num_res':         10000,
        'x_key':           'depth',
        'x_label':         'depth',
        'y_label':         'beta',
        # plot_transpose=True: swap axes so x=beta, y=depth (matches original 01_arch_depth.png)
        'plot_transpose':  True,
        # only include runs matching the original grid to avoid sparse white cells
        'plot_x_filter':   [30.0, 50.0],   # filter pde_param (beta) → becomes x-axis after transpose
        'plot_y_filter':   [2, 4, 8, 16],  # filter x_val (depth) → becomes y-axis after transpose
        'out_csv':         os.path.join(ROOT, 'output', 'arch_depth',   'phase_results_pi.csv'),
        'out_png':         os.path.join(OUT_DIR, '01_arch_depth_pi.png'),
        'title':           'Convection  beta × depth  (power-iter overlap)',
    },
    'arch_width': {
        'run_dir':         os.path.join(ROOT, 'output', 'arch_width'),
        'run_re':          r'^convection_beta_([\d.]+)_nf\d+_w(\d+)_d4_seed(\d+)_original$',
        'pde_type':        'convection',
        'pde_param_key':   'beta',
        'pde_fixed':       {},
        'num_res_from_x':  False,
        'num_res':         10000,
        'x_key':           'width',
        'x_label':         'width',
        'y_label':         'beta',
        'x_val_skip':      [512],
        'plot_transpose':  True,
        'plot_x_filter':   [10.0, 20.0, 30.0],   # beta → x-axis after transpose
        'plot_y_filter':   [4, 16, 64, 128, 256], # width → y-axis after transpose
        'show_pairs_k':    [100],
        'out_csv':         os.path.join(ROOT, 'output', 'arch_width',   'phase_results_pi.csv'),
        'out_png':         os.path.join(OUT_DIR, '03_arch_width_pi.png'),
        'title':           'Convection  beta × width  (power-iter overlap, w≤256)',
    },
    'exp_convection': {
        'run_dir':         os.path.join(ROOT, 'output', 'exp_convection'),
        'run_re':          r'^convection_beta_([\d.]+)_nf\d+_w(\d+)_d4_seed(\d+)_original$',
        'pde_type':        'convection',
        'pde_param_key':   'beta',
        'pde_fixed':       {},
        'num_res_from_x':  False,
        'num_res':         10000,
        'x_key':           'width',
        'x_label':         'width',
        'y_label':         'beta',
        'plot_transpose':  True,
        'out_csv':         os.path.join(ROOT, 'output', 'exp_convection', 'phase_results_pi.csv'),
        'out_png':         os.path.join(OUT_DIR, '06_convection_beta_width_pi.png'),
        'title':           'Convection  beta × width  (power-iter overlap)',
    },
    'exp_reaction': {
        'run_dir':         os.path.join(ROOT, 'output', 'exp_reaction'),
        'run_re':          r'^reaction_rho_([\d.]+)_nf\d+_w(\d+)_d4_seed(\d+)_original$',
        'pde_type':        'reaction',
        'pde_param_key':   'rho',
        'pde_fixed':       {},
        'num_res_from_x':  False,
        'num_res':         10000,
        'x_key':           'width',
        'x_label':         'width',
        'y_label':         'rho',
        'x_val_skip':      [512],
        'plot_transpose':  True,
        'plot_x_filter':   [2.0, 4.0, 10.0],   # rho → x-axis; skip rho=6 (incomplete)
        'show_pairs_k':    [100],
        'out_csv':         os.path.join(ROOT, 'output', 'exp_reaction',  'phase_results_pi.csv'),
        'out_png':         os.path.join(OUT_DIR, '07_reaction_rho_width_pi.png'),
        'title':           'Reaction  rho × width  (power-iter overlap)',
    },
    'exp_wave': {
        'run_dir':         os.path.join(ROOT, 'output', 'exp_wave'),
        'run_re':          r'^wave_c_([\d.]+)_nf\d+_w(\d+)_d4_seed(\d+)_original$',
        'pde_type':        'wave',
        'pde_param_key':   'c',
        'pde_fixed':       {'beta': 2},
        'num_res_from_x':  False,
        'num_res':         10000,
        'x_key':           'width',
        'x_label':         'width',
        'y_label':         'c',
        'x_val_skip':      [512],
        'plot_transpose':  True,
        'out_csv':         os.path.join(ROOT, 'output', 'exp_wave',      'phase_results_pi.csv'),
        'out_png':         os.path.join(OUT_DIR, '08_wave_c_width_pi.png'),
        'title':           'Wave  c × width  (power-iter overlap, w≤256)',
    },
    'exp_alm': {
        'run_dir':         os.path.join(ROOT, 'output', 'exp_alm'),
        'run_re':          r'^convection_beta_([\d.]+)_nf\d+_w(\d+)_d4_seed(\d+)_original_alm$',
        'pde_type':        'convection',
        'pde_param_key':   'beta',
        'pde_fixed':       {},
        'num_res_from_x':  False,
        'num_res':         10000,
        'x_key':           'width',
        'x_label':         'width',
        'y_label':         'beta',
        'plot_transpose':  True,
        'out_csv':         os.path.join(ROOT, 'output', 'exp_alm',       'phase_results_pi.csv'),
        'out_png':         os.path.join(OUT_DIR, '10_convection_beta_width_alm_pi.png'),
        'title':           'Convection ALM  beta × width  (power-iter overlap)',
    },
    'exp_numres': {
        'run_dir':         os.path.join(ROOT, 'output', 'exp_numres'),
        'run_re':          r'^convection_beta_([\d.]+)_nf(\d+)_w64_d4_seed(\d+)_original$',
        'pde_type':        'convection',
        'pde_param_key':   'beta',
        'pde_fixed':       {},
        'num_res_from_x':  True,   # x_val IS num_res
        'num_res':         10000,  # fallback, unused when num_res_from_x=True
        'x_key':           'num_res',
        'x_label':         'num_res',
        'y_label':         'beta',
        'plot_transpose':  True,
        'show_pairs_k':    [100],
        'out_csv':         os.path.join(ROOT, 'output', 'exp_numres',    'phase_results_pi.csv'),
        'out_png':         os.path.join(OUT_DIR, '09_convection_beta_numres_lbfgs_pi.png'),
        'title':           'Convection LBFGS  beta × num_res  (power-iter overlap)',
    },
    'exp_alm_numres': {
        'run_dir':         os.path.join(ROOT, 'output', 'exp_alm_numres'),
        'run_re':          r'^convection_beta_([\d.]+)_nf(\d+)_w64_d4_seed(\d+)_original_alm$',
        'pde_type':        'convection',
        'pde_param_key':   'beta',
        'pde_fixed':       {},
        'num_res_from_x':  True,
        'num_res':         10000,
        'x_key':           'num_res',
        'x_label':         'num_res',
        'y_label':         'beta',
        'plot_transpose':  True,
        'out_csv':         os.path.join(ROOT, 'output', 'exp_alm_numres', 'phase_results_pi.csv'),
        'out_png':         os.path.join(OUT_DIR, '13_convection_beta_numres_alm_pi.png'),
        'title':           'Convection ALM  beta × num_res  (power-iter overlap)',
    },
    'exp_soap': {
        'run_dir':         os.path.join(ROOT, 'output', 'exp_soap'),
        'run_re':          r'^convection_beta_([\d.]+)_nf(\d+)_w64_d4_seed(\d+)_original_soap$',
        'pde_type':        'convection',
        'pde_param_key':   'beta',
        'pde_fixed':       {},
        'num_res_from_x':  True,
        'num_res':         10000,
        'x_key':           'num_res',
        'x_label':         'num_res',
        'y_label':         'beta',
        'plot_transpose':  True,
        'out_csv':         os.path.join(ROOT, 'output', 'exp_soap',      'phase_results_pi.csv'),
        'out_png':         os.path.join(OUT_DIR, '11_convection_beta_numres_soap_pi.png'),
        'title':           'Convection SOAP  beta × num_res  (power-iter overlap)',
    },
    'exp_gpinn': {
        'run_dir':         os.path.join(ROOT, 'output', 'exp_gpinn'),
        'run_re':          r'^convection_beta_([\d.]+)_nf(\d+)_w64_d4_seed(\d+)_original_gpinn_wg[\de.+-]+$',
        'pde_type':        'convection',
        'pde_param_key':   'beta',
        'pde_fixed':       {},
        'num_res_from_x':  True,
        'num_res':         10000,
        'x_key':           'num_res',
        'x_label':         'num_res',
        'y_label':         'beta',
        'out_csv':         os.path.join(ROOT, 'output', 'exp_gpinn',     'phase_results_pi.csv'),
        'out_png':         os.path.join(OUT_DIR, '12_convection_beta_numres_gpinn_pi.png'),
        'title':           'Convection gPINN  beta × num_res  (power-iter overlap)',
    },
}

ALL_EXPS = list(EXP_CONFIGS.keys())


# ─────────────────────────────────────────────────────────────────────────────
def _imports():
    import torch
    from src.models import PINN
    from src.train_utils import get_pde, get_data, set_random_seed, predict
    from src.pyhessian import hessian
    return torch, PINN, get_pde, get_data, set_random_seed, predict, hessian


def subspace_overlap(Q1, Q2, k):
    A = Q1[:, :k].astype(np.float64).T @ Q2[:, :k].astype(np.float64)
    return float(np.sum(A ** 2)) / k


def _eigvecs_poweriter(model, x, t, loss_func, comp, top_n, max_iter):
    torch, _, _, _, _, predict, hessian_cls = _imports()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    h = hessian_cls(model, predict, loss_func, data=(xf, tf),
                    device=DEVICE, loss_comp=COMP_LOSS_KEY[comp])
    eigs, evecs, _ = h.eigenvalues(max_num_iter=max_iter, tol=1e-3, top_n=top_n)
    V = np.column_stack([
        np.concatenate([v.detach().cpu().numpy().flatten() for v in ev])
        for ev in evecs
    ])
    Q, _ = np.linalg.qr(V.astype(np.float64), mode='reduced')  # enforce orthonormality
    return Q, eigs


# ─────────────────────────────────────────────────────────────────────────────
def parse_runs(exp):
    cfg      = EXP_CONFIGS[exp]
    x_skip   = set(cfg.get('x_val_skip', []))   # e.g. [512] to skip width=512
    runs = []
    for name in sorted(os.listdir(cfg['run_dir'])):
        m = re.match(cfg['run_re'], name)
        if m:
            pde_param = float(m.group(1))
            x_val     = int(m.group(2))
            seed      = int(m.group(3))
            if x_val in x_skip:
                continue
            runs.append((pde_param, x_val, seed,
                         os.path.join(cfg['run_dir'], name)))
    return runs


def _perrun_csv(exp):
    return EXP_CONFIGS[exp]['out_csv'].replace('.csv', '_perrun.csv')


def load_done_keys(exp):
    path = _perrun_csv(exp)
    done = set()
    if not os.path.exists(path):
        return done
    with open(path) as f:
        for row in csv.DictReader(f):
            try:
                done.add((float(row['pde_param']), int(float(row['x_val'])),
                           int(float(row['seed']))))
            except Exception:
                pass
    return done


def append_perrun(result, k_values, exp, lock):
    path = _perrun_csv(exp)
    fields = ['pde_param', 'x_val', 'seed']
    for k in k_values:
        for c1, c2 in PAIRS:
            fields.append(f'pair_{c1}_{c2}_k{k}')
    row = {'pde_param': result['pde_param'], 'x_val': result['x_val'],
           'seed': result['seed']}
    for k in k_values:
        for c1, c2 in PAIRS:
            row[f'pair_{c1}_{c2}_k{k}'] = result[k][f'{c1}_{c2}']
    with lock:
        new_file = not os.path.exists(path)
        with open(path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fields)
            if new_file:
                w.writeheader()
            w.writerow(row)


def load_all_perrun(exp, k_values):
    path = _perrun_csv(exp)
    results = []
    if not os.path.exists(path):
        return results
    with open(path) as f:
        for row in csv.DictReader(f):
            r = {'pde_param': float(row['pde_param']),
                 'x_val':     int(float(row['x_val'])),
                 'seed':      int(float(row['seed']))}
            for k in k_values:
                r[k] = {f'{c1}_{c2}': float(row[f'pair_{c1}_{c2}_k{k}'])
                        for c1, c2 in PAIRS}
            results.append(r)
    return results


# ─────────────────────────────────────────────────────────────────────────────
def compute_one(pde_param, x_val, seed, run_dir, k_values, max_iter, exp):
    """Compute power-iter overlap for one run directory."""
    import time
    torch, PINN, get_pde, get_data, set_random_seed, _, _ = _imports()
    cfg = EXP_CONFIGS[exp]

    cfg_path = os.path.join(run_dir, 'model_config.json')
    if not os.path.exists(cfg_path):
        print(f'  [SKIP] no model_config.json: {run_dir}', flush=True)
        return None
    with open(cfg_path) as f:
        mc = json.load(f)
    hd = int(mc.get('hidden_dim', 50))
    nl = int(mc.get('num_layer', mc.get('num_layers', 4)))

    model = PINN(in_dim=2, hidden_dim=hd, out_dim=1, num_layer=nl).to(DEVICE)
    ckpts = sorted(glob.glob(os.path.join(run_dir, 'model_e*.pt')))
    if not ckpts:
        print(f'  [SKIP] no checkpoint: {run_dir}', flush=True)
        return None
    model.load_state_dict(torch.load(ckpts[-1], map_location=DEVICE))
    model.eval()

    # PDE setup
    pde_params = {cfg['pde_param_key']: float(pde_param)}
    pde_params.update(cfg['pde_fixed'])
    x_range, t_range, loss_func, _, _ = get_pde(
        cfg['pde_type'], json.dumps(pde_params), 'mse')

    nr = int(x_val) if cfg['num_res_from_x'] else cfg['num_res']
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=nr, device=DEVICE)

    top_n = max(k_values)
    tag = f'{cfg["y_label"]}={pde_param} {cfg["x_key"]}={x_val} s={seed}'
    print(f'  Computing (top_n={top_n}) for {tag} ...', flush=True)

    Q = {}
    for comp in ['total', 'pde', 'bc', 'ic']:
        t0 = time.time()
        V, eigs = _eigvecs_poweriter(model, x, t, loss_func, comp, top_n, max_iter)
        Q[comp] = V
        print(f'    {comp:5s}: {time.time()-t0:.1f}s  '
              f'top-3={[f"{e:.1f}" for e in eigs[:3]]}', flush=True)

    result = {'pde_param': pde_param, 'x_val': x_val, 'seed': seed}
    for k in k_values:
        k_eff = min(k, min(Q[c].shape[1] for c in Q))
        result[k] = {f'{c1}_{c2}': subspace_overlap(Q[c1], Q[c2], k_eff)
                     for c1, c2 in PAIRS}

    del model
    return result


# ─────────────────────────────────────────────────────────────────────────────
def aggregate_runs(results, k_values):
    from collections import defaultdict
    buckets = defaultdict(list)
    for r in results:
        buckets[(r['pde_param'], r['x_val'])].append(r)

    rows = []
    for (pp, xv), rlist in sorted(buckets.items()):
        row = {'pde_param': pp, 'x_val': xv, 'n_seeds': len(rlist)}
        for k in k_values:
            for c1, c2 in PAIRS:
                key = f'{c1}_{c2}'
                vals = [r[k][key] for r in rlist]
                row[f'pi_pair_{c1}_{c2}_k{k}'] = float(np.mean(vals))
            row[f'pi_avg_ov_k{k}'] = float(np.mean(
                [r[k][f'{c1}_{c2}'] for r in rlist for c1, c2 in PAIRS]))
        rows.append(row)
    return rows


def load_run_metrics(run_dir):
    p = os.path.join(run_dir, 'run_metrics.npz')
    if not os.path.exists(p):
        return None
    z = np.load(p, allow_pickle=True)
    return {'train_loss': float(z['train_loss_total']),
            'test_l2re':  float(z['test_l2_rel_error'])}


def build_full_table(exp, ov_rows, k_values):
    """Merge overlap rows with train_loss/test_l2re from run_metrics."""
    cfg  = EXP_CONFIGS[exp]
    runs = parse_runs(exp)

    # group metrics by (pde_param, x_val)
    from collections import defaultdict
    metrics_bucket = defaultdict(list)
    for pp, xv, seed, run_dir in runs:
        m = load_run_metrics(run_dir)
        if m:
            metrics_bucket[(pp, xv)].append(m)

    # merge
    met_by_key = {}
    for (pp, xv), mlist in metrics_bucket.items():
        met_by_key[(pp, xv)] = {
            'train_loss': float(np.mean([m['train_loss'] for m in mlist])),
            'test_l2re':  float(np.mean([m['test_l2re']  for m in mlist])),
        }

    full = []
    for row in ov_rows:
        key = (row['pde_param'], row['x_val'])
        m = met_by_key.get(key, {'train_loss': np.nan, 'test_l2re': np.nan})
        full.append({**row, **m})
    return full


def save_csv(rows, k_values, path):
    if not rows:
        return
    fields = ['pde_param', 'x_val', 'n_seeds', 'train_loss', 'test_l2re']
    for k in k_values:
        fields.append(f'pi_avg_ov_k{k}')
        for c1, c2 in PAIRS:
            fields.append(f'pi_pair_{c1}_{c2}_k{k}')
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction='ignore')
        w.writeheader()
        w.writerows(rows)
    print(f'Saved CSV → {path}', flush=True)


# ─────────────────────────────────────────────────────────────────────────────
def plot_phase(rows, exp, k_values, out_png):
    cfg       = EXP_CONFIGS[exp]
    x_label   = cfg['x_label']
    y_label   = cfg['y_label']
    transpose = cfg.get('plot_transpose', False)

    # Optional whitelist filters (applied before building the grid)
    x_filter = cfg.get('plot_x_filter', None)  # filter on pde_param when transpose=True
    y_filter = cfg.get('plot_y_filter', None)   # filter on x_val   when transpose=True

    if transpose and x_filter is not None:
        rows = [r for r in rows if float(r['pde_param']) in [float(v) for v in x_filter]]
    if transpose and y_filter is not None:
        rows = [r for r in rows if int(r['x_val']) in [int(v) for v in y_filter]]

    pde_params = sorted({r['pde_param'] for r in rows})
    x_vals     = sorted({r['x_val']     for r in rows})

    def mat(metric):
        Z = np.full((len(pde_params), len(x_vals)), np.nan)
        for row in rows:
            pi = pde_params.index(row['pde_param'])
            xi = x_vals.index(row['x_val'])
            v  = row.get(metric, np.nan)
            try:
                Z[pi, xi] = float(v) if np.isfinite(float(v)) else np.nan
            except (TypeError, ValueError):
                pass
        return Z

    panels = [
        ('train_loss', 'Train loss', 'viridis_r'),
        ('test_l2re',  'Test L2 rel. error', 'viridis_r'),
    ]
    for k in k_values:
        panels.append((f'pi_avg_ov_k{k}', f'PI overlap avg  k={k}', 'viridis_r'))

    ncols = 4
    nrows = int(np.ceil(len(panels) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 3.8))
    axes = np.array(axes).flatten()

    for idx, (metric, title, cmap) in enumerate(panels):
        ax = axes[idx]
        Z  = mat(metric)

        if transpose:
            # After transpose: rows=x_vals (depth), cols=pde_params (beta)
            # x-axis = pde_param (beta), y-axis = x_val (depth)
            Zplot = np.ma.masked_invalid(Z.T)
            row_labels = [str(v) for v in x_vals]     # y-axis tick labels (depth)
            col_labels = [str(p) for p in pde_params]  # x-axis tick labels (beta)
            ax_xlabel = y_label   # "beta"
            ax_ylabel = x_label   # "depth"
            n_rows_plot, n_cols_plot = len(x_vals), len(pde_params)
        else:
            Zplot = np.ma.masked_invalid(Z)
            col_labels = [str(v) for v in x_vals]
            row_labels = [str(p) for p in pde_params]
            ax_xlabel = x_label
            ax_ylabel = y_label
            n_rows_plot, n_cols_plot = len(pde_params), len(x_vals)

        vmin = float(np.nanmin(Z)) if not np.all(np.isnan(Z)) else 0.0
        vmax = float(np.nanmax(Z)) if not np.all(np.isnan(Z)) else 1.0
        if vmin == vmax:
            vmax = vmin + 1e-6

        im = ax.imshow(Zplot, aspect='auto', origin='lower',
                       cmap=cmap, vmin=vmin, vmax=vmax)
        ax.set_xticks(range(n_cols_plot))
        ax.set_xticklabels(col_labels, fontsize=8)
        ax.set_yticks(range(n_rows_plot))
        ax.set_yticklabels(row_labels, fontsize=8)
        ax.set_xlabel(ax_xlabel, fontsize=9)
        ax.set_ylabel(ax_ylabel, fontsize=9)
        ax.set_title(title, fontsize=8.5)
        plt.colorbar(im, ax=ax, pad=0.02)

        mid = (vmin + vmax) / 2
        if transpose:
            for yi, xi_val in enumerate(x_vals):
                for xi, pp in enumerate(pde_params):
                    v = Z[pde_params.index(pp), x_vals.index(xi_val)]
                    if np.isfinite(v):
                        ax.text(xi, yi, f'{v:.3f}', ha='center', va='center',
                                fontsize=6, color='white' if v > mid else 'black')
        else:
            for pi in range(len(pde_params)):
                for xi in range(len(x_vals)):
                    v = Z[pi, xi]
                    if np.isfinite(v):
                        ax.text(xi, pi, f'{v:.3f}', ha='center', va='center',
                                fontsize=6, color='white' if v > mid else 'black')

    for idx in range(len(panels), len(axes)):
        axes[idx].set_visible(False)

    fig.suptitle(cfg['title'], fontsize=11, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved plot → {out_png}', flush=True)


# ─────────────────────────────────────────────────────────────────────────────
PAIR_LABELS = {
    'total_pde': 'total ∩ pde',
    'total_bc':  'total ∩ bc',
    'total_ic':  'total ∩ ic',
    'pde_bc':    'pde ∩ bc',
    'pde_ic':    'pde ∩ ic',
    'bc_ic':     'bc ∩ ic',
}

def plot_phase_pairs(rows, exp, k_val, out_png):
    """Phase plot showing all 6 individual pair overlaps at a fixed k."""
    cfg       = EXP_CONFIGS[exp]
    transpose = cfg.get('plot_transpose', False)
    x_filter  = cfg.get('plot_x_filter', None)
    y_filter  = cfg.get('plot_y_filter', None)

    if transpose and x_filter is not None:
        rows = [r for r in rows if float(r['pde_param']) in [float(v) for v in x_filter]]
    if transpose and y_filter is not None:
        rows = [r for r in rows if int(r['x_val']) in [int(v) for v in y_filter]]

    pde_params = sorted({r['pde_param'] for r in rows})
    x_vals     = sorted({r['x_val']     for r in rows})

    pair_keys = [f'{c1}_{c2}' for c1, c2 in PAIRS]   # 6 pairs

    def mat(metric):
        Z = np.full((len(pde_params), len(x_vals)), np.nan)
        for row in rows:
            pi = pde_params.index(row['pde_param'])
            xi = x_vals.index(row['x_val'])
            v  = row.get(metric, np.nan)
            try:
                Z[pi, xi] = float(v) if np.isfinite(float(v)) else np.nan
            except (TypeError, ValueError):
                pass
        return Z

    ncols, nrows = 3, 2
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 4.5, nrows * 3.8))
    axes = axes.flatten()

    for idx, pk in enumerate(pair_keys):
        ax     = axes[idx]
        col    = f'pi_pair_{pk}_k{k_val}'
        Z      = mat(col)

        if transpose:
            Zplot     = np.ma.masked_invalid(Z.T)
            col_lbls  = [str(int(v) if v == int(v) else v) for v in pde_params]
            row_lbls  = [str(int(v) if v == int(v) else v) for v in x_vals]
            ax_xlabel = cfg['y_label']
            ax_ylabel = cfg['x_label']
            n_rows_p, n_cols_p = len(x_vals), len(pde_params)
        else:
            Zplot     = np.ma.masked_invalid(Z)
            col_lbls  = [str(int(v) if v == int(v) else v) for v in x_vals]
            row_lbls  = [str(int(v) if v == int(v) else v) for v in pde_params]
            ax_xlabel = cfg['x_label']
            ax_ylabel = cfg['y_label']
            n_rows_p, n_cols_p = len(pde_params), len(x_vals)

        vmin = float(np.nanmin(Z)) if not np.all(np.isnan(Z)) else 0.0
        vmax = float(np.nanmax(Z)) if not np.all(np.isnan(Z)) else 1.0
        if vmin == vmax:
            vmax = vmin + 1e-6

        im = ax.imshow(Zplot, aspect='auto', origin='lower',
                       cmap='viridis_r', vmin=vmin, vmax=vmax)
        ax.set_xticks(range(n_cols_p))
        ax.set_xticklabels(col_lbls, fontsize=8)
        ax.set_yticks(range(n_rows_p))
        ax.set_yticklabels(row_lbls, fontsize=8)
        ax.set_xlabel(ax_xlabel, fontsize=9)
        ax.set_ylabel(ax_ylabel, fontsize=9)
        ax.set_title(PAIR_LABELS[pk], fontsize=9)
        plt.colorbar(im, ax=ax, pad=0.02)

        mid = (vmin + vmax) / 2
        if transpose:
            for yi, xv in enumerate(x_vals):
                for xi, pp in enumerate(pde_params):
                    v = Z[pde_params.index(pp), x_vals.index(xv)]
                    if np.isfinite(v):
                        ax.text(xi, yi, f'{v:.3f}', ha='center', va='center',
                                fontsize=6, color='white' if v > mid else 'black')
        else:
            for pi in range(len(pde_params)):
                for xi in range(len(x_vals)):
                    v = Z[pi, xi]
                    if np.isfinite(v):
                        ax.text(xi, pi, f'{v:.3f}', ha='center', va='center',
                                fontsize=6, color='white' if v > mid else 'black')

    fig.suptitle(f'{cfg["title"]}  —  pair breakdown  k={k_val}', fontsize=11, y=1.01)
    plt.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches='tight', dpi=150)
    plt.close(fig)
    print(f'Saved pair plot → {out_png}', flush=True)


# ─────────────────────────────────────────────────────────────────────────────
def run_exp(exp, k_values, max_iter, workers, plot_only=False):
    cfg  = EXP_CONFIGS[exp]
    print(f'\n{"="*60}', flush=True)
    print(f'EXP: {exp}  ({cfg["y_label"]} × {cfg["x_key"]}, {cfg["pde_type"]})',
          flush=True)
    print(f'{"="*60}', flush=True)

    if not plot_only:
        runs     = parse_runs(exp)
        done     = load_done_keys(exp)
        pending  = [(pp, xv, s, rd) for (pp, xv, s, rd) in runs
                    if (pp, xv, s) not in done]
        print(f'  {len(runs)} total runs, {len(done)} done, '
              f'{len(pending)} pending  workers={workers}', flush=True)

        lock = threading.Lock()

        def _run(pp, xv, seed, run_dir):
            tag = f'{cfg["y_label"]}={pp} {cfg["x_key"]}={xv} s={seed}'
            print(f'\n[{exp}:{tag}] {run_dir}', flush=True)
            r = compute_one(pp, xv, seed, run_dir, k_values, max_iter, exp)
            if r is not None:
                append_perrun(r, k_values, exp, lock)
                print(f'  [{exp}:{tag}] saved', flush=True)
            return r

        if workers > 1:
            with ThreadPoolExecutor(max_workers=workers) as pool:
                futs = {pool.submit(_run, pp, xv, s, rd): (pp, xv, s)
                        for (pp, xv, s, rd) in pending}
                for fut in as_completed(futs):
                    pp, xv, s = futs[fut]
                    try:
                        fut.result()
                    except Exception as e:
                        print(f'  [ERR] {pp} {xv} {s}: {e}', flush=True)
        else:
            for pp, xv, seed, run_dir in pending:
                _run(pp, xv, seed, run_dir)

    # Aggregate and plot
    all_results = load_all_perrun(exp, k_values)
    if not all_results:
        print(f'  [SKIP plot] no data for {exp}', flush=True)
        return
    ov_rows  = aggregate_runs(all_results, k_values)
    full     = build_full_table(exp, ov_rows, k_values)
    save_csv(full, k_values, cfg['out_csv'])
    plot_phase(full, exp, k_values, cfg['out_png'])
    # Optional: pair breakdown plots
    for k_val in cfg.get('show_pairs_k', []):
        pairs_png = cfg['out_png'].replace('_pi.png', f'_pi_pairs_k{k_val}.png')
        plot_phase_pairs(full, exp, k_val, pairs_png)


# ─────────────────────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp',       nargs='+', default=None,
                        choices=ALL_EXPS,
                        help='Which experiment(s) to run (default: all)')
    parser.add_argument('--k',         type=int, nargs='+', default=K_VALUES)
    parser.add_argument('--max-iter',  type=int, default=MAX_ITER)
    parser.add_argument('--workers',   type=int, default=1)
    parser.add_argument('--plot-only', action='store_true')
    args = parser.parse_args()

    exps = args.exp if args.exp else ALL_EXPS
    print(f'Experiments: {exps}', flush=True)
    print(f'k={args.k}  max_iter={args.max_iter}  workers={args.workers}',
          flush=True)

    for exp in exps:
        run_exp(exp, args.k, args.max_iter, args.workers, args.plot_only)

    print('\nAll done.', flush=True)


if __name__ == '__main__':
    main()
