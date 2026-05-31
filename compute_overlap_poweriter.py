#!/usr/bin/env python3
"""
compute_overlap_poweriter.py
============================
Recompute Hessian subspace overlap for arch_depth runs using
pyhessian's eigenvalues() (power iteration, max_num_iter=100)
instead of Lanczos, then append results to the phase plot for comparison.

Usage:
  python compute_overlap_poweriter.py             # run all arch_depth
  python compute_overlap_poweriter.py --k 20      # only k=20
  python compute_overlap_poweriter.py --plot-only # replot from saved CSV
  python compute_overlap_poweriter.py --workers 6 # parallel workers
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

ROOT      = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

# ── experiment targets (set by --exp flag) ────────────────────────────────
EXP_CONFIGS = {
    'arch_depth': {
        'run_dir':    os.path.join(ROOT, 'output', 'arch_depth'),
        'out_csv':    os.path.join(ROOT, 'output', 'arch_depth', 'phase_results_depth_poweriter.csv'),
        'orig_csv':   os.path.join(ROOT, 'output', 'arch_depth', 'phase_results_depth.csv'),
        'out_png':    os.path.join(ROOT, 'output', 'all_phase_plots', '01b_arch_depth_poweriter_vs_lanczos.png'),
        'run_re':     r'^convection_beta_(\d+\.?\d*)_nf\d+_w64_d(\d+)_seed(\d+)_original$',
        'x_key':      'depth',   # x-axis of phase plot
        'x_label':    'depth',
        'orig_x_key': 'arch_val',
        'title':      'arch_depth  (convection, beta x depth)',
    },
    'numres': {
        'run_dir':    os.path.join(ROOT, 'output', 'exp_numres'),
        'out_csv':    os.path.join(ROOT, 'output', 'exp_numres', 'phase_results_numres_poweriter.csv'),
        'orig_csv':   os.path.join(ROOT, 'output', 'exp_numres', 'phase_results.csv'),
        'out_png':    os.path.join(ROOT, 'output', 'all_phase_plots', '09b_numres_poweriter_vs_lanczos.png'),
        'run_re':     r'^convection_beta_(\d+\.?\d*)_nf(\d+)_w64_d4_seed(\d+)_original$',
        'x_key':      'num_res',
        'x_label':    'num_res',
        'orig_x_key': 'y_val',
        'title':      'exp_numres  (convection, beta x num_res, d=4)',
    },
}

# defaults (overridden by --exp)
ARCH_DIR  = EXP_CONFIGS['arch_depth']['run_dir']
OUT_CSV   = EXP_CONFIGS['arch_depth']['out_csv']
ORIG_CSV  = EXP_CONFIGS['arch_depth']['orig_csv']
OUT_PNG   = EXP_CONFIGS['arch_depth']['out_png']

K_VALUES  = [20, 40, 60, 80, 100]
MAX_ITER  = 100
DATA_SEED = 0
NF        = 10000
DEVICE    = 'cpu'

PAIRS = [('total','pde'),('total','bc'),('total','ic'),
         ('pde','bc'),('pde','ic'),('bc','ic')]
COMP_LOSS_KEY = {'total': None, 'pde': 'res', 'bc': 'bc', 'ic': 'ic'}


# ─────────────────────────────────────────────────────────────────────────────
def _imports():
    import torch
    from src.models import PINN
    from src.train_utils import get_pde, get_data, set_random_seed, predict
    from src.pyhessian import hessian
    return torch, PINN, get_pde, get_data, set_random_seed, predict, hessian


def subspace_overlap(Q1, Q2, k):
    A = Q1[:, :k].astype(np.float64).T @ Q2[:, :k].astype(np.float64)
    return float(np.sum(A**2)) / k


def _eigvecs_poweriter(model, x, t, loss_func, comp, top_n, max_iter):
    """Return (num_params, top_n) matrix of eigenvectors via power iteration."""
    torch, _, _, _, _, predict, hessian_cls = _imports()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    h = hessian_cls(model, predict, loss_func, data=(xf, tf),
                    device=DEVICE, loss_comp=COMP_LOSS_KEY[comp])
    eigs, evecs, _ = h.eigenvalues(max_num_iter=max_iter, tol=1e-3, top_n=top_n)
    # evecs[i] is a list of param tensors; flatten each to a numpy vector
    V = np.column_stack([
        np.concatenate([v.detach().cpu().numpy().flatten() for v in ev])
        for ev in evecs
    ])   # (num_params, top_n)
    # QR-orthonormalize columns (same post-processing as Lanczos in compute_overlap_item.py)
    # Power iteration with GS deflation accumulates numerical errors for large top_n;
    # QR ensures V^T V = I so that subspace_overlap stays in [0, 1].
    Q, _ = np.linalg.qr(V.astype(np.float64), mode='reduced')
    return Q, eigs


def parse_runs(cfg):
    """Return list of (beta, x_val, seed, run_dir) using cfg's regex."""
    runs = []
    run_dir = cfg['run_dir']
    pattern = cfg['run_re']
    for name in sorted(os.listdir(run_dir)):
        m = re.match(pattern, name)
        if m:
            runs.append((float(m.group(1)), int(m.group(2)),
                         int(m.group(3)), os.path.join(run_dir, name)))
    return runs


# ─────────────────────────────────────────────────────────────────────────────
def compute_one(beta, x_val, seed, run_dir, k_values, max_iter):
    """Compute power-iter overlap for a single run. Returns dict of results."""
    torch, PINN, get_pde, get_data, set_random_seed, predict, _ = _imports()

    # --- load model ---
    cfg_path = os.path.join(run_dir, 'model_config.json')
    if not os.path.exists(cfg_path):
        print(f'  [SKIP] no model_config.json in {run_dir}', flush=True)
        return None
    with open(cfg_path) as f:
        cfg = json.load(f)
    hd = int(cfg.get('hidden_dim', 50))
    nl = int(cfg.get('num_layer', cfg.get('num_layers', 4)))
    model = PINN(in_dim=2, hidden_dim=hd, out_dim=1, num_layer=nl).to(DEVICE)
    ckpts = sorted(glob.glob(os.path.join(run_dir, 'model_e*.pt')))
    if not ckpts:
        print(f'  [SKIP] no checkpoint in {run_dir}', flush=True)
        return None
    model.load_state_dict(torch.load(ckpts[-1], map_location=DEVICE))
    model.eval()

    # --- data ---
    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(beta)}), 'mse')
    set_random_seed(DATA_SEED)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NF, device=DEVICE)

    # top_n needed = max(k_values)
    top_n = max(k_values)
    print(f'  Computing eigenvectors (top_n={top_n}, max_iter={max_iter}) '
          f'for β={beta} x={x_val} s={seed} ...', flush=True)

    Q = {}
    eigs_info = {}
    for comp in ['total', 'pde', 'bc', 'ic']:
        import time
        t0 = time.time()
        V, eigs = _eigvecs_poweriter(model, x, t, loss_func, comp, top_n, max_iter)
        Q[comp] = V
        eigs_info[comp] = eigs
        print(f'    {comp:5s}: {time.time()-t0:.1f}s  '
              f'top-3 eigs = {[f"{e:.1f}" for e in eigs[:3]]}', flush=True)

    result = {'beta': beta, 'x_val': x_val, 'seed': seed}
    for k in k_values:
        n_ritz = min(Q[c].shape[1] for c in Q)
        k_eff = min(k, n_ritz)
        pairs_ov = {}
        for (c1, c2) in PAIRS:
            pairs_ov[f'{c1}_{c2}'] = subspace_overlap(Q[c1], Q[c2], k_eff)
        result[k] = pairs_ov

    del model
    return result


# ─────────────────────────────────────────────────────────────────────────────
def aggregate(results, k_values):
    """Aggregate per-seed results into mean over seeds, per (beta, x_val)."""
    from collections import defaultdict
    buckets = defaultdict(list)
    for r in results:
        buckets[(r['beta'], r['x_val'])].append(r)

    rows = []
    for (beta, x_val), rlist in sorted(buckets.items()):
        row = {'beta': beta, 'x_val': x_val, 'n_seeds': len(rlist)}
        for k in k_values:
            for (c1, c2) in PAIRS:
                key = f'{c1}_{c2}'
                vals = [r[k][key] for r in rlist]
                row[f'pi_pair_{c1}_{c2}_k{k}'] = np.mean(vals)
            all_vals = [r[k][f'{c1}_{c2}']
                        for r in rlist for (c1, c2) in PAIRS]
            row[f'pi_avg_ov_k{k}'] = np.mean(all_vals)
        rows.append(row)
    return rows


def save_csv(rows, k_values, path):
    if not rows:
        return
    fieldnames = ['beta', 'x_val', 'n_seeds']
    for k in k_values:
        fieldnames.append(f'pi_avg_ov_k{k}')
        for (c1, c2) in PAIRS:
            fieldnames.append(f'pi_pair_{c1}_{c2}_k{k}')
    with open(path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)
    print(f'Saved → {path}', flush=True)


# ─────────────────────────────────────────────────────────────────────────────
def load_orig_csv(path, x_key):
    """Load original Lanczos-based phase results into dict[(beta, x_val)] -> row."""
    data = {}
    if not os.path.exists(path):
        return data
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            b = float(row['beta'])
            xv = int(float(row[x_key]))
            data[(b, xv)] = row
    return data


def load_pi_csv(path):
    data = {}
    if not os.path.exists(path):
        return data
    with open(path) as f:
        reader = csv.DictReader(f)
        for row in reader:
            b = float(row['beta'])
            xv = int(float(row['x_val']))
            data[(b, xv)] = row
    return data


# ─────────────────────────────────────────────────────────────────────────────
PAIR_LABELS = {
    'total_pde': 'Tot–PDE', 'total_bc': 'Tot–BC', 'total_ic': 'Tot–IC',
    'pde_bc':    'PDE–BC',  'pde_ic':   'PDE–IC', 'bc_ic':    'BC–IC',
}


def plot_comparison(orig_data, pi_data, k_values, out_png, cfg):
    """
    Side-by-side phase heatmaps: Lanczos avg overlap vs Power-iter avg overlap.
    One row per k value.
    """
    all_keys = set(orig_data.keys()) | set(pi_data.keys())
    betas  = sorted({b for (b, _) in all_keys})
    depths = sorted({d for (_, d) in all_keys})

    n_rows = len(k_values)
    n_cols = 2   # Lanczos | Power-iter
    fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 5, n_rows * 3.5),
                             squeeze=False)

    cmap = 'RdYlGn'

    for row_i, k in enumerate(k_values):
        for col_i, (label, src) in enumerate([('Lanczos', orig_data),
                                               ('Power-iter (100)', pi_data)]):
            ax = axes[row_i][col_i]
            mat = np.full((len(betas), len(depths)), np.nan)
            for bi, b in enumerate(betas):
                for di, d in enumerate(depths):
                    key = (b, d)
                    if key not in src:
                        continue
                    row = src[key]
                    if label == 'Lanczos':
                        v = row.get(f'avg_ov_k{k}')
                    else:
                        v = row.get(f'pi_avg_ov_k{k}')
                    if v is not None:
                        try:
                            mat[bi, di] = float(v)
                        except (ValueError, TypeError):
                            pass

            vmax = np.nanmax(mat) if not np.all(np.isnan(mat)) else 1.0
            im = ax.imshow(mat, aspect='auto', cmap=cmap,
                           vmin=0, vmax=max(vmax, 0.01),
                           origin='lower')
            ax.set_xticks(range(len(depths)))
            ax.set_xticklabels(depths)
            ax.set_yticks(range(len(betas)))
            ax.set_yticklabels([f'β={b:.0f}' for b in betas])
            ax.set_xlabel(cfg['x_label'])
            if col_i == 0:
                ax.set_ylabel(f'k={k}')
            ax.set_title(f'{label}  (avg overlap, k={k})')

            # annotate cells
            for bi in range(len(betas)):
                for di in range(len(depths)):
                    v = mat[bi, di]
                    if not np.isnan(v):
                        ax.text(di, bi, f'{v:.2f}', ha='center', va='center',
                                fontsize=7, color='black')
            plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.suptitle(f'Hessian Subspace Overlap: Lanczos vs Power-iteration ({cfg["title"]})',
                 fontsize=11, y=1.01)
    fig.tight_layout()
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    fig.savefig(out_png, bbox_inches='tight', dpi=120)
    plt.close(fig)
    print(f'Saved → {out_png}', flush=True)


# ─────────────────────────────────────────────────────────────────────────────
def _load_done_keys(csv_path):
    """Return set of (beta, x_val, seed) already saved in per-run CSV."""
    done = set()
    raw_path = csv_path.replace('.csv', '_perrun.csv')
    if not os.path.exists(raw_path):
        return done
    with open(raw_path) as f:
        for row in csv.DictReader(f):
            try:
                done.add((float(row['beta']), int(float(row['x_val'])),
                           int(float(row['seed']))))
            except Exception:
                pass
    return done


def _append_perrun_csv(result, k_values, csv_path, lock):
    """Append one run's result to a per-run CSV (with lock)."""
    raw_path = csv_path.replace('.csv', '_perrun.csv')
    fieldnames = ['beta', 'x_val', 'seed']
    for k in k_values:
        for (c1, c2) in PAIRS:
            fieldnames.append(f'pair_{c1}_{c2}_k{k}')
    row = {'beta': result['beta'], 'x_val': result['x_val'],
           'seed': result['seed']}
    for k in k_values:
        for (c1, c2) in PAIRS:
            row[f'pair_{c1}_{c2}_k{k}'] = result[k][f'{c1}_{c2}']
    with lock:
        write_header = not os.path.exists(raw_path)
        with open(raw_path, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=fieldnames)
            if write_header:
                w.writeheader()
            w.writerow(row)


def _load_all_perrun(csv_path, k_values):
    """Re-load all per-run results from incremental CSV into result dicts."""
    raw_path = csv_path.replace('.csv', '_perrun.csv')
    results = []
    if not os.path.exists(raw_path):
        return results
    with open(raw_path) as f:
        for row in csv.DictReader(f):
            r = {'beta': float(row['beta']),
                 'x_val': int(float(row['x_val'])),
                 'seed': int(float(row['seed']))}
            for k in k_values:
                r[k] = {f'{c1}_{c2}': float(row[f'pair_{c1}_{c2}_k{k}'])
                        for (c1, c2) in PAIRS}
            results.append(r)
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--exp',       default='numres',
                        choices=list(EXP_CONFIGS.keys()),
                        help='Which experiment to process (default: numres)')
    parser.add_argument('--k',         type=int, nargs='+', default=None)
    parser.add_argument('--max-iter',  type=int, default=MAX_ITER)
    parser.add_argument('--plot-only', action='store_true')
    parser.add_argument('--beta',      type=float, nargs='+', default=None)
    parser.add_argument('--x-val',     type=int,   nargs='+', default=None,
                        help='Restrict to specific x-axis values (depth / num_res)')
    parser.add_argument('--workers',   type=int,   default=1,
                        help='Parallel workers for compute_one (default: 1)')
    args = parser.parse_args()

    cfg      = EXP_CONFIGS[args.exp]
    k_values = args.k if args.k else K_VALUES
    max_iter = args.max_iter

    if not args.plot_only:
        runs = parse_runs(cfg)
        if args.beta:
            runs = [r for r in runs if r[0] in args.beta]
        if args.x_val:
            runs = [r for r in runs if r[1] in args.x_val]

        # skip already-done runs (incremental resume)
        done_keys = _load_done_keys(cfg['out_csv'])
        pending = [(b, xv, s, rd) for (b, xv, s, rd) in runs
                   if (b, xv, s) not in done_keys]
        print(f'[{args.exp}] Found {len(runs)} run(s), '
              f'{len(done_keys)} already done, '
              f'{len(pending)} remaining.  '
              f'k={k_values}  max_iter={max_iter}  workers={args.workers}')

        csv_lock = threading.Lock()

        def _run_one(beta, x_val, seed, run_dir):
            tag = f'β={beta} x={x_val} s={seed}'
            print(f'\n[{tag}] {run_dir}', flush=True)
            r = compute_one(beta, x_val, seed, run_dir, k_values, max_iter)
            if r is not None:
                _append_perrun_csv(r, k_values, cfg['out_csv'], csv_lock)
                print(f'  [{tag}] saved to incremental CSV', flush=True)
            return r

        if args.workers > 1:
            with ThreadPoolExecutor(max_workers=args.workers) as pool:
                futs = {pool.submit(_run_one, b, xv, s, rd): (b, xv, s)
                        for (b, xv, s, rd) in pending}
                for fut in as_completed(futs):
                    b, xv, s = futs[fut]
                    try:
                        fut.result()
                    except Exception as e:
                        print(f'  [ERR] β={b} x={xv} s={s}: {e}', flush=True)
        else:
            for beta, x_val, seed, run_dir in pending:
                _run_one(beta, x_val, seed, run_dir)

        # aggregate all per-run results (done + newly computed) and write final CSV
        all_results = _load_all_perrun(cfg['out_csv'], k_values)
        agg = aggregate(all_results, k_values)
        save_csv(agg, k_values, cfg['out_csv'])

    # --- plot ---
    orig_data = load_orig_csv(cfg['orig_csv'], cfg['orig_x_key'])
    pi_data   = load_pi_csv(cfg['out_csv'])
    kv        = k_values if not args.plot_only else K_VALUES

    if orig_data or pi_data:
        plot_comparison(orig_data, pi_data, kv, cfg['out_png'], cfg)
    else:
        print('No data to plot.')


if __name__ == '__main__':
    main()
