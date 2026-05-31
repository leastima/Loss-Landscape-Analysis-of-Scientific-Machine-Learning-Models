#!/usr/bin/env python3
"""
For each training checkpoint, count how many Ritz eigenvalues exceed each
10^n threshold – for all 4 loss components (total, pde, bc, ic).

total  → ritz_eigs already saved in snap_e*.npz  (no recomputation)
pde/bc/ic → Lanczos on saved model_e*.pt checkpoints

Output: output/hessian_distribution/<run_stem>.csv
Columns:
    epoch, component, n_gt_<thr>, ...  (one column per threshold)

Usage:
    python compute_eigenvalue_distribution.py \\
        --pde convection --param 30 --init-seed 0 --init original
    python compute_eigenvalue_distribution.py --dir <run_dir>
"""
import argparse, os, sys, json
import numpy as np
import pandas as pd

sys.path.insert(0, '.')
from src.models import PINN
from src.pyhessian import hessian
from src.train_utils import set_random_seed, get_pde, get_data, predict

DEVICE      = 'cpu'
NUM_LANCZOS = 150   # Lanczos iterations for per-component (matches snapshot)
DATA_SEED   = 0
NF          = 10000

# Thresholds: count eigenvalues STRICTLY GREATER than each value
THRESHOLDS = [-1e4, -1e3, -1e2, -1e1, -1.0, 0.0,
               1.0,  1e1,  1e2,  1e3,  1e4]

COMP_MAP = {          # loss_comp arg for pyhessian.hessian()
    'pde': 'res',
    'bc':  'bc',
    'ic':  'ic',
}

OUT_BASE = 'output/hessian_distribution'


# ── helpers ──────────────────────────────────────────────────────────────────

def threshold_col(t):
    """Column name for threshold t, e.g. 0.0 → 'n_gt_0', 1e3 → 'n_gt_1e3'."""
    if t == 0.0:
        return 'n_gt_0'
    sign = 'neg_' if t < 0 else ''
    v = abs(t)
    exp = int(round(np.log10(v)))
    if v == 10 ** exp:
        return f'n_gt_{sign}1e{exp}' if exp != 0 else f'n_gt_{sign}1'
    return f'n_gt_{sign}{v:.0e}'


THR_COLS = [threshold_col(t) for t in THRESHOLDS]


def count_above(eigs):
    """Return dict {col: count} for one array of eigenvalues."""
    eigs = np.asarray(eigs, dtype=float).flatten()
    return {col: int(np.sum(eigs > t)) for col, t in zip(THR_COLS, THRESHOLDS)}


def load_snap_eigs(snap_path):
    """Load ritz_eigs (total Hessian) from a snapshot file."""
    d = np.load(snap_path, allow_pickle=True)
    return np.asarray(d['ritz_eigs'], dtype=float).flatten()


def compute_comp_eigs(model_path, model, x, t, loss_func, comp):
    """Load model weights and run Lanczos for one loss component."""
    model.load_state_dict(
        __import__('torch').load(model_path, map_location=DEVICE))
    model.eval()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    h = hessian(model, predict, loss_func,
                data=(xf, tf), loss_comp=COMP_MAP[comp], device=DEVICE)
    _, _, ritz_eigs_list, _ = h.lanczos_with_ritz(
        num_iter=NUM_LANCZOS, num_run=1)
    return ritz_eigs_list[0].flatten()   # (NUM_LANCZOS,) sorted descending


# ── main ─────────────────────────────────────────────────────────────────────

def run(run_dir, pde_type, param_value):
    snap_files  = sorted(f for f in os.listdir(run_dir)
                         if f.startswith('snap_e') and f.endswith('.npz'))
    model_files = {
        int(f[len('model_e'):-len('.pt')]): os.path.join(run_dir, f)
        for f in os.listdir(run_dir)
        if f.startswith('model_e') and f.endswith('.pt')
    }
    if not snap_files:
        sys.exit(f'No snap_e*.npz found in {run_dir}')
    if not model_files:
        sys.exit(f'No model_e*.pt found in {run_dir}')

    # ── Setup PDE + data (fixed DATA_SEED) ───────────────────────────────────
    set_random_seed(DATA_SEED)
    pkey = 'beta' if pde_type == 'convection' else 'rho'
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps({pkey: float(param_value)}), 'mse')
    x, t, _ = get_data(x_range, t_range, 257, 101,
                       random=True, num_res_samples=NF, device=DEVICE)
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)

    rows = []
    n_snaps = len(snap_files)

    for idx, snap_fname in enumerate(snap_files):
        epoch = int(snap_fname[len('snap_e'):-len('.npz')])
        snap_path = os.path.join(run_dir, snap_fname)
        print(f'[{idx+1}/{n_snaps}] epoch={epoch}', flush=True)

        # ── total: read directly from snapshot ───────────────────────────────
        eigs_total = load_snap_eigs(snap_path)
        rows.append({'epoch': epoch, 'component': 'total',
                     **count_above(eigs_total)})

        # ── pde / bc / ic: load model and run Lanczos ────────────────────────
        # find nearest saved model checkpoint
        avail = sorted(model_files.keys())
        nearest = min(avail, key=lambda e: abs(e - epoch))
        model_path = model_files[nearest]
        if nearest != epoch:
            print(f'  (using model_e{nearest:04d}.pt for epoch {epoch})',
                  flush=True)

        for comp in ('pde', 'bc', 'ic'):
            print(f'  [{comp}] Lanczos …', end=' ', flush=True)
            eigs = compute_comp_eigs(model_path, model, x, t, loss_func, comp)
            rows.append({'epoch': epoch, 'component': comp,
                         **count_above(eigs)})
            print(f'max={eigs.max():.2e}', flush=True)

    df = pd.DataFrame(rows, columns=['epoch', 'component'] + THR_COLS)
    df = df.sort_values(['component', 'epoch']).reset_index(drop=True)
    return df


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--dir',       default=None)
    parser.add_argument('--pde',       default='convection',
                        choices=['convection', 'reaction'])
    parser.add_argument('--param',     type=float, default=30)
    parser.add_argument('--init-seed', type=int,   default=0)
    parser.add_argument('--init',      default='original',
                        choices=['xavier', 'kaiming', 'original'])
    args = parser.parse_args()

    if args.dir:
        run_dir = args.dir
        stem = os.path.basename(run_dir.rstrip('/'))
        pde_type, param_value = args.pde, args.param
    else:
        pv      = float(args.param)
        pkey    = 'beta' if args.pde == 'convection' else 'rho'
        run_dir = f'output/paper_analysis/{args.pde}_{pkey}_{pv}_seed{args.init_seed}_{args.init}'
        stem    = f'{args.pde}_{pkey}{pv}_seed{args.init_seed}_{args.init}'
        pde_type, param_value = args.pde, pv

    if not os.path.isdir(run_dir):
        sys.exit(f'Directory not found: {run_dir}')

    print(f'Run dir : {run_dir}')
    print(f'Thresholds: {THRESHOLDS}')
    print(f'Columns   : {THR_COLS}\n')

    df = run(run_dir, pde_type, param_value)

    os.makedirs(OUT_BASE, exist_ok=True)
    out_csv = os.path.join(OUT_BASE, f'{stem}.csv')
    df.to_csv(out_csv, index=False)
    print(f'\nSaved → {out_csv}')
    print(df.to_string())
