#!/usr/bin/env python3
"""
run_exp_zd.py
=============
Two-Matrix Conditioning Experiment: do component-Hessian overlaps predict
how the total Hessian inherits ill-conditioning from its parts?

Loss decomposition
------------------
    L = L_pde + L_bc + L_ic
    H_total = H_pde + (H_bc + H_ic)
            ≡ A1   +  A2          (A2 := H_BIC, "boundary+initial")

Two-matrix abstraction is the main story.  We additionally measure the
three-matrix breakdown {H_pde, H_bc, H_ic} as sanity check that the
BC+IC merge into a single "constraint" matrix is faithful (i.e.
ov(bc,ic) should dominate ov(pde,bc), ov(pde,ic)).

Per-component metrics
---------------------
For each component  c ∈ {total, pde, bc, ic, BIC}:

    lambda_max_c      = λ_1
    lambda_at_k_c     = λ_{k*}                  (last eigval in ZD subspace)
    lambda_min_pos_c  = smallest positive eigval in top-100
    kappa_eff_c       = λ_1 / λ_{k*}            (Ghorbani 2019 style)
    kappa_full_c      = λ_1 / λ_min_pos         (Roy-Vetterli pseudo-κ)
    sr_c              = Σ_{i≤100} λ_i² / λ_1²   (top-100 stable rank approx)
    k_zd_c            = ZD-selected outlier count

Pair overlaps  (k_pair = min(k_zd_A, k_zd_B);  Q_A^T Q_B Frobenius² / k_pair)
----------------------------------------------------------------------------
    PRIMARY            ov_pde_BIC
    Two-matrix support ov_total_pde,  ov_total_BIC
    Three-matrix sanity ov_pde_bc, ov_pde_ic, ov_bc_ic
    Aggregate          ov_avg_3sanity = mean(pde-bc, pde-ic, bc-ic)

Sweep
-----
    Convection (default):  β ∈ {10, 30, 50}  × width × n_res × seeds  → 135 runs
    Reaction:              ρ ∈ {1, 3, 5}    × same width / n_res / seeds → 135 runs
        ``python run_exp_zd.py --pde reaction …``

CLI
---
    python run_exp_zd.py                # train + compute + plot (convection)
    python run_exp_zd.py --pde reaction # same grid on Fisher–KPP reaction
    python run_exp_zd.py --train-only
    python run_exp_zd.py --compute-only
    python run_exp_zd.py --plot-only
    python run_exp_zd.py --workers 6
"""
import argparse
import csv
import glob
import json
import os
import subprocess
import sys
import threading
import time
import warnings
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

warnings.filterwarnings('ignore')

ROOT       = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
VENV_PY    = os.path.join(ROOT, '.venv', 'bin', 'python3')

# ── Experiment grid (PDE / param list set by set_experiment) ────────────────
WIDTHS       = [16, 64, 128]
NUM_RES_LIST = [500, 2000, 8000]
SEEDS        = [0, 1, 2, 3, 4]
NUM_LAYERS   = 3
TOTAL_EPOCHS = 500
TOP_K_MAX    = 100        # Lanczos cap; ZD k* is selected within this
LANCZOS_ITER = 160        # 1.6 × top-K, matches recommended margin
SLQ_ITER     = 100
SLQ_RUNS     = 1
ZD_EPS       = 1e-10
DEVICE       = 'cpu'

# Globals mutated by set_experiment() before any train/compute/plot.
PDE          = 'convection'
PARAMS       = [10.0, 30.0, 50.0]   # β for convection, ρ for reaction
PARAM_AXIS   = 'β'                  # x-axis label on phase plots
OUT_BASE     = ''                   # filled by set_experiment
PERRUN_CSV   = ''                   # filled by set_experiment
PARAM_COLORS = {}                   # param → colour for scatter legends


def set_experiment(pde: str):
    """Select PDE family, PDE-specific parameter grid, and output directory."""
    global PDE, PARAMS, PARAM_AXIS, OUT_BASE, PERRUN_CSV, PARAM_COLORS
    if pde == 'convection':
        PDE = 'convection'
        PARAMS = [10.0, 30.0, 50.0]
        PARAM_AXIS = 'β'
        OUT_BASE = os.path.join(ROOT, 'output', f'exp_d{NUM_LAYERS}_zd')
        PARAM_COLORS = {10.0: '#1f77b4', 30.0: '#ff7f0e', 50.0: '#2ca02c'}
    elif pde == 'reaction':
        PDE = 'reaction'
        PARAMS = [1.0, 3.0, 5.0]
        PARAM_AXIS = 'ρ'
        OUT_BASE = os.path.join(ROOT, 'output', f'exp_d{NUM_LAYERS}_zd_reaction')
        PARAM_COLORS = {1.0: '#1f77b4', 3.0: '#ff7f0e', 5.0: '#2ca02c'}
    else:
        raise ValueError(f'--pde must be convection or reaction (got {pde!r})')
    PERRUN_CSV = os.path.join(OUT_BASE, 'perrun.csv')


set_experiment('convection')  # default; main() may switch via --pde

# ── Components and overlap pairs ───────────────────────────────────────────
# Display name → loss_comp argument for src.pyhessian.hessian().
# The 'data' loss_comp option implements H_bc + H_ic in a single backward.
COMPS         = ['total', 'pde', 'bc', 'ic', 'BIC']
COMP_LOSS_KEY = {'total': None, 'pde': 'res',
                 'bc':    'bc', 'ic':  'ic', 'BIC': 'data'}

# Pairs we measure overlap for, in the order they go into the CSV.
OVERLAP_PAIRS = [
    # primary two-matrix story
    ('pde',   'BIC'),
    # two-matrix supports (total = A1 + A2 alignment with each part)
    ('total', 'pde'),
    ('total', 'BIC'),
    # three-matrix sanity (validates BC+IC merge)
    ('pde',   'bc'),
    ('pde',   'ic'),
    ('bc',    'ic'),
]
# Pairs averaged in the "three-matrix sanity" aggregate.
SANITY_PAIRS = [('pde', 'bc'), ('pde', 'ic'), ('bc', 'ic')]


# ══════════════════════════════════════════════════════════════════════════
# Run-folder naming (matches run_paper_analysis.py)
# ══════════════════════════════════════════════════════════════════════════
def run_dirname(param, width, num_res, seed):
    pv = float(param)
    arch = f'_w{int(width)}_d{NUM_LAYERS}'
    if PDE == 'convection':
        return (f'convection_beta_{pv}_nf{int(num_res)}{arch}'
                f'_seed{int(seed)}_original')
    if PDE == 'reaction':
        return (f'reaction_rho_{pv}_nf{int(num_res)}{arch}'
                f'_seed{int(seed)}_original')
    raise RuntimeError(f'unknown PDE {PDE}')


def run_dirpath(param, width, num_res, seed):
    return os.path.join(OUT_BASE, run_dirname(param, width, num_res, seed))


def run_is_done(param, width, num_res, seed):
    d = run_dirpath(param, width, num_res, seed)
    if not os.path.isdir(d):
        return False
    if not glob.glob(os.path.join(d, 'model_e*.pt')):
        return False
    if not os.path.exists(os.path.join(d, 'run_metrics.npz')):
        return False
    return True


# ══════════════════════════════════════════════════════════════════════════
# Step 1 — Training (subprocess to run_paper_analysis.py)
# ══════════════════════════════════════════════════════════════════════════
def train_one(param, width, num_res, seed, dry_run=False):
    if run_is_done(param, width, num_res, seed):
        print(f'[train] {PARAM_AXIS}={param} w={width} nf={num_res} s={seed} '
              f'ALREADY DONE', flush=True)
        return True
    cmd = [
        VENV_PY, os.path.join(ROOT, 'run_paper_analysis.py'),
        '--pde', PDE,
        '--param', str(float(param)),
        '--seed', str(seed),
        '--init', 'original',
        '--total-epochs', str(TOTAL_EPOCHS),
        '--n-snaps', '21',
        '--num-res', str(int(num_res)),
        '--hidden-dim', str(int(width)),
        '--num-layers', str(NUM_LAYERS),
        '--out-base', OUT_BASE,
        '--method', 'lbfgs',
        '--skip-density4',
        '--light-snapshots',
        '--keep-last-only',
    ]
    print(f'[train] {PARAM_AXIS}={param} w={width} nf={num_res} s={seed} → starting',
          flush=True)
    if dry_run:
        print('         CMD:', ' '.join(cmd), flush=True)
        return True
    t0 = time.time()
    log_dir = os.path.join(OUT_BASE, 'logs')
    os.makedirs(log_dir, exist_ok=True)
    log_path = os.path.join(
        log_dir, f'train_{PARAM_AXIS}{param}_w{width}_nf{num_res}_s{seed}.log')
    # Limit BLAS threads per subprocess so multiple workers don't
    # oversubscribe the machine.
    sub_env = dict(os.environ)
    sub_env.setdefault('OMP_NUM_THREADS',     '2')
    sub_env.setdefault('MKL_NUM_THREADS',     '2')
    sub_env.setdefault('OPENBLAS_NUM_THREADS', '2')
    sub_env.setdefault('NUMEXPR_NUM_THREADS', '2')
    try:
        with open(log_path, 'w') as logf:
            r = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT,
                                env=sub_env)
        ok = (r.returncode == 0)
    except Exception as e:
        print(f'[train] {PARAM_AXIS}={param} w={width} nf={num_res} s={seed} '
              f'FAILED: {e}', flush=True)
        return False
    elapsed = time.time() - t0
    status = ('DONE' if ok and run_is_done(param, width, num_res, seed)
              else 'FAILED')
    print(f'[train] {PARAM_AXIS}={param} w={width} nf={num_res} s={seed} {status} '
          f'({elapsed:.0f}s)', flush=True)
    return ok and run_is_done(param, width, num_res, seed)


def train_all(workers=1, dry_run=False):
    os.makedirs(OUT_BASE, exist_ok=True)
    todo = []
    for param in PARAMS:
        for width in WIDTHS:
            for num_res in NUM_RES_LIST:
                for seed in SEEDS:
                    todo.append((param, width, num_res, seed))

    if workers <= 1 or dry_run:
        for args in todo:
            train_one(*args, dry_run=dry_run)
        return

    print(f'[train] {len(todo)} runs with {workers} parallel subprocesses',
          flush=True)
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futures = [ex.submit(train_one, *a, dry_run=False) for a in todo]
        for f in as_completed(futures):
            try:
                f.result()
            except Exception as e:
                print(f'[train] worker raised: {e}', flush=True)


# ══════════════════════════════════════════════════════════════════════════
# Step 2 — Hessian metrics via topk_eigenpairs + ZD
# ══════════════════════════════════════════════════════════════════════════
def _imports():
    import torch
    from src.models       import PINN
    from src.train_utils  import get_pde, get_data, set_random_seed, predict
    from src.pyhessian    import hessian
    from src.pick_k       import pick_k_zd
    return torch, PINN, get_pde, get_data, set_random_seed, predict, hessian, pick_k_zd


def stable_rank_topk(eigvals_full, lam_max):
    """Stable rank approximated on the top-K Lanczos subspace:
         sr ≈ Σ_{i≤K} λ_i² / λ_max²
       For PINN Hessians the bulk contributes negligibly to ‖H‖_F²
       once λ_max is dominant, so K=100 is more than enough."""
    if abs(lam_max) < 1e-30:
        return float('nan')
    return float(np.sum(np.asarray(eigvals_full) ** 2) / (lam_max ** 2))


def lam_min_pos(eigvals_full):
    """Smallest positive eigenvalue in the top-K Lanczos pairs.
       Used for κ_full⁺ (Roy-Vetterli pseudo-condition number)."""
    pos = np.asarray(eigvals_full)
    pos = pos[pos > 0]
    return float(pos.min()) if len(pos) else float('nan')


def lam_at_k(eigvals_full, k):
    """k*-th eigenvalue (1-indexed → eigvals_full[k-1]).
       Returns NaN if k <= 0 or k > len(eigvals_full)."""
    if k <= 0 or k > len(eigvals_full):
        return float('nan')
    return float(eigvals_full[k - 1])


def safe_div(a, b):
    if b is None or b == 0 or b != b:
        return float('nan')
    return float(a) / float(b)


def subspace_overlap(Q1, Q2, k):
    """‖Q_1[:, :k]ᵀ Q_2[:, :k]‖_F² / k.  Both inputs assumed orthonormal."""
    if k <= 0:
        return float('nan')
    A = Q1[:, :k].T @ Q2[:, :k]
    return float(np.sum(A ** 2)) / k


def compute_metrics(param, width, num_res, seed):
    """Compute all ZD-based metrics for one trained run."""
    (torch_mod, PINN, get_pde, get_data, set_random_seed,
     predict, hessian_cls, pick_k_zd) = _imports()

    run_dir  = run_dirpath(param, width, num_res, seed)
    cfg_path = os.path.join(run_dir, 'model_config.json')
    if not os.path.exists(cfg_path):
        return None
    with open(cfg_path) as f:
        mc = json.load(f)
    hd = int(mc['hidden_dim'])
    nl = int(mc.get('num_layer', mc.get('num_layers', NUM_LAYERS)))

    model = PINN(in_dim=2, hidden_dim=hd, out_dim=1, num_layer=nl).to(DEVICE)
    ckpts = sorted(glob.glob(os.path.join(run_dir, 'model_e*.pt')))
    if not ckpts:
        return None
    model.load_state_dict(torch_mod.load(ckpts[-1], map_location=DEVICE))
    model.eval()

    if PDE == 'convection':
        pde_params = {'beta': float(param)}
    elif PDE == 'reaction':
        pde_params = {'rho': float(param)}
    else:
        raise RuntimeError(f'unknown PDE {PDE}')
    x_range, t_range, loss_func, _, _ = get_pde(
        PDE, json.dumps(pde_params), 'mse')
    set_random_seed(0)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=int(num_res),
                        device=DEVICE)

    # ── per-component ZD pipeline (build a fresh Hessian for each comp)
    k_zd, eigvals_full, eigvecs_full = {}, {}, {}
    P = None
    t0 = time.time()
    for comp in COMPS:
        # Hessian autograd graph requires fresh requires_grad on residual pts.
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        xf = (xr, x[1], x[2], x[3])
        tf = (tr, t[1], t[2], t[3])
        h  = hessian_cls(model, predict, loss_func, data=(xf, tf),
                          device=DEVICE, loss_comp=COMP_LOSS_KEY[comp])
        if P is None:
            P = sum(p.numel() for p in h.params)

        torch_mod.manual_seed(int(seed) * 1000 + hash(comp) % 997)
        out = pick_k_zd(h,
                        top_k_max    = TOP_K_MAX,
                        eps_ratio    = ZD_EPS,
                        lanczos_iter = LANCZOS_ITER,
                        slq_iter     = SLQ_ITER,
                        slq_runs     = SLQ_RUNS,
                        reorth       = 'cgs2',
                        final_qr     = True)
        k_zd[comp]          = int(out['k'])
        eigvals_full[comp]  = np.asarray(out['eigvals_full'])
        eigvecs_full[comp]  = np.asarray(out['eigvecs_full'])

    # ── per-component derived scalars
    lam_max_all   = {c: float(eigvals_full[c][0])           for c in COMPS}
    lam_at_k_all  = {c: lam_at_k(eigvals_full[c], k_zd[c])  for c in COMPS}
    lam_min_pos_a = {c: lam_min_pos(eigvals_full[c])        for c in COMPS}
    kappa_eff_a   = {c: safe_div(lam_max_all[c], lam_at_k_all[c])
                     for c in COMPS}
    kappa_full_a  = {c: safe_div(lam_max_all[c], lam_min_pos_a[c])
                     for c in COMPS}
    sr_all        = {c: stable_rank_topk(eigvals_full[c], lam_max_all[c])
                     for c in COMPS}

    # ── pairwise overlaps (k_pair = min(k_A, k_B))
    overlaps = {}
    for c1, c2 in OVERLAP_PAIRS:
        kp = min(k_zd[c1], k_zd[c2])
        v  = subspace_overlap(eigvecs_full[c1], eigvecs_full[c2], kp)
        overlaps[f'ov_{c1}_{c2}']    = v
        overlaps[f'kpair_{c1}_{c2}'] = kp
    sanity_vals = [overlaps[f'ov_{c1}_{c2}'] for c1, c2 in SANITY_PAIRS]
    overlaps['ov_avg_3sanity'] = float(np.mean(sanity_vals))

    # ── load training/test metrics
    p_metrics = os.path.join(run_dir, 'run_metrics.npz')
    if os.path.exists(p_metrics):
        z = np.load(p_metrics, allow_pickle=True)
        train_loss = float(z['train_loss_total'])
        test_l2re  = float(z['test_l2_rel_error'])
    else:
        train_loss = float('nan')
        test_l2re  = float('nan')

    elapsed = time.time() - t0
    print(f'  [metrics] {PARAM_AXIS}={param} w={width} nf={num_res} s={seed}  '
          f'P={P}  k_zd={[k_zd[c] for c in COMPS]}  ({elapsed:.1f}s)', flush=True)

    return {
        'pde':        PDE,
        'param':      float(param),
        'width':      width,
        'num_res':    num_res,
        'seed':       seed,
        'train_loss': train_loss,
        'test_l2re':  test_l2re,
        **{f'k_zd_{c}':          k_zd[c]          for c in COMPS},
        **{f'lambda_max_{c}':    lam_max_all[c]   for c in COMPS},
        **{f'lambda_at_k_{c}':   lam_at_k_all[c]  for c in COMPS},
        **{f'lambda_min_pos_{c}':lam_min_pos_a[c] for c in COMPS},
        **{f'kappa_eff_{c}':     kappa_eff_a[c]   for c in COMPS},
        **{f'kappa_full_{c}':    kappa_full_a[c]  for c in COMPS},
        **{f'sr_{c}':            sr_all[c]        for c in COMPS},
        **overlaps,
    }


# ══════════════════════════════════════════════════════════════════════════
# Per-run CSV (incremental + resumable)
# ══════════════════════════════════════════════════════════════════════════
PERRUN_FIELDS = (
    ['pde', 'param', 'width', 'num_res', 'seed', 'train_loss', 'test_l2re']
    + [f'k_zd_{c}'           for c in COMPS]
    + [f'lambda_max_{c}'     for c in COMPS]
    + [f'lambda_at_k_{c}'    for c in COMPS]
    + [f'lambda_min_pos_{c}' for c in COMPS]
    + [f'kappa_eff_{c}'      for c in COMPS]
    + [f'kappa_full_{c}'     for c in COMPS]
    + [f'sr_{c}'             for c in COMPS]
    + [f'ov_{c1}_{c2}'       for c1, c2 in OVERLAP_PAIRS]
    + [f'kpair_{c1}_{c2}'    for c1, c2 in OVERLAP_PAIRS]
    + ['ov_avg_3sanity']
)


def load_done_keys():
    if not os.path.exists(PERRUN_CSV):
        return set()
    done = set()
    with open(PERRUN_CSV) as f:
        for row in csv.DictReader(f):
            try:
                pv = row.get('param', row.get('beta', ''))
                done.add((float(pv),
                          int(float(row['width'])),
                          int(float(row['num_res'])),
                          int(float(row['seed']))))
            except Exception:
                pass
    return done


def append_perrun(row, lock):
    with lock:
        new = not os.path.exists(PERRUN_CSV)
        os.makedirs(os.path.dirname(PERRUN_CSV), exist_ok=True)
        with open(PERRUN_CSV, 'a', newline='') as f:
            w = csv.DictWriter(f, fieldnames=PERRUN_FIELDS)
            if new:
                w.writeheader()
            w.writerow({k: row.get(k, '') for k in PERRUN_FIELDS})


def load_all_perrun():
    if not os.path.exists(PERRUN_CSV):
        return []
    out = []
    with open(PERRUN_CSV) as f:
        for row in csv.DictReader(f):
            try:
                pv = float(row.get('param', row['beta']))
                pde_raw = row.get('pde') or 'convection'
                pde_s = (pde_raw if isinstance(pde_raw, str) else str(pde_raw)).strip()
                r = {'pde':     pde_s or 'convection',
                     'param':   pv,
                     'width':   int(float(row['width'])),
                     'num_res': int(float(row['num_res'])),
                     'seed':    int(float(row['seed']))}
            except Exception:
                continue
            for k in PERRUN_FIELDS[5:]:
                try:
                    r[k] = float(row[k])
                except Exception:
                    r[k] = float('nan')
            out.append(r)
    return out


# ══════════════════════════════════════════════════════════════════════════
# Step 3 — Compute (parallel + resumable)
# ══════════════════════════════════════════════════════════════════════════
def compute_all(workers=1):
    os.makedirs(OUT_BASE, exist_ok=True)
    done = load_done_keys()
    todo = []
    for param in PARAMS:
        for width in WIDTHS:
            for num_res in NUM_RES_LIST:
                for seed in SEEDS:
                    if not run_is_done(param, width, num_res, seed):
                        continue
                    key = (float(param), int(width), int(num_res), int(seed))
                    if key in done:
                        continue
                    todo.append((param, width, num_res, seed))

    if not todo:
        print('[compute] nothing to do — all rows already in CSV.', flush=True)
        return

    print(f'[compute] {len(todo)} runs to process with {workers} worker(s)',
          flush=True)
    lock = threading.Lock()

    def worker(args):
        try:
            row = compute_metrics(*args)
            if row is not None:
                append_perrun(row, lock)
            return args, row is not None
        except Exception as e:
            print(f'  [metrics] {args} FAILED: {e}', flush=True)
            return args, False

    if workers <= 1:
        for args in todo:
            worker(args)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            futures = [ex.submit(worker, a) for a in todo]
            for f in as_completed(futures):
                args, ok = f.result()
                tag = 'OK' if ok else 'FAIL'
                print(f'  [metrics] {args} {tag}', flush=True)


# ══════════════════════════════════════════════════════════════════════════
# Step 4 — Plotting
# ══════════════════════════════════════════════════════════════════════════
def _attach_loss_components(rows):
    """Read each run's last snap_e*.npz (stores losses = [total,pde,bc,ic])
    and attach `loss_pde`, `loss_bc`, `loss_ic`, `loss_bic` to each row.
    Falls back to NaN if the snap file is missing or malformed."""
    for r in rows:
        pv = r.get('param', r.get('beta'))
        d = run_dirpath(pv, r['width'], r['num_res'], r['seed'])
        snaps = sorted(glob.glob(os.path.join(d, 'snap_e*.npz')))
        l_pde = l_bc = l_ic = l_bic = float('nan')
        if snaps:
            try:
                z = np.load(snaps[-1], allow_pickle=True)
                arr = np.asarray(z['losses']).flatten()
                if arr.size >= 4:
                    l_pde = float(arr[1])
                    l_bc  = float(arr[2])
                    l_ic  = float(arr[3])
                    l_bic = l_bc + l_ic
            except Exception:
                pass
        r['loss_pde'] = l_pde
        r['loss_bc']  = l_bc
        r['loss_ic']  = l_ic
        r['loss_bic'] = l_bic
    return rows


def _add_derived_ratios(rows):
    """Add four derived ratios + ov_avg6 per row:
        sr_ratio        = S(total) / (S(pde) + S(BIC))
        lam_max_ratio   = λ_max(total) / (λ_max(pde) + λ_max(BIC))
        kappa_eff_ratio = κ_eff(total) / max(κ_eff(pde), κ_eff(BIC))
        kappa_full_ratio= κ_full(total) / max(κ_full(pde), κ_full(BIC))
        ov_avg6         = mean of all 6 pairwise overlaps in OVERLAP_PAIRS
    """
    ov_keys = [f'ov_{c1}_{c2}' for c1, c2 in OVERLAP_PAIRS]
    for r in rows:
        sr_t, sr_p, sr_b = r['sr_total'], r['sr_pde'], r['sr_BIC']
        r['sr_ratio'] = safe_div(sr_t, (sr_p + sr_b)) if sr_p + sr_b > 0 \
                         else float('nan')
        r['lam_max_ratio'] = safe_div(
            r['lambda_max_total'],
            r['lambda_max_pde'] + r['lambda_max_BIC'])
        r['kappa_eff_ratio'] = safe_div(
            r['kappa_eff_total'],
            max(r['kappa_eff_pde'], r['kappa_eff_BIC']))
        r['kappa_full_ratio'] = safe_div(
            r['kappa_full_total'],
            max(r['kappa_full_pde'], r['kappa_full_BIC']))
        vals = [r[k] for k in ov_keys
                if r.get(k, float('nan')) == r.get(k, float('nan'))]
        r['ov_avg6'] = float(np.mean(vals)) if vals else float('nan')
    return rows


def _agg_grid(rows, key, param, width, num_res, agg=np.nanmean, log=False):
    """Aggregate matching rows → scalar.  NaN if no rows."""
    vals = [r[key] for r in rows
            if r.get('param', r.get('beta')) == param and r['width'] == width
            and r['num_res'] == num_res
            and r.get(key, float('nan')) == r.get(key, float('nan'))]
    if not vals:
        return float('nan')
    a = np.asarray(vals, dtype=np.float64)
    if log:
        a = np.log10(np.maximum(a, 1e-30))
    return float(agg(a))


def _heatmap(ax, G, param_vals, width_vals, title,
              fmt='{:.2e}', cmap='viridis_r', logfmt=False, txt_color=None):
    """Draw a heatmap with per-cell adaptive text color.
    Each cell picks black or white text based on its own background
    luminance (Rec. 709 weights), so labels stay legible without ugly
    text outlines.  `txt_color` is ignored (kept for backward compat)."""
    im = ax.imshow(G, cmap=cmap, aspect='auto')
    ax.set_xticks(range(len(param_vals)))
    ax.set_xticklabels([f'{PARAM_AXIS}={b:g}' for b in param_vals])
    ax.set_yticks(range(len(width_vals)))
    ax.set_yticklabels([f'w={w}' for w in width_vals])
    ax.set_title(title, fontsize=10)

    norm = im.norm
    cm   = im.cmap
    for i in range(G.shape[0]):
        for j in range(G.shape[1]):
            v = G[i, j]
            if v != v:
                txt   = '—'
                color = 'black'
            else:
                txt = f'10^{v:.2f}' if logfmt else fmt.format(v)
                # luminance of the cell background (Rec. 709)
                rgba = cm(norm(v))
                lum  = (0.2126 * rgba[0] + 0.7152 * rgba[1]
                        + 0.0722 * rgba[2])
                color = 'black' if lum > 0.55 else 'white'
            ax.text(j, i, txt, ha='center', va='center',
                     color=color, fontsize=8)
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)


# Style helpers shared across scatter plots (PARAM_COLORS set in set_experiment)
_WIDTH_MARKERS = {16: 'o', 64: 's', 128: '^'}
_WIDTH_SIZES   = {16: 38, 64: 60, 128: 90}


# ─────────────────────────────────────────────────────────────────────────
# Plot 1 — phase grids (one figure per metric, 3 facets = n_res rows)
# ─────────────────────────────────────────────────────────────────────────
def plot_phase_grids(rows, comps_to_plot=('total', 'pde', 'BIC')):
    """For each selected metric × component, produce a figure with 3 rows
    (one per n_res) of (width × β) heatmaps.
    """
    metrics = [
        ('lambda_max',     '{:.1e}',      'viridis_r',  False, 'λ_max'),
        ('sr',             '{:.2f}',      'viridis_r',  False, 'stable rank'),
        ('kappa_eff',      '{:.1e}',      'viridis_r',  False, 'κ_eff'),
        ('kappa_full',     '{:.1e}',      'viridis_r',  False, 'κ_full⁺'),
        ('k_zd',           '{:.0f}',      'viridis_r',  False, 'k* (ZD)'),
    ]
    for metric_key, fmt, cmap, log, label in metrics:
        ncols = len(comps_to_plot)
        nrows = len(NUM_RES_LIST)
        fig, axes = plt.subplots(nrows, ncols,
                                  figsize=(4.5 * ncols, 3.4 * nrows),
                                  squeeze=False)
        for ir, num_res in enumerate(NUM_RES_LIST):
            for ic, comp in enumerate(comps_to_plot):
                key = f'{metric_key}_{comp}'
                G = np.full((len(WIDTHS), len(PARAMS)), np.nan)
                for iw, w in enumerate(WIDTHS):
                    for ib, b in enumerate(PARAMS):
                        G[iw, ib] = _agg_grid(rows, key, b, w, num_res,
                                                 log=log)
                _heatmap(axes[ir, ic], G, PARAMS, WIDTHS,
                          title=f'{label} — {comp}  '
                                f'(n_res={num_res})',
                          fmt=fmt, cmap=cmap, logfmt=log)
        fig.suptitle(f'Phase grid — {label}\n'
                      f'PINN {PDE}, d={NUM_LAYERS}, seeds={SEEDS}',
                      fontsize=12)
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        out = os.path.join(OUT_BASE, f'phase_grid_{metric_key}.png')
        fig.savefig(out, dpi=130, bbox_inches='tight')
        plt.close(fig)
        print(f'[plot] saved → {out}', flush=True)

    # Also save a phase grid for the four derived ratios + performance.
    deriv_metrics = [
        ('lam_max_ratio',   '{:.2f}', 'viridis_r', False,
         'λ_max(total)/(λ_max(pde)+λ_max(BIC))'),
        ('sr_ratio',        '{:.2f}', 'viridis_r', False,
         'sr(total)/(sr(pde)+sr(BIC))'),
        ('kappa_eff_ratio', '{:.2f}', 'viridis_r', False,
         'κ_eff(total)/max(κ_eff(pde),κ_eff(BIC))'),
        ('kappa_full_ratio','{:.2f}', 'viridis_r', False,
         'κ_full(total)/max(κ_full(pde),κ_full(BIC))'),
        ('ov_pde_BIC',      '{:.3f}', 'viridis_r', False,
         'overlap(pde, BIC)'),
        ('test_l2re',       '{:.2f}', 'viridis_r', False,
         'test L²-relative error'),
        ('train_loss',      '{:.1e}', 'viridis_r', False,
         'train loss'),
    ]
    nrows = len(NUM_RES_LIST)
    ncols = len(deriv_metrics)
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(3.2 * ncols, 3.0 * nrows),
                              squeeze=False)
    for ir, num_res in enumerate(NUM_RES_LIST):
        for ic, (key, fmt, cmap, log, label) in enumerate(deriv_metrics):
            G = np.full((len(WIDTHS), len(PARAMS)), np.nan)
            for iw, w in enumerate(WIDTHS):
                for ib, b in enumerate(PARAMS):
                    G[iw, ib] = _agg_grid(rows, key, b, w, num_res, log=log)
            _heatmap(axes[ir, ic], G, PARAMS, WIDTHS,
                      title=f'{label}\n(n_res={num_res})',
                      fmt=fmt, cmap=cmap, logfmt=log)
    fig.suptitle('Derived ratios + performance — phase grid',
                  fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(OUT_BASE, 'phase_grid_derived.png')
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'[plot] saved → {out}', flush=True)


def plot_phase_grid_losses(rows):
    """One figure with 3 rows (n_res) × 4 cols (loss components):
        col0 = train_loss   (total)
        col1 = loss_pde
        col2 = loss_bic     (=loss_bc + loss_ic)
        col3 = test_l2re
    """
    cols = [
        ('train_loss', 'training loss (total)', '{:.1e}'),
        ('loss_pde',   'PDE loss',              '{:.1e}'),
        ('loss_bic',   'BIC loss (=bc+ic)',     '{:.1e}'),
        ('test_l2re',  'test L²-relative error','{:.2f}'),
    ]
    nrows = len(NUM_RES_LIST)
    ncols = len(cols)
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(4.5 * ncols, 3.4 * nrows),
                              squeeze=False)
    for ir, num_res in enumerate(NUM_RES_LIST):
        for ic, (key, label, fmt) in enumerate(cols):
            G = np.full((len(WIDTHS), len(PARAMS)), np.nan)
            for iw, w in enumerate(WIDTHS):
                for ib, b in enumerate(PARAMS):
                    G[iw, ib] = _agg_grid(rows, key, b, w, num_res, log=False)
            _heatmap(axes[ir, ic], G, PARAMS, WIDTHS,
                      title=f'{label}  (n_res={num_res})',
                      fmt=fmt, cmap='viridis_r', logfmt=False)
    fig.suptitle('Phase grid — loss components & test error\n'
                  f'PINN {PDE}, d={NUM_LAYERS}, seeds={SEEDS}',
                  fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(OUT_BASE, 'phase_grid_losses.png')
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'[plot] saved → {out}', flush=True)


def plot_phase_grid_overlap(rows):
    """One figure with 3 rows (n_res) × 3 cols (overlap variants):
        col0 = ov_pde_BIC      (primary 2-matrix pair)
        col1 = ov_avg6         (mean of all 6 pairs in OVERLAP_PAIRS)
        col2 = ov_avg_3sanity  (mean of pde-bc, pde-ic, bc-ic)
    """
    cols = [
        ('ov_pde_BIC',     'overlap(pde, BIC)'),
        ('ov_avg6',        'avg overlap (6 pairs)'),
        ('ov_avg_3sanity', 'avg overlap (3 sanity pairs)'),
    ]
    nrows = len(NUM_RES_LIST)
    ncols = len(cols)
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(4.5 * ncols, 3.4 * nrows),
                              squeeze=False)
    for ir, num_res in enumerate(NUM_RES_LIST):
        for ic, (key, label) in enumerate(cols):
            G = np.full((len(WIDTHS), len(PARAMS)), np.nan)
            for iw, w in enumerate(WIDTHS):
                for ib, b in enumerate(PARAMS):
                    G[iw, ib] = _agg_grid(rows, key, b, w, num_res, log=False)
            _heatmap(axes[ir, ic], G, PARAMS, WIDTHS,
                      title=f'{label}  (n_res={num_res})',
                      fmt='{:.2f}', cmap='viridis_r', logfmt=False)
    fig.suptitle('Phase grid — subspace overlap variants\n'
                  f'PINN {PDE}, d={NUM_LAYERS}, seeds={SEEDS}',
                  fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(OUT_BASE, 'phase_grid_overlap.png')
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'[plot] saved → {out}', flush=True)


# ─────────────────────────────────────────────────────────────────────────
# Plot 2 — scatter overlap → ratios
# ─────────────────────────────────────────────────────────────────────────
def plot_overlap_vs_ratios(rows):
    """3 ratios × 3 num_res facets, color = PDE param (β or ρ), marker = w."""
    ratios = [
        ('lam_max_ratio',
         'λ_max(total)/(λ_max(pde)+λ_max(BIC))',
         (0.45, 1.05),
         False),
        ('sr_ratio',
         'sr(total)/(sr(pde)+sr(BIC))',
         None,
         False),
        ('kappa_eff_ratio',
         'κ_eff(total)/max(κ_eff(pde), κ_eff(BIC))',
         None,
         False),
    ]
    nrows = len(ratios)
    ncols = len(NUM_RES_LIST)
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(4.6 * ncols, 3.6 * nrows),
                              squeeze=False)
    for ir, (key, ylabel, ylim, ylog) in enumerate(ratios):
        for ic, num_res in enumerate(NUM_RES_LIST):
            ax = axes[ir, ic]
            for r in rows:
                if r['num_res'] != num_res:
                    continue
                x = r.get('ov_pde_BIC', float('nan'))
                y = r.get(key, float('nan'))
                if x != x or y != y:
                    continue
                ax.scatter(x, y,
                            color=PARAM_COLORS.get(
                                r.get('param', r.get('beta')), 'k'),
                            marker=_WIDTH_MARKERS.get(r['width'], 'o'),
                            s=_WIDTH_SIZES.get(r['width'], 50),
                            alpha=0.75, edgecolors='k', linewidths=0.4)
            ax.set_xlabel('overlap(pde, BIC)')
            ax.set_ylabel(ylabel)
            ax.set_title(f'n_res={num_res}', fontsize=10)
            ax.grid(True, alpha=0.3)
            if ylim is not None:
                ax.set_ylim(*ylim)
            if ylog:
                ax.set_yscale('log')
            ax.set_xlim(-0.02, 1.02)
            ax.axhline(1.0, color='k', linestyle='--', linewidth=0.7)
    # legend
    handles = []
    for b, c in PARAM_COLORS.items():
        handles.append(plt.Line2D([0], [0], marker='o', linestyle='None',
                                    color=c, markeredgecolor='k',
                                    markersize=7, label=f'{PARAM_AXIS}={b:g}'))
    for w, m in _WIDTH_MARKERS.items():
        handles.append(plt.Line2D([0], [0], marker=m, linestyle='None',
                                    color='lightgray', markeredgecolor='k',
                                    markersize=8, label=f'w={w}'))
    fig.legend(handles=handles, loc='upper center',
                ncol=len(handles), bbox_to_anchor=(0.5, 1.005))
    fig.suptitle(f'Two-matrix conditioning ratios vs overlap — PINN {PDE} '
                  f'(A1=H_pde, A2=H_BIC)', y=1.03, fontsize=12)
    fig.tight_layout()
    out = os.path.join(OUT_BASE, 'scatter_overlap_vs_ratios.png')
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'[plot] saved → {out}', flush=True)


# ─────────────────────────────────────────────────────────────────────────
# Plot 3 — performance vs conditioning / overlap
# ─────────────────────────────────────────────────────────────────────────
def plot_perf_vs_conditioning(rows):
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.6))

    # (a) test error vs κ_eff(total)
    ax = axes[0]
    for r in rows:
        x = r.get('kappa_eff_total', float('nan'))
        y = r.get('test_l2re', float('nan'))
        if x != x or y != y or x <= 0:
            continue
        ax.scatter(x, y,
                    color=PARAM_COLORS.get(
                        r.get('param', r.get('beta')), 'k'),
                    marker=_WIDTH_MARKERS.get(r['width'], 'o'),
                    s=_WIDTH_SIZES.get(r['width'], 50),
                    alpha=0.75, edgecolors='k', linewidths=0.4)
    ax.set_xlabel('κ_eff(total) = λ_max / λ_{k*}')
    ax.set_ylabel('test L²-relative error')
    ax.set_title('Performance vs total-Hessian ill-conditioning')
    ax.grid(True, which='both', alpha=0.3)

    # (b) test error vs overlap(pde, BIC)
    ax = axes[1]
    for r in rows:
        x = r.get('ov_pde_BIC', float('nan'))
        y = r.get('test_l2re', float('nan'))
        if x != x or y != y:
            continue
        ax.scatter(x, y,
                    color=PARAM_COLORS.get(
                        r.get('param', r.get('beta')), 'k'),
                    marker=_WIDTH_MARKERS.get(r['width'], 'o'),
                    s=_WIDTH_SIZES.get(r['width'], 50),
                    alpha=0.75, edgecolors='k', linewidths=0.4)
    ax.set_xlabel('overlap(pde, BIC)')
    ax.set_ylabel('test L²-relative error')
    ax.set_title('Performance vs A1↔A2 subspace overlap')
    ax.set_xlim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)

    handles = []
    for b, c in PARAM_COLORS.items():
        handles.append(plt.Line2D([0], [0], marker='o', linestyle='None',
                                    color=c, markeredgecolor='k',
                                    markersize=7, label=f'{PARAM_AXIS}={b:g}'))
    for w, m in _WIDTH_MARKERS.items():
        handles.append(plt.Line2D([0], [0], marker=m, linestyle='None',
                                    color='lightgray', markeredgecolor='k',
                                    markersize=8, label=f'w={w}'))
    fig.legend(handles=handles, loc='upper center',
                ncol=len(handles), bbox_to_anchor=(0.5, 1.02))
    fig.suptitle(f'Performance vs conditioning & overlap — PINN {PDE}',
                  y=1.07, fontsize=12)
    fig.tight_layout()
    out = os.path.join(OUT_BASE, 'perf_vs_conditioning.png')
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'[plot] saved → {out}', flush=True)


# ─────────────────────────────────────────────────────────────────────────
# Plot 4 — BIC merge sanity check
# ─────────────────────────────────────────────────────────────────────────
def plot_bic_sanity(rows):
    """Verify ov(bc, ic) > max(ov(pde, bc), ov(pde, ic)) generally holds."""
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.6))

    # (a) histograms
    ax = axes[0]
    bins = np.linspace(0, 1, 26)
    ov_pde_bc = [r['ov_pde_bc'] for r in rows
                  if r.get('ov_pde_bc', float('nan')) ==
                     r.get('ov_pde_bc', float('nan'))]
    ov_pde_ic = [r['ov_pde_ic'] for r in rows
                  if r.get('ov_pde_ic', float('nan')) ==
                     r.get('ov_pde_ic', float('nan'))]
    ov_bc_ic  = [r['ov_bc_ic']  for r in rows
                  if r.get('ov_bc_ic',  float('nan')) ==
                     r.get('ov_bc_ic',  float('nan'))]
    ax.hist(ov_pde_bc, bins=bins, alpha=0.55, label='ov(pde, bc)',
             color='#fdbb84', edgecolor='k', linewidth=0.4)
    ax.hist(ov_pde_ic, bins=bins, alpha=0.55, label='ov(pde, ic)',
             color='#fc8d59', edgecolor='k', linewidth=0.4)
    ax.hist(ov_bc_ic,  bins=bins, alpha=0.55, label='ov(bc, ic)',
             color='#2c7fb8', edgecolor='k', linewidth=0.4)
    ax.set_xlabel('subspace overlap')
    ax.set_ylabel('# runs')
    ax.set_title('Overlap distributions across all runs')
    ax.legend()
    ax.grid(True, alpha=0.3)

    # (b) per-run scatter — does ov(bc,ic) dominate the others?
    ax = axes[1]
    xs = [max(r.get('ov_pde_bc', np.nan), r.get('ov_pde_ic', np.nan))
          for r in rows]
    ys = [r.get('ov_bc_ic', np.nan) for r in rows]
    for r, x, y in zip(rows, xs, ys):
        if x != x or y != y:
            continue
        ax.scatter(x, y,
                    color=PARAM_COLORS.get(
                        r.get('param', r.get('beta')), 'k'),
                    marker=_WIDTH_MARKERS.get(r['width'], 'o'),
                    s=_WIDTH_SIZES.get(r['width'], 50),
                    alpha=0.75, edgecolors='k', linewidths=0.4)
    ax.plot([0, 1], [0, 1], 'k--', linewidth=0.8,
             label='y=x  (BIC merge faithful above this line)')
    ax.set_xlabel('max(ov(pde, bc), ov(pde, ic))')
    ax.set_ylabel('ov(bc, ic)')
    ax.set_title('BC↔IC overlap should dominate PDE↔(BC|IC)')
    ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.02, 1.02)
    ax.grid(True, alpha=0.3)
    ax.legend(loc='lower right', fontsize=8)

    fig.suptitle('Three-matrix sanity: is the BC+IC merge into "BIC" '
                  'faithful?', fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    out = os.path.join(OUT_BASE, 'bic_sanity.png')
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'[plot] saved → {out}', flush=True)


# ─────────────────────────────────────────────────────────────────────────
# Plot 0 — single-figure summary (3×3 grid of headline metrics)
# ─────────────────────────────────────────────────────────────────────────
def plot_summary_phase(rows, only_nres=None):
    """One clean figure with 9 headline metrics on (β × w) heatmaps.

    If ``only_nres`` is None: averages each cell over n_res × seeds and
    saves to ``phase_summary.png``.

    If ``only_nres`` is an int: keeps only runs with ``num_res==only_nres``,
    averages over the 5 seeds, and saves to
    ``phase_summary_nres{only_nres}.png``.
    """
    # Add an "avg overlap (6 pairs)" field for this plot.
    ov_keys = [f'ov_{c1}_{c2}' for c1, c2 in OVERLAP_PAIRS]
    for r in rows:
        vals = [r[k] for k in ov_keys
                if r.get(k, float('nan')) == r.get(k, float('nan'))]
        r['ov_avg6'] = float(np.mean(vals)) if vals else float('nan')

    panels = [
        # (key, title, log-color, cmap, fmt)
        ('train_loss',     'Training loss',                  False,
         'viridis_r', '{:.1e}'),
        ('test_l2re',      'Test L²-relative error',         False,
         'viridis_r', '{:.2f}'),
        ('ov_avg6',        'Avg overlap (6 pairs)',          False,
         'viridis_r', '{:.2f}'),

        ('sr_total',       'Stable rank — total',            False,
         'viridis_r', '{:.2f}'),
        ('sr_pde',         'Stable rank — pde',              False,
         'viridis_r', '{:.2f}'),
        ('sr_BIC',         'Stable rank — BIC (=bc+ic)',     False,
         'viridis_r', '{:.2f}'),

        ('kappa_eff_total','κ_eff — total',                  False,
         'viridis_r', '{:.1e}'),
        ('kappa_eff_pde',  'κ_eff — pde',                    False,
         'viridis_r', '{:.1e}'),
        ('kappa_eff_BIC',  'κ_eff — BIC',                    False,
         'viridis_r', '{:.1e}'),
    ]

    sel = (rows if only_nres is None
           else [r for r in rows if r['num_res'] == only_nres])

    # Aggregator: mean over remaining axes for each (param, w) cell.
    def cell(rows, key, param, width, log):
        vals = [r[key] for r in rows
                if r.get('param', r.get('beta')) == param and r['width'] == width
                and r.get(key, float('nan')) == r.get(key, float('nan'))]
        if not vals:
            return float('nan')
        a = np.asarray(vals, dtype=np.float64)
        if log:
            a = np.log10(np.maximum(a, 1e-30))
        return float(np.nanmean(a))

    nrows, ncols = 3, 3
    fig, axes = plt.subplots(nrows, ncols,
                              figsize=(4.6 * ncols, 3.7 * nrows),
                              squeeze=False)
    for ax, (key, title, log, cmap, fmt) in zip(axes.flatten(), panels):
        G = np.full((len(WIDTHS), len(PARAMS)), np.nan)
        for iw, w in enumerate(WIDTHS):
            for ib, b in enumerate(PARAMS):
                G[iw, ib] = cell(sel, key, b, w, log)
        _heatmap(ax, G, PARAMS, WIDTHS, title=title,
                  fmt=fmt, cmap=cmap, logfmt=log)

    if only_nres is None:
        suptitle = (f'PINN {PDE} — d={NUM_LAYERS}, '
                    f'avg over n_res={NUM_RES_LIST} × seeds={SEEDS}\n'
                    f'A1=H_pde, A2=H_BIC (=H_bc+H_ic)')
        fname = 'phase_summary.png'
    else:
        suptitle = (f'PINN {PDE} — d={NUM_LAYERS}, n_res={only_nres}, '
                    f'avg over seeds={SEEDS}\n'
                    f'A1=H_pde, A2=H_BIC (=H_bc+H_ic)')
        fname = f'phase_summary_nres{only_nres}.png'

    fig.suptitle(suptitle, fontsize=12)
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    out = os.path.join(OUT_BASE, fname)
    fig.savefig(out, dpi=130, bbox_inches='tight')
    plt.close(fig)
    print(f'[plot] saved → {out}', flush=True)


# ─────────────────────────────────────────────────────────────────────────
# Plot driver
# ─────────────────────────────────────────────────────────────────────────
def make_all_plots():
    rows = load_all_perrun()
    if not rows:
        print('[plot] no rows in CSV; nothing to plot.', flush=True)
        return
    rows = _attach_loss_components(rows)
    rows = _add_derived_ratios(rows)
    plot_summary_phase(rows)
    for nr in NUM_RES_LIST:
        plot_summary_phase(rows, only_nres=nr)
    plot_phase_grids(rows)
    plot_phase_grid_overlap(rows)
    plot_phase_grid_losses(rows)
    plot_overlap_vs_ratios(rows)
    plot_perf_vs_conditioning(rows)
    plot_bic_sanity(rows)


# ══════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pde', choices=['convection', 'reaction'], default='convection',
                    help='PDE family: convection (β) or reaction Fisher–KPP (ρ)')
    ap.add_argument('--train-only',   action='store_true')
    ap.add_argument('--compute-only', action='store_true')
    ap.add_argument('--plot-only',    action='store_true')
    ap.add_argument('--dry-run',      action='store_true')
    ap.add_argument('--workers',      type=int, default=1)
    args = ap.parse_args()

    set_experiment(args.pde)

    if args.plot_only:
        make_all_plots()
        return
    if args.compute_only:
        compute_all(workers=args.workers)
        make_all_plots()
        return

    train_all(workers=args.workers, dry_run=args.dry_run)
    if args.train_only:
        return
    compute_all(workers=args.workers)
    make_all_plots()


if __name__ == '__main__':
    main()
