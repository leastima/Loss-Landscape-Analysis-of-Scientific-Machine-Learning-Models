#!/usr/bin/env python3
"""
run_exp_d2_smallw.py
====================
Small-MLP diagnostic experiment:

  PDE:    convection
  β:      {10, 30, 50}
  depth:  3  (PINN with two hidden layers)
  width:  {16, 32, 64}
  seeds:  {0, 1, 2, 3, 4}
  num_res 1000
  → 45 training runs total

For each trained model we compute Hessian metrics via implicit HVPs
(scipy.eigsh + Hutchinson — feasible up to P ≈ 20k):

  • Top-K eigenvectors of {total, pde, bc, ic, data}  via scipy.eigsh
    (data := bc + ic, accessed as a lazy sum LinearOperator)
  • Stable rank  sr = ‖H‖_F² / λ_max²  via Hutchinson (Rademacher, m=50)
  • For k ∈ {2, 5, 10, 20}:
      – per-pair overlaps  (kept in CSV for completeness)
      – ov_avg6:  mean of 6 pairs from {total, pde, bc, ic}
      – ov_avg3:  mean of 3 pairs from {total, pde, data}
  • Train loss and test L²-relative error

Output dir : output/exp_d{depth}_smallw/
Per-run CSV: output/exp_d{depth}_smallw/perrun.csv

CLI:
  python run_exp_d2_smallw.py                    # train + compute + plot
  python run_exp_d2_smallw.py --train-only       # just train
  python run_exp_d2_smallw.py --compute-only     # skip train, compute metrics
  python run_exp_d2_smallw.py --plot-only        # rebuild plot from CSV
  python run_exp_d2_smallw.py --workers 6        # parallel workers (compute step)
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

# ── Experiment grid ────────────────────────────────────────────────────────
PDE          = 'convection'
BETAS        = [10.0, 30.0, 50.0]
WIDTHS       = [16, 64, 128]
SEEDS        = [0, 1, 2, 3, 4]
NUM_LAYERS   = 3
NUM_RES      = 1000
TOTAL_EPOCHS = 500
TOP_K        = 20
OUT_BASE     = os.path.join(ROOT, 'output', f'exp_d{NUM_LAYERS}_smallw')
PERRUN_CSV   = os.path.join(OUT_BASE, 'perrun.csv')
PHASE_CSV    = os.path.join(OUT_BASE, 'phase_results.csv')
PHASE_PNG    = os.path.join(OUT_BASE, 'phase_plot.png')
DEVICE       = 'cpu'

PAIRS = [('total', 'pde'),  ('total', 'bc'),  ('total', 'ic'),
         ('pde',   'bc'),   ('pde',   'ic'),  ('bc',    'ic')]
COMPS         = ['total', 'pde', 'bc', 'ic', 'data']     # data = bc + ic
COMP_LOSS_KEY = {'total': None, 'pde': 'res', 'bc': 'bc', 'ic': 'ic'}
# 'data' is computed post-hoc as H_bc + H_ic (Hessian of sum = sum of Hessians)

PAIRS_AB = [('total', 'pde'), ('total', 'data'), ('data', 'pde')]
K_VALUES = [2, 5, 10, 20]


# ══════════════════════════════════════════════════════════════════════════
# Run-folder naming (must match run_paper_analysis.py)
# ══════════════════════════════════════════════════════════════════════════
def run_dirname(beta, width, seed):
    return f'convection_beta_{float(beta)}_nf{NUM_RES}_w{width}_d{NUM_LAYERS}_seed{seed}_original'


def run_dirpath(beta, width, seed):
    return os.path.join(OUT_BASE, run_dirname(beta, width, seed))


def run_is_done(beta, width, seed):
    """Heuristic: training done if a model_e*.pt + run_metrics.npz exist."""
    d = run_dirpath(beta, width, seed)
    if not os.path.isdir(d):
        return False
    if not glob.glob(os.path.join(d, 'model_e*.pt')):
        return False
    if not os.path.exists(os.path.join(d, 'run_metrics.npz')):
        return False
    return True


# ══════════════════════════════════════════════════════════════════════════
# Step 1: Training (subprocess call to run_paper_analysis.py)
# ══════════════════════════════════════════════════════════════════════════
def train_one(beta, width, seed, dry_run=False):
    if run_is_done(beta, width, seed):
        print(f'[train] β={beta} w={width} s={seed} ALREADY DONE', flush=True)
        return True
    cmd = [
        VENV_PY, os.path.join(ROOT, 'run_paper_analysis.py'),
        '--pde', PDE,
        '--param', str(float(beta)),
        '--seed', str(seed),
        '--init', 'original',
        '--total-epochs', str(TOTAL_EPOCHS),
        '--n-snaps', '21',
        '--num-res', str(NUM_RES),
        '--hidden-dim', str(width),
        '--num-layers', str(NUM_LAYERS),
        '--out-base', OUT_BASE,
        '--method', 'lbfgs',
        '--skip-density4',
        '--light-snapshots',
        '--keep-last-only',
    ]
    print(f'[train] β={beta} w={width} s={seed} → starting', flush=True)
    if dry_run:
        print('         CMD:', ' '.join(cmd), flush=True)
        return True
    t0 = time.time()
    try:
        log_dir = os.path.join(OUT_BASE, 'logs')
        os.makedirs(log_dir, exist_ok=True)
        log_path = os.path.join(log_dir,
                                f'train_b{beta}_w{width}_s{seed}.log')
        with open(log_path, 'w') as logf:
            r = subprocess.run(cmd, stdout=logf, stderr=subprocess.STDOUT)
        ok = (r.returncode == 0)
    except Exception as e:
        print(f'[train] β={beta} w={width} s={seed} FAILED: {e}', flush=True)
        return False
    elapsed = time.time() - t0
    status = 'DONE' if ok and run_is_done(beta, width, seed) else 'FAILED'
    print(f'[train] β={beta} w={width} s={seed} {status} ({elapsed:.0f}s)',
          flush=True)
    return ok and run_is_done(beta, width, seed)


def train_all(dry_run=False):
    os.makedirs(OUT_BASE, exist_ok=True)
    for beta in BETAS:
        for width in WIDTHS:
            for seed in SEEDS:
                train_one(beta, width, seed, dry_run=dry_run)


# ══════════════════════════════════════════════════════════════════════════
# Step 2: Hessian metrics via scipy.eigsh (top-k) + Hutchinson (stable rank)
# ══════════════════════════════════════════════════════════════════════════
def _imports():
    import torch
    from src.models import PINN
    from src.train_utils import get_pde, get_data, set_random_seed, predict
    from src.pyhessian import hessian
    return torch, PINN, get_pde, get_data, set_random_seed, predict, hessian


def make_lop(model, pred_func, loss_func, x, t, comp, torch_mod, hessian_cls):
    """Build a scipy LinearOperator that performs H_comp @ v via autograd."""
    from scipy.sparse.linalg import LinearOperator
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    h = hessian_cls(model, pred_func, loss_func, data=(xf, tf),
                    device=DEVICE, loss_comp=COMP_LOSS_KEY[comp])
    shapes = [p.shape for p in h.params]
    sizes  = [p.numel() for p in h.params]
    P      = int(sum(sizes))

    def hvp(v_np):
        v_split, idx = [], 0
        for shape, n in zip(shapes, sizes):
            v_split.append(torch_mod.from_numpy(
                np.asarray(v_np[idx:idx+n], dtype=np.float32)
            ).reshape(shape).to(DEVICE))
            idx += n
        Hv = torch_mod.autograd.grad(h.gradsH, h.params, grad_outputs=v_split,
                                      only_inputs=True, retain_graph=True)
        return np.concatenate([H_i.detach().cpu().numpy().flatten()
                               for H_i in Hv]).astype(np.float64)

    return LinearOperator((P, P), matvec=hvp, dtype=np.float64), P


class _SumLop:
    """LinearOperator whose action is (A + B) @ v.  Mimics scipy interface."""
    def __init__(self, A, B):
        self.A = A; self.B = B
        self.shape = A.shape
        self.dtype = A.dtype
    def matvec(self, v):
        return self.A.matvec(v) + self.B.matvec(v)
    def __matmul__(self, v):
        return self.matvec(v)


def topk_eigsh(lop, k):
    """scipy.eigsh top-k (algebraically largest), returned in descending order."""
    from scipy.sparse.linalg import eigsh
    P = int(lop.shape[0])
    if k >= P - 1:
        # fall back to dense eigh (only happens for tiny models)
        H = np.zeros((P, P), dtype=np.float64)
        e = np.zeros(P)
        for j in range(P):
            e[:] = 0; e[j] = 1.0
            H[:, j] = lop.matvec(e)
        H = 0.5 * (H + H.T)
        eigs, V = np.linalg.eigh(H)
        eigs = eigs[::-1]; V = V[:, ::-1]
        return eigs[:k], V[:, :k]
    ncv = min(max(2 * k + 20, 40), P - 1)
    eigs, V = eigsh(lop, k=k, which='LA', ncv=ncv, tol=1e-8, maxiter=2000)
    order = np.argsort(eigs)[::-1]
    return eigs[order], V[:, order]


def stable_rank_hutchinson(lop, lam_max, num_samples=50, rng_seed=0):
    """Estimate sr = ‖H‖_F² / λ_max² via Hutchinson trace(H²)."""
    if abs(lam_max) < 1e-30:
        return float('nan')
    P = int(lop.shape[0])
    rng = np.random.default_rng(rng_seed)
    fro2 = 0.0
    for _ in range(num_samples):
        v = rng.choice([-1.0, 1.0], size=P).astype(np.float64)
        Hv  = lop.matvec(v)
        H2v = lop.matvec(Hv)
        fro2 += float(np.dot(v, H2v))
    fro2 /= num_samples
    return float(fro2 / (lam_max ** 2))


def subspace_overlap(Q1, Q2, k):
    A = Q1[:, :k].T @ Q2[:, :k]
    return float(np.sum(A ** 2)) / k


def compute_metrics(beta, width, seed):
    """Compute all metrics for one run.  Returns a dict or None on failure."""
    torch_mod, PINN, get_pde, get_data, set_random_seed, predict, hessian_cls \
        = _imports()
    run_dir = run_dirpath(beta, width, seed)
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

    pde_params = {'beta': float(beta)}
    x_range, t_range, loss_func, _, _ = get_pde(
        PDE, json.dumps(pde_params), 'mse')
    set_random_seed(0)
    x, t, _ = get_data(x_range, t_range, 257, 101,
                        random=True, num_res_samples=NUM_RES, device=DEVICE)

    # build LinearOperators for each component (data := bc + ic, lazy sum)
    lops = {}
    P = None
    for comp in ['total', 'pde', 'bc', 'ic']:
        lops[comp], P = make_lop(model, predict, loss_func, x, t, comp,
                                  torch_mod, hessian_cls)
    lops['data'] = _SumLop(lops['bc'], lops['ic'])

    eigs_all = {}
    V_all    = {}
    sr_all   = {}
    K_MAX = max(K_VALUES)
    t0 = time.time()
    for comp in COMPS:
        eigs, V = topk_eigsh(lops[comp], k=K_MAX)
        eigs_all[comp] = eigs
        V_all[comp]    = V
        lam_max = float(eigs[0])
        sr_all[comp] = stable_rank_hutchinson(
            lops[comp], lam_max, num_samples=50,
            rng_seed=int(seed) * 17 + hash(comp) % 1000)

    # ── pairwise overlaps at every k ∈ K_VALUES, plus their averages
    overlaps = {}
    for k in K_VALUES:
        vals6 = []
        for c1, c2 in PAIRS:
            v = subspace_overlap(V_all[c1][:, :k], V_all[c2][:, :k], k)
            overlaps[f'ov_{c1}_{c2}_k{k}'] = v
            vals6.append(v)
        vals3 = []
        for c1, c2 in PAIRS_AB:
            v = subspace_overlap(V_all[c1][:, :k], V_all[c2][:, :k], k)
            overlaps[f'ov_{c1}_{c2}_k{k}'] = v
            vals3.append(v)
        overlaps[f'ov_avg6_k{k}'] = float(np.mean(vals6))   # mean over 6 pairs of {total,pde,bc,ic}
        overlaps[f'ov_avg3_k{k}'] = float(np.mean(vals3))   # mean over 3 pairs of {total,pde,data}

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
    print(f'  [metrics] β={beta} w={width} s={seed} '
          f'P={P} ({elapsed:.1f}s)', flush=True)

    return {
        'beta':        beta,
        'width':       width,
        'seed':        seed,
        'train_loss':  train_loss,
        'test_l2re':   test_l2re,
        **{f'sr_{c}': sr_all[c] for c in COMPS},
        **{f'lambda_max_{c}': float(eigs_all[c][0]) for c in COMPS},
        **overlaps,
    }


# ══════════════════════════════════════════════════════════════════════════
# Per-run CSV (incremental + resumable)
# ══════════════════════════════════════════════════════════════════════════
_OV_FIELDS = []
for _k in K_VALUES:
    for _c1, _c2 in PAIRS:
        _OV_FIELDS.append(f'ov_{_c1}_{_c2}_k{_k}')
    for _c1, _c2 in PAIRS_AB:
        _OV_FIELDS.append(f'ov_{_c1}_{_c2}_k{_k}')
    _OV_FIELDS.append(f'ov_avg6_k{_k}')
    _OV_FIELDS.append(f'ov_avg3_k{_k}')

PERRUN_FIELDS = (
    ['beta', 'width', 'seed', 'train_loss', 'test_l2re']
    + [f'sr_{c}' for c in COMPS]
    + [f'lambda_max_{c}' for c in COMPS]
    + _OV_FIELDS
)


def load_done_keys():
    if not os.path.exists(PERRUN_CSV):
        return set()
    done = set()
    with open(PERRUN_CSV) as f:
        for row in csv.DictReader(f):
            try:
                done.add((float(row['beta']),
                          int(float(row['width'])),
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
            w.writerow(row)


def load_all_perrun():
    if not os.path.exists(PERRUN_CSV):
        return []
    out = []
    with open(PERRUN_CSV) as f:
        for row in csv.DictReader(f):
            r = {'beta': float(row['beta']),
                 'width': int(float(row['width'])),
                 'seed': int(float(row['seed']))}
            for k in PERRUN_FIELDS[3:]:
                try:
                    r[k] = float(row[k])
                except Exception:
                    r[k] = float('nan')
            out.append(r)
    return out


# ══════════════════════════════════════════════════════════════════════════
# Step 3: Compute (parallel + resumable)
# ══════════════════════════════════════════════════════════════════════════
def compute_all(workers=1):
    os.makedirs(OUT_BASE, exist_ok=True)
    done = load_done_keys()
    todo = []
    for beta in BETAS:
        for width in WIDTHS:
            for seed in SEEDS:
                if (beta, width, seed) in done:
                    continue
                if not run_is_done(beta, width, seed):
                    print(f'  [skip] β={beta} w={width} s={seed} not trained',
                          flush=True)
                    continue
                todo.append((beta, width, seed))
    print(f'[compute] {len(todo)} runs todo (workers={workers})', flush=True)

    lock = threading.Lock()

    def _one(args):
        b, w, s = args
        try:
            result = compute_metrics(b, w, s)
        except Exception as e:
            print(f'  [ERR] β={b} w={w} s={s}: {e}', flush=True)
            return False
        if result is None:
            return False
        append_perrun(result, lock)
        return True

    if workers <= 1:
        for args in todo:
            _one(args)
    else:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            list(ex.map(_one, todo))


# ══════════════════════════════════════════════════════════════════════════
# Step 4: Aggregate per-seed → per-(beta,width)
# ══════════════════════════════════════════════════════════════════════════
def aggregate():
    perrun = load_all_perrun()
    if not perrun:
        print('[aggregate] no per-run data; abort.', flush=True)
        return []
    from collections import defaultdict
    buckets = defaultdict(list)
    for r in perrun:
        buckets[(r['beta'], r['width'])].append(r)

    rows = []
    metric_keys = (['train_loss', 'test_l2re']
                   + [f'sr_{c}' for c in COMPS]
                   + [f'lambda_max_{c}' for c in COMPS]
                   + _OV_FIELDS)

    for (b, w), rlist in sorted(buckets.items()):
        row = {'beta': b, 'width': w, 'n_seeds': len(rlist)}
        for k in metric_keys:
            vals = [r[k] for r in rlist if not np.isnan(r[k])]
            row[k] = float(np.mean(vals)) if vals else float('nan')
        rows.append(row)

    # save aggregated CSV
    if rows:
        os.makedirs(os.path.dirname(PHASE_CSV), exist_ok=True)
        fields = ['beta', 'width', 'n_seeds'] + metric_keys
        with open(PHASE_CSV, 'w', newline='') as f:
            wcsv = csv.DictWriter(f, fieldnames=fields)
            wcsv.writeheader()
            for row in rows:
                wcsv.writerow(row)
        print(f'[aggregate] wrote {PHASE_CSV} ({len(rows)} cells)', flush=True)
    return rows


# ══════════════════════════════════════════════════════════════════════════
# Step 5: Plotting — phase grids, multi-k comparison, correlation scatter,
#         simplified (data vs pde) view.
# ══════════════════════════════════════════════════════════════════════════
def _matrix(rows, metric, widths, betas):
    """Return a (n_widths × n_betas) matrix:
       - rows = width  (Y axis)
       - cols = β      (X axis)
    """
    by = {(r['beta'], r['width']): r for r in rows}
    M = np.full((len(widths), len(betas)), np.nan)
    for i, w in enumerate(widths):
        for j, b in enumerate(betas):
            r = by.get((b, w))
            if r is not None:
                v = r.get(metric, np.nan)
                if not (v is None or (isinstance(v, float) and np.isnan(v))):
                    M[i, j] = v
    return M


def _draw_panel(ax, M, title, scale, widths, betas, vmin=None, vmax=None,
                cmap='viridis_r'):
    """rows = width, cols = β."""
    Mp = np.ma.masked_invalid(M)
    if scale == 'log':
        valid = Mp.compressed()
        valid = valid[valid > 0]
        if valid.size:
            from matplotlib.colors import LogNorm
            norm = LogNorm(vmin=max(valid.min(), 1e-30), vmax=valid.max())
            im = ax.imshow(Mp, aspect='auto', cmap=cmap, norm=norm)
        else:
            im = ax.imshow(Mp, aspect='auto', cmap=cmap)
    else:
        im = ax.imshow(Mp, aspect='auto', cmap=cmap,
                        vmin=0 if vmin is None else vmin,
                        vmax=1 if vmax is None else vmax)
    ax.set_title(title, fontsize=10)
    ax.set_xticks(range(len(betas)));   ax.set_xticklabels([str(b) for b in betas])
    ax.set_yticks(range(len(widths)));  ax.set_yticklabels([str(w) for w in widths])
    for i in range(len(widths)):
        for j in range(len(betas)):
            if np.isnan(M[i, j]):
                txt = '–'
            else:
                v = M[i, j]
                txt = f'{v:.2g}' if scale == 'log' else f'{v:.2f}'
            ax.text(j, i, txt, ha='center', va='center', fontsize=7,
                    color='white' if scale == 'log' else 'black')
    plt.colorbar(im, ax=ax, fraction=0.05, pad=0.03)
    return im


def plot_phase_for_k(rows, k, out_png, suptitle):
    """2×4 grid summarising one k value:
       row 1: train_loss | test_l2re | sr_total | sr_pde
       row 2: sr_data    | ov(total,pde) | ov(data,pde) | ov_avg6
    `ov_avg6` is the mean of all 6 pairwise overlaps among
    {total, pde, bc, ic}.
    """
    if not rows:
        return
    betas  = sorted({r['beta']  for r in rows})
    widths = sorted({r['width'] for r in rows})

    layout = [
        ('train_loss',          'train loss',                 'log'),
        ('test_l2re',           'test L2 rel err',            'log'),
        ('sr_total',            'sr(total)',                  'log'),
        ('sr_pde',              'sr(pde)',                    'log'),
        ('sr_data',             'sr(data = bc+ic)',           'log'),
        (f'ov_total_pde_k{k}',  f'ov(total, pde)   [k={k}]',  'linear'),
        (f'ov_data_pde_k{k}',   f'ov(data,  pde)   [k={k}]',  'linear'),
        (f'ov_avg6_k{k}',       f'ov_avg(6 pairs)  [k={k}]',  'linear'),
    ]

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for idx, (metric, title, scale) in enumerate(layout):
        ax = axes[idx // 4, idx % 4]
        M = _matrix(rows, metric, widths, betas)
        _draw_panel(ax, M, title, scale, widths, betas)
        if idx % 4 == 0:
            ax.set_ylabel('width')
        if idx >= 4:
            ax.set_xlabel('β')

    fig.suptitle(suptitle, fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.96))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'[plot] saved → {out_png}', flush=True)


def plot_avg_ov_vs_k(rows, out_png):
    """Single figure showing how the averaged overlap varies with k.
       Two panels: ov_avg6 (4-component world) and ov_avg3 (simplified world),
       each as a 2D phase grid for k ∈ K_VALUES.
    """
    if not rows:
        return
    betas  = sorted({r['beta']  for r in rows})
    widths = sorted({r['width'] for r in rows})

    fig, axes = plt.subplots(2, len(K_VALUES),
                             figsize=(4 * len(K_VALUES), 7))
    for col, k in enumerate(K_VALUES):
        for row_i, (metric_key, title) in enumerate([
                (f'ov_avg6_k{k}', f'ov_avg6  [k={k}]'),
                (f'ov_avg3_k{k}', f'ov_avg3  [k={k}]'),
        ]):
            ax = axes[row_i, col]
            M = _matrix(rows, metric_key, widths, betas)
            _draw_panel(ax, M, title, 'linear', widths, betas)
            if col == 0:
                ax.set_ylabel('width')
            if row_i == 1:
                ax.set_xlabel('β')

    fig.suptitle(f'Averaged subspace overlap   (depth={NUM_LAYERS})\n'
                 f'top: avg over 6 pairs of {{total, pde, bc, ic}}   |   '
                 f'bottom: avg over 3 pairs of {{total, pde, data}}',
                 fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'[plot] saved → {out_png}', flush=True)


def plot_correlation(perrun_rows, out_png):
    """Per-seed scatter:  metrics vs metrics across all 27 runs.
       Compute Spearman ρ for each pair and annotate.
    """
    if not perrun_rows:
        return
    from scipy.stats import spearmanr

    pairs_to_plot = [
        ('test_l2re',          'sr_total',      'log',    'log'),
        ('test_l2re',          'sr_pde',        'log',    'log'),
        ('test_l2re',          'sr_data',       'log',    'log'),
        ('test_l2re',          'ov_avg6_k5',    'log',    'linear'),
        ('test_l2re',          'ov_avg6_k10',   'log',    'linear'),
        ('test_l2re',          'ov_avg3_k5',    'log',    'linear'),
        ('train_loss',         'sr_total',      'log',    'log'),
        ('train_loss',         'ov_avg6_k5',    'log',    'linear'),
        ('sr_total',           'ov_avg6_k5',    'log',    'linear'),
        ('sr_data',            'ov_avg6_k5',    'log',    'linear'),
        ('sr_pde',             'ov_avg6_k5',    'log',    'linear'),
        ('ov_avg6_k5',         'ov_avg3_k5',    'linear', 'linear'),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(16, 12))
    for idx, (xkey, ykey, xs, ys) in enumerate(pairs_to_plot):
        ax = axes[idx // 4, idx % 4]
        X = np.array([r[xkey] for r in perrun_rows])
        Y = np.array([r[ykey] for r in perrun_rows])
        mask = (~np.isnan(X)) & (~np.isnan(Y))
        if xs == 'log': mask &= (X > 0)
        if ys == 'log': mask &= (Y > 0)
        X = X[mask]; Y = Y[mask]
        if X.size < 3:
            ax.set_title(f'{xkey}  vs  {ykey}\n(no data)', fontsize=9)
            continue
        # color by beta
        betas = np.array([r['beta'] for r in perrun_rows])[mask]
        ax.scatter(X, Y, c=betas, cmap='plasma', s=40, edgecolor='k',
                    linewidth=0.5)
        if xs == 'log': ax.set_xscale('log')
        if ys == 'log': ax.set_yscale('log')
        ax.set_xlabel(xkey, fontsize=8)
        ax.set_ylabel(ykey, fontsize=8)
        rho, _ = spearmanr(X, Y)
        ax.set_title(f'{xkey}  vs  {ykey}\nSpearman ρ = {rho:.3f}',
                     fontsize=9)
        ax.grid(alpha=0.3)

    fig.suptitle('Per-run correlations across (β, width, seed)  — color = β',
                 fontsize=13)
    plt.tight_layout(rect=(0, 0, 1, 0.97))
    os.makedirs(os.path.dirname(out_png), exist_ok=True)
    plt.savefig(out_png, dpi=130, bbox_inches='tight')
    plt.close()
    print(f'[plot] saved → {out_png}', flush=True)


def plot_phase(rows):
    """Wrapper: generate all the phase plots we want."""
    if not rows:
        return
    seeds_used = sorted({r['seed'] for r in load_all_perrun()})
    base = (f'Convection  width × β  '
            f'(depth={NUM_LAYERS}, num_res={NUM_RES}, '
            f'seeds={seeds_used}, scipy.eigsh + Hutchinson)')

    # one consolidated 2×4 phase plot per k
    for k in K_VALUES:
        out = os.path.join(OUT_BASE, f'phase_plot_k{k}.png')
        plot_phase_for_k(rows, k, out,
                         suptitle=f'{base}   |   top-{k} subspace, avg overlap')

    # average-overlap sweep over k
    plot_avg_ov_vs_k(rows, os.path.join(OUT_BASE, 'avg_overlap_vs_k.png'))

    # correlation scatter (uses all per-seed data)
    perrun = load_all_perrun()
    plot_correlation(perrun, os.path.join(OUT_BASE, 'correlation_scatter.png'))


# ══════════════════════════════════════════════════════════════════════════
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--train-only',   action='store_true')
    p.add_argument('--compute-only', action='store_true')
    p.add_argument('--plot-only',    action='store_true')
    p.add_argument('--dry-run',      action='store_true')
    p.add_argument('--workers',      type=int, default=4)
    args = p.parse_args()

    os.makedirs(OUT_BASE, exist_ok=True)

    if args.plot_only:
        rows = aggregate()
        plot_phase(rows)
        return

    if not args.compute_only:
        train_all(dry_run=args.dry_run)
        if args.train_only:
            return

    if args.dry_run:
        return

    compute_all(workers=args.workers)
    rows = aggregate()
    plot_phase(rows)


if __name__ == '__main__':
    main()
