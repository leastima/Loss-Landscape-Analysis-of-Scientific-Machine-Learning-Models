#!/usr/bin/env python3
"""
run_paper_analysis.py
=====================
Master analysis script for PINN Hessian subspace study (Convection + Reaction).

Training (per run):
  - PDE: convection (param=beta) or reaction (param=rho)
  - At N_SNAPS checkpoints: Hessian snapshot (Ritz, f_top(k) for k=1,5,10,...,100)
  - Fig1 plots f_top for k=1, k=10, k=50 + loss vs step; saved to figs/ and fig1_results/

Output dirs:
  - output/paper_analysis/convection_beta_<b>_seed<seed>_<init>/
  - output/paper_analysis/reaction_rho_<r>_seed<seed>_<init>/
  - output/paper_analysis/figs/          (all figures)
  - output/paper_analysis/fig1_results/ (Paper Fig1 only)

Usage
-----
  # train one run (e.g. convection beta=50, seed=9999, kaiming):
  python run_paper_analysis.py --pde convection --param 50 --seed 9999 --init kaiming

  # train all: convection beta=5,10,30,50,150 + reaction rho=1,3,5,7,9, each with seed 1234/xavier and 9999/kaiming:
  python run_paper_analysis.py --train-all

  # legacy: train convection one beta to beta_<b>/ (seed=1234, xavier):
  python run_paper_analysis.py --beta 50

  # plot from all existing run dirs (incl. legacy beta_*):
  python run_paper_analysis.py --plot-only
"""

import argparse, os, sys, json, time, warnings
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable, get_cmap
from matplotlib.ticker import SymmetricalLogLocator, LogFormatterSciNotation
import matplotlib.gridspec as gridspec

warnings.filterwarnings('ignore')

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from src.models import PINN
from src.train_utils import (
    get_pde,
    get_data,
    set_random_seed,
    predict,
    get_opt,
    parse_params_list,
    get_ref_solutions,
    l2_relative_error,
    alm as _alm_fn,
    curriculum_learning as _cl_fn,
)
from src.pyhessian import hessian

# ══════════════════════════════════════════════════════════════════════════════
# Config
# ══════════════════════════════════════════════════════════════════════════════
BETAS         = [5, 10, 30, 50, 150]
NF            = 10000
WAVE_BETA_FIXED = 2   # IC frequency for wave PDE: u(x,0)=sin(πx)+0.5*sin(β*π*x)
HIDDEN_DIM    = 50      # model width (can be overridden by --hidden-dim)
NUM_LAYERS    = 4       # model depth (can be overridden by --num-layers)
SEED          = 1234
TOTAL_EPOCHS  = 1000
N_SNAPS       = 37    # checkpoints incl. epoch 0 and epoch TOTAL_EPOCHS (~4x of original 9)
SNAP_EPOCHS   = [int(round(TOTAL_EPOCHS * i / (N_SNAPS - 1))) for i in range(N_SNAPS)]
# → [0, 125, 250, 375, 500, 625, 750, 875, 1000]

NUM_LANCZOS      = 150   # Lanczos steps → 150 Ritz pairs per snapshot
N_RUNS_CKPT      = 1     # density runs at checkpoints (speed)
N_RUNS_FINAL     = 10    # density runs for 4-comp density (10 runs for smooth KDE)

FIXED_K       = [1, 5, 10, 20, 50, 100]
BULK_THRESH   = [1e3, 1e2, 10.0, 1.0, 1e-1, 1e-2]

LBFGS_CFG        = {'lr': 1.0, 'history_size': 100, 'max_iter': 20}
# ALM inner L-BFGS uses a higher max_iter so each sub-problem converges properly
ALM_LBFGS_CFG   = {'lr': 1.0, 'history_size': 100, 'max_iter': 500}
CL_WARMUP_EPOCHS = 200   # L-BFGS steps per curriculum step during CL warm-up
ALM_ITER         = 50    # default ALM outer iterations (overrideable via --alm-iter)
ALM_L            = 1000  # default ALM soft-constraint weight
ALM_BETA         = 1.2   # default ALM penalty multiplier
SOAP_LR          = 3e-3  # SOAP learning rate (Adam-style; 5000+ epochs recommended)
W_GPINN          = 0.01   # weight for gPINN gradient residual terms (Lu et al. 2021)
DEVICE        = 'cpu'   # pyhessian requires CPU (torch.linalg.eig not on MPS)

# Separate seeds matching original train_utils.py:
#   DATA_SEED  → set_random_seed(sample_seed)  before get_data()
#   seed param → set_random_seed(initial_seed) before model init
# This mirrors: set_random_seed(initial_seed) → model.apply(init_weights)
#               set_random_seed(sample_seed)   → get_data(...)
DATA_SEED     = 0  # fixed data seed for all runs (reproducible collocation points)

OUT_BASE      = 'output/paper_analysis'
FIG_DIR       = os.path.join(OUT_BASE, 'figs')
FIG1_DIR      = os.path.join(OUT_BASE, 'fig1_results')   # fig1 only, as requested

# Convection: beta in [5,10,30,50,150]; Reaction: rho in [1,3,5,7,9]
# Planned configs: (seed, init)
#   (0,    'original') – mirrors train_utils.init_weights + seed=0, same as old experiments
#   (1234, 'xavier')   – xavier + seed 1234
#   (9999, 'kaiming')  – kaiming + seed 9999
CONVECTION_PARAMS = [5, 10, 30, 50, 150]
REACTION_PARAMS   = [1, 3, 5, 7, 9]
PLANNED_CONFIGS   = [(0, 'original'), (1234, 'xavier'), (9999, 'kaiming')]

# KDE / plot params
SIGMA_SQ      = 5e-5
N_GRID        = int(1e5) # match spectral_densities.py (100k grid points for smooth KDE)
Y_CUTOFF      = 1e-10
LINTHRESH     = 1.0     # match plot_density_notebook_style.py (was 0.1)
FONT_SIZE     = 11
matplotlib.rcParams.update({'font.size': FONT_SIZE, 'font.family': 'serif'})

COMP_COLORS   = {'total': '#1f77b4', 'pde': '#d62728', 'bc': '#2ca02c', 'ic': '#ff7f0e'}
COMP_LABELS   = {'total': 'Total', 'pde': 'PDE', 'bc': 'BC', 'ic': 'IC'}
PAPER_K       = 10   # paper-style reference subspace size


# ══════════════════════════════════════════════════════════════════════════════
# Utilities
# ══════════════════════════════════════════════════════════════════════════════
def _out_dir(pde_type, param_value, seed, init, num_res=None,
             hidden_dim=None, num_layers=None, method=None, gpinn_w=None):
    """Directory for one run.
    - If num_res is set, insert _nf{N} into the folder name.
    - If hidden_dim / num_layers differ from defaults (50/4), append _w{W}_d{D}.
    - If method is 'alm' or 'cl', append _{method} to distinguish from lbfgs runs.
    - If method is 'gpinn' and gpinn_w is set, append _wg{scientific} (e.g. _wg1e-02).
    """
    pv = float(param_value)
    arch = ''
    if hidden_dim is not None or num_layers is not None:
        w = int(hidden_dim) if hidden_dim is not None else HIDDEN_DIM
        d = int(num_layers) if num_layers is not None else NUM_LAYERS
        arch = f'_w{w}_d{d}'
    if method == 'gpinn':
        if gpinn_w is not None:
            method_sfx = f'_gpinn_wg{float(gpinn_w):.0e}'
        else:
            method_sfx = '_gpinn'
    elif method and method != 'lbfgs':
        method_sfx = f'_{method}'
    else:
        method_sfx = ''
    if pde_type == 'convection':
        if num_res is not None:
            return os.path.join(
                OUT_BASE, f'convection_beta_{pv}_nf{int(num_res)}{arch}_seed{seed}_{init}{method_sfx}')
        return os.path.join(OUT_BASE, f'convection_beta_{pv}{arch}_seed{seed}_{init}{method_sfx}')
    if pde_type == 'reaction':
        if num_res is not None:
            return os.path.join(
                OUT_BASE, f'reaction_rho_{pv}_nf{int(num_res)}{arch}_seed{seed}_{init}{method_sfx}')
        return os.path.join(OUT_BASE, f'reaction_rho_{pv}{arch}_seed{seed}_{init}{method_sfx}')
    if pde_type == 'wave':
        if num_res is not None:
            return os.path.join(
                OUT_BASE, f'wave_c_{pv}_nf{int(num_res)}{arch}_seed{seed}_{init}{method_sfx}')
        return os.path.join(OUT_BASE, f'wave_c_{pv}{arch}_seed{seed}_{init}{method_sfx}')
    raise ValueError('pde_type must be convection, reaction, or wave')


def _out_dir_legacy(beta):
    """Legacy: folder beta_50.0 for backward compatibility."""
    return os.path.join(OUT_BASE, f'beta_{float(beta)}')


def get_planned_runs():
    """Same run list as run_analysis.sh / --train-all: (pde_type, param_value, seed, init)."""
    runs = []
    for b in CONVECTION_PARAMS:
        for (seed, init) in PLANNED_CONFIGS:
            runs.append(('convection', b, seed, init))
    for r in REACTION_PARAMS:
        for (seed, init) in PLANNED_CONFIGS:
            runs.append(('reaction', r, seed, init))
    return runs


def run_is_complete(pde_type, param_value, seed, init):
    """True if this run has all snapshots and density4 files (can skip training)."""
    od = _out_dir(pde_type, param_value, seed, init)
    snap_files = [os.path.join(od, f'snap_e{ep:04d}.npz') for ep in SNAP_EPOCHS]
    d4_files = [
        os.path.join(od, 'density4_init.npz'),
        os.path.join(od, 'density4_final.npz'),
    ]
    return all(os.path.exists(f) for f in snap_files + d4_files)


def _pde_param_key(pde_type):
    if pde_type == 'convection':
        return 'beta'
    if pde_type == 'wave':
        return 'c'
    return 'rho'


def _init_model(model, init_type='xavier'):
    """
    Apply weight init.  init_type: 'xavier' | 'kaiming' | 'original'.
    'xavier' and 'original' are identical: xavier_normal_ + zero bias
    (matches train_utils.init_weights exactly).

    Call set_random_seed(initial_seed) BEFORE this function to control
    which weights are drawn – matching the original train_utils.py pattern:
        set_random_seed(initial_seed)
        model.apply(init_weights)
    """
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            if init_type == 'kaiming':
                torch.nn.init.kaiming_normal_(m.weight, mode='fan_in', nonlinearity='relu')
            else:
                # 'xavier' and 'original' both use xavier_normal_ + zeros bias
                torch.nn.init.xavier_normal_(m.weight)
            torch.nn.init.zeros_(m.bias)


def _list_run_dirs():
    """Return list of (pde_type, param_value, seed, init, out_dir) for existing runs (legacy + new)."""
    import re
    runs = []
    if not os.path.isdir(OUT_BASE):
        return runs
    for name in os.listdir(OUT_BASE):
        if name in ('figs', 'fig1_results', 'logs'):
            continue
        path = os.path.join(OUT_BASE, name)
        if not os.path.isdir(path):
            continue
        # Legacy: beta_5.0, beta_50.0
        m = re.match(r'^beta_(\d+\.?\d*)$', name)
        if m:
            runs.append(('convection', float(m.group(1)), 1234, 'xavier', path))
            continue
        # New: convection_beta_50.0_seed1234_xavier
        m = re.match(r'^convection_beta_(\d+\.?\d*)_seed(\d+)_(\w+)$', name)
        if m:
            runs.append(('convection', float(m.group(1)), int(m.group(2)), m.group(3), path))
            continue
        # reaction_rho_5.0_seed1234_xavier
        m = re.match(r'^reaction_rho_(\d+\.?\d*)_seed(\d+)_(\w+)$', name)
        if m:
            runs.append(('reaction', float(m.group(1)), int(m.group(2)), m.group(3), path))
    return runs


def _fig1_basename(run_id):
    """run_id = (pde_type, param_value, seed, init) -> filename stem for fig1."""
    pde_type, param_value, seed, init = run_id
    pv = float(param_value)
    if pde_type == 'convection':
        return f'convection_beta{pv:.0f}_seed{seed}_{init}'
    return f'reaction_rho{pv:.0f}_seed{seed}_{init}'


def _run_label(run_id):
    """Short label for titles: e.g. 'Convection β=50' or 'Reaction ρ=5'."""
    pde_type, param_value, seed, init = run_id
    pv = float(param_value)
    if pde_type == 'convection':
        return r'Convection $\beta=%s$ (seed=%s, %s)' % (pv, run_id[2], run_id[3])
    return r'Reaction $\rho=%s$ (seed=%s, %s)' % (pv, run_id[2], run_id[3])


def generate_density_kde(eigenvalues, weights, num_grid_points=None, sigma_squared=None,
                         boundary_margin=1e-3):
    """
    Spectral density from SLQ Lanczos output.
    Mirrors spectral_densities.ipynb generate_density() exactly.

    eigenvalues : (num_runs, num_eigvals), may be complex
    weights     : (num_runs, num_eigvals), Lanczos first-component squared
    Returns     : (densities 1d, grid_points)
    """
    if num_grid_points is None:
        num_grid_points = N_GRID
    if sigma_squared is None:
        sigma_squared = SIGMA_SQ

    eigenvalues = np.array(eigenvalues).real
    weights = np.array(weights).real
    if eigenvalues.ndim == 1:
        eigenvalues = eigenvalues.reshape(1, -1)
        weights = weights.reshape(1, -1)
    num_runs, num_eigvals = eigenvalues.shape

    lambda_max = np.mean(np.max(eigenvalues, axis=1), axis=0) + boundary_margin
    lambda_min = np.mean(np.min(eigenvalues, axis=1), axis=0) - boundary_margin

    grid_points = np.linspace(lambda_min, lambda_max, num=num_grid_points)
    grid_length = (lambda_max - lambda_min) / (num_grid_points - 1) if num_grid_points > 1 else 1.0

    sigma = sigma_squared * max(1.0, (lambda_max - lambda_min))

    # compute density: for each run i, density at grid j = sum_k weights[i,k] * gaussian(eig[i,k], grid[j], sigma)
    densities = np.zeros((num_runs, num_grid_points), dtype=np.float64)
    for i in range(num_runs):
        # (num_grid_points, num_eigvals)
        diff = grid_points[:, None] - eigenvalues[i, None, :]
        gauss = np.exp(-(diff ** 2) / (2.0 * sigma)) / np.sqrt(2.0 * np.pi * sigma)
        densities[i, :] = np.sum(gauss * weights[i, None, :], axis=1)

    densities = np.mean(densities, axis=0)
    densities = densities / (np.sum(densities) * grid_length + 1e-30)
    densities = np.maximum(densities, Y_CUTOFF)

    return densities, grid_points


def find_bulk_k(ritz_eigs, threshold):
    """Index of first eigenvalue (sorted descending) with |ev| < threshold."""
    for ki, ev in enumerate(ritz_eigs):
        if abs(ev) < threshold:
            return ki
    return len(ritz_eigs)


def subspace_overlap(Q1, Q2, k):
    """
    Grassmann overlap S(k) = ||Q1[:k].T @ Q2[:k]||_F^2 / k
    Q1, Q2 : (num_params, ≥k) orthonormal-column matrices
    """
    A1 = Q1[:, :k]
    A2 = Q2[:, :k]
    sv = np.linalg.svd(A1.T @ A2, compute_uv=False)
    return float(np.sum(sv**2) / k)


def subspace_overlap_slice(Q1, Q2, start, k):
    """
    Overlap between subspaces spanned by Q[:, start:start+k] for two checkpoints.
    """
    A1 = Q1[:, start:start+k]
    A2 = Q2[:, start:start+k]
    if A1.shape[1] < k or A2.shape[1] < k:
        return np.nan
    sv = np.linalg.svd(A1.T @ A2, compute_uv=False)
    return float(np.sum(sv**2) / k)


# ══════════════════════════════════════════════════════════════════════════════
# Core: Hessian snapshot
# ══════════════════════════════════════════════════════════════════════════════
def _flat_grad_component(model, x, t, loss_func, comp, device=DEVICE):
    """Flat parameter grad for one loss component: 'pde' | 'bc' | 'ic'."""
    model.eval()
    model.zero_grad()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf, tf = (xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3])
    out = predict(xf, tf, model)
    lr, lb, li = loss_func(xf, tf, out)
    loss_map = {'pde': lr, 'bc': lb, 'ic': li}
    loss_map[comp].backward()
    g = np.concatenate([
        p.grad.detach().cpu().numpy().flatten()
        if p.grad is not None else np.zeros(p.numel(), dtype=np.float32)
        for p in model.parameters()])
    model.zero_grad()
    model.train()
    return g.astype(np.float64)


def _flat_grad_total(model, x, t, loss_func, device=DEVICE):
    model.eval()
    model.zero_grad()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf, tf = (xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3])
    out = predict(xf, tf, model)
    lr, lb, li = loss_func(xf, tf, out)
    (lr + lb + li).backward()
    g = np.concatenate([
        p.grad.detach().cpu().numpy().flatten()
        if p.grad is not None else np.zeros(p.numel(), dtype=np.float32)
        for p in model.parameters()])
    model.zero_grad()
    model.train()
    return g.astype(np.float64)


def wang_A_intra_three(gp, gb, gi):
    """Wang et al. 2025 Eq. (3.1) with n=3 (PDE, BC, IC). Range [-1, 1]."""
    normed = []
    for v in (gp, gb, gi):
        nv = float(np.linalg.norm(v))
        if nv < 1e-30:
            return float('nan')
        normed.append(v / nv)
    u = np.mean(np.stack(normed, axis=0), axis=0)
    return float(2.0 * np.dot(u, u) - 1.0)


def take_snapshot_light(model, x, t, loss_func, device=DEVICE):
    """Losses only — no Hessian / Lanczos (small memory)."""
    model.eval()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf, tf = (xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3])
    out = predict(xf, tf, model)
    lr_, lb_, li_ = loss_func(xf, tf, out)
    losses = {
        'total': float((lr_ + lb_ + li_).item()),
        'pde':   float(lr_.item()),
        'bc':    float(lb_.item()),
        'ic':    float(li_.item()),
    }
    model.train()
    return {'light': True, 'losses': losses}


def take_snapshot(model, x, t, loss_func, device=DEVICE):
    """
    At the current model state compute:
      – losses (total, pde, bc, ic)
      – gradient (flat numpy)
      – Lanczos spectral density + Ritz eigenpairs
      – bulk k* for each threshold in BULK_THRESH
      – combined k_list
      – f_top(k) for all k in k_list
    Uses fresh x_res / t_res leaves to avoid stale pyhessian graphs.
    """
    model.eval()

    # ── 1. Losses (values only) ───────────────────────────────────────────────
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf, tf = (xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3])
    out = predict(xf, tf, model)
    lr_, lb_, li_ = loss_func(xf, tf, out)
    losses = {
        'total': float((lr_ + lb_ + li_).item()),
        'pde':   float(lr_.item()),
        'bc':    float(lb_.item()),
        'ic':    float(li_.item()),
    }

    # ── 2. Gradient w.r.t. model parameters ──────────────────────────────────
    model.zero_grad()
    xr2 = x[0].detach().requires_grad_(True)
    tr2 = t[0].detach().requires_grad_(True)
    xf2, tf2 = (xr2, x[1], x[2], x[3]), (tr2, t[1], t[2], t[3])
    out2 = predict(xf2, tf2, model)
    lr2, lb2, li2 = loss_func(xf2, tf2, out2)
    (lr2 + lb2 + li2).backward()
    g = np.concatenate([
        p.grad.detach().cpu().numpy().flatten()
        for p in model.parameters() if p.grad is not None
    ])

    # ── 3. Hessian: Lanczos + Ritz vectors ───────────────────────────────────
    xr3 = x[0].detach().requires_grad_(True)
    tr3 = t[0].detach().requires_grad_(True)
    xf3, tf3 = (xr3, x[1], x[2], x[3]), (tr3, t[1], t[2], t[3])
    h_obj = hessian(model, predict, loss_func, data=(xf3, tf3), device=device)
    el, wl, ritz_eigs_list, ritz_vecs_list = h_obj.lanczos_with_ritz(
        num_iter=NUM_LANCZOS, num_run=N_RUNS_CKPT)

    ritz_eigs = ritz_eigs_list[0]   # (NUM_LANCZOS,) sorted descending
    ritz_vecs = ritz_vecs_list[0]   # (num_params, NUM_LANCZOS)

    # Orthonormalise Ritz vectors (QR)
    Q, _ = np.linalg.qr(ritz_vecs, mode='reduced')  # (num_params, NUM_LANCZOS)

    # ── 4. Bulk k* values ─────────────────────────────────────────────────────
    bulk_k = {thr: find_bulk_k(ritz_eigs, thr) for thr in BULK_THRESH}

    # ── 5. Combined k list ────────────────────────────────────────────────────
    k_set = set(FIXED_K) | {min(v, NUM_LANCZOS) for v in bulk_k.values()}
    k_list = sorted(k for k in k_set if 1 <= k <= NUM_LANCZOS)
    if not k_list:
        k_list = FIXED_K[:]

    # ── 6. f_top(k) ──────────────────────────────────────────────────────────
    gn2 = float(np.dot(g, g)) + 1e-30
    projs      = Q.T @ g                  # (NUM_LANCZOS,)
    cumsum_sq  = np.cumsum(projs ** 2)    # cumulative squared projections
    ftop = {k: float(min(cumsum_sq[k-1] / gn2, 1.0))
            for k in k_list if k <= len(cumsum_sq)}

    model.train()
    return {
        'losses':      losses,
        'ritz_eigs':   ritz_eigs,          # (NUM_LANCZOS,)
        'ritz_vecs_qr': Q,                 # (num_params, NUM_LANCZOS)
        'density_e':   np.array(el),       # (N_RUNS_CKPT, NUM_LANCZOS)
        'density_w':   np.array(wl),       # (N_RUNS_CKPT, NUM_LANCZOS)
        'bulk_k':      bulk_k,             # dict: threshold -> k*
        'k_list':      k_list,
        'ftop':        ftop,               # dict: k -> f_top(k)
    }


def compute_4comp_density(model, x, t, loss_func, device=DEVICE):
    """
    Spectral density for all 4 loss components (total, PDE, BC, IC).
    Uses N_RUNS_FINAL Lanczos runs per component.
    """
    results = {}
    for comp, lc in [('total', None), ('pde', 'res'), ('bc', 'bc'), ('ic', 'ic')]:
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        xf = (xr, x[1], x[2], x[3])
        tf = (tr, t[1], t[2], t[3])
        h_obj = hessian(model, predict, loss_func, data=(xf, tf),
                        loss_comp=lc, device=device)
        el, wl = h_obj.density(num_iter=NUM_LANCZOS, num_run=N_RUNS_FINAL)
        e = np.array(el)
        w = np.array(wl)
        if np.iscomplexobj(e): e = e.real
        if np.iscomplexobj(w): w = w.real
        e = e.astype(np.float64)
        w = w.astype(np.float64)
        results[f'e_{comp}'] = e
        results[f'w_{comp}'] = w
        print(f"    [4-comp] {comp} done", flush=True)
    model.train()
    return results


# ══════════════════════════════════════════════════════════════════════════════
# Training loop
# ══════════════════════════════════════════════════════════════════════════════
# ── Per-step update-vector sampling schedule ─────────────────────────────────
# (start_epoch_inclusive, end_epoch_exclusive, stride)
# Dense in first 200 steps; progressively sparser to cap Lanczos cost at
# analysis time (~220 sampled steps total for a 1000-epoch run).
UPDATE_SCHEDULE = [
    (0,   200,  1),    # every step   → 200 samples  (early dynamics, critical)
    (200, 500,  20),   # every 20th   →  15 samples
    (500, 9999, 100),  # every 100th  →   5 samples  (for 1000 total epochs)
]


def _should_record(global_step, schedule=UPDATE_SCHEDULE):
    for start, end, stride in schedule:
        if start <= global_step < end:
            return (global_step - start) % stride == 0
    return False


def train_for_epochs(model, optimizer, x, t, loss_func, n_epochs):
    """n_epochs L-BFGS steps (each step = up to max_iter=20 closures)."""
    model.train()
    for _ in range(n_epochs):
        def closure():
            optimizer.zero_grad()
            out = predict(x, t, model)
            lr, lb, li = loss_func(x, t, out)
            (lr + lb + li).backward()
            return lr + lb + li
        optimizer.step(closure)


def train_for_epochs_soap(model, optimizer, x, t, loss_func, n_epochs):
    """n_epochs SOAP gradient steps (one forward+backward per step, no closure)."""
    model.train()
    for _ in range(n_epochs):
        optimizer.zero_grad()
        out = predict(x, t, model)
        lr_, lb_, li_ = loss_func(x, t, out)
        (lr_ + lb_ + li_).backward()
        optimizer.step()


def _flat_params(model):
    return np.concatenate([p.detach().cpu().numpy().flatten()
                           for p in model.parameters()])


def _flat_grad(model):
    return np.concatenate([
        p.grad.detach().cpu().numpy().flatten()
        if p.grad is not None else np.zeros(p.numel(), dtype=np.float32)
        for p in model.parameters()
    ])


def train_for_epochs_with_log(model, optimizer, x, t, loss_func,
                               n_epochs, step_log, epoch_offset,
                               update_log=None, update_save_dir=None):
    """
    Same as train_for_epochs but records per-step data:

    step_log       : dict with lists 'step', 'cos_sim', 'grad_norm', 'update_norm'
                     populated at every step.
    update_log     : optional dict with lists 'steps', 'grads', 'updates'
                     populated at sampled steps (per UPDATE_SCHEDULE).
                       grads  : g_t = ∇L(θ_t) at the START of the step
                       updates: Δθ_t = θ_{t+1} − θ_t  (actual parameter change)
    update_save_dir: directory to save model checkpoint update_step_XXXXXX.pt
                     at each sampled step (for exact Lanczos Q(t) at analysis time).
    epoch_offset   : global epoch index of the first step in this call.
    """
    model.train()
    for local_step in range(n_epochs):
        g_step       = epoch_offset + local_step
        need_vectors = update_log is not None and _should_record(g_step)

        theta_before = _flat_params(model)   # always needed for delta

        first_call = [True]
        g_ref = [None]

        def closure():
            optimizer.zero_grad()
            out = predict(x, t, model)
            lr, lb, li = loss_func(x, t, out)
            (lr + lb + li).backward()
            if first_call[0]:
                g_ref[0] = _flat_grad(model).copy()
                first_call[0] = False
            return lr + lb + li

        # Save model BEFORE the step so Q(t) = Ritz(θ_t) is recoverable later
        if need_vectors and update_save_dir is not None:
            torch.save(model.state_dict(),
                       os.path.join(update_save_dir,
                                    f'update_step_{g_step:06d}.pt'))

        optimizer.step(closure)

        theta_after = _flat_params(model)
        delta = theta_after - theta_before
        g = g_ref[0]

        gn = float(np.linalg.norm(g))   if g is not None else float('nan')
        un = float(np.linalg.norm(delta))
        if g is not None and gn > 1e-30 and un > 1e-30:
            sim = float(np.dot(g, -delta) / (gn * un))
        else:
            sim = float('nan')

        step_log['step'].append(g_step)
        step_log['cos_sim'].append(sim)
        step_log['grad_norm'].append(gn)
        step_log['update_norm'].append(un)

        # Store grad and update vectors at sampled steps
        if need_vectors and g is not None:
            update_log['steps'].append(g_step)
            update_log['grads'].append(g.astype(np.float32))
            update_log['updates'].append(delta.astype(np.float32))


# ══════════════════════════════════════════════════════════════════════════════
# Save / load helpers
# ══════════════════════════════════════════════════════════════════════════════
def save_snapshot(snap, target_epoch, out_dir):
    path = os.path.join(out_dir, f'snap_e{target_epoch:04d}.npz')
    if snap.get('light'):
        np.savez_compressed(
            path,
            epoch=np.array(target_epoch),
            losses=np.array([snap['losses']['total'], snap['losses']['pde'],
                             snap['losses']['bc'], snap['losses']['ic']]),
            light=np.array(True),
        )
        return
    k_list = snap['k_list']
    np.savez(
        path,
        epoch       = np.array(target_epoch),
        losses      = np.array([snap['losses']['total'], snap['losses']['pde'],
                                 snap['losses']['bc'],   snap['losses']['ic']]),
        ritz_eigs   = snap['ritz_eigs'],
        ritz_vecs_qr= snap['ritz_vecs_qr'],
        density_e   = snap['density_e'],
        density_w   = snap['density_w'],
        k_list      = np.array(k_list),
        ftop_vals   = np.array([snap['ftop'].get(k, np.nan) for k in k_list]),
        bulk_thresh = np.array(BULK_THRESH),
        bulk_k_vals = np.array([snap['bulk_k'].get(thr, 0) for thr in BULK_THRESH]),
    )


def load_snapshots(out_dir):
    """Load all snapshot npz from out_dir (path string)."""
    snaps = []
    for ep in SNAP_EPOCHS:
        f = os.path.join(out_dir, f'snap_e{ep:04d}.npz')
        if os.path.exists(f):
            d = dict(np.load(f, allow_pickle=True))
            d['epoch'] = int(d['epoch'])
            snaps.append(d)
    return snaps


def load_density4(out_dir, which='final'):
    f = os.path.join(out_dir, f'density4_{which}.npz')
    if os.path.exists(f):
        return dict(np.load(f, allow_pickle=True))
    return None


# ══════════════════════════════════════════════════════════════════════════════
# Keep-last-only helpers
# ══════════════════════════════════════════════════════════════════════════════
def _plot_wang_alignment_trace_fig(out_dir, epochs, A_intra, A_inter, pde_type, param_value, seed):
    """Wang et al. 2025-style intra- / inter-step alignment vs epoch (arXiv:2502.00604)."""
    epochs = np.array(epochs, dtype=float)
    fig, ax = plt.subplots(figsize=(7.5, 4))
    ax.plot(epochs, A_intra, lw=1.8, color='#1f77b4',
            label=r'$\mathcal{A}_{\mathrm{intra}}$ (Eq. 3.3, PDE/BC/IC)')
    ax.plot(epochs, A_inter, lw=1.8, color='#d62728',
            label=r'$\mathcal{A}_{\mathrm{inter}}$ (Eq. 3.4, total grad)')
    ax.axhline(0.0, color='gray', lw=0.7, ls='--')
    ax.set_ylim(-1.05, 1.05)
    ax.set_xlabel('Epoch')
    ax.set_ylabel('Alignment score')
    ax.set_title('Gradient alignment (Wang et al. 2025)')
    ax.legend(fontsize=8, loc='best')
    ax.grid(True, alpha=0.3)
    pv = float(param_value)
    fig.suptitle(f'{pde_type} param={pv} seed={seed}  (w={HIDDEN_DIM} d={NUM_LAYERS})',
                 fontsize=10, y=1.02)
    plt.tight_layout()
    stem = f'wang_alignment_trace_p{pv:.0f}_s{seed}'
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'{stem}.{ext}'), bbox_inches='tight', dpi=130)
    plt.close(fig)
    print(f"  [Wang trace fig] saved → {stem}.pdf/.png", flush=True)


def _save_training_summary_fig(summary, out_dir, pde_type, param_value, seed, light=False):
    """Save training-curve figure summarising the full training run."""
    epochs = np.array(summary['epochs'])
    if len(epochs) == 0:
        return
    if light:
        fig, axes = plt.subplots(1, 2, figsize=(10, 3.5))
        ax = axes[0]
        for name, color in [('loss_total', '#1f77b4'), ('loss_pde', '#d62728'),
                             ('loss_bc',    '#2ca02c'), ('loss_ic',  '#ff7f0e')]:
            vals = np.array(summary[name])
            ax.semilogy(epochs, vals, label=name.replace('loss_', '').upper(),
                        color=color, lw=1.5)
        ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (log)')
        ax.set_title('Training loss'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)
        axes[1].axis('off')
        axes[1].text(0.5, 0.5, '--light-snapshots:\nno Hessian / Lanczos\n(see wang_alignment_trace*)',
                     ha='center', va='center', fontsize=11, transform=axes[1].transAxes)
        pv = float(param_value)
        fig.suptitle(f'{pde_type} param={pv} seed={seed}  (w={HIDDEN_DIM} d={NUM_LAYERS})',
                     fontsize=10)
        plt.tight_layout()
        stem = f'training_summary_p{pv:.0f}_s{seed}'
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(out_dir, f'{stem}.{ext}'), bbox_inches='tight', dpi=120)
        plt.close(fig)
        print(f"  [summary fig] saved → {stem}.pdf/.png", flush=True)
        return

    fig, axes = plt.subplots(1, 3, figsize=(13, 3.5))

    # (a) losses
    ax = axes[0]
    for name, color in [('loss_total', '#1f77b4'), ('loss_pde', '#d62728'),
                         ('loss_bc',    '#2ca02c'), ('loss_ic',  '#ff7f0e')]:
        vals = np.array(summary[name])
        ax.semilogy(epochs, vals, label=name.replace('loss_', '').upper(),
                    color=color, lw=1.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel('Loss (log)')
    ax.set_title('Training loss'); ax.legend(fontsize=8); ax.grid(True, alpha=0.3)

    # (b) max Hessian eigenvalue
    ax = axes[1]
    ax.semilogy(epochs, np.array(summary['max_eig']), color='darkred', lw=1.5)
    ax.set_xlabel('Epoch'); ax.set_ylabel('λ_max (log)')
    ax.set_title('Max Hessian eigenvalue'); ax.grid(True, alpha=0.3)

    # (c) f_top
    ax = axes[2]
    ax.plot(epochs, np.array(summary['ftop']), color='steelblue', lw=1.5)
    ax.set_ylim(0, 1.05); ax.set_xlabel('Epoch'); ax.set_ylabel('f_top')
    ax.set_title('f_top (k≥20)'); ax.grid(True, alpha=0.3)

    pv = float(param_value)
    fig.suptitle(f'{pde_type} param={pv} seed={seed}  (w={HIDDEN_DIM} d={NUM_LAYERS})',
                 fontsize=10)
    plt.tight_layout()
    stem = f'training_summary_p{pv:.0f}_s{seed}'
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'{stem}.{ext}'), bbox_inches='tight', dpi=120)
    plt.close(fig)
    print(f"  [summary fig] saved → {stem}.pdf/.png", flush=True)


def _prune_to_last_epoch(out_dir, snap_epochs_list):
    """Delete all snap_e*.npz and model_e*.pt except the last epoch."""
    last_ep = snap_epochs_list[-1]
    removed_snaps = removed_models = 0
    for ep in snap_epochs_list[:-1]:
        sf = os.path.join(out_dir, f'snap_e{ep:04d}.npz')
        mf = os.path.join(out_dir, f'model_e{ep:04d}.pt')
        if os.path.exists(sf):
            os.remove(sf); removed_snaps += 1
        if os.path.exists(mf):
            os.remove(mf); removed_models += 1
    print(f"  [prune] removed {removed_snaps} intermediate snaps, "
          f"{removed_models} intermediate models  (kept ep={last_ep})", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Training phase
# ══════════════════════════════════════════════════════════════════════════════
def main_train(pde_type, param_value, seed, init, out_dir_override=None):
    num_res_arg    = getattr(args, 'num_res',     None)
    hidden_dim_arg = getattr(args, 'hidden_dim',  None)
    num_layers_arg = getattr(args, 'num_layers',  None)
    method_arg     = getattr(args, 'method',      None) or 'lbfgs'
    _wg = None
    if method_arg == 'gpinn':
        _wg = float(getattr(args, 'w_gpinn', None) or W_GPINN)
    od = (out_dir_override if out_dir_override is not None
          else _out_dir(pde_type, param_value, seed, init,
                        num_res=num_res_arg,
                        hidden_dim=hidden_dim_arg,
                        num_layers=num_layers_arg,
                        method=method_arg,
                        gpinn_w=_wg))
    os.makedirs(od, exist_ok=True)

    # Persist arch config immediately so downstream scripts can always load it
    import json as _json_mod
    with open(os.path.join(od, 'model_config.json'), 'w') as _cf:
        _json_mod.dump({'hidden_dim': HIDDEN_DIM, 'num_layer': NUM_LAYERS}, _cf)

    skip_d4 = getattr(args, 'skip_density4', False)
    all_snap_files = [os.path.join(od, f'snap_e{ep:04d}.npz') for ep in SNAP_EPOCHS]
    d4_files = ([] if skip_d4 else [
        os.path.join(od, 'density4_init.npz'),
        os.path.join(od, 'density4_final.npz'),
    ])
    log_wang  = getattr(args, 'log_wang_alignment', False)
    wang_path = os.path.join(od, 'wang_alignment_trace.npz')
    extras    = [wang_path] if log_wang else []
    if all(os.path.exists(f) for f in all_snap_files + d4_files + extras):
        print(f"[{pde_type} {_pde_param_key(pde_type)}={param_value} seed={seed} {init}] All outputs exist – skipping.", flush=True)
        return

    print(f"\n{'='*60}", flush=True)
    print(f"[{pde_type} {_pde_param_key(pde_type)}={param_value} seed={seed} {init}] Starting training  (SNAP_EPOCHS={SNAP_EPOCHS})", flush=True)
    print(f"{'='*60}", flush=True)

    # ── Setup: match original train_utils.py order ───────────────────────────
    # Step 1: model init with initial_seed (matches: set_random_seed(initial_seed) → model.apply(init_weights))
    model = PINN(in_dim=2, hidden_dim=HIDDEN_DIM, out_dim=1, num_layer=NUM_LAYERS).to(DEVICE)
    set_random_seed(seed)   # initial_seed → controls weight initialization
    _init_model(model, init)

    # Step 2: data generation with DATA_SEED (matches: set_random_seed(sample_seed) → get_data())
    set_random_seed(DATA_SEED)
    pk = _pde_param_key(pde_type)
    _pde_params = {pk: float(param_value)}
    if pde_type == 'wave':
        _pde_params['beta'] = WAVE_BETA_FIXED
    _use_gpinn = (method_arg == 'gpinn')
    x_range, t_range, loss_func, _, loss_func_list = get_pde(
        pde_type, json.dumps(_pde_params), 'mse',
        gpinn=_use_gpinn, w_gpinn=getattr(args, 'w_gpinn', None) or W_GPINN)
    x, t, data_params = get_data(x_range, t_range, 257, 101,
                                 random=True, num_res_samples=NF, device=DEVICE)

    # Save initial model state (for 4-comp density at epoch 0)
    init_state = {k: v.clone() for k, v in model.state_dict().items()}

    _opt_name = (args.optimizer if hasattr(args, 'optimizer') and args.optimizer else 'lbfgs')
    _opt_lr   = (args.lr if hasattr(args, 'lr') and args.lr else None)
    # method=soap overrides optimizer choice
    if method_arg == 'soap':
        _opt_name = 'soap'
    if _opt_name == 'soap':
        _soap_cfg = {'lr': _opt_lr or SOAP_LR, 'weight_decay': 0.0,
                     'precondition_frequency': 10}
        optimizer = get_opt('soap', _soap_cfg, model.parameters())
        _train_fn = train_for_epochs_soap
    elif _opt_name == 'lbfgs':
        _opt_cfg = dict(LBFGS_CFG)
        if _opt_lr: _opt_cfg['lr'] = _opt_lr
        optimizer = get_opt('lbfgs', _opt_cfg, model.parameters())
        _train_fn = train_for_epochs
    elif _opt_name == 'sgd':
        import torch as _torch
        optimizer = _torch.optim.SGD(model.parameters(), lr=_opt_lr or 1e-3)
        _train_fn = train_for_epochs
    elif _opt_name == 'adam':
        optimizer = get_opt('adam', {'lr': _opt_lr or 1e-3}, model.parameters())
        _train_fn = train_for_epochs
    else:
        _train_fn = train_for_epochs
    epoch       = 0
    log_sim     = args.log_update_sim if hasattr(args, 'log_update_sim') else False
    log_updates = args.log_updates    if hasattr(args, 'log_updates')    else False
    step_log    = {'step': [], 'cos_sim': [], 'grad_norm': [], 'update_norm': []}
    update_log  = {'steps': [], 'grads': [], 'updates': []} if log_updates else None

    keep_last_only = getattr(args, 'keep_last_only', False)
    light_snaps = getattr(args, 'light_snapshots', False)

    # Accumulate summary data for the training-curve figure (used when keep_last_only)
    _summary = {'epochs': [], 'loss_total': [], 'loss_pde': [],
                'loss_bc': [], 'loss_ic': [], 'max_eig': [], 'ftop': []}

    wang_epochs, wang_A_intra, wang_A_inter = [], [], []
    prev_g_tot = None

    # ── CL warm-up (curriculum learning: gradually increase param from 0 to target) ──
    if method_arg == 'cl':
        print(f"[{pde_type} {param_value}] CL warm-up "
              f"(delta=0.05, {CL_WARMUP_EPOCHS} ep/step)…", flush=True)
        t0_cl = time.time()
        _cl_fn(model, x, t, pde_type, json.dumps(_pde_params), 'mse',
               'lbfgs', json.dumps(LBFGS_CFG), 257, 101, NF,
               CL_WARMUP_EPOCHS, DEVICE)
        # Re-create a fresh optimizer so L-BFGS state doesn't bleed from CL
        optimizer = get_opt('lbfgs', dict(LBFGS_CFG), model.parameters())
        print(f"  CL warm-up done in {time.time()-t0_cl:.0f}s. "
              f"Starting L-BFGS fine-tune…", flush=True)

    # ── Training loop with snapshots ─────────────────────────────────────────
    for target_epoch in SNAP_EPOCHS:
        snap_file  = os.path.join(od, f'snap_e{target_epoch:04d}.npz')
        model_file = os.path.join(od, f'model_e{target_epoch:04d}.pt')

        # Train if not yet at target_epoch
        if target_epoch > epoch:
            n = target_epoch - epoch
            print(f"[{pde_type} {param_value}] Training {epoch}→{target_epoch} ({n} steps)…",
                  flush=True)
            t0 = time.time()
            if log_sim or log_updates:
                train_for_epochs_with_log(model, optimizer, x, t, loss_func,
                                          n, step_log, epoch_offset=epoch,
                                          update_log=update_log,
                                          update_save_dir=od if log_updates else None)
            else:
                _train_fn(model, optimizer, x, t, loss_func, n)
            epoch = target_epoch
            print(f"  done in {time.time()-t0:.0f}s", flush=True)

        # Save model weights at this checkpoint
        torch.save(model.state_dict(), model_file)

        # Snapshot (full Hessian or light: losses only)
        print(f"[{pde_type} {param_value}] Snapshot @ epoch={target_epoch}…", flush=True)
        t0 = time.time()
        if light_snaps:
            snap = take_snapshot_light(model, x, t, loss_func, DEVICE)
        else:
            snap = take_snapshot(model, x, t, loss_func, DEVICE)
        elapsed = time.time() - t0
        save_snapshot(snap, target_epoch, od)
        if snap.get('light'):
            print(f"  done in {elapsed:.0f}s  (light) loss={snap['losses']['total']:.3e}", flush=True)
        else:
            print(f"  done in {elapsed:.0f}s  loss={snap['losses']['total']:.3e}"
                  f"  k_list={snap['k_list']}", flush=True)

        # Accumulate for summary figure
        _summary['epochs'].append(target_epoch)
        _summary['loss_total'].append(snap['losses']['total'])
        _summary['loss_pde'].append(snap['losses']['pde'])
        _summary['loss_bc'].append(snap['losses']['bc'])
        _summary['loss_ic'].append(snap['losses']['ic'])
        if snap.get('light'):
            _summary['max_eig'].append(float('nan'))
            _summary['ftop'].append(float('nan'))
        else:
            _summary['max_eig'].append(float(snap['ritz_eigs'][0]) if len(snap['ritz_eigs']) > 0 else float('nan'))
            k20 = next((k for k in snap.get('k_list', []) if k >= 20), None)
            if k20 is None and len(snap.get('k_list', [])) > 0:
                k20 = snap['k_list'][-1]
            ftop_val = snap['ftop'].get(k20, float('nan')) if k20 else float('nan')
            _summary['ftop'].append(ftop_val)

        # Wang et al. 2025 alignment (cheap: a few backward passes per checkpoint)
        if log_wang:
            gp = _flat_grad_component(model, x, t, loss_func, 'pde')
            gb = _flat_grad_component(model, x, t, loss_func, 'bc')
            gi = _flat_grad_component(model, x, t, loss_func, 'ic')
            A_in = wang_A_intra_three(gp, gb, gi)
            g_tot = _flat_grad_total(model, x, t, loss_func)
            if prev_g_tot is not None:
                n0 = float(np.linalg.norm(prev_g_tot))
                n1 = float(np.linalg.norm(g_tot))
                A_ie = (float(np.dot(prev_g_tot, g_tot) / (n0 * n1))
                        if n0 > 1e-30 and n1 > 1e-30 else float('nan'))
            else:
                A_ie = float('nan')
            prev_g_tot = g_tot.copy()
            wang_epochs.append(target_epoch)
            wang_A_intra.append(A_in)
            wang_A_inter.append(A_ie)

    # ── Wang alignment trace (full trajectory on this snap grid) ─────────────
    if log_wang and wang_epochs:
        np.savez_compressed(
            wang_path,
            epochs=np.array(wang_epochs, dtype=np.int32),
            A_intra=np.array(wang_A_intra, dtype=np.float64),
            A_inter=np.array(wang_A_inter, dtype=np.float64),
        )
        _plot_wang_alignment_trace_fig(od, wang_epochs, wang_A_intra, wang_A_inter,
                                       pde_type, param_value, seed)
        print(f"  [Wang trace] saved → wang_alignment_trace.npz", flush=True)

    # ── If keep_last_only: generate summary figure then prune intermediate files ──
    if keep_last_only:
        _save_training_summary_fig(_summary, od, pde_type, param_value, seed,
                                   light=light_snaps)
        _prune_to_last_epoch(od, SNAP_EPOCHS)

    # ── ALM refinement (runs after L-BFGS pre-training) ──────────────────────
    if method_arg == 'alm':
        print(f"[{pde_type} {param_value}] ALM refinement "
              f"(iter={ALM_ITER}, L={ALM_L}, beta={ALM_BETA})…", flush=True)
        t0_alm = time.time()
        model.train_x       = x
        model.train_t       = t
        model.loss_func_list = loss_func_list
        _alm_optimizer      = get_opt('lbfgs', dict(ALM_LBFGS_CFG), model.parameters())
        model.opt           = _alm_optimizer
        model.opt_name      = 'lbfgs'
        model.opt_params    = dict(ALM_LBFGS_CFG)  # inner sub-problem uses max_iter=500
        _alm_fn(model, DEVICE,
                alm_mu=2, alm_L=ALM_L, alm_beta=ALM_BETA,
                alm_iter=ALM_ITER, alm_hc=0b11110, weight_decay=0)
        # Overwrite final checkpoint + snapshot with the ALM-refined model
        final_ep = SNAP_EPOCHS[-1]
        torch.save(model.state_dict(), os.path.join(od, f'model_e{final_ep:04d}.pt'))
        snap_alm = take_snapshot_light(model, x, t, loss_func, DEVICE)
        save_snapshot(snap_alm, final_ep, od)
        print(f"  ALM done in {time.time()-t0_alm:.0f}s. "
              f"Final model + snapshot overwritten.", flush=True)

    # ── 4-component density (optional; skip with --skip-density4) ─────────────
    if not skip_d4:
        d4_init_file = os.path.join(od, 'density4_init.npz')
        if not os.path.exists(d4_init_file):
            print(f"[{pde_type} {param_value}] 4-comp density (init)…", flush=True)
            t0 = time.time()
            model.load_state_dict(init_state)
            d4 = compute_4comp_density(model, x, t, loss_func, DEVICE)
            np.savez(d4_init_file, **d4)
            print(f"  done in {time.time()-t0:.0f}s", flush=True)

        d4_final_file = os.path.join(od, 'density4_final.npz')
        if not os.path.exists(d4_final_file):
            print(f"[{pde_type} {param_value}] 4-comp density (final)…", flush=True)
            t0 = time.time()
            final_model_f = os.path.join(od, f'model_e{SNAP_EPOCHS[-1]:04d}.pt')
            model.load_state_dict(torch.load(final_model_f, map_location=DEVICE))
            d4 = compute_4comp_density(model, x, t, loss_func, DEVICE)
            np.savez(d4_final_file, **d4)
            print(f"  done in {time.time()-t0:.0f}s", flush=True)

    # ── Train / test relative L2 + final training loss (for phase plots) ─────
    pk_m = _pde_param_key(pde_type)
    _coef_dict = {pk_m: float(param_value)}
    if pde_type == 'wave':
        _coef_dict['beta'] = WAVE_BETA_FIXED
    pde_coefs = parse_params_list(json.dumps(_coef_dict))
    final_model_f = os.path.join(od, f'model_e{SNAP_EPOCHS[-1]:04d}.pt')
    model.load_state_dict(torch.load(final_model_f, map_location=DEVICE))
    model.eval()
    with torch.no_grad():
        preds_tr = torch.vstack(predict(x, t, model)).cpu().detach().numpy()
    tgt_tr = get_ref_solutions(pde_type, pde_coefs, x, t, data_params)
    train_l2re = float(l2_relative_error(preds_tr, tgt_tr))

    n_x_tr = int(data_params['x_num'])
    n_t_tr = int(data_params['t_num'])
    n_x_test = int((n_x_tr - 1) / 2) + 1
    x_test, t_test, dp_test = get_data(
        x_range, t_range, n_x_test, n_t_tr, random=False,
        num_res_samples=1, device=DEVICE)
    with torch.no_grad():
        preds_te = torch.vstack(predict(x_test, t_test, model)).cpu().detach().numpy()
    tgt_te = get_ref_solutions(pde_type, pde_coefs, x_test, t_test, dp_test)
    test_l2re = float(l2_relative_error(preds_te, tgt_te))

    snap_last = np.load(os.path.join(od, f'snap_e{SNAP_EPOCHS[-1]:04d}.npz'),
                        allow_pickle=True)
    train_loss_total = float(np.asarray(snap_last['losses']).flatten()[0])

    np.savez_compressed(
        os.path.join(od, 'run_metrics.npz'),
        beta=float(param_value),
        num_res_samples=int(NF),
        seed=int(seed),
        train_loss_total=train_loss_total,
        train_l2_rel_error=train_l2re,
        test_l2_rel_error=test_l2re,
        total_epochs=int(SNAP_EPOCHS[-1]),
    )
    print(f"[{pde_type} {param_value}] run_metrics.npz  "
          f"train_loss={train_loss_total:.3e}  test_L2RE={test_l2re:.3e}", flush=True)

    # ── Save per-step update vectors (if --log-updates was set) ──────────────
    if log_updates and update_log and update_log['steps']:
        vecs_file = os.path.join(od, 'update_vectors.npz')
        np.savez(vecs_file,
                 steps   = np.array(update_log['steps'],   dtype=np.int32),
                 grads   = np.stack(update_log['grads']),    # (N, n_params)
                 updates = np.stack(update_log['updates']))  # (N, n_params)
        n_rec = len(update_log['steps'])
        print(f"[{pde_type} {param_value}] Saved {n_rec} update vectors → {vecs_file}",
              flush=True)

    # ── Save per-step update-similarity log (if --log-update-sim was set) ─────
    if log_sim and step_log['step']:
        log_file = os.path.join(od, 'update_sim_steps.npz')
        np.savez(log_file,
                 step        = np.array(step_log['step'],        dtype=np.int32),
                 cos_sim     = np.array(step_log['cos_sim'],     dtype=np.float32),
                 grad_norm   = np.array(step_log['grad_norm'],   dtype=np.float32),
                 update_norm = np.array(step_log['update_norm'], dtype=np.float32))
        print(f"[{pde_type} {param_value}] Saved per-step similarity log → {log_file}",
              flush=True)

    print(f"[{pde_type} {param_value}] ✓ ALL DONE", flush=True)


def recompute_density4(pde_type, param_value, seed, init, out_dir_override=None):
    """
    Recompute density4_init.npz and density4_final.npz for an existing run
    (overwrites old files).  Loads model checkpoints from disk; no retraining.
    Useful when N_RUNS_FINAL was increased after original training.
    """
    od = out_dir_override if out_dir_override else _out_dir(pde_type, param_value, seed, init)
    tag = f'{pde_type} {_pde_param_key(pde_type)}={param_value} seed={seed} {init}'

    # Check that model checkpoints exist
    init_model_f  = os.path.join(od, 'model_e%04d.pt' % 0)
    final_epoch   = SNAP_EPOCHS[-1]
    final_model_f = os.path.join(od, f'model_e{final_epoch:04d}.pt')
    if not os.path.exists(final_model_f):
        # Try to find the first/last saved checkpoint
        pts = sorted(f for f in os.listdir(od) if f.startswith('model_e') and f.endswith('.pt'))
        if not pts:
            print(f'[{tag}] No model_e*.pt found in {od}, skipping.', flush=True)
            return
        init_model_f  = os.path.join(od, pts[0])
        final_model_f = os.path.join(od, pts[-1])

    # Data must use the same DATA_SEED as training so Hessian is on the same points
    set_random_seed(DATA_SEED)
    pk = _pde_param_key(pde_type)
    x_range, t_range, loss_func, _, _ = get_pde(
        pde_type, json.dumps({pk: float(param_value)}), 'mse')
    x, t, _ = get_data(x_range, t_range, 257, 101,
                       random=True, num_res_samples=NF, device=DEVICE)

    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=4).to(DEVICE)

    for which, model_f, out_f in [
        ('init',  init_model_f,  os.path.join(od, 'density4_init.npz')),
        ('final', final_model_f, os.path.join(od, 'density4_final.npz')),
    ]:
        print(f'[{tag}] recompute density4_{which} (N_RUNS_FINAL={N_RUNS_FINAL})…', flush=True)
        t0 = time.time()
        model.load_state_dict(torch.load(model_f, map_location=DEVICE))
        d4 = compute_4comp_density(model, x, t, loss_func, DEVICE)
        np.savez(out_f, **d4)
        print(f'  done in {time.time()-t0:.0f}s  →  {out_f}', flush=True)

    print(f'[{tag}] density4 recomputed ✓', flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Plotting helpers
# ══════════════════════════════════════════════════════════════════════════════
def _epoch_colormap(snaps, cmap_name='plasma'):
    epochs = [s['epoch'] for s in snaps]
    cmap   = get_cmap(cmap_name)
    norm   = Normalize(vmin=min(epochs), vmax=max(epochs))
    return cmap, norm


def _add_colorbar(fig, ax, cmap, norm, label='Epoch'):
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    fig.colorbar(sm, ax=ax, label=label, pad=0.02)


# ── Paper Figure 1: f_top and loss vs training step (Gur-Ari et al. Fig 1) ───
def _get_ftop_at_k(snap, k_want=10):
    """Return f_top(k) for k=k_want; use closest available k in snapshot."""
    k_list = np.asarray(snap['k_list']).flatten()
    f_vals = np.asarray(snap['ftop_vals']).flatten()
    if k_want in k_list:
        return float(f_vals[k_list == k_want][0])
    idx = np.argmin(np.abs(k_list - k_want))
    return float(f_vals[idx])


# Paper Fig1: plot f_top for k=1, k=10, k=50 + loss vs step; save to fig_dir and to FIG1_DIR
FIG1_K_LIST = [1, 10, 50]


def plot_paper_fig1(run_id, snaps, fig_dir):
    """
    Paper Fig 1 (2×2):
      Row 0: full training — (a) f_top(k=1,10,50) vs epoch,  (b) loss vs epoch
      Row 1: early phase   — same axes but zoomed into first ~10% of training
    Saves to fig_dir and to FIG1_DIR (fig1_results).
    """
    if not snaps:
        return
    steps = np.array([s['epoch'] for s in snaps])
    loss  = np.array([float(np.asarray(s['losses']).flatten()[0]) for s in snaps])
    colors = {'1': 'tab:blue', '10': 'tab:green', '50': 'tab:red'}
    ftop_by_k = {k: np.array([_get_ftop_at_k(s, k) for s in snaps]) for k in FIG1_K_LIST}

    # Early-phase cutoff: first 10% of total steps (at least 5 checkpoints if possible)
    max_epoch  = int(steps[-1])
    early_cut  = max(steps[min(4, len(steps)-1)], max_epoch // 10)
    early_mask = steps <= early_cut

    fig, axes = plt.subplots(2, 2, figsize=(12, 8))

    for row, (mask, row_label) in enumerate([(np.ones(len(steps), bool), 'Full training'),
                                              (early_mask,             'Early phase')]):
        ax_f, ax_l = axes[row]

        for k in FIG1_K_LIST:
            ax_f.plot(steps[mask], ftop_by_k[k][mask],
                      'o-', color=colors.get(str(k), 'gray'),
                      lw=1.5, ms=4 if row == 0 else 6,
                      label=r'$k=%d$' % k)
        ax_f.set_xlabel('Training step (epoch)')
        ax_f.set_ylabel(r'$f_{\mathrm{top}}$')
        ax_f.set_ylim(0, 1.05)
        ax_f.set_title(r'$f_{\mathrm{top}}$ — ' + row_label)
        ax_f.legend(fontsize=FONT_SIZE - 1)
        ax_f.grid(True, alpha=0.3)

        ax_l.semilogy(steps[mask], loss[mask],
                      'o-', color='tab:orange',
                      lw=2, ms=4 if row == 0 else 6)
        ax_l.set_xlabel('Training step (epoch)')
        ax_l.set_ylabel('Loss')
        ax_l.set_title('Loss — ' + row_label)
        ax_l.grid(True, alpha=0.3)

        if row == 1 and early_mask.sum() < 3:
            ax_f.text(0.5, 0.5, 'Too few early checkpoints\n(increase N_SNAPS)',
                      ha='center', va='center', transform=ax_f.transAxes,
                      fontsize=FONT_SIZE, color='red')

    fig.suptitle(_run_label(run_id) + ' — Paper Figure 1', y=1.01)
    plt.tight_layout()
    stem = _fig1_basename(run_id)
    fig.savefig(os.path.join(fig_dir, f'paper_fig1_ftop_loss_{stem}.pdf'), bbox_inches='tight')
    os.makedirs(FIG1_DIR, exist_ok=True)
    fig.savefig(os.path.join(FIG1_DIR, f'paper_fig1_{stem}.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f"  paper_fig1 saved (figs + fig1_results) for {stem}", flush=True)


# ── Paper Figure 2: overlap(V^t1, V^t2) vs t2, curves for several t1 ──────────
def plot_paper_fig2(run_id, snaps, fig_dir, k=10):
    """
    Paper Fig 2: (a) Top-k subspace: for each t1, plot overlap(t1,t2) vs t2.
                 (b) Next-k subspace: same for eigenvectors k..2k-1.
    """
    if len(snaps) < 2:
        return
    steps = np.array([s['epoch'] for s in snaps])
    Q_list = [s['ritz_vecs_qr'] for s in snaps]
    n = len(Q_list)
    k = min(k, Q_list[0].shape[1] // 2)
    if k < 1:
        return

    # Choose t1 indices: epoch 0, first 1/8, 1/4, 1/2, 3/4 of training
    # (denser at beginning to capture the rapid L-BFGS stabilisation)
    candidates = sorted({0, 1, max(1, n // 8), max(1, n // 4),
                          max(1, n // 2), max(1, 3 * n // 4)})
    t1_indices = [i for i in candidates if i < n - 1]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    for i in t1_indices:
        t2_steps = []
        ov_top = []
        ov_next = []
        for j in range(i + 1, n):
            t2_steps.append(steps[j])
            ov_top.append(subspace_overlap_slice(Q_list[i], Q_list[j], 0, k))
            ov_next.append(subspace_overlap_slice(Q_list[i], Q_list[j], k, k))
        ax1.plot(t2_steps, ov_top, 'o-', lw=1.5, label=r'$t_1=%d$' % steps[i])
        ax2.plot(t2_steps, ov_next, 'o-', lw=1.5, label=r'$t_1=%d$' % steps[i])

    ax1.set_xlabel(r'$t_2$ (training step)')
    ax1.set_ylabel('Overlap')
    ax1.set_title(r'Top-%d subspace' % k)
    ax1.set_ylim(0, 1.05)
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    ax2.set_xlabel(r'$t_2$ (training step)')
    ax2.set_title(r'Next-%d subspace' % k)
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    fig.suptitle(_run_label(run_id) + ' — Paper Figure 2')
    plt.tight_layout()
    stem = _fig1_basename(run_id)
    fig.savefig(os.path.join(fig_dir, f'paper_fig2_subspace_overlap_{stem}.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f"  paper_fig2 saved for {stem}", flush=True)


# ── Paper Figure 3: mean overlap vs subspace dimension d, several t1 ─────────
def plot_paper_fig3(run_id, snaps, fig_dir, d_max=30):
    """
    Paper Fig 3: For each t1, mean_{t2>t1} overlap(V_d^t1, V_d^t2) vs d.
    """
    if len(snaps) < 3:
        return
    steps = np.array([s['epoch'] for s in snaps])
    Q_list = [s['ritz_vecs_qr'] for s in snaps]
    n = len(Q_list)
    d_cap = min(d_max, Q_list[0].shape[1])
    if d_cap < 2:
        return
    d_vals = np.arange(1, d_cap + 1, dtype=int)

    candidates = sorted({0, 1, max(1, n // 8), max(1, n // 4), max(1, n // 2)})
    t1_indices = [i for i in candidates if i < n - 1]

    fig, ax = plt.subplots(figsize=(6, 4))
    for i in t1_indices:
        means = []
        for d in d_vals:
            vals = [subspace_overlap(Q_list[i], Q_list[j], d) for j in range(i + 1, n)]
            means.append(float(np.nanmean(vals)))
        ax.plot(d_vals, means, 'o-', lw=1.5, label=r'$t_1=%d$' % steps[i])

    ax.axvline(PAPER_K, ls='--', color='gray', alpha=0.8, label=r'$k=%d$' % PAPER_K)
    ax.set_xlabel('Subspace dimension $d$')
    ax.set_ylabel('Mean overlap')
    ax.set_ylim(0, 1.05)
    ax.legend()
    ax.grid(True, alpha=0.3)
    fig.suptitle(_run_label(run_id) + ' — Paper Figure 3')
    plt.tight_layout()
    stem = _fig1_basename(run_id)
    fig.savefig(os.path.join(fig_dir, f'paper_fig3_overlap_vs_dimension_{stem}.pdf'), bbox_inches='tight')
    plt.close(fig)
    print(f"  paper_fig3 saved for {stem}", flush=True)


# ── Fig 1-style: notebook-format merged panel per model ───────────────────────
def _notebook_xlim(grid_before, dens_before, grid_after, dens_after,
                   y_cutoff=Y_CUTOFF, padding_ratio=0.1):
    """Compute x-limits using the same rule as spectral_densities.ipynb."""
    idx_before = np.argwhere(dens_before >= y_cutoff)
    idx_after = np.argwhere(dens_after >= y_cutoff)
    if idx_before.size == 0 or idx_after.size == 0:
        # Fallback: use full support if density is everywhere below cutoff.
        xlim_lower = min(float(grid_before[0]), float(grid_after[0]))
        xlim_upper = max(float(grid_before[-1]), float(grid_after[-1]))
        return xlim_lower, xlim_upper

    xlim_lower = min(float(grid_before[idx_before[0, 0]]), float(grid_after[idx_after[0, 0]]))
    xlim_upper = max(float(grid_before[idx_before[-1, 0]]), float(grid_after[idx_after[-1, 0]]))

    lower_exponent = np.floor(np.log10(np.abs(xlim_lower))) if xlim_lower != 0 else 0
    xlim_lower = -1 * (10 ** (lower_exponent + 1)) if xlim_lower < 0 else 10 ** lower_exponent
    if (xlim_lower <= 0) and (xlim_lower > -0.5):
        xlim_lower = -0.5

    upper_exponent = np.floor(np.log10(np.abs(xlim_upper))) if xlim_upper != 0 else 0
    xlim_upper = np.ceil(xlim_upper / (10 ** upper_exponent)) * (10 ** upper_exponent)
    xlim_upper = xlim_upper * (1 + padding_ratio)
    return float(xlim_lower), float(xlim_upper)


def plot_density_before_after_per_loss(out_dir, run_id, fig_dir):
    """
    Notebook-like format, merged in one complete figure per model:
      - 2x2 subplots = total / pde / bc / ic
      - each subplot overlays before/after curves
      - xlim, symlog locator, formatter follow spectral_densities.ipynb
    """
    d_init  = load_density4(out_dir, 'init')
    d_final = load_density4(out_dir, 'final')
    if d_init is None or d_final is None:
        print(f"  fig_1 skipped for {_fig1_basename(run_id)} (missing density4 files)", flush=True)
        return

    # Match notebook default styles.
    curve_styles = {
        'before': dict(color='tab:blue', linestyle='solid', linewidth=2.0, label='Before Training'),
        'after':  dict(color='tab:orange', linestyle='dashed', linewidth=2.0, label='After Training'),
    }

    fig, axes = plt.subplots(2, 2, figsize=(11, 8))
    axes = axes.flatten()

    for ax, comp in zip(axes, ['total', 'pde', 'bc', 'ic']):
        e0 = d_init.get(f'e_{comp}')
        w0 = d_init.get(f'w_{comp}')
        e1 = d_final.get(f'e_{comp}')
        w1 = d_final.get(f'w_{comp}')
        if e0 is None or e1 is None:
            ax.set_visible(False)
            continue

        e0 = np.asarray(e0, dtype=float); w0 = np.asarray(w0, dtype=float)
        e1 = np.asarray(e1, dtype=float); w1 = np.asarray(w1, dtype=float)
        if e0.ndim == 1:
            e0 = e0.reshape(1, -1); w0 = w0.reshape(1, -1)
        if e1.ndim == 1:
            e1 = e1.reshape(1, -1); w1 = w1.reshape(1, -1)

        dens0, grid0 = generate_density_kde(e0, w0)
        dens1, grid1 = generate_density_kde(e1, w1)

        ax.semilogy(grid0, dens0, **curve_styles['before'])
        ax.semilogy(grid1, dens1, **curve_styles['after'])
        xlim_lower, xlim_upper = _notebook_xlim(grid0, dens0, grid1, dens1,
                                                y_cutoff=Y_CUTOFF, padding_ratio=0.1)
        ax.set_xscale('symlog', linthresh=LINTHRESH)
        ax.xaxis.set_major_locator(SymmetricalLogLocator(base=10, linthresh=LINTHRESH))
        ax.xaxis.set_major_formatter(LogFormatterSciNotation(base=10, linthresh=LINTHRESH))
        ax.set_ylim(bottom=Y_CUTOFF)
        ax.set_xlim(left=xlim_lower, right=xlim_upper)
        ax.set_xlabel('Eigenvalue')
        ax.set_ylabel('Density')
        ax.set_title(f'{COMP_LABELS[comp]} loss')

    legend_elements = [
        plt.Line2D([0], [0], **curve_styles['before']),
        plt.Line2D([0], [0], **curve_styles['after']),
    ]
    fig.legend(handles=legend_elements, labels=['Before Training', 'After Training'],
               loc='lower center', bbox_to_anchor=(0.5, -0.02), ncol=2)
    fig.suptitle(_run_label(run_id) + ' (before/after spectral density by loss)', y=0.98)
    fig.tight_layout(rect=[0, 0.05, 1, 0.95])
    stem = _fig1_basename(run_id)
    fig.savefig(os.path.join(fig_dir, f'fig_1_density_before_after_all_losses_{stem}.pdf'),
                bbox_inches='tight')
    plt.close(fig)

    print(f"  fig_1 merged panel saved for {stem}", flush=True)


# ── Fig 6: summary across all runs ─────────────────────────────────────────────
def plot_summary(fig_dir):
    """
    Grid: rows = runs (from _list_run_dirs), cols = [density after, f_top(k) after, max_eigenvalue vs epoch].
    """
    runs = [((pde, pv, seed, init), od) for (pde, pv, seed, init, od) in _list_run_dirs()
            if os.path.exists(os.path.join(od, 'density4_final.npz'))]
    if not runs:
        return

    nrows = len(runs)
    fig, axes = plt.subplots(nrows, 3, figsize=(14, nrows*3.5), squeeze=False)

    for row, (run_id, out_dir) in enumerate(runs):
        snaps  = load_snapshots(out_dir)
        d_fin  = load_density4(out_dir, 'final')

        # col 0: final 4-comp density
        ax = axes[row][0]
        if d_fin:
            for comp in ['total', 'pde', 'bc', 'ic']:
                e = np.asarray(d_fin.get(f'e_{comp}', np.array([])), dtype=float)
                w = np.asarray(d_fin.get(f'w_{comp}', np.array([])), dtype=float)
                if e.size == 0:
                    continue
                if e.ndim == 1:
                    e = e.reshape(1, -1); w = w.reshape(1, -1)
                dens, grid = generate_density_kde(e, w)
                ax.semilogy(grid, dens, color=COMP_COLORS[comp], lw=1.5,
                            label=COMP_LABELS[comp])
        ax.set_xscale('symlog', linthresh=LINTHRESH)
        ax.set_ylabel(_fig1_basename(run_id), fontsize=FONT_SIZE-1, rotation=0, labelpad=35)
        if row == 0:
            ax.set_title('Density (after)')
            ax.legend(fontsize=FONT_SIZE-2)

        # col 1: f_top(k) at final checkpoint
        ax = axes[row][1]
        if snaps:
            s_fin = snaps[-1]
            k_arr = s_fin['k_list'].tolist()
            f_arr = s_fin['ftop_vals']
            valid = np.isfinite(f_arr)
            ax.plot(np.array(k_arr)[valid], f_arr[valid], lw=2, color='steelblue')
        ax.set_ylim(0, 1.05)
        ax.set_xlabel('k')
        if row == 0:
            ax.set_title('f_top(k) — final')
        ax.axhline(0.9, ls='--', color='grey', lw=0.7)

        # col 2: max ritz eigenvalue vs epoch
        ax = axes[row][2]
        if snaps:
            eps  = [s['epoch'] for s in snaps]
            lmax = [s['ritz_eigs'][0] for s in snaps]
            ax.semilogy(eps, lmax, lw=2, marker='o', ms=4, color='darkred')
        ax.set_xlabel('Epoch')
        if row == 0:
            ax.set_title('Max eigenvalue')

    plt.suptitle('Multi-run summary (convection + reaction)', fontsize=FONT_SIZE+2, y=1.01)
    plt.tight_layout()
    fig.savefig(os.path.join(fig_dir, 'fig6_summary_all_runs.pdf'),
                bbox_inches='tight')
    plt.close(fig)
    print("  fig6 summary saved", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Main plotting phase
# ══════════════════════════════════════════════════════════════════════════════
def main_plot():
    """Discover all run dirs (legacy beta_* + convection_* + reaction_*), generate figures."""
    os.makedirs(FIG_DIR, exist_ok=True)
    os.makedirs(FIG1_DIR, exist_ok=True)
    runs = _list_run_dirs()
    print(f"\n{'='*60}", flush=True)
    print(f"Generating figures → {FIG_DIR} and fig1 → {FIG1_DIR}", flush=True)
    print(f"Found {len(runs)} run(s)", flush=True)
    print(f"{'='*60}", flush=True)

    for (pde_type, param_value, seed, init, out_dir) in runs:
        run_id = (pde_type, param_value, seed, init)
        print(f"\n[{_fig1_basename(run_id)}]", flush=True)
        snaps = load_snapshots(out_dir)
        if not snaps:
            print(f"  No snapshots found, skipping.", flush=True)
            continue

        plot_paper_fig1(run_id, snaps, FIG_DIR)
        plot_paper_fig2(run_id, snaps, FIG_DIR)
        plot_paper_fig3(run_id, snaps, FIG_DIR)
        plot_density_before_after_per_loss(out_dir, run_id, FIG_DIR)

    plot_summary(FIG_DIR)
    print(f"\nDone.  Figures in {FIG_DIR}; fig1 only in {FIG1_DIR}", flush=True)


# ══════════════════════════════════════════════════════════════════════════════
# Entry point
# ══════════════════════════════════════════════════════════════════════════════
def _apply_global_overrides(args):
    """Update module-level config constants from CLI args (must be a function for `global` to work)."""
    global TOTAL_EPOCHS, N_SNAPS, SNAP_EPOCHS, OUT_BASE, FIG_DIR, FIG1_DIR, NF, HIDDEN_DIM, NUM_LAYERS
    if args.total_epochs is not None:
        TOTAL_EPOCHS = args.total_epochs
    if args.n_snaps is not None:
        N_SNAPS = args.n_snaps
    if args.total_epochs is not None or args.n_snaps is not None:
        SNAP_EPOCHS = [int(round(TOTAL_EPOCHS * i / (N_SNAPS - 1)))
                       for i in range(N_SNAPS)]
        print(f'[CONFIG] TOTAL_EPOCHS={TOTAL_EPOCHS}  N_SNAPS={N_SNAPS}  '
              f'SNAP_EPOCHS[0..5]={SNAP_EPOCHS[:6]}…', flush=True)
    if getattr(args, 'num_res', None) is not None:
        NF = int(args.num_res)
        print(f'[CONFIG] num_res_samples (NF)={NF}', flush=True)
    if getattr(args, 'hidden_dim', None) is not None:
        HIDDEN_DIM = int(args.hidden_dim)
        print(f'[CONFIG] HIDDEN_DIM={HIDDEN_DIM}', flush=True)
    if getattr(args, 'num_layers', None) is not None:
        NUM_LAYERS = int(args.num_layers)
        print(f'[CONFIG] NUM_LAYERS={NUM_LAYERS}', flush=True)
    if args.out_base is not None:
        OUT_BASE = args.out_base
        FIG_DIR  = os.path.join(OUT_BASE, 'figs')
        FIG1_DIR = os.path.join(OUT_BASE, 'fig1_results')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='PINN Hessian subspace analysis')
    parser.add_argument('--beta', type=float, default=None,
                        help='Legacy: train convection with this beta only (seed=1234, xavier), save to beta_<b>/')
    parser.add_argument('--plot-only', action='store_true',
                        help='Skip training, only generate figures from existing run dirs')
    parser.add_argument('--pde', choices=['convection', 'reaction', 'wave'], default=None,
                        help='PDE type (with --param)')
    parser.add_argument('--param', type=float, default=None,
                        help='PDE param: beta for convection, rho for reaction')
    parser.add_argument('--seed', type=int, default=1234, help='Random seed')
    parser.add_argument('--init', choices=['xavier', 'kaiming', 'original'], default='xavier', help='Weight init')
    parser.add_argument('--train-all', action='store_true',
                        help='Train all: convection BETAS x (seed 1234 xavier, seed 9999 kaiming) + reaction RHOS x same')
    parser.add_argument('--recompute-density4', action='store_true',
                        help='Recompute density4_init/final.npz for all existing runs '
                             '(uses saved model checkpoints, no retraining). '
                             'Apply after increasing N_RUNS_FINAL to get smoother density curves.')
    parser.add_argument('--log-updates', action='store_true',
                        help='Record per-step gradient & parameter-update vectors during training '
                             '(saved as update_vectors.npz). Dense for first 200 steps, '
                             'sparser later. Required for compute_ftop_update.py.')
    parser.add_argument('--log-update-sim', action='store_true',
                        help='Record per-step gradient–update cosine similarity during training '
                             '(saved as update_sim_steps.npz in the run directory)')
    parser.add_argument('--status', action='store_true',
                        help='Print progress: which runs are DONE vs TODO (then exit)')
    parser.add_argument('--print-todo', action='store_true',
                        help='Print one line per incomplete run: "pde param seed init" (for shell)')
    parser.add_argument('--total-epochs', type=int, default=None,
                        help='Override TOTAL_EPOCHS (default 1000)')
    parser.add_argument('--n-snaps', type=int, default=None,
                        help='Override N_SNAPS (default 37). '
                             'Use 101 for every-3-epoch over 300 epochs.')
    parser.add_argument('--out-base', type=str, default=None,
                        help='Override output base directory (default output/paper_analysis)')
    parser.add_argument('--optimizer', choices=['lbfgs', 'sgd', 'adam', 'soap'], default=None,
                        help='Optimizer (default: lbfgs)')
    parser.add_argument('--w-gpinn', type=float, default=None,
                        help='gPINN gradient residual weight (default: W_GPINN=0.01)')
    parser.add_argument('--method', choices=['lbfgs', 'alm', 'cl', 'gpinn', 'soap'], default=None,
                        help='Training method: lbfgs (default) | alm (L-BFGS + ALM refine) '
                             '| cl (CL warm-up + L-BFGS) | gpinn (gPINN gradient loss + L-BFGS) '
                             '| soap (SOAP optimizer, set --total-epochs to >=5000)')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (default: 1.0 for lbfgs, 1e-3 for sgd/adam)')
    parser.add_argument('--num-res', type=int, default=None,
                        help='Number of random residual collocation points (default: 10000). '
                             'If set, run folder becomes convection_beta_<b>_nf<N>_seed<seed>_...')
    parser.add_argument('--skip-density4', action='store_true',
                        help='Skip density4_init/final.npz (saves time; not needed for overlap_item).')
    parser.add_argument('--hidden-dim', type=int, default=None,
                        help='Model width (hidden_dim). Default: 50. '
                             'If set, adds _w{N}_d{M} suffix to run folder.')
    parser.add_argument('--num-layers', type=int, default=None,
                        help='Model depth (num_layer). Default: 4. '
                             'If set, adds _w{N}_d{M} suffix to run folder.')
    parser.add_argument('--keep-last-only', action='store_true',
                        help='After training: save a summary figure, then delete all '
                             'intermediate snap_e*.npz and model_e*.pt, keeping only '
                             'the final epoch. Saves ~100x disk for large models.')
    parser.add_argument('--light-snapshots', action='store_true',
                        help='Skip Hessian/Lanczos at each checkpoint; save tiny snap '
                             'npz (losses only). Use with --log-wang-alignment for '
                             'cheap full-trajectory Wang et al. 2025 metrics.')
    parser.add_argument('--log-wang-alignment', action='store_true',
                        help='At each snapshot epoch: compute Wang et al. (2025) '
                             'intra-step A(g_pde,g_bc,g_ic) and inter-step cosine of '
                             'consecutive total-loss gradients; save '
                             'wang_alignment_trace.npz + figure.')
    args = parser.parse_args()
    _apply_global_overrides(args)

    if args.status or args.print_todo:
        planned = get_planned_runs()
        done = [r for r in planned if run_is_complete(*r)]
        todo = [r for r in planned if not run_is_complete(*r)]
        if args.print_todo:
            for (pde, param, seed, init) in todo:
                print(pde, param, seed, init, flush=True)
        else:
            print(f"\n  Planned runs: {len(planned)}  |  DONE: {len(done)}  |  TODO: {len(todo)}\n", flush=True)
            for r in planned:
                tag = f"{r[0]} {_pde_param_key(r[0])}={r[1]} seed={r[2]} {r[3]}"
                if run_is_complete(*r):
                    print(f"  [DONE]  {tag}", flush=True)
                else:
                    print(f"  [TODO]  {tag}", flush=True)
            print("", flush=True)
        sys.exit(0)

    if args.recompute_density4:
        for (pde_type, param_value, seed, init, out_dir) in _list_run_dirs():
            recompute_density4(pde_type, param_value, seed, init, out_dir_override=out_dir)
        print('\nAll density4 files recomputed. Run --plot-only to regenerate figures.')
        sys.exit(0)

    if args.plot_only:
        main_plot()
    elif args.train_all:
        for (pde_type, param_value, seed, init) in get_planned_runs():
            main_train(pde_type, param_value, seed, init)
    elif args.pde is not None and args.param is not None:
        main_train(args.pde, args.param, args.seed, args.init)
    elif args.beta is not None:
        main_train('convection', args.beta, SEED, 'xavier', out_dir_override=_out_dir_legacy(args.beta))
    else:
        parser.print_help()
