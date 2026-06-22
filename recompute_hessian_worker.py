#!/usr/bin/env python3
"""
recompute_hessian_worker.py  —  per-seed Hessian recomputation worker.

Usage:
    python recompute_hessian_worker.py <jobs_file> --gpu <gpu_id>

Each line in jobs_file is an absolute path to a seed_X.pt file.
For each seed, the script:
  1. Loads PINN model
  2. Loads training dataset (train_0.pt from the config's dataset dir)
  3. Computes SLQ density (10 runs × 100 iter)
  4. Computes new k via gap-window method (eps=1e-10, min_width=1.0)
  5. Computes top-k eigenvectors for {total, res, bc, ic} loss components
  6. Computes 4×4 cross-overlap matrix
  7. Saves results as seed_X_hessian_v2.npy in the same directory

Skips models that already have a valid seed_X_hessian_v2.npy.
"""
import argparse, re, sys, warnings, os, traceback
warnings.filterwarnings('ignore')

import numpy as np
import torch
import torch.nn as nn
from pathlib import Path

REPO = Path(__file__).parent
sys.path.insert(0, str(REPO))

from src.models import PINN
from src.pyhessian import hessian as PyHessian
from src.pick_k import generate_density, find_gap
from src.hessian_analysis import (
    compute_all_components, compute_cross_overlap_matrix, LOSS_COMP_NAMES
)
from src.train_utils import predict
from plot_hessian_spectra import generate_density as gen_dens_wide, SIGMA_SQ

# ── constants ────────────────────────────────────────────────────────────────
SLQ_RUNS   = 10
SLQ_ITER   = 100
TOP_K_MAX  = 50        # Lanczos top-K for density SLQ (same as training)
EPS_GAP    = 1e-10
MIN_WIDTH  = 1.0
BETA_CONV  = None      # filled per-model from path

# ── loss builder (convection PDE, beta read from path) ────────────────────────
_mse = nn.MSELoss()

def make_loss_func(beta: float):
    def loss_func(x, t, pred):
        x_res, x_left, x_upper, x_lower = x
        t_res, t_left, t_upper, t_lower = t
        out_res, out_left, out_upper, out_lower = pred
        u_x = torch.autograd.grad(
            out_res, x_res, grad_outputs=torch.ones_like(out_res),
            retain_graph=True, create_graph=True)[0]
        u_t = torch.autograd.grad(
            out_res, t_res, grad_outputs=torch.ones_like(out_res),
            retain_graph=True, create_graph=True)[0]
        res      = u_t + beta * u_x
        loss_res = _mse(res, torch.zeros_like(res))
        loss_bc  = _mse(out_upper[:, 0], out_lower[:, 0])
        loss_ic  = _mse(out_left[:, 0], torch.sin(x_left[:, 0]))
        return loss_res, loss_bc, loss_ic
    return loss_func

# ── path parsing ──────────────────────────────────────────────────────────────
def parse_path(seed_path: Path):
    s = str(seed_path)
    arch  = re.search(r'w(\d+)_d(\d+)', s)
    w     = int(arch.group(1)) if arch else 50
    d     = int(arch.group(2)) if arch else 4
    nf    = int(re.search(r'N_f_(\d+)', s).group(1))
    beta  = float(re.search(r'beta_([\d.]+)', s).group(1))
    seed  = int(re.search(r'seed_(\d+)\.pt', seed_path.name).group(1))
    opt   = seed_path.parts[seed_path.parts.index('output') + 1]
    ds    = REPO / 'dataset' / 'system_convection' / f'N_f_{nf}' / f'beta_{beta}' / 'train_0.pt'
    return dict(w=w, d=d, nf=nf, beta=beta, seed=seed, opt=opt, dataset=ds)

def n_params(w, d):
    return 3 * w + (d - 2) * w * (w + 1) + (w + 1)

# ── main per-seed function ────────────────────────────────────────────────────
def process_seed(seed_path: Path, device: str):
    cfg      = parse_path(seed_path)
    out_path = seed_path.parent / f"seed_{cfg['seed']}_hessian_v2.npy"
    # Skip if already done
    if out_path.exists():
        print(f"  [SKIP] {out_path.name} already exists")
        return

    print(f"\n[START] {seed_path.relative_to(REPO)}")
    w, d, beta = cfg['w'], cfg['d'], cfg['beta']
    P = n_params(w, d)

    # ── load model ────────────────────────────────────────────────────────────
    model = PINN(in_dim=2, hidden_dim=w, out_dim=1, num_layer=d)
    state = torch.load(seed_path, map_location='cpu', weights_only=False)
    model.load_state_dict(state)
    model = model.to(device)
    model.eval()

    # ── load dataset ──────────────────────────────────────────────────────────
    data = torch.load(cfg['dataset'], map_location=device, weights_only=False)
    x = (data['x_res'].requires_grad_(True),
         data['x_left'].requires_grad_(True),
         data['x_upper'].requires_grad_(True),
         data['x_lower'].requires_grad_(True))
    t = (data['t_res'].requires_grad_(True),
         data['t_left'].requires_grad_(True),
         data['t_upper'].requires_grad_(True),
         data['t_lower'].requires_grad_(True))

    loss_func = make_loss_func(beta)

    # ── SLQ density ───────────────────────────────────────────────────────────
    print(f"  SLQ density ({SLQ_RUNS} runs × {SLQ_ITER} iter) …")
    hess = PyHessian(model, predict, loss_func, data=(x, t), device=device)
    de, dw = hess.density(num_run=SLQ_RUNS, num_iter=SLQ_ITER)
    ef = np.concatenate([np.asarray(r).flatten() for r in de]).real
    wf = np.concatenate([np.asarray(r).flatten() for r in dw]).real
    nr = SLQ_RUNS; ne = ef.size // nr
    ev_slq = ef.reshape(nr, ne)
    wt_slq = wf.reshape(nr, ne)

    # ── new k via gap-window ──────────────────────────────────────────────────
    d_wide, g_wide = gen_dens_wide(ev_slq, wt_slq, sigma_squared=SIGMA_SQ)
    _, lam_right = find_gap(d_wide, g_wide, eps_ratio=EPS_GAP, min_width=MIN_WIDTH)
    if np.isnan(lam_right):
        k_new = 1   # fallback: at least 1
    else:
        mean_w = float(np.mean([wt_slq[i][ev_slq[i] > lam_right].sum()
                                for i in range(nr)]))
        k_new = max(1, int(round(P * mean_w)))
    print(f"  k_new = {k_new}  (lam_right = {lam_right:.3g})")

    # Cleanup before component eigenvector computation
    del hess
    model.zero_grad()
    if device.startswith('cuda'):
        torch.cuda.synchronize()

    # ── per-component top-k eigenvectors + 4×4 overlap ───────────────────────
    print(f"  Computing top-{k_new} eigenvectors for 4 components …")
    comp_data = compute_all_components(model, predict, loss_func, x, t,
                                       k_new, device)
    cross_mat = compute_cross_overlap_matrix(comp_data)
    off_diag  = cross_mat[~np.eye(4, dtype=bool)]
    avg_overlap = float(np.nanmean(off_diag))

    # ── save ──────────────────────────────────────────────────────────────────
    result = {
        'k_new'                : k_new,
        'lam_right'            : float(lam_right) if not np.isnan(lam_right) else float('nan'),
        'eigen_total'          : ev_slq,
        'weight_total'         : wt_slq,
        'cross_overlap_matrix' : cross_mat,
        'avg_cross_overlap'    : avg_overlap,
        'min_cross_overlap'    : float(np.nanmin(off_diag)),
        'component_eigenvalues': {name: comp_data[name]['eigenvalues']
                                   for name in LOSS_COMP_NAMES},
        'config'               : cfg,
    }
    np.save(out_path, result)
    print(f"  [DONE] saved {out_path.name}  avg_overlap={avg_overlap:.4f}")


# ── entry point ───────────────────────────────────────────────────────────────
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('jobs_file', help='Text file with one seed_X.pt path per line')
    parser.add_argument('--gpu', type=int, default=0, help='CUDA device index')
    args = parser.parse_args()

    device = f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu'
    print(f"[worker] device={device}")

    jobs = [Path(l.strip()) for l in open(args.jobs_file) if l.strip()]
    print(f"[worker] {len(jobs)} jobs")

    ok = err = 0
    for seed_path in jobs:
        try:
            process_seed(seed_path, device)
            ok += 1
        except Exception as e:
            print(f"  [ERR] {seed_path}: {e}")
            traceback.print_exc()
            err += 1

    print(f"\n[worker] done  ok={ok}  err={err}")


if __name__ == '__main__':
    main()
