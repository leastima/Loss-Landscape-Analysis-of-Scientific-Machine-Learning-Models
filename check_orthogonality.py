#!/usr/bin/env python3
"""Reproduce the non-orthogonality issue of pyhessian.eigenvalues() outputs."""
import os, sys, json, glob
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings('ignore')

from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian

DEVICE = 'cpu'

run_dir = os.path.join(ROOT, 'output', 'exp_numres',
                       'convection_beta_10.0_nf10000_w64_d4_seed0_original')

with open(os.path.join(run_dir, 'model_config.json')) as f:
    mc = json.load(f)

model = PINN(in_dim=2, hidden_dim=int(mc['hidden_dim']),
             out_dim=1, num_layer=int(mc.get('num_layer', 4))).to(DEVICE)
ckpt  = sorted(glob.glob(os.path.join(run_dir, 'model_e*.pt')))[-1]
model.load_state_dict(torch.load(ckpt, map_location=DEVICE))
model.eval()

x_range, t_range, loss_func, _, _ = get_pde('convection',
                                            json.dumps({'beta': 10.0}), 'mse')
set_random_seed(0)
x, t, _ = get_data(x_range, t_range, 257, 101,
                    random=True, num_res_samples=10000, device=DEVICE)
xr = x[0].detach().requires_grad_(True)
tr = t[0].detach().requires_grad_(True)
xf = (xr, x[1], x[2], x[3])
tf = (tr, t[1], t[2], t[3])

print('=' * 70)
print(f'Model: width=64, depth=4, beta=10, num_res=10000')
print(f'Total params: {sum(p.numel() for p in model.parameters())}')
print('=' * 70)

for top_n in [10, 50, 100]:
    h = hessian(model, predict, loss_func, data=(xf, tf),
                device=DEVICE, loss_comp=None)   # total loss
    eigs, evecs, _ = h.eigenvalues(max_num_iter=100, tol=1e-3, top_n=top_n)

    # flatten eigenvectors to numpy matrix (p, top_n)
    V = np.column_stack([
        np.concatenate([v.detach().cpu().numpy().flatten() for v in ev])
        for ev in evecs
    ])

    # measure deviation from orthonormality:  ||V^T V - I||_F  and max |off-diag|
    G_raw = V.T @ V
    err_raw = np.linalg.norm(G_raw - np.eye(top_n))
    off_raw = np.max(np.abs(G_raw - np.diag(np.diag(G_raw))))
    diag_min = np.min(np.diag(G_raw))
    diag_max = np.max(np.diag(G_raw))

    Q, _ = np.linalg.qr(V.astype(np.float64), mode='reduced')
    G_qr = Q.T @ Q
    err_qr  = np.linalg.norm(G_qr - np.eye(top_n))
    off_qr  = np.max(np.abs(G_qr - np.diag(np.diag(G_qr))))

    print(f'\n  top_n = {top_n}')
    print(f'  ── raw output of pyhessian.eigenvalues() ──')
    print(f'    diag(V^T V):  min={diag_min:.6f},  max={diag_max:.6f}')
    print(f'    max |off-diag(V^T V)|       = {off_raw:.6e}')
    print(f'    ||V^T V - I||_F             = {err_raw:.6e}')
    print(f'  ── after QR orthonormalisation ──')
    print(f'    max |off-diag(Q^T Q)|       = {off_qr:.6e}')
    print(f'    ||Q^T Q - I||_F             = {err_qr:.6e}')

    # demonstrate impact on overlap formula: overlap of V with itself should be 1.0
    k_test = top_n
    A_raw = V[:, :k_test].T @ V[:, :k_test]
    A_qr  = Q[:, :k_test].T @ Q[:, :k_test]
    print(f'  ── self-overlap = ||V^T V||_F^2 / k  (should be 1.0) ──')
    print(f'    raw : {np.sum(A_raw**2) / k_test:.4f}')
    print(f'    QR  : {np.sum(A_qr **2) / k_test:.4f}')
