#!/usr/bin/env python3
"""Verify scipy.eigsh against TWO method-independent standards:
   (1) Residual ‖Hv - λv‖/|λ| for each eigenpair (definition-based check).
   (2) Dense Hessian + np.linalg.eigh as exact ground truth (8577×8577 fits).
"""
import os, sys, json, glob, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings('ignore')

from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import (hessian, hessian_vector_product,
                            group_product)
from scipy.sparse.linalg import eigsh, LinearOperator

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

P = sum(p.numel() for p in model.parameters())
print(f'#params: {P}\n')

# ─── set up HVP closure ────────────────────────────────────────────────────
href = hessian(model, predict, loss_func, data=(xf, tf),
               device=DEVICE, loss_comp=None)

def hvp_np(v_np):
    v_split, idx = [], 0
    for p in href.params:
        n = p.numel()
        v_split.append(torch.from_numpy(v_np[idx:idx+n].astype(np.float32))
                       .reshape(p.shape).to(DEVICE))
        idx += n
    Hv = torch.autograd.grad(href.gradsH, href.params, grad_outputs=v_split,
                              only_inputs=True, retain_graph=True)
    return np.concatenate([H.detach().cpu().numpy().flatten()
                           for H in Hv]).astype(np.float64)

# ─── (1) scipy.eigsh top-100 ───────────────────────────────────────────────
print('[A] Run scipy.eigsh top-100 ...', flush=True)
A = LinearOperator((P, P), matvec=hvp_np, dtype=np.float64)
t0 = time.time()
eigs_sci, V_sci = eigsh(A, k=100, which='LA', tol=1e-6, maxiter=500)
print(f'    elapsed: {time.time()-t0:.1f}s')
order = np.argsort(eigs_sci)[::-1]
eigs_sci = eigs_sci[order]
V_sci = V_sci[:, order]

# ─── (2) Method-independent residual check on scipy.eigsh output ──────────
print('\n[B] Method-INDEPENDENT residual check ‖Hv-λv‖/|λ| on scipy.eigsh ...',
      flush=True)
res_list = []
for k in range(100):
    Hv = hvp_np(V_sci[:, k])
    diff = Hv - eigs_sci[k] * V_sci[:, k]
    rel  = np.linalg.norm(diff) / (abs(eigs_sci[k]) + 1e-12)
    res_list.append(rel)
res_arr = np.array(res_list)

print(f'    {"k":>4}  {"λ":>14}  {"‖Hv-λv‖/|λ|":>14}  {"verdict":>10}')
for k in [0, 4, 9, 19, 49, 79, 99]:
    flag = '✓' if res_arr[k] < 1e-3 else ('~' if res_arr[k] < 0.05 else '✗')
    print(f'    {k+1:>4}  {eigs_sci[k]:>14.4f}  {res_arr[k]:>14.4e}  {flag:>10}')
print(f'\n    residual stats: median={np.median(res_arr):.2e}, '
      f'max={res_arr.max():.2e}')
print(f'    fraction with rel_res < 1e-3:  {(res_arr<1e-3).mean()*100:.1f}%')
print(f'    fraction with rel_res < 1e-6:  {(res_arr<1e-6).mean()*100:.1f}%')

# Also check orthogonality
G = V_sci.T @ V_sci
err_orth = np.linalg.norm(G - np.eye(100), 'fro')
print(f'    ‖VᵀV − I‖_F = {err_orth:.3e}  (should be machine ε)')

# ─── (3) BUILD DENSE HESSIAN + np.linalg.eigh (true ground truth) ──────────
print('\n[C] Building dense Hessian (8577×8577) via 8577 HVPs ...', flush=True)
print(f'    estimated memory: {P*P*8/1e9:.2f} GB')

t0 = time.time()
H_dense = np.zeros((P, P), dtype=np.float64)
e_basis = np.zeros(P, dtype=np.float64)
for j in range(P):
    e_basis[:] = 0
    e_basis[j] = 1.0
    H_dense[:, j] = hvp_np(e_basis)
    if (j + 1) % 1000 == 0:
        elapsed = time.time() - t0
        eta = elapsed / (j + 1) * (P - j - 1)
        print(f'    column {j+1:>5}/{P}  elapsed={elapsed:.0f}s  ETA={eta:.0f}s')
print(f'    dense Hessian built: {time.time()-t0:.0f}s')

# Symmetrise (numerical autograd noise)
asym = np.linalg.norm(H_dense - H_dense.T, 'fro') / np.linalg.norm(H_dense, 'fro')
print(f'    asymmetry ‖H-Hᵀ‖_F / ‖H‖_F = {asym:.3e}')
H_dense = 0.5 * (H_dense + H_dense.T)

print('\n[D] np.linalg.eigh on dense Hessian (TRUE ground truth) ...', flush=True)
t0 = time.time()
eigs_true_all, V_true_all = np.linalg.eigh(H_dense)
print(f'    elapsed: {time.time()-t0:.0f}s')
# eigh returns ascending; take top-100
eigs_true = eigs_true_all[::-1][:100]
V_true    = V_true_all[:, ::-1][:, :100]

# ─── (4) Compare scipy.eigsh vs true ground truth ─────────────────────────
print('\n[E] scipy.eigsh vs true ground truth (np.linalg.eigh) ──────────────')
print(f'    {"k":>4}  {"scipy":>14}  {"truth":>14}  {"|rel_err|":>11}')
for k in [0, 4, 9, 19, 49, 79, 99]:
    rel = abs(eigs_sci[k] - eigs_true[k]) / (abs(eigs_true[k]) + 1e-12)
    flag = '✓' if rel < 1e-3 else ('~' if rel < 0.05 else '✗')
    print(f'    {k+1:>4}  {eigs_sci[k]:>14.6f}  {eigs_true[k]:>14.6f}  '
          f'{rel:>11.3e} {flag}')

# subspace overlap (top-n)
def grass(Q1, Q2, n):
    A = Q1[:, :n].T @ Q2[:, :n]
    return float(np.sum(A**2)) / n

print(f'\n    subspace overlap (scipy_eigsh vs true) at various n:')
for n in [10, 30, 50, 100]:
    Qs, _ = np.linalg.qr(V_sci[:, :n])
    Qt, _ = np.linalg.qr(V_true[:, :n])
    ov = grass(Qs, Qt, n)
    flag = '✓' if ov > 0.999 else ('~' if ov > 0.99 else '✗')
    print(f'      n={n:>3}: subspace_overlap = {ov:.6f}  {flag}')
