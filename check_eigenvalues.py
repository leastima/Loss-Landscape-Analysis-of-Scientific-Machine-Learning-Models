#!/usr/bin/env python3
"""Check whether eigenvalues from pyhessian.eigenvalues() are accurate."""
import os, sys, json, glob
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings('ignore')

from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian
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

h = hessian(model, predict, loss_func, data=(xf, tf),
            device=DEVICE, loss_comp=None)

p = sum(P.numel() for P in model.parameters())
print(f'Total params: {p}\n')

# ─── (A) Compute top-100 with pyhessian.eigenvalues() ───────────────────────
print('[A] pyhessian.eigenvalues(max_iter=100, top_n=100) ...', flush=True)
import time; t0 = time.time()
eigs_pi, _, iter_used = h.eigenvalues(max_num_iter=100, tol=1e-3, top_n=100)
print(f'    elapsed: {time.time()-t0:.1f}s')
print(f'    iter_used: avg={iter_used.mean():.1f}, max={int(iter_used.max())}')

# ─── (B) Reference: scipy.sparse.linalg.eigsh via LinearOperator ────────────
print('\n[B] scipy.sparse.linalg.eigsh (Lanczos with full reorth) top-100 ...',
      flush=True)

def hvp_numpy(v_np):
    """Map numpy vector → flat numpy Hv via PyTorch."""
    v_split = []
    idx = 0
    for P in h.params:
        n = P.numel()
        v_split.append(torch.from_numpy(v_np[idx:idx+n].astype(np.float32))
                       .reshape(P.shape).to(DEVICE))
        idx += n
    Hv_list = torch.autograd.grad(h.gradsH, h.params, grad_outputs=v_split,
                                   only_inputs=True, retain_graph=True)
    return np.concatenate([Hv.detach().cpu().numpy().flatten()
                           for Hv in Hv_list]).astype(np.float64)

A = LinearOperator((p, p), matvec=hvp_numpy, dtype=np.float64)
t0 = time.time()
eigs_ref, _ = eigsh(A, k=100, which='LA', tol=1e-6, maxiter=500)
print(f'    elapsed: {time.time()-t0:.1f}s')
eigs_ref = np.sort(eigs_ref)[::-1]   # descending

# ─── compare ────────────────────────────────────────────────────────────────
eigs_pi = np.array(eigs_pi)
print('\n──────────────────────────────────────────────────────────')
print(f'{"k":>4}  {"pyhessian":>14}  {"scipy eigsh":>14}  {"rel_err":>10}')
print('──────────────────────────────────────────────────────────')
for k in [0, 1, 2, 4, 9, 19, 49, 79, 99]:
    e_pi  = eigs_pi[k]
    e_ref = eigs_ref[k]
    rel = abs(e_pi - e_ref) / (abs(e_ref) + 1e-12)
    print(f'{k+1:>4}  {e_pi:>14.4f}  {e_ref:>14.4f}  {rel:>10.4f}')
print('──────────────────────────────────────────────────────────')

# look for duplicates / mis-ordering
print(f'\n  pyhessian eigenvalues monotone decreasing? '
      f'{bool(np.all(np.diff(eigs_pi) <= 0))}')
n_dup = np.sum(np.abs(np.diff(np.sort(eigs_pi)[::-1])) < 1e-3)
print(f'  near-duplicate count (within 1e-3): {n_dup}')

# Distribution mismatch metric
top10_match = np.allclose(np.sort(eigs_pi[:10]), np.sort(eigs_ref[:10]),
                           rtol=0.01)
top50_match = np.allclose(np.sort(eigs_pi[:50]), np.sort(eigs_ref[:50]),
                           rtol=0.05)
top100_match = np.allclose(np.sort(eigs_pi),     np.sort(eigs_ref),
                            rtol=0.10)
print(f'\n  top-10  match (rel 1%):  {top10_match}')
print(f'  top-50  match (rel 5%):  {top50_match}')
print(f'  top-100 match (rel 10%): {top100_match}')
