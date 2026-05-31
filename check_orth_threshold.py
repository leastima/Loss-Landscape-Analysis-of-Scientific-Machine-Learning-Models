#!/usr/bin/env python3
"""For each method, measure how orthogonal the top-n eigenvectors are
(WITHOUT QR post-processing) as a function of n."""
import os, sys, json, glob, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings('ignore')

from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import (hessian, hessian_vector_product,
                            group_product, group_add, normalization)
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

p_total = sum(P.numel() for P in model.parameters())
print(f'#params: {p_total}\n')


def vecs_to_matrix(vecs):
    """Convert list-of-list-of-tensors to (P, n) numpy matrix."""
    return np.column_stack([
        np.concatenate([v.detach().cpu().numpy().flatten() for v in ev])
        for ev in vecs
    ]).astype(np.float64)


def orth_stats(V, n):
    """V: (P, K). Compute orthogonality metrics for first n columns
       AFTER normalising columns to unit norm (so we measure orthogonality,
       not magnitude)."""
    Vn = V[:, :n].copy()
    norms = np.linalg.norm(Vn, axis=0)
    norms_safe = np.where(norms > 0, norms, 1.0)
    Vn_unit = Vn / norms_safe
    G  = Vn_unit.T @ Vn_unit
    I  = np.eye(n)
    off = G - I
    max_off = np.max(np.abs(off - np.diag(np.diag(off))))
    fro     = np.linalg.norm(off - np.diag(np.diag(off)), 'fro')
    norm_dev = np.max(np.abs(norms - 1.0))   # ‖v_i‖ deviation from 1
    return max_off, fro, norm_dev


# ─── (1) pyhessian baseline (single GS, tol=1e-3, mi=100) ──────────────────
print('[1] pyhessian baseline (single GS, tol=1e-3, mi=100) ...', flush=True)
h1 = hessian(model, predict, loss_func, data=(xf, tf),
             device=DEVICE, loss_comp=None)
t0 = time.time()
_, vecs1, _ = h1.eigenvalues(max_num_iter=100, tol=1e-3, top_n=100)
V1 = vecs_to_matrix(vecs1)
print(f'    elapsed: {time.time()-t0:.1f}s')

# ─── (2) scipy.eigsh ───────────────────────────────────────────────────────
print('[2] scipy.eigsh ...', flush=True)
href = hessian(model, predict, loss_func, data=(xf, tf),
               device=DEVICE, loss_comp=None)
def hvp_np(v_np):
    v_split, idx = [], 0
    for P in href.params:
        n = P.numel()
        v_split.append(torch.from_numpy(v_np[idx:idx+n].astype(np.float32))
                       .reshape(P.shape).to(DEVICE))
        idx += n
    Hv_list = torch.autograd.grad(href.gradsH, href.params, grad_outputs=v_split,
                                   only_inputs=True, retain_graph=True)
    return np.concatenate([Hv.detach().cpu().numpy().flatten()
                           for Hv in Hv_list]).astype(np.float64)
A = LinearOperator((p_total, p_total), matvec=hvp_np, dtype=np.float64)
t0 = time.time()
eigs_ref, V2 = eigsh(A, k=100, which='LA', tol=1e-6, maxiter=500)
print(f'    elapsed: {time.time()-t0:.1f}s')
# eigsh returns ascending, reorder descending to match pyhessian convention
order = np.argsort(eigs_ref)[::-1]
V2 = V2[:, order]

# ─── (3) Lanczos (our lanczos_with_ritz from compute_overlap_item) ─────────
# Optional - this is the method behind the original (non-_pi) overlap plots.
# Skip if not needed.
print('[3] our lanczos_with_ritz (compute_overlap_item style) ...', flush=True)
hL = hessian(model, predict, loss_func, data=(xf, tf),
             device=DEVICE, loss_comp=None)
t0 = time.time()
try:
    _, _, ritz_eigs, ritz_vecs = hL.lanczos_with_ritz(num_iter=100, num_run=1)
    V3 = ritz_vecs[0].astype(np.float64)   # (num_params, 100), already sorted desc
    have_lanczos = True
    print(f'    elapsed: {time.time()-t0:.1f}s, V3.shape={V3.shape}')
except Exception as e:
    print(f'    [skipped: {e}]')
    V3 = None
    have_lanczos = False

# ─── orthogonality stats vs n ──────────────────────────────────────────────
ns = [5, 10, 15, 20, 30, 50, 75, 100]
print()
print(f'              {"n":>4}  {"max|off|":>10}  {"‖G-I‖_F":>10}  {"|‖v‖-1|max":>11}')

def report(label, V, max_n=100):
    print(f'\n  ── {label} ──')
    for n in ns:
        if n > V.shape[1]: continue
        max_off, fro, dev = orth_stats(V, n)
        flag = '✓' if max_off < 1e-3 else ('~' if max_off < 1e-1 else '✗')
        print(f'              {n:>4}  {max_off:>10.3e}  {fro:>10.3e}  '
              f'{dev:>11.3e} {flag}')

report('pyhessian (single GS)', V1)
report('scipy.eigsh (Lanczos+full reorth)', V2)
if have_lanczos:
    report('our lanczos_with_ritz (no QR)', V3)
