#!/usr/bin/env python3
"""Verify that 'unorthogonal but linearly-independent' eigenvectors
   still span the CORRECT top-n eigen-subspace.

Strategy:
  - Use scipy.eigsh as ground truth (machine-precision orthogonal).
  - For each candidate method, check:
      (a) rank of V[:, :n]  via singular values
      (b) principal-angle subspace overlap with the ground-truth subspace
          ⟹ ‖Q_method^T Q_truth‖_F^2 / n   (after QR-orthonormalising both sides)
  - If (a) = n AND (b) ≈ 1, the subspace is correct (just not orthogonally based).
"""
import os, sys, json, glob, time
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
P = sum(p.numel() for p in model.parameters())
print(f'#params: {P}\n')


def vecs_to_matrix(vecs):
    return np.column_stack([
        np.concatenate([v.detach().cpu().numpy().flatten() for v in ev])
        for ev in vecs
    ]).astype(np.float64)


def subspace_overlap(Q1, Q2, n):
    """Standard Grassmannian overlap; both inputs assumed orthonormal,
       columns truncated to first n."""
    A = Q1[:, :n].T @ Q2[:, :n]
    return float(np.sum(A ** 2)) / n


# ─── Truth: scipy.eigsh ────────────────────────────────────────────────────
print('Computing ground truth (scipy.eigsh) ...', flush=True)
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
A = LinearOperator((P, P), matvec=hvp_np, dtype=np.float64)
t0 = time.time()
eigs_truth, V_truth = eigsh(A, k=100, which='LA', tol=1e-6, maxiter=500)
print(f'  scipy.eigsh: {time.time()-t0:.1f}s')
order = np.argsort(eigs_truth)[::-1]
V_truth = V_truth[:, order]                   # already orthonormal

# ─── Methods to compare ────────────────────────────────────────────────────
print('\nComputing candidate methods ...', flush=True)

print('  pyhessian single-GS ...', flush=True)
h1 = hessian(model, predict, loss_func, data=(xf, tf),
             device=DEVICE, loss_comp=None)
_, vecs_pi, _ = h1.eigenvalues(max_num_iter=100, tol=1e-3, top_n=100)
V_pi = vecs_to_matrix(vecs_pi)

print('  our lanczos_with_ritz ...', flush=True)
hL = hessian(model, predict, loss_func, data=(xf, tf),
             device=DEVICE, loss_comp=None)
_, _, _, ritz_vecs = hL.lanczos_with_ritz(num_iter=100, num_run=1)
V_lan = ritz_vecs[0].astype(np.float64)


def report(label, V):
    print(f'\n══════ {label} ══════')
    print(f'{"n":>4}  {"smallest σ":>11}  {"largest σ":>11}  {"cond":>10}  '
          f'{"rank":>5}  {"subspace_ov":>11}  {"verdict":>30}')
    print('─' * 100)
    for n in [5, 10, 15, 20, 30, 50, 75, 100]:
        Vn = V[:, :n]
        # SVD: smallest singular value tells us how close to rank-deficient
        sigs = np.linalg.svd(Vn, compute_uv=False)
        sigma_min = sigs[-1]
        sigma_max = sigs[0]
        cond      = sigma_max / max(sigma_min, 1e-30)
        # numerical rank: count σ > tol·σ_max
        rank = int(np.sum(sigs > 1e-10 * sigma_max))

        # subspace overlap with truth (after QR on Vn so basis is orthonormal)
        # if Vn is rank-deficient, Q has fewer columns ⟹ pad with zeros
        try:
            Q, _ = np.linalg.qr(Vn, mode='reduced')
            ov   = subspace_overlap(Q, V_truth, n)
        except np.linalg.LinAlgError:
            ov   = float('nan')

        if rank < n:
            verdict = f'subspace COLLAPSED ({rank}/{n} dim)'
        elif ov > 0.99:
            verdict = 'subspace CORRECT  ✓'
        elif ov > 0.9:
            verdict = 'subspace mostly OK ~'
        else:
            verdict = 'subspace WRONG ✗'

        print(f'{n:>4}  {sigma_min:>11.3e}  {sigma_max:>11.3e}  {cond:>10.2e}  '
              f'{rank:>5}  {ov:>11.4f}  {verdict:>30}')


report('pyhessian (single GS, NO QR applied)', V_pi)
report('our lanczos_with_ritz (NO QR applied)', V_lan)

# Also verify: scipy.eigsh's V_truth itself
print('\n══════ scipy.eigsh (sanity check) ══════')
print(f'{"n":>4}  {"smallest σ":>11}  {"subspace_ov":>11}')
for n in [5, 100]:
    sigs = np.linalg.svd(V_truth[:, :n], compute_uv=False)
    Q, _ = np.linalg.qr(V_truth[:, :n], mode='reduced')
    ov   = subspace_overlap(Q, V_truth, n)
    print(f'{n:>4}  {sigs[-1]:>11.3e}  {ov:>11.4f}')
