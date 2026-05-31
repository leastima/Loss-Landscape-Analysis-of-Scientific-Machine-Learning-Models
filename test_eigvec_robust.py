#!/usr/bin/env python3
"""Test whether tightening tol / increasing max_iter / double-orthogonalization
can make ALL top-100 eigenvectors truly converge (residual ‖Hv-λv‖/|λ| < tol)."""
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


def orthonormalization_double(w, v_list):
    """Double Gram-Schmidt: project twice for numerical stability."""
    for _ in range(2):
        for v in v_list:
            w = group_add(w, v, alpha=-group_product(w, v))
    return normalization(w)


def eigenvalues_robust(h, top_n=100, max_iter=500, tol_eig=1e-8,
                        tol_res=0.05, double_orth=True, verbose=False):
    """Drop-in replacement that:
       - Uses double Gram-Schmidt deflation (combats orthogonality drift)
       - Uses BOTH Rayleigh-quotient stability AND residual ‖Hv-λv‖/|λ|
       - Increased max_iter
    Returns: eigs, vecs, iter_used, residuals (final ‖Hv-λv‖/|λ|)
    """
    device     = h.device
    eigs       = []
    vecs       = []
    iter_used  = np.zeros(top_n)
    residuals  = np.zeros(top_n)
    orth = orthonormalization_double if double_orth else None
    if orth is None:
        from src.pyhessian import orthonormalization as orth

    for d in range(top_n):
        v = [torch.randn(p.size()).to(device) for p in h.params]
        v = orth(v, vecs)
        eigenvalue = None

        for it in range(max_iter):
            iter_used[d] += 1
            v = orth(v, vecs)
            h.model.zero_grad()
            Hv = hessian_vector_product(h.gradsH, h.params, v)
            tmp_eig = float(group_product(Hv, v))

            # residual ‖Hv - λv‖
            diff = [(Hv_i - tmp_eig * v_i) for Hv_i, v_i in zip(Hv, v)]
            res  = float(group_product(diff, diff)) ** 0.5
            rel_res = res / (abs(tmp_eig) + 1e-12)

            v = normalization(Hv)

            # convergence: BOTH Rayleigh stable AND residual small
            if eigenvalue is not None:
                rel_eig = abs(eigenvalue - tmp_eig) / (abs(eigenvalue) + 1e-12)
                if rel_eig < tol_eig and rel_res < tol_res:
                    break
            eigenvalue = tmp_eig

        eigs.append(tmp_eig)
        vecs.append(v)
        residuals[d] = rel_res
        if verbose and (d < 5 or d % 10 == 0 or d >= top_n - 3):
            print(f'    [#{d+1:3d}] λ={tmp_eig:>12.4f}  iter={int(iter_used[d]):>4}  '
                  f'res={rel_res:.3e}')

    return eigs, vecs, iter_used, residuals


def evaluate(eigs, vecs, iter_used, residuals, top_n, tag):
    print(f'\n══════ {tag} ══════')
    print(f'  iter_used: avg={iter_used.mean():.1f}, max={int(iter_used.max())}')
    print(f'  residuals: median={np.median(residuals):.2e}, '
          f'mean={residuals.mean():.2e}, max={residuals.max():.2e}')
    for thr in (0.05, 0.1, 0.5):
        frac = (residuals < thr).mean() * 100
        print(f'    fraction converged (rel_res<{thr}): {frac:.1f}%')


print(f'#params: {sum(P.numel() for P in model.parameters())}')

# ─── (1) baseline: stock pyhessian.eigenvalues ─────────────────────────────
print('\n[1] baseline pyhessian (tol=1e-3, max_iter=100, single GS) ...')
h1 = hessian(model, predict, loss_func, data=(xf, tf),
             device=DEVICE, loss_comp=None)
t0 = time.time()
eigs1, vecs1, iu1 = h1.eigenvalues(max_num_iter=100, tol=1e-3, top_n=100)
print(f'    elapsed: {time.time()-t0:.1f}s')
# compute residuals manually
res1 = []
for lam, v in zip(eigs1, vecs1):
    Hv = hessian_vector_product(h1.gradsH, h1.params, v)
    diff = [(Hv_i - lam * v_i) for Hv_i, v_i in zip(Hv, v)]
    r = float(group_product(diff, diff)) ** 0.5
    res1.append(r / (abs(lam) + 1e-12))
res1 = np.array(res1)
evaluate(eigs1, vecs1, iu1, res1, 100, 'baseline (single GS, tol=1e-3, mi=100)')

# ─── (2) tighter tol + larger max_iter ────────────────────────────────────
print('\n[2] tightened (tol_eig=1e-8, mi=500, single GS, residual-aware) ...',
      flush=True)
h2 = hessian(model, predict, loss_func, data=(xf, tf),
             device=DEVICE, loss_comp=None)
t0 = time.time()
e2, v2, iu2, res2 = eigenvalues_robust(h2, top_n=100, max_iter=500,
                                        tol_eig=1e-8, tol_res=0.05,
                                        double_orth=False)
print(f'    elapsed: {time.time()-t0:.1f}s')
evaluate(e2, v2, iu2, res2, 100, 'tight tol + larger mi (single GS)')

# ─── (3) + double Gram-Schmidt ─────────────────────────────────────────────
print('\n[3] tightened + DOUBLE Gram-Schmidt deflation ...', flush=True)
h3 = hessian(model, predict, loss_func, data=(xf, tf),
             device=DEVICE, loss_comp=None)
t0 = time.time()
e3, v3, iu3, res3 = eigenvalues_robust(h3, top_n=100, max_iter=500,
                                        tol_eig=1e-8, tol_res=0.05,
                                        double_orth=True)
print(f'    elapsed: {time.time()-t0:.1f}s')
evaluate(e3, v3, iu3, res3, 100, 'tight tol + double GS')

# ─── compare to scipy.eigsh reference ──────────────────────────────────────
print('\n[ref] scipy.sparse.linalg.eigsh top-100 ...', flush=True)
from scipy.sparse.linalg import eigsh, LinearOperator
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
p = sum(P.numel() for P in model.parameters())
A = LinearOperator((p, p), matvec=hvp_np, dtype=np.float64)
t0 = time.time()
eigs_ref, _ = eigsh(A, k=100, which='LA', tol=1e-6, maxiter=500)
print(f'    elapsed: {time.time()-t0:.1f}s')
eigs_ref = np.sort(eigs_ref)[::-1]

# eigenvalue accuracy check
print(f'\n──── eigenvalue accuracy at selected k (vs scipy.eigsh) ────')
print(f'{"k":>4}  {"baseline":>10}  {"tight":>10}  {"tight+DGS":>10}  {"ref":>10}')
for k in [0, 4, 9, 19, 49, 99]:
    e_b   = eigs1[k]
    e_t   = e2[k]
    e_d   = e3[k]
    e_r   = eigs_ref[k]
    print(f'{k+1:>4}  {e_b:>10.2f}  {e_t:>10.2f}  {e_d:>10.2f}  {e_r:>10.2f}')
