#!/usr/bin/env python3
"""
check_density_vs_eigenvalues.py
================================
Direct comparison of three pyhessian methods against EXACT dense `eigh`
ground truth, on a small PINN model where dense Hessian is feasible.

Methods compared (all using same HVP infrastructure):
  M1.  pyhessian.eigenvalues(top_n=K, max_num_iter=500, tol=1e-3)
       Power iteration with deflation.

  M2.  pyhessian.density(num_iter=L, num_run=R) - take TOP-K Ritz values.
       Stochastic Lanczos (one Krylov subspace of dimension L).

  M3.  scipy.sparse.linalg.eigsh(H_op, k=K) - ARPACK Lanczos with
       full reorthogonalization + implicit restart.

Ground truth:
  M0.  Full dense Hessian → np.linalg.eigh, top-K eigenvalues.

Metrics
-------
  • Per-eigenvalue relative error |λ_method - λ_true| / |λ_true|
  • Eigenvector residual (when available)  ‖Hv - λv‖ / |λ|
  • Total HVPs spent (proxy for runtime)
"""
import os, sys, json, glob, time, warnings
import numpy as np
import torch
sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian
warnings.filterwarnings('ignore')


# ── load a model ──────────────────────────────────────────────────────────
RD = 'output/exp_d3_smallw/convection_beta_30.0_nf1000_w64_d3_seed0_original'
with open(os.path.join(RD, 'model_config.json')) as f: mc = json.load(f)
hd = int(mc['hidden_dim']); nl = int(mc.get('num_layer', mc.get('num_layers', 3)))
DEV = 'cpu'

model = PINN(2, hd, 1, nl).to(DEV)
ckpt = sorted(glob.glob(os.path.join(RD, 'model_e*.pt')))[-1]
model.load_state_dict(torch.load(ckpt, map_location=DEV))
model.eval()

x_range, t_range, loss_func, _, _ = get_pde('convection', json.dumps({'beta': 30.0}), 'mse')
set_random_seed(0)
x, t, _ = get_data(x_range, t_range, 257, 101, random=True, num_res_samples=1000, device=DEV)
xr = x[0].detach().requires_grad_(True); tr = t[0].detach().requires_grad_(True)
xf = (xr, x[1], x[2], x[3]); tf = (tr, t[1], t[2], t[3])

h = hessian(model, predict, loss_func, data=(xf, tf), device=DEV, loss_comp=None)
P = sum(p.numel() for p in h.params)
print(f'\nModel: depth={nl}, width={hd}, P={P} params')


# ── M0: Ground truth from dense Hessian ──────────────────────────────────
print('\n[M0] Building dense Hessian ...')
shapes = [p.shape for p in h.params]
sizes  = [p.numel() for p in h.params]

def hvp(v_np):
    vs, idx = [], 0
    for shp, n in zip(shapes, sizes):
        vs.append(torch.from_numpy(np.asarray(v_np[idx:idx+n], dtype=np.float32))
                   .reshape(shp).to(DEV))
        idx += n
    Hv = torch.autograd.grad(h.gradsH, h.params, grad_outputs=vs,
                              only_inputs=True, retain_graph=True)
    return np.concatenate([H_i.detach().cpu().numpy().flatten()
                           for H_i in Hv]).astype(np.float64)

t0 = time.time()
H_dense = np.zeros((P, P), dtype=np.float64)
e = np.zeros(P)
for j in range(P):
    e[:] = 0; e[j] = 1.0
    H_dense[:, j] = hvp(e)
H_dense = 0.5 * (H_dense + H_dense.T)
print(f'   dense Hessian built in {time.time()-t0:.1f}s ({P} HVPs)')

t0 = time.time()
eigs_true, V_true = np.linalg.eigh(H_dense)
eigs_true = eigs_true[::-1]; V_true = V_true[:, ::-1]
print(f'   np.linalg.eigh: {time.time()-t0:.1f}s, λ₁={eigs_true[0]:.4e}, λ₅₀={eigs_true[49]:.4e}')


K = 50    # top-K to compare


# ── M1: pyhessian.eigenvalues  (power iteration) ──────────────────────────
print(f'\n[M1] pyhessian.eigenvalues(top_n={K}) ...')
torch.manual_seed(0)
t0 = time.time()
eigs_pi, vecs_pi, iter_used = h.eigenvalues(max_num_iter=500, tol=1e-3, top_n=K)
t_pi = time.time() - t0
hvp_pi = int(iter_used.sum())   # total HVPs
print(f'   {t_pi:.1f}s, total HVPs={hvp_pi},  λ₁={eigs_pi[0]:.4e}, λ_K={eigs_pi[-1]:.4e}')


# ── M2: pyhessian.density (SLQ Lanczos) ──────────────────────────────────
for L in [80, 150, 300]:
    print(f'\n[M2] pyhessian.density(num_iter={L}, num_run=1) ...')
    torch.manual_seed(0)
    t0 = time.time()
    eig_lst, _ = h.density(num_iter=L, num_run=1)
    t_d = time.time() - t0
    eigs_density = sorted(eig_lst[0], reverse=True)[:K]
    print(f'   {t_d:.1f}s, HVPs={L},  '
          f'λ₁={eigs_density[0]:.4e}, λ_K={eigs_density[-1]:.4e}')

    rel = np.abs(np.array(eigs_density) - eigs_true[:K]) / np.abs(eigs_true[:K])
    print(f'   density(num_iter={L})  median rel-err={np.median(rel):.2e}  '
          f'p95={np.percentile(rel, 95):.2e}  max={rel.max():.2e}')


# ── M3: scipy.eigsh ──────────────────────────────────────────────────────
print(f'\n[M3] scipy.sparse.linalg.eigsh(k={K}) ...')
from scipy.sparse.linalg import LinearOperator, eigsh
op = LinearOperator((P, P), matvec=hvp, dtype=np.float64)
t0 = time.time()
eigs_sp, V_sp = eigsh(op, k=K, which='LA', tol=1e-8, maxiter=2000)
t_sp = time.time() - t0
ord_ = np.argsort(eigs_sp)[::-1]
eigs_sp = eigs_sp[ord_]; V_sp = V_sp[:, ord_]
print(f'   {t_sp:.1f}s,  λ₁={eigs_sp[0]:.4e}, λ_K={eigs_sp[-1]:.4e}')


# ── Final summary table ──────────────────────────────────────────────────
print('\n' + '='*86)
print('Eigenvalue accuracy vs dense-eigh ground truth (top-50 each)')
print('='*86)

def eigvec_residual(V_method, eigs_method):
    """For each (λ, v): compute ‖Hv - λv‖ / |λ|. Returns array of size K."""
    res = []
    for i in range(V_method.shape[1]):
        v = V_method[:, i]
        Hv = hvp(v)
        r = np.linalg.norm(Hv - eigs_method[i] * v) / max(abs(eigs_method[i]), 1e-30)
        res.append(r)
    return np.array(res)

# M1 power iteration
eigs_pi_arr = np.array(eigs_pi)
rel_pi = np.abs(eigs_pi_arr - eigs_true[:K]) / np.abs(eigs_true[:K])
# build vec matrix
V_pi = np.stack([np.concatenate([vi.detach().cpu().numpy().flatten()
                                  for vi in vec])
                  for vec in vecs_pi], axis=1)
res_pi = eigvec_residual(V_pi, eigs_pi_arr)

# M3 scipy
rel_sp = np.abs(eigs_sp - eigs_true[:K]) / np.abs(eigs_true[:K])
res_sp = eigvec_residual(V_sp, eigs_sp)

print(f'\n  M1  pyhessian.eigenvalues(power iter)')
print(f'      time={t_pi:.1f}s,  HVPs={hvp_pi}')
print(f'      λ rel-err  median={np.median(rel_pi):.2e}  p95={np.percentile(rel_pi,95):.2e}  max={rel_pi.max():.2e}')
print(f'      v residual median={np.median(res_pi):.2e}  p95={np.percentile(res_pi,95):.2e}  max={res_pi.max():.2e}')

print(f'\n  M3  scipy.eigsh (ARPACK Lanczos)')
print(f'      time={t_sp:.1f}s')
print(f'      λ rel-err  median={np.median(rel_sp):.2e}  p95={np.percentile(rel_sp,95):.2e}  max={rel_sp.max():.2e}')
print(f'      v residual median={np.median(res_sp):.2e}  p95={np.percentile(res_sp,95):.2e}  max={res_sp.max():.2e}')

# also break down rel-err per eigenvalue rank for M1 vs M3
print('\nPer-rank λ rel-err:')
print(f'  rank      true_λ        M1(power)     M3(eigsh)')
for r in [0, 4, 9, 19, 29, 39, 49]:
    print(f'  {r:>4}   {eigs_true[r]:>10.3e}    {rel_pi[r]:>10.2e}    {rel_sp[r]:>10.2e}')
