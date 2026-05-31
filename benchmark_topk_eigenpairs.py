#!/usr/bin/env python3
"""
benchmark_topk_eigenpairs.py
=============================
Compare the NEW `hessian.topk_eigenpairs()` method against existing options:

  M0  np.linalg.eigh on full dense Hessian              (ground truth)
  M1  pyhessian.eigenvalues   (power iter)              (legacy, slow)
  M2  pyhessian.lanczos_with_ritz                       (existing Lanczos+Ritz)
  M3  scipy.sparse.linalg.eigsh                         (ARPACK, gold std)
  M4  pyhessian.topk_eigenpairs(reorth='mgs')           (new, MGS)
  M5  pyhessian.topk_eigenpairs(reorth='cgs2')          (new, CGS-2 — robust)
  M5q pyhessian.topk_eigenpairs(reorth='cgs2', qr=True) (new, + final QR)

For each method, we report at top-50 eigenpairs:
  – median / max relative eigenvalue error
  – median / max eigenvector residual ‖Hv − λv‖ / |λ|
  – orthogonality of returned vectors:  max |<v_i, v_j>|, i≠j
  – wall time
"""
import os, sys, json, glob, time, warnings
import numpy as np
import torch
sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian
warnings.filterwarnings('ignore')


RD = 'output/exp_d3_smallw/convection_beta_30.0_nf1000_w64_d3_seed0_original'
with open(os.path.join(RD,'model_config.json')) as f: mc = json.load(f)
hd = int(mc['hidden_dim']); nl = int(mc.get('num_layer', mc.get('num_layers', 3)))
DEV = 'cpu'
model = PINN(2, hd, 1, nl).to(DEV)
ckpt = sorted(glob.glob(os.path.join(RD,'model_e*.pt')))[-1]
model.load_state_dict(torch.load(ckpt, map_location=DEV))
model.eval()

x_range, t_range, loss_func, _, _ = get_pde('convection', json.dumps({'beta': 30.0}), 'mse')
set_random_seed(0)
x, t, _ = get_data(x_range, t_range, 257, 101, random=True, num_res_samples=1000, device=DEV)
xr = x[0].detach().requires_grad_(True); tr = t[0].detach().requires_grad_(True)
xf = (xr,x[1],x[2],x[3]); tf = (tr,t[1],t[2],t[3])
h = hessian(model, predict, loss_func, data=(xf,tf), device=DEV, loss_comp=None)
P = sum(p.numel() for p in h.params)
print(f'\nModel: depth={nl}, width={hd}, P={P}\n')

shapes = [p.shape for p in h.params]; sizes = [p.numel() for p in h.params]
def hvp(v_np):
    vs, idx = [], 0
    for shp, n in zip(shapes, sizes):
        vs.append(torch.from_numpy(np.asarray(v_np[idx:idx+n], dtype=np.float32))
                   .reshape(shp).to(DEV))
        idx += n
    Hv = torch.autograd.grad(h.gradsH, h.params, grad_outputs=vs,
                              only_inputs=True, retain_graph=True)
    return np.concatenate([H_i.detach().cpu().numpy().flatten() for H_i in Hv]).astype(np.float64)


# ── M0: Ground truth ──────────────────────────────────────────────────────
print('[M0] Building dense Hessian ground truth ...', flush=True)
t0 = time.time()
H = np.zeros((P, P), dtype=np.float64); e = np.zeros(P)
for j in range(P):
    e[:] = 0; e[j] = 1.0
    H[:, j] = hvp(e)
H = 0.5 * (H + H.T)
eigs_true_all, V_true_all = np.linalg.eigh(H)
eigs_true = eigs_true_all[::-1]; V_true = V_true_all[:, ::-1]
print(f'   done in {time.time()-t0:.0f}s ({P} HVPs)\n')


K = 50
NUM_ITER = 100


def metrics(eigs, V, name, t_elapsed):
    """Print all stats for a method."""
    K_ = len(eigs)
    rel = np.abs(eigs - eigs_true[:K_]) / np.abs(eigs_true[:K_])
    res = []
    for i in range(K_):
        v = V[:, i]
        Hv = hvp(v)
        # for QR'd vectors, "λ_i v_i" pair is meaningless, but Rayleigh quotient ≈ true λ
        # If "v" is supposed to be eigenvector for eigs[i], then residual is meaningful.
        rq = float(v @ Hv) / max(float(v @ v), 1e-30)
        # report ||Hv - λv||/|λ| using eigs[i] (Ritz value)
        r = np.linalg.norm(Hv - eigs[i] * v) / max(abs(eigs[i]), 1e-30)
        res.append(r)
    res = np.array(res)
    # orthogonality
    G = V.T @ V
    off = G - np.diag(np.diag(G))
    orth_max = float(np.max(np.abs(off)))
    norm_dev = float(np.max(np.abs(np.diag(G) - 1)))
    print(f'  {name:50s} time={t_elapsed:>6.2f}s')
    print(f'    λ rel-err  median={np.median(rel):.2e}  '
          f'p95={np.percentile(rel,95):.2e}  max={rel.max():.2e}')
    print(f'    v residual median={np.median(res):.2e}  '
          f'p95={np.percentile(res,95):.2e}  max={res.max():.2e}')
    print(f'    orthogonality  max|off|={orth_max:.2e}  '
          f'max|‖v‖-1|={norm_dev:.2e}')


# ── M1: power iteration (legacy) ──────────────────────────────────────────
print(f'[M1] pyhessian.eigenvalues(top_n={K}) ...')
torch.manual_seed(0)
t0 = time.time()
eigs_pi, vecs_pi, iter_used = h.eigenvalues(max_num_iter=500, tol=1e-3, top_n=K)
t_pi = time.time() - t0
V_pi = np.stack([np.concatenate([vi.detach().cpu().numpy().flatten()
                                  for vi in vec]) for vec in vecs_pi], axis=1)
metrics(np.array(eigs_pi), V_pi, 'M1  pyhessian.eigenvalues  (power iter)', t_pi)


# ── M2: existing lanczos_with_ritz ────────────────────────────────────────
print(f'\n[M2] pyhessian.lanczos_with_ritz(num_iter={NUM_ITER}) ...')
torch.manual_seed(0)
t0 = time.time()
_, _, ritz_eigs, ritz_vecs = h.lanczos_with_ritz(num_iter=NUM_ITER, num_run=1)
t_lr = time.time() - t0
eigs_lr = ritz_eigs[0][:K]
V_lr   = ritz_vecs[0][:, :K]
metrics(eigs_lr, V_lr, f'M2  lanczos_with_ritz(num_iter={NUM_ITER})', t_lr)


# ── M3: scipy.eigsh ───────────────────────────────────────────────────────
print(f'\n[M3] scipy.sparse.linalg.eigsh(k={K}) ...')
from scipy.sparse.linalg import LinearOperator, eigsh
op = LinearOperator((P, P), matvec=hvp, dtype=np.float64)
t0 = time.time()
e_sp, V_sp = eigsh(op, k=K, which='LA', tol=1e-8, maxiter=2000)
t_sp = time.time() - t0
ord_ = np.argsort(e_sp)[::-1]; e_sp = e_sp[ord_]; V_sp = V_sp[:, ord_]
metrics(e_sp, V_sp, 'M3  scipy.eigsh  (ARPACK, full reorth + restart)', t_sp)


# ── M4: NEW topk_eigenpairs with MGS (= density-style reorth) ────────────
print(f'\n[M4] topk_eigenpairs(reorth=\'mgs\', num_iter={NUM_ITER}, k={K}) ...')
torch.manual_seed(0)
t0 = time.time()
eigs_m4, vecs_m4 = h.topk_eigenpairs(num_iter=NUM_ITER, top_k=K, reorth='mgs',
                                      final_qr=False)
t_m4 = time.time() - t0
metrics(eigs_m4[0], vecs_m4[0], 'M4  topk_eigenpairs  reorth=mgs   final_qr=F', t_m4)


# ── M5: NEW topk_eigenpairs with CGS-2 ────────────────────────────────────
print(f'\n[M5] topk_eigenpairs(reorth=\'cgs2\', num_iter={NUM_ITER}, k={K}) ...')
torch.manual_seed(0)
t0 = time.time()
eigs_m5, vecs_m5 = h.topk_eigenpairs(num_iter=NUM_ITER, top_k=K, reorth='cgs2',
                                      final_qr=False)
t_m5 = time.time() - t0
metrics(eigs_m5[0], vecs_m5[0], 'M5  topk_eigenpairs  reorth=cgs2  final_qr=F', t_m5)


# ── M5q: NEW topk_eigenpairs with CGS-2 + final QR ───────────────────────
print(f'\n[M5q] topk_eigenpairs(reorth=\'cgs2\', final_qr=True, ...) — for SUBSPACE')
torch.manual_seed(0)
t0 = time.time()
eigs_m5q, vecs_m5q = h.topk_eigenpairs(num_iter=NUM_ITER, top_k=K, reorth='cgs2',
                                        final_qr=True)
t_m5q = time.time() - t0
print(f'  M5q  topk_eigenpairs  reorth=cgs2  final_qr=T  time={t_m5q:.2f}s')
print(f'    NOTE: per-column (λ, v) pair is broken by QR;')
print(f'          but subspace span IS the same as M5 → identical overlap.')

# ── Subspace overlap (k=20, 50) of each method vs ground truth ───────────
def subspace_overlap(Q1, Q2, k):
    A = Q1[:, :k].T @ Q2[:, :k]
    return float(np.sum(A**2)) / k

print('\n' + '='*78)
print('Subspace overlap with ground truth Q_true at top-K')
print('='*78)
print(f'{"method":<55s} {"k=10":>10s} {"k=20":>10s} {"k=50":>10s}')
for name, V_meth in [
    ('M1  power iter',                            V_pi),
    ('M2  lanczos_with_ritz',                     V_lr),
    ('M3  scipy.eigsh',                            V_sp),
    ('M4  topk_eigenpairs MGS',                    vecs_m4[0]),
    ('M5  topk_eigenpairs CGS-2',                  vecs_m5[0]),
    ('M5q topk_eigenpairs CGS-2 + QR (subspace)',  vecs_m5q[0]),
]:
    o10 = subspace_overlap(V_meth, V_true, 10)
    o20 = subspace_overlap(V_meth, V_true, 20)
    o50 = subspace_overlap(V_meth, V_true, 50)
    print(f'{name:<55s} {o10:>10.6f} {o20:>10.6f} {o50:>10.6f}')
