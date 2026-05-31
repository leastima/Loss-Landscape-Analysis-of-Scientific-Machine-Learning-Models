#!/usr/bin/env python3
"""
check_density_topk_sweep.py
============================
Sweep `num_iter` for pyhessian.density() and find:
  • max K such that top-K eigenvalues match dense-eigh ground truth
    within rel-err tolerance (1e-2 / 1e-3 / 1e-4)
  • robustness across num_run = 3 random starting vectors

Output is a table:  num_iter  |  K@1e-2  K@1e-3  K@1e-4  |  λ₁ rel-err
"""
import os, sys, json, glob, time, warnings
import numpy as np
import torch
sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian
warnings.filterwarnings('ignore')


# ── Load model ────────────────────────────────────────────────────────────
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


# ── Ground truth dense eigh ──────────────────────────────────────────────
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

print('Building dense Hessian (one-time, ground truth) ...', flush=True)
t0 = time.time()
H = np.zeros((P, P), dtype=np.float64); e = np.zeros(P)
for j in range(P):
    e[:] = 0; e[j] = 1.0
    H[:, j] = hvp(e)
H = 0.5 * (H + H.T)
eigs_true = np.sort(np.linalg.eigh(H)[0])[::-1]
print(f'   done in {time.time()-t0:.0f}s.  λ₁={eigs_true[0]:.3e}  λ₅₀={eigs_true[49]:.3e}  λ₁₀₀={eigs_true[99]:.3e}\n')


# ── Sweep ──────────────────────────────────────────────────────────────────
ITERS    = [30, 50, 80, 100, 120, 150, 200, 300]
NUM_RUN  = 3
TOLS     = [1e-2, 1e-3, 1e-4]

def safe_top_k(eigs_estimate, eigs_ref, tol):
    """Return max K such that for all i < K, rel-err(λ_i_estimate, λ_i_ref) < tol."""
    eigs_estimate = np.sort(eigs_estimate)[::-1]
    K_max = min(len(eigs_estimate), len(eigs_ref))
    rel = np.abs(eigs_estimate[:K_max] - eigs_ref[:K_max]) / np.abs(eigs_ref[:K_max])
    bad = np.where(rel >= tol)[0]
    return K_max if bad.size == 0 else int(bad[0])

print(f'{"num_iter":>9} | {"runs":>5} | {"K@1e-2":>7} {"K@1e-3":>7} {"K@1e-4":>7} | '
      f'{"λ₁ rel-err":>13} {"λ_K=20":>13} {"λ_K=50":>13} | {"time(s)":>8}')
print('-'*100)

for L in ITERS:
    Ks = {tol: [] for tol in TOLS}
    rel1, rel20, rel50, ts = [], [], [], []
    for r in range(NUM_RUN):
        torch.manual_seed(r * 7 + 1)
        np.random.seed(r * 7 + 1)
        t0 = time.time()
        eig_lst, _ = h.density(num_iter=L, num_run=1)
        ts.append(time.time() - t0)
        eigs_est = np.sort(np.array(eig_lst[0]))[::-1]

        for tol in TOLS:
            Ks[tol].append(safe_top_k(eigs_est, eigs_true, tol))

        K_max = min(len(eigs_est), len(eigs_true))
        rel1.append(abs(eigs_est[0] - eigs_true[0]) / abs(eigs_true[0]))
        if K_max >= 20:
            rel20.append(abs(eigs_est[19] - eigs_true[19]) / abs(eigs_true[19]))
        if K_max >= 50:
            rel50.append(abs(eigs_est[49] - eigs_true[49]) / abs(eigs_true[49]))

    K_med = {tol: int(np.median(Ks[tol])) for tol in TOLS}
    K_min = {tol: int(np.min(Ks[tol])) for tol in TOLS}
    r1 = np.median(rel1); r20 = np.median(rel20) if rel20 else float('nan')
    r50 = np.median(rel50) if rel50 else float('nan')

    print(f'{L:>9} | {NUM_RUN:>5} | '
          f'{K_med[1e-2]:>2}({K_min[1e-2]:>2})  '
          f'{K_med[1e-3]:>2}({K_min[1e-3]:>2})  '
          f'{K_med[1e-4]:>2}({K_min[1e-4]:>2}) | '
          f'{r1:>13.2e} {r20:>13.2e} {r50:>13.2e} | '
          f'{np.median(ts):>8.2f}')

print()
print('Notation: K(K_min) = median(K) over runs (worst-case K)')
print('K@tol = max top-K such that ALL top-K eigenvalues have rel-err < tol')
