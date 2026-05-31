#!/usr/bin/env python3
"""
check_topk_cliff_float64.py
===========================
Cliff analysis of topk_eigenpairs on the SAME 4×50 PINN, but with the
model + HVP machinery upgraded to float64.

Hypothesis:  the cliff at λ/λ_max ≈ 10× float32-eps (≈ 1e-6) was set by
single-precision noise, not by the algorithm.  Going double should move
the cliff to λ/λ_max ≈ 1e-15.
"""
import os, sys, json, glob, time, warnings
import numpy as np
import torch
sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian
warnings.filterwarnings('ignore')

torch.set_default_dtype(torch.float64)

RD = 'output/exp_d4_w50/convection_beta_30.0_nf1000_w50_d4_seed0_original'
with open(os.path.join(RD,'model_config.json')) as f: mc = json.load(f)
hd = int(mc['hidden_dim']); nl = int(mc.get('num_layer', mc.get('num_layers', 4)))
DEV = 'cpu'

# load checkpoint (float32) and immediately upcast to float64
model = PINN(2, hd, 1, nl).to(DEV)
ckpt  = sorted(glob.glob(os.path.join(RD,'model_e*.pt')))[-1]
sd = torch.load(ckpt, map_location=DEV)
sd = {k: v.double() for k, v in sd.items()}
model.load_state_dict(sd)
model.double().to(DEV)
model.eval()

x_range, t_range, loss_func, _, _ = get_pde('convection',
                                              json.dumps({'beta': 30.0}), 'mse')
set_random_seed(0)
x, t, _ = get_data(x_range, t_range, 257, 101, random=True,
                   num_res_samples=1000, device=DEV)
x = tuple(xi.double() for xi in x); t = tuple(ti.double() for ti in t)
xr = x[0].detach().requires_grad_(True); tr = t[0].detach().requires_grad_(True)
xf = (xr,x[1],x[2],x[3]); tf = (tr,t[1],t[2],t[3])

h = hessian(model, predict, loss_func, data=(xf,tf), device=DEV, loss_comp=None)
P = sum(p.numel() for p in h.params)
print(f'\nModel: depth={nl}, width={hd}, P={P}, dtype={h.gradsH[0].dtype}\n', flush=True)

shapes = [p.shape for p in h.params]; sizes = [p.numel() for p in h.params]
def hvp(v_np):
    """HVP in float64 throughout."""
    vs, idx = [], 0
    for shp, n in zip(shapes, sizes):
        vs.append(torch.from_numpy(np.asarray(v_np[idx:idx+n], dtype=np.float64))
                   .reshape(shp).to(DEV))
        idx += n
    Hv = torch.autograd.grad(h.gradsH, h.params, grad_outputs=vs,
                              only_inputs=True, retain_graph=True)
    return np.concatenate([H_i.detach().cpu().numpy().flatten()
                            for H_i in Hv]).astype(np.float64)


# ── ground truth ─────────────────────────────────────────────────────────
print(f'Building dense Hessian via {P} HVPs in float64 ...', flush=True)
t0 = time.time()
H = np.zeros((P, P), dtype=np.float64); e = np.zeros(P)
for j in range(P):
    e[:] = 0; e[j] = 1.0
    H[:, j] = hvp(e)
    if j % 1000 == 0 and j > 0:
        eta = (time.time() - t0) * (P - j) / j
        print(f'  {j}/{P}  eta {eta:.0f}s', flush=True)
H = 0.5 * (H + H.T)
sym_err = np.linalg.norm(H - H.T) / np.linalg.norm(H)
eigs_true_all, V_true_all = np.linalg.eigh(H)
eigs_true = eigs_true_all[::-1]; V_true = V_true_all[:, ::-1]
print(f'  done in {time.time()-t0:.0f}s   λ_max={eigs_true[0]:.4e}, sym err={sym_err:.2e}\n')


# ── eigenvalue spectrum: where would float64 cliff land? ─────────────────
print('λ_n / λ_max  vs  rank  (float64 eps ≈ 2.22e-16):')
EPS64 = 2.22e-16
for n in [0, 10, 30, 50, 70, 100, 150, 200, 300, 500, 1000, 2000, 3000, 4000]:
    if n < P:
        ratio = eigs_true[n] / eigs_true[0]
        flag = ''
        if abs(ratio) < EPS64: flag = '  ← below float64 eps'
        elif abs(ratio) < 1e-12: flag = '  (near float64 noise)'
        print(f'  rank {n:4d}: λ = {eigs_true[n]:+.4e}, λ/λ_max = {ratio:+.2e}{flag}')


# ── sweep num_iter ────────────────────────────────────────────────────────
def first_drop(pair, thresh):
    n_star = -1
    for i in range(len(pair)):
        if pair[i] >= thresh: n_star = i
        else: break
    return n_star + 1

print('\n' + '='*100)
print(f'Per-rank pairing  (largest n* with s_i ≥ thresh for ALL i ≤ n*)')
print('='*100)
print(f'{"num_iter":>10s}{"top_k":>8s}'
      f'{"n*(s≥0.999)":>14s}{"n*(s≥0.99)":>14s}{"n*(s≥0.9)":>14s}'
      f'{"min s":>10s}{"time(s)":>10s}')
print('-'*100)

CONFIGS = [(150, 100), (200, 130), (300, 200), (500, 350)]

results = {}
for ni, k in CONFIGS:
    if k > P: continue
    torch.manual_seed(0)
    t0 = time.time()
    eigs_l, vecs_l = h.topk_eigenpairs(num_iter=ni, top_k=k,
                                        reorth='cgs2', final_qr=False)
    elapsed = time.time() - t0
    eigs_l = eigs_l[0]; V_l = vecs_l[0]
    pair = np.array([abs(float(V_l[:, i] @ V_true[:, i])) for i in range(k)])
    print(f'{ni:>10d}{k:>8d}{first_drop(pair, 0.999):>14d}{first_drop(pair, 0.99):>14d}'
          f'{first_drop(pair, 0.9):>14d}{pair.min():>10.4f}{elapsed:>10.2f}',
          flush=True)
    results[(ni, k)] = (pair, eigs_l, V_l, elapsed)


# ── per-rank diagnostic table ────────────────────────────────────────────
ni_diag, k_diag = 300, 200
pair, eigs_l, V_l, _ = results[(ni_diag, k_diag)]
print('\n' + '='*100)
print(f'Per-rank stats at num_iter={ni_diag}, top_k={k_diag}  (FLOAT64)')
print('='*100)
print(f'{"rank":<6s}{"|λ|":>12s}{"λ/λ_max":>12s}{"pair s_i":>14s}{"λ rel-err":>14s}')
for i in [0, 5, 10, 20, 30, 50, 70, 100, 130, 150, 170, 190, 199]:
    if i < k_diag:
        rel = abs(eigs_l[i] - eigs_true[i]) / max(abs(eigs_true[i]), 1e-30)
        print(f'{i:<6d}{abs(eigs_true[i]):>12.4e}'
              f'{eigs_true[i]/eigs_true[0]:>12.2e}'
              f'{pair[i]:>14.6f}'
              f'{rel:>14.2e}')


# ── plot ──────────────────────────────────────────────────────────────────
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 2, figsize=(13, 4.7))

ax = axes[0]
for (ni, k), (pair, _, _, _) in results.items():
    ax.plot(np.arange(k), pair, '-', alpha=0.85,
             label=f'num_iter={ni}, top_k={k}', lw=1.2)
ax.axhline(0.999, color='k', linestyle='--', alpha=0.4, lw=0.8)
ax.axhline(0.99,  color='r', linestyle='--', alpha=0.4, lw=0.8)
ax.set_xlabel('rank i')
ax.set_ylabel(r'$|\langle v_i^{\rm Lanczos}, v_i^{\rm true}\rangle|$')
ax.set_title('Per-rank pairing  (FLOAT64 model + HVP)')
ax.set_ylim(-0.05, 1.05); ax.grid(alpha=0.4); ax.legend(fontsize=8)

ax = axes[1]
top_k_max = max(k for _, k in CONFIGS)
ratio = np.abs(eigs_true[:top_k_max]) / eigs_true[0]
ax.semilogy(np.arange(top_k_max), ratio, '-k', lw=1.5)
ax.axhline(2.22e-16, color='red', linestyle='--', lw=1, label='float64 eps')
ax.axhline(1.19e-7,  color='orange', linestyle='--', lw=1, label='float32 eps (old cliff)')
ax.set_xlabel('rank i'); ax.set_ylabel(r'$|\lambda_i| / \lambda_{\max}$')
ax.set_title('Eigenvalue spectrum (P=5301)')
ax.grid(alpha=0.4, which='both'); ax.legend(fontsize=9)

plt.suptitle('topk_eigenpairs cliff diagnosis  —  FLOAT64', y=1.02, fontsize=12)
plt.tight_layout()
out_png = 'output/exp_d4_w50/topk_per_rank_diag_float64.png'
plt.savefig(out_png, dpi=140, bbox_inches='tight')
print(f'\n  → saved {out_png}')
