#!/usr/bin/env python3
"""
check_topk_cliff_d4w50.py
=========================
Cliff analysis for new `topk_eigenpairs(reorth='cgs2')` on the original
4×50 PINN configuration (P=5301), convection β=30, num_res=1000.

Builds dense Hessian ground truth and answers:
  • Up to which rank n* are individual Ritz eigenvectors close to ground truth?
  • Where is the cliff?  Is it set by num_iter, or by float32 noise floor?

Outputs:
  • Per-rank pairing s_i = |<v_i^lanczos, v_i^true>|
  • Per-rank residual ‖Hv − λv‖/|λ|
  • Cumulative subspace overlap
  • A summary table sweeping num_iter ∈ {100, 150, 200, 300, 500}
  • A plot at output/exp_d4_w50/topk_per_rank_diag.png
"""
import os, sys, json, glob, time, warnings
import numpy as np
import torch
sys.path.insert(0, '.')
from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian
warnings.filterwarnings('ignore')


RD = 'output/exp_d4_w50/convection_beta_30.0_nf1000_w50_d4_seed0_original'
with open(os.path.join(RD,'model_config.json')) as f: mc = json.load(f)
hd = int(mc['hidden_dim']); nl = int(mc.get('num_layer', mc.get('num_layers', 4)))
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
h  = hessian(model, predict, loss_func, data=(xf,tf), device=DEV, loss_comp=None)
P  = sum(p.numel() for p in h.params)
print(f'\nModel: depth={nl}, width={hd}, P={P}', flush=True)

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


# ── ground truth ─────────────────────────────────────────────────────────
print(f'\nBuilding dense Hessian via {P} HVPs ...', flush=True)
t0 = time.time()
H = np.zeros((P, P), dtype=np.float64); e = np.zeros(P)
for j in range(P):
    e[:] = 0; e[j] = 1.0
    H[:, j] = hvp(e)
    if j % 1000 == 0 and j > 0:
        eta = (time.time() - t0) * (P - j) / j
        print(f'  {j}/{P}  eta {eta:.0f}s', flush=True)
H = 0.5 * (H + H.T)
eigs_true_all, V_true_all = np.linalg.eigh(H)
eigs_true = eigs_true_all[::-1]; V_true = V_true_all[:, ::-1]
print(f'  done in {time.time()-t0:.0f}s   λ_max={eigs_true[0]:.4e}\n', flush=True)


# ── eigenvalue spectrum: identify float32 cliff ───────────────────────────
print(f'\nλ_n / λ_max  vs  rank  (float32 eps ≈ 1.19e-7):')
for n in [0, 10, 20, 30, 50, 60, 70, 80, 100, 120, 150, 200, 300, 500, 1000]:
    if n < P:
        ratio = eigs_true[n] / eigs_true[0]
        flag = '  ← below float32 eps' if abs(ratio) < 1.19e-7 else ''
        print(f'  rank {n:4d}: λ = {eigs_true[n]:+.4e}, λ/λ_max = {ratio:+.2e}{flag}')


# ── sweep num_iter ────────────────────────────────────────────────────────
def first_drop(pair, thresh):
    n_star = -1
    for i in range(len(pair)):
        if pair[i] >= thresh:
            n_star = i
        else:
            break
    return n_star + 1

print('\n' + '='*100)
print(f'Per-rank pairing  s_i = |<v_i^lanczos, v_i^true>|   '
      f'(largest n* with s_i ≥ thresh for ALL i ≤ n*)')
print('='*100)
print(f'{"num_iter":>10s}{"top_k":>8s}'
      f'{"n*(s≥0.999)":>14s}{"n*(s≥0.99)":>14s}{"n*(s≥0.9)":>14s}'
      f'{"min s":>10s}{"time(s)":>10s}')
print('-'*100)

CONFIGS = [(100, 80), (150, 100), (200, 130), (300, 200), (500, 300)]

results = {}
for ni, k in CONFIGS:
    if k > P:
        continue
    torch.manual_seed(0)
    t0 = time.time()
    eigs_l, vecs_l = h.topk_eigenpairs(num_iter=ni, top_k=k,
                                        reorth='cgs2', final_qr=False)
    elapsed = time.time() - t0
    eigs_l = eigs_l[0]; V_l = vecs_l[0]
    pair = np.array([abs(float(V_l[:, i] @ V_true[:, i])) for i in range(k)])
    c999 = first_drop(pair, 0.999)
    c99  = first_drop(pair, 0.99)
    c9   = first_drop(pair, 0.9)
    print(f'{ni:>10d}{k:>8d}{c999:>14d}{c99:>14d}{c9:>14d}'
          f'{pair.min():>10.4f}{elapsed:>10.2f}', flush=True)
    results[(ni, k)] = (pair, eigs_l, V_l, elapsed)


# ── pick a representative config for the per-rank diagnostic table ────────
ni_diag, k_diag = 200, 130
pair, eigs_l, V_l, _ = results[(ni_diag, k_diag)]
print('\n' + '='*100)
print(f'Per-rank stats at num_iter={ni_diag}, top_k={k_diag}')
print('='*100)
print(f'{"rank":<6s}{"|λ|":>12s}{"λ/λ_max":>12s}{"pair s_i":>14s}{"λ rel-err":>14s}')
for i in range(0, k_diag, 5 if k_diag > 50 else 2):
    rel = abs(eigs_l[i] - eigs_true[i]) / max(abs(eigs_true[i]), 1e-30)
    print(f'{i:<6d}{abs(eigs_true[i]):>12.4e}'
          f'{eigs_true[i]/eigs_true[0]:>12.2e}'
          f'{pair[i]:>14.6f}'
          f'{rel:>14.2e}')
# also print last 10 ranks
print('  ... last 10 ranks ...')
for i in range(k_diag - 10, k_diag):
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
             label=f'num_iter={ni}, top_k={k}', lw=1.5)
ax.axhline(0.999, color='k', linestyle='--', alpha=0.4, lw=0.8, label='s=0.999')
ax.axhline(0.99,  color='r', linestyle='--', alpha=0.4, lw=0.8, label='s=0.99')
ax.set_xlabel('rank i')
ax.set_ylabel(r'$|\langle v_i^{\rm Lanczos}, v_i^{\rm true}\rangle|$')
ax.set_title('Per-rank eigenvector pairing')
ax.set_ylim(-0.05, 1.05); ax.grid(alpha=0.4); ax.legend(fontsize=8)

ax = axes[1]
ratio = eigs_true[:max(k for _, k in CONFIGS)] / eigs_true[0]
ax.semilogy(np.arange(len(ratio)), np.abs(ratio), '-k', lw=1.5)
ax.axhline(1.19e-7, color='red', linestyle='--', lw=1, label='float32 eps')
ax.axhline(1e-6,    color='orange', linestyle='--', lw=1, label='10× float32 eps')
ax.set_xlabel('rank i'); ax.set_ylabel(r'$|\lambda_i| / \lambda_{\max}$')
ax.set_title('Eigenvalue spectrum')
ax.grid(alpha=0.4, which='both'); ax.legend(fontsize=9)

plt.suptitle(f'topk_eigenpairs cliff diagnosis  (P={P}, depth={nl}, width={hd})',
             y=1.02, fontsize=12)
plt.tight_layout()
out_png = 'output/exp_d4_w50/topk_per_rank_diag.png'
plt.savefig(out_png, dpi=140, bbox_inches='tight')
print(f'\n  → saved {out_png}')
