#!/usr/bin/env python3
"""
check_topk_per_rank.py
======================
For the new `hessian.topk_eigenpairs()` method, measure per-rank similarity
between Ritz eigenvectors and ground-truth eigenvectors:

  s_i = |<v_i^lanczos, v_i^true>|   (sign-invariant cosine)

Sweep num_iter ∈ {30, 50, 80, 100, 120} and report:
  • per-rank pairing s_i  (1.0 = perfect, 0 = orthogonal)
  • per-rank residual    ‖H v_i − λ_i v_i‖ / |λ_i|
  • detected near-degenerate clusters (where pairing legitimately fails)
"""
import os, sys, json, glob, warnings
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
h  = hessian(model, predict, loss_func, data=(xf,tf), device=DEV, loss_comp=None)
P  = sum(p.numel() for p in h.params)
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


# ── ground truth ─────────────────────────────────────────────────────────
print('Building dense Hessian ...', flush=True)
H = np.zeros((P, P), dtype=np.float64); e = np.zeros(P)
for j in range(P):
    e[:] = 0; e[j] = 1.0
    H[:, j] = hvp(e)
H = 0.5 * (H + H.T)
eigs_true_all, V_true_all = np.linalg.eigh(H)
eigs_true = eigs_true_all[::-1]; V_true = V_true_all[:, ::-1]


# ── identify near-degenerate clusters in top-60 ─────────────────────────
TOP = 60
print('\nTop-60 eigenvalue gaps (rank | λ | gap_to_next):')
gap_ranks = []
for i in range(TOP):
    gap = (eigs_true[i] - eigs_true[i+1]) / max(abs(eigs_true[i]), 1e-30)
    flag = '  ← TIGHT (degenerate cluster)' if gap < 1e-3 else ''
    if i < 20 or gap < 1e-3 or i % 10 == 0:
        print(f'  rank {i:2d}  λ={eigs_true[i]:+11.4e}   rel-gap={gap:.2e}{flag}')
    if gap < 1e-3:
        gap_ranks.append(i)


# ── sweep num_iter ───────────────────────────────────────────────────────
NUM_ITERS = [50, 80, 100, 120]
K_OUT     = 50

results = {}
for ni in NUM_ITERS:
    torch.manual_seed(0)
    eigs_l, vecs_l = h.topk_eigenpairs(num_iter=ni, top_k=K_OUT,
                                        reorth='cgs2', final_qr=False)
    eigs_l = eigs_l[0]; V_l = vecs_l[0]

    # per-rank pairing |<v_i, v_i^true>|
    pair = np.array([abs(float(V_l[:, i] @ V_true[:, i])) for i in range(K_OUT)])
    # cumulative subspace overlap
    cum  = np.array([float(np.sum((V_l[:, :i+1].T @ V_true[:, :i+1])**2)) / (i+1)
                     for i in range(K_OUT)])
    # residual ‖Hv − λv‖/|λ|
    res = []
    for i in range(K_OUT):
        v = V_l[:, i]; Hv = hvp(v)
        res.append(np.linalg.norm(Hv - eigs_l[i]*v) / max(abs(eigs_l[i]), 1e-30))
    res = np.array(res)
    # eigenvalue rel-err
    rel = np.abs(eigs_l - eigs_true[:K_OUT]) / np.abs(eigs_true[:K_OUT])
    results[ni] = (pair, cum, res, rel)


# ── print: thresholds where per-rank pairing drops ───────────────────────
print('\n' + '='*92)
print(f'Per-rank EIGENVECTOR pairing |<v_i^lanczos, v_i^true>| vs num_iter')
print('='*92)
print(f'{"rank":<6s}' + ''.join([f'{f"ni={ni}":>14s}' for ni in NUM_ITERS]))
print('-'*92)
for i in range(0, K_OUT, 1 if K_OUT <= 20 else 2):
    row = f'{i:<6d}'
    for ni in NUM_ITERS:
        if ni in results:
            row += f'{results[ni][0][i]:>14.6f}'
        else:
            row += f'{"--":>14s}'
    extra = '  ← in degenerate cluster' if i in gap_ranks or (i-1) in gap_ranks else ''
    print(row + extra)


# ── summary: largest-rank where pairing > threshold ──────────────────────
print('\n' + '='*92)
print('Largest rank n* where  s_i = |<v_i^lanczos, v_i^true>| ≥ threshold for ALL i ≤ n*')
print('(exclude ranks inside degenerate clusters where individual pairing is ill-defined)')
print('='*92)
print(f'{"num_iter":>10s}  {"≥ 0.999":>10s}  {"≥ 0.99":>10s}  {"≥ 0.95":>10s}  {"≥ 0.90":>10s}  {"≥ 0.50":>10s}')
print('-'*92)
in_cluster = set()
for r in gap_ranks:
    in_cluster.add(r); in_cluster.add(r+1)

def first_drop(pair, thresh):
    """largest n* such that pair[i] >= thresh for all i in [0,n*], skipping degenerate ranks."""
    n_star = -1
    for i in range(len(pair)):
        if i in in_cluster:
            continue
        if pair[i] >= thresh:
            n_star = i
        else:
            break
    return n_star + 1   # report count, not index

for ni in NUM_ITERS:
    if ni not in results: continue
    pair = results[ni][0]
    cells = [first_drop(pair, t) for t in (0.999, 0.99, 0.95, 0.90, 0.50)]
    print(f'{ni:>10d}  ' + '  '.join(f'{c:>10d}' for c in cells))


# ── per-rank residual + cumulative subspace ─────────────────────────────
print('\n' + '='*92)
print('Per-rank RESIDUAL  ‖H v_i − λ_i v_i‖ / |λ_i|     [num_iter=100]')
print('='*92)
print(f'{"rank":<6s}{"|λ|":>12s}{"pair s_i":>14s}{"cum overlap":>16s}{"residual":>14s}{"λ rel-err":>14s}')
pair, cum, res, rel = results[100]
for i in range(K_OUT):
    if i < 20 or i % 5 == 0 or i >= K_OUT - 5:
        print(f'{i:<6d}{abs(eigs_true[i]):>12.4e}{pair[i]:>14.6f}{cum[i]:>16.6f}{res[i]:>14.2e}{rel[i]:>14.2e}')


# ── plot ────────────────────────────────────────────────────────────────
import matplotlib.pyplot as plt
fig, axes = plt.subplots(1, 3, figsize=(16, 4.5))
ranks = np.arange(K_OUT)

ax = axes[0]
for ni in NUM_ITERS:
    if ni not in results: continue
    ax.plot(ranks, results[ni][0], '-o', ms=4, label=f'num_iter={ni}')
ax.set_xlabel('rank i'); ax.set_ylabel(r'$|\langle v_i^{\rm Lanczos}, v_i^{\rm true}\rangle|$')
ax.set_title('Per-rank eigenvector pairing\n(1.0 = perfect)')
ax.set_ylim(-0.05, 1.05); ax.grid(alpha=0.4); ax.legend(fontsize=9)
for r in gap_ranks:
    ax.axvspan(r-0.4, r+1.4, color='red', alpha=0.10)

ax = axes[1]
for ni in NUM_ITERS:
    if ni not in results: continue
    ax.plot(ranks, results[ni][1], '-o', ms=4, label=f'num_iter={ni}')
ax.set_xlabel('rank k'); ax.set_ylabel(r'cumulative overlap $\frac{1}{k}\|V_k^\top Q_k\|_F^2$')
ax.set_title('Cumulative SUBSPACE overlap\n(top-k subspace vs ground truth)')
ax.set_ylim(0.5, 1.05); ax.grid(alpha=0.4); ax.legend(fontsize=9)

ax = axes[2]
for ni in NUM_ITERS:
    if ni not in results: continue
    ax.semilogy(ranks, results[ni][2], '-o', ms=4, label=f'num_iter={ni}')
ax.set_xlabel('rank i'); ax.set_ylabel(r'$\|Hv_i - \lambda_i v_i\| / |\lambda_i|$')
ax.set_title('Per-rank residual')
ax.grid(alpha=0.4, which='both'); ax.legend(fontsize=9)

plt.suptitle(f'topk_eigenpairs (CGS-2)  vs  ground-truth dense eigh   (P={P}, depth={nl}, width={hd})',
             y=1.02, fontsize=12)
plt.tight_layout()
plt.savefig('output/exp_d3_smallw/topk_per_rank_diag.png', dpi=140, bbox_inches='tight')
print('\n  → saved output/exp_d3_smallw/topk_per_rank_diag.png')
