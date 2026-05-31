#!/usr/bin/env python3
"""
check_density_error_by_rank.py
===============================
For each "healthy" num_iter ∈ {30, 50, 80, 100}, report relative error
of density() eigenvalues vs dense-eigh ground truth, broken down by
rank bucket k ∈ [1..5], [6..10], [11..20], [21..30], [31..40], [41..50],
[51..60], [61..70], [71..80].

Aggregated over NUM_RUN random seeds (median + max in each bucket).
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

# ── Ground truth ──────────────────────────────────────────────────────────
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

print('Building dense Hessian (ground truth) ...', flush=True)
t0 = time.time()
H = np.zeros((P, P), dtype=np.float64); e = np.zeros(P)
for j in range(P):
    e[:] = 0; e[j] = 1.0
    H[:, j] = hvp(e)
H = 0.5 * (H + H.T)
eigs_true = np.sort(np.linalg.eigh(H)[0])[::-1]
print(f'   done in {time.time()-t0:.0f}s\n')

# Show top-1, 5, 10, 20, 30, 50, 70, 100 true eigenvalues
print('True top eigenvalues (descending):')
for r in [0, 4, 9, 19, 29, 49, 69, 99]:
    print(f'   λ_{{{r+1}}} = {eigs_true[r]:.4e}')
print()

# ── Sweep num_iter and aggregate over runs ───────────────────────────────
HEALTHY_ITERS = [30, 50, 80, 100]
NUM_RUN = 5
BUCKETS = [(1,5), (6,10), (11,20), (21,30), (31,40), (41,50), (51,60), (61,70), (71,80)]

# Collect rel-err arrays per (num_iter, run)
results = {L: [] for L in HEALTHY_ITERS}
for L in HEALTHY_ITERS:
    print(f'Running num_iter={L}, num_run={NUM_RUN} ...')
    for r in range(NUM_RUN):
        torch.manual_seed(r * 7 + 1)
        np.random.seed(r * 7 + 1)
        eig_lst, _ = h.density(num_iter=L, num_run=1)
        eigs_est = np.sort(np.array(eig_lst[0]))[::-1]
        K = min(len(eigs_est), len(eigs_true))
        rel = np.abs(eigs_est[:K] - eigs_true[:K]) / np.abs(eigs_true[:K])
        results[L].append(rel)

# ── Print per-bucket statistics ──────────────────────────────────────────
print('\n' + '='*92)
print('Relative error of density() eigenvalues vs dense-eigh ground truth')
print(f'(median over {NUM_RUN} runs, format: median[bucket_max] over indices)')
print('='*92)

# header
hdr = f'{"rank bucket":>14} | '
for L in HEALTHY_ITERS:
    hdr += f'  num_iter={L:<3}        |'
print(hdr)
print('-'*len(hdr))

for lo, hi in BUCKETS:
    row = f'k ∈ [{lo:>2}, {hi:>2}]   | '
    for L in HEALTHY_ITERS:
        if lo - 1 >= L:                 # bucket beyond the Lanczos size
            row += f'   {"--":>10}        |'
            continue
        # collect rel-errs in this bucket across all runs
        bucket_vals = []
        for rel in results[L]:
            top = min(hi, len(rel))
            bucket_vals.extend(rel[lo-1:top])
        if not bucket_vals:
            row += f'   {"--":>10}        |'
            continue
        med = np.median(bucket_vals)
        mx  = np.max(bucket_vals)
        row += f' {med:>9.2e} [{mx:>7.1e}] |'
    print(row)

print()
print('Format:  median[max]   med = typical case,   max = worst case in that bucket')
