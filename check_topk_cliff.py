#!/usr/bin/env python3
"""Find the cliff for new topk_eigenpairs(reorth='cgs2') method.
At what (num_iter, top_k) does per-rank pairing degrade?"""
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
DEV='cpu'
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

shapes = [p.shape for p in h.params]; sizes = [p.numel() for p in h.params]
def hvp(v_np):
    vs, idx = [], 0
    for shp, n in zip(shapes, sizes):
        vs.append(torch.from_numpy(np.asarray(v_np[idx:idx+n], dtype=np.float32))
                   .reshape(shp).to(DEV)); idx += n
    Hv = torch.autograd.grad(h.gradsH, h.params, grad_outputs=vs,
                              only_inputs=True, retain_graph=True)
    return np.concatenate([H_i.detach().cpu().numpy().flatten() for H_i in Hv]).astype(np.float64)

print(f'Building dense H ground truth ... (P={P})', flush=True)
H = np.zeros((P, P), dtype=np.float64); e = np.zeros(P)
for j in range(P):
    e[:] = 0; e[j] = 1.0; H[:, j] = hvp(e)
H = 0.5*(H+H.T)
eigs_t, V_t = np.linalg.eigh(H)
eigs_t = eigs_t[::-1]; V_t = V_t[:, ::-1]

print(f'\n{"num_iter":>10s}{"top_k":>8s}{"n* (s≥0.999)":>16s}{"n* (s≥0.99)":>14s}{"n* (s≥0.9)":>14s}{"min s_i in top_k":>20s}{"time(s)":>10s}')
print('-'*90)
import time

def first_drop(pair, thresh):
    n_star = -1
    for i in range(len(pair)):
        if pair[i] >= thresh:
            n_star = i
        else:
            break
    return n_star + 1

CONFIGS = [(100, 80), (150, 80), (150, 100), (200, 100), (200, 130), (250, 150),
           (300, 200), (350, 250), (400, 300)]

for ni, k in CONFIGS:
    if k > P:
        continue
    torch.manual_seed(0)
    t0 = time.time()
    try:
        eigs_l, vecs_l = h.topk_eigenpairs(num_iter=ni, top_k=k,
                                            reorth='cgs2', final_qr=False)
        elapsed = time.time() - t0
        eigs_l = eigs_l[0]; V_l = vecs_l[0]
        pair = np.array([abs(float(V_l[:, i] @ V_t[:, i])) for i in range(k)])
        c999 = first_drop(pair, 0.999)
        c99  = first_drop(pair, 0.99)
        c9   = first_drop(pair, 0.9)
        min_s = pair.min()
    except Exception as ex:
        elapsed = time.time() - t0
        c999 = c99 = c9 = -1; min_s = float('nan')
        print(f'   FAILED ({ex})')
        continue
    print(f'{ni:>10d}{k:>8d}{c999:>16d}{c99:>14d}{c9:>14d}{min_s:>20.6f}{elapsed:>10.2f}')
