#!/usr/bin/env python3
"""Find the largest k for which pyhessian.eigenvalues() stays accurate."""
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

p = sum(P.numel() for P in model.parameters())
print(f'Total params: {p}\n')

# ─── reference: scipy.eigsh top-30 ──────────────────────────────────────────
print('Reference (scipy.eigsh top-30) ...', flush=True)
def hvp_numpy(v_np):
    h = hessian(model, predict, loss_func, data=(xf, tf),
                device=DEVICE, loss_comp=None)
    v_split, idx = [], 0
    for P in h.params:
        n = P.numel()
        v_split.append(torch.from_numpy(v_np[idx:idx+n].astype(np.float32))
                       .reshape(P.shape).to(DEVICE))
        idx += n
    Hv_list = torch.autograd.grad(h.gradsH, h.params, grad_outputs=v_split,
                                   only_inputs=True, retain_graph=True)
    return np.concatenate([Hv.detach().cpu().numpy().flatten()
                           for Hv in Hv_list]).astype(np.float64)

# build one stable reference Hessian (don't recreate per-call → cheaper)
href = hessian(model, predict, loss_func, data=(xf, tf),
               device=DEVICE, loss_comp=None)
def hvp_numpy_ref(v_np):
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

A = LinearOperator((p, p), matvec=hvp_numpy_ref, dtype=np.float64)
t0 = time.time()
eigs_ref, _ = eigsh(A, k=30, which='LA', tol=1e-6, maxiter=500)
print(f'  scipy.eigsh top-30: {time.time()-t0:.1f}s')
eigs_ref = np.sort(eigs_ref)[::-1]

# ─── pyhessian for several top_n values ─────────────────────────────────────
print()
print(f'{"top_n":>6}  {"k":>3}  {"pyhessian":>12}  {"reference":>12}  {"rel_err":>10}')
print('─' * 60)

for TOP_N in [5, 10, 15, 20, 25, 30]:
    h2 = hessian(model, predict, loss_func, data=(xf, tf),
                  device=DEVICE, loss_comp=None)
    eigs_pi, _, _ = h2.eigenvalues(max_num_iter=100, tol=1e-3, top_n=TOP_N)
    eigs_pi = np.array(eigs_pi)
    show_ks = [0, TOP_N // 2, TOP_N - 1] if TOP_N >= 3 else list(range(TOP_N))
    for k in show_ks:
        rel = abs(eigs_pi[k] - eigs_ref[k]) / (abs(eigs_ref[k]) + 1e-12)
        marker = '✓' if rel < 0.05 else '✗'
        print(f'{TOP_N:>6}  {k+1:>3}  {eigs_pi[k]:>12.4f}  '
              f'{eigs_ref[k]:>12.4f}  {rel:>9.4f} {marker}')
    # also report whether monotone
    mono = bool(np.all(np.diff(eigs_pi) <= 0))
    print(f'{"":<6}  monotone? {mono}')
    print()
