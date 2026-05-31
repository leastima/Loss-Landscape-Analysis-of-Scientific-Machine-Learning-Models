#!/usr/bin/env python3
"""Check whether each (eigval, eigvec) pair from pyhessian.eigenvalues()
   actually satisfies H v = λ v  (i.e. residual ‖Hv-λv‖/|λ| is small)."""
import os, sys, json, glob, time
import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)
import warnings; warnings.filterwarnings('ignore')

from src.models import PINN
from src.train_utils import get_pde, get_data, set_random_seed, predict
from src.pyhessian import hessian, hessian_vector_product, group_product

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


def diag(top_n, max_iter=100):
    print(f'\n══════ top_n={top_n}, max_iter={max_iter} ══════')
    h = hessian(model, predict, loss_func, data=(xf, tf),
                device=DEVICE, loss_comp=None)
    t0 = time.time()
    eigs, vecs, iter_used = h.eigenvalues(max_num_iter=max_iter,
                                           tol=1e-3, top_n=top_n)
    elapsed = time.time() - t0
    print(f'  elapsed: {elapsed:.1f}s')
    not_conv = int(np.sum(iter_used >= max_iter))
    print(f'  iter_used: avg={iter_used.mean():.1f}, max={int(iter_used.max())}, '
          f'#hit_max={not_conv}/{top_n}')

    # compute residuals ‖Hv - λv‖ / |λ|
    print(f'  {"k":>3}  {"λ":>12}  {"iters":>5}  {"‖Hv-λv‖/|λ|":>14}')
    print('  ' + '─' * 42)
    rels = []
    for k, (lam, v) in enumerate(zip(eigs, vecs)):
        # H v
        Hv = hessian_vector_product(h.gradsH, h.params, v)
        # H v - λ v
        diff = [(Hv_i - lam * v_i) for Hv_i, v_i in zip(Hv, v)]
        # ‖diff‖
        res = float(group_product(diff, diff)) ** 0.5
        rel = res / (abs(lam) + 1e-12)
        rels.append(rel)
        if k < 5 or k >= top_n - 3 or k in (top_n // 2,):
            mark = '✓' if rel < 0.05 else ('~' if rel < 0.5 else '✗')
            print(f'  {k+1:>3}  {lam:>12.4f}  {int(iter_used[k]):>5}  '
                  f'{rel:>14.4e} {mark}')
    rels = np.array(rels)
    print(f'\n  residual stats: median={np.median(rels):.2e}, '
          f'mean={rels.mean():.2e}, max={rels.max():.2e}')
    print(f'  fraction converged (rel<0.05): {(rels<0.05).mean()*100:.1f}%')
    print(f'  fraction converged (rel<0.5):  {(rels<0.5).mean()*100:.1f}%')


# Test several top_n
for tn in [10, 20, 50, 100]:
    diag(top_n=tn, max_iter=100)
