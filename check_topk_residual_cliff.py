#!/usr/bin/env python3
"""
check_topk_residual_cliff.py
============================
Self-contained diagnostic: build a **small** convection PINN, form dense Hessian
(ground truth), run ``hessian.topk_eigenpairs(..., reorth='cgs2', final_qr=False)``,
then for each rank i report:

  • rel_res[i] = ‖H v_i − λ_i v_i‖ / |λ_i|   (Ritz pair residual, v_i unit)
  • |⟨v_i^ritz, v_i^true⟩|   (pairing with same index from eigh — breaks in clusters)
  • |λ_i^ritz − λ_i^true| / |λ_i^true|

Print **first i** where rel_res exceeds thresholds, and optional comparison with
``final_qr=True`` (QR breaks (λ,v) pairing — residual vs printed λ is not meaningful).

Default model is tiny (few hundred parameters) so dense H is cheap without checkpoints.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.models import PINN
from src.train_utils import get_data, get_pde, init_weights, predict, set_random_seed
from src.pyhessian import hessian


def count_params(model: torch.nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def build_hvp_fn(h: hessian, device: str):
    shapes = [p.shape for p in h.params]
    sizes = [p.numel() for p in h.params]

    def hvp(v_np: np.ndarray) -> np.ndarray:
        vs, idx = [], 0
        v_np = np.asarray(v_np, dtype=np.float64).ravel()
        for shp, n in zip(shapes, sizes):
            t = torch.from_numpy(v_np[idx : idx + n].astype(np.float32)).reshape(shp).to(device)
            vs.append(t)
            idx += n
        Hv = torch.autograd.grad(
            h.gradsH, h.params, grad_outputs=vs, only_inputs=True, retain_graph=True
        )
        return np.concatenate([Hi.detach().cpu().numpy().ravel() for Hi in Hv], dtype=np.float64)

    return hvp


def dense_hessian(hvp, P: int) -> np.ndarray:
    H = np.zeros((P, P), dtype=np.float64)
    e = np.zeros(P, dtype=np.float64)
    t0 = time.time()
    for j in range(P):
        e[:] = 0.0
        e[j] = 1.0
        H[:, j] = hvp(e)
        if j > 0 and j % max(1, P // 10) == 0:
            eta = (time.time() - t0) * (P - j) / j
            print(f'    dense column {j}/{P}  ETA ~{eta:.0f}s', flush=True)
    return 0.5 * (H + H.T)


def first_index_above(arr: np.ndarray, thresh: float) -> int | None:
    idx = np.where(arr > thresh)[0]
    return int(idx[0]) if len(idx) else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hidden', type=int, default=14, help='hidden_dim (keep P small)')
    ap.add_argument('--num-layer', type=int, default=4, help='PINN num_layer (same as run scripts)')
    ap.add_argument('--beta', type=float, default=30.0)
    ap.add_argument('--num-res', type=int, default=500, help='collocation count (smaller = faster)')
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--num-iter', type=int, default=100, help='Lanczos / Krylov dim for topk_eigenpairs')
    ap.add_argument('--max-p', type=int, default=8000, help='refuse dense H if P exceeds this')
    ap.add_argument('--compare-qr', action='store_true', help='also run final_qr=True (overlap basis)')
    args = ap.parse_args()

    device = 'cpu'
    set_random_seed(0)
    model = PINN(2, args.hidden, 1, args.num_layer).to(device)
    model.apply(init_weights)

    x_range, t_range, loss_func, _, _ = get_pde(
        'convection', json.dumps({'beta': float(args.beta)}), 'mse')
    x, t, _ = get_data(
        x_range, t_range, 257, 101, random=True,
        num_res_samples=int(args.num_res), device=device)
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf = (xr, x[1], x[2], x[3])
    tf = (tr, t[1], t[2], t[3])
    h = hessian(model, predict, loss_func, data=(xf, tf), device=device, loss_comp=None)
    P = count_params(model)
    if P != sum(p.numel() for p in h.params):
        raise RuntimeError('parameter count mismatch')
    print(f'\nP={P}  hidden={args.hidden}  num_layer={args.num_layer}  num_res={args.num_res}', flush=True)
    if P > args.max_p:
        raise SystemExit(f'P={P} > --max-p={args.max_p}; use smaller --hidden/--num-layer')

    hvp = build_hvp_fn(h, device)

    print('\n[1] Dense Hessian + eigh (truth) …', flush=True)
    t0 = time.time()
    H = dense_hessian(hvp, P)
    print(f'    dense build wall {time.time() - t0:.1f}s', flush=True)
    ew, Vw = np.linalg.eigh(H)
    e_true = ew[::-1].astype(np.float64)
    V_true = Vw[:, ::-1]

    top_k = min(args.top_k, P, args.num_iter)
    num_iter = max(args.num_iter, top_k)

    def analyze(final_qr: bool, label: str):
        print(f"\n[2] topk_eigenpairs final_qr={final_qr}  ({label}) …", flush=True)
        torch.manual_seed(0)
        t0 = time.time()
        eigs_l, vecs_l = h.topk_eigenpairs(
            num_iter=num_iter, top_k=top_k, num_run=1, reorth='cgs2', final_qr=final_qr)
        print(f'    topk wall {time.time() - t0:.1f}s', flush=True)
        lam = np.asarray(eigs_l[0], dtype=np.float64)
        V = np.asarray(vecs_l[0], dtype=np.float64)

        rel_res = np.empty(top_k, dtype=np.float64)
        pair = np.empty(top_k, dtype=np.float64)
        lam_err = np.empty(top_k, dtype=np.float64)
        for i in range(top_k):
            v = V[:, i]
            nv = np.linalg.norm(v)
            if nv > 0:
                v = v / nv
            Hv = hvp(v)
            rel_res[i] = np.linalg.norm(Hv - lam[i] * v) / max(abs(lam[i]), 1e-30)
            pair[i] = abs(float(v @ V_true[:, i]))
            lam_err[i] = abs(lam[i] - e_true[i]) / max(abs(e_true[i]), 1e-30)

        for thr in (1e-3, 1e-2, 0.05, 0.1, 0.5):
            j = first_index_above(rel_res, thr)
            print(f'    first i with rel_res > {thr:g}:  {j if j is not None else "(none)"}')

        # "cliff": first i where rel_res > 5× median of first max(5, top_k//10) values
        warm = max(5, min(top_k // 10, 15))
        med0 = float(np.median(rel_res[:warm])) if warm >= 3 else float(np.median(rel_res))
        cliff_thr = max(5.0 * med0, 0.05)
        j_cliff = first_index_above(rel_res, cliff_thr)
        print(f'    heuristic cliff (rel_res > max(5×median[:{warm}], 0.05)={cliff_thr:.3g}):  i={j_cliff}')

        print(f'\n    {"i":>4} {"rel_res":>10} {"|dot truth|":>12} {"rel_λ_err":>10}')
        show = list(range(0, min(15, top_k))) + list(range(max(15, top_k - 8), top_k))
        for i in sorted(set(show)):
            print(f'    {i:>4d} {rel_res[i]:>10.2e} {pair[i]:>12.6f} {lam_err[i]:>10.2e}')

        return rel_res, pair, lam_err

    analyze(False, 'Ritz pairs — residual vs λ is meaningful')

    if args.compare_qr:
        analyze(True, 'QR basis — do not trust per-column λ residual')

    print('\nNote: ``final_qr=True`` is for a **strict orthonormal subspace basis** for overlap;')
    print('it is not a substitute for “more accurate Ritz vectors”. If ``final_qr=False``')
    print('already gives small rel_res across the ranks you care about, QR is optional.\n')


if __name__ == '__main__':
    main()
