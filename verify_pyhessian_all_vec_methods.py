#!/usr/bin/env python3
"""
verify_pyhessian_all_vec_methods.py
===================================
For every ``src.pyhessian.hessian`` API that yields **full-size** vectors in R^P
(or a clear Ritz pair), measure eigenpair quality vs a **dense** Hessian ground
truth (``np.linalg.eigh``) on a **small** PINN so the cost is acceptable.

Methods exercised
-------------------
1. ``eigenvalues()`` — power iteration + deflation (torch list-of-blocks → numpy P-vector).
2. ``lanczos_with_ritz()`` — Lanczos + Ritz ``V @ U_T`` (MGS-style reorth, like ``density``).
3. ``topk_eigenpairs(..., reorth='mgs',   final_qr=False)``
4. ``topk_eigenpairs(..., reorth='cgs2', final_qr=False)``
5. ``topk_eigenpairs(..., reorth='cgs2', final_qr=True)`` — columns are a **QR** basis;
   paired ``λ`` from ``topk`` is **not** a true eigenvalue for column ``i``; we report
   **Rayleigh** residual ``‖Hq − (qᵀHq)q‖ / |qᵀHq|`` instead of ``‖Hq − λᵢq‖/|λᵢ|``.

Skipped (no P-dimensional eigenvector list)
--------------------------------------------
* ``density()`` — returns SLQ grid weights on ``T`` only; Ritz vectors are not exposed
  the same way as ``lanczos_with_ritz`` (use (2) instead).

Metrics (per rank i, unit ``v``)
--------------------------------
* ``rel_res`` = ``‖Hv − λv‖ / (|λ|+ε)`` with method's ``λᵢ`` **except** QR case (Rayleigh λ).
* ``|⟨vᵢ, vᵢ^true⟩|`` — breaks under eigenvalue clusters; for ``eigenvalues()`` power
  iteration, index pairing can **fail** even when individual vectors are good (check
  ``rel_res`` first).
* ``|λᵢ − λᵢ^true| / |λᵢ^true|``

Summary printed: for thresholds ``1e-3, 1e-2, 0.05, 0.1``, **how many** indices satisfy
``rel_res < τ``, and **first** ``i`` with ``rel_res > τ``.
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


def dense_hessian(hvp, P: int, log_every: int) -> np.ndarray:
    H = np.zeros((P, P), dtype=np.float64)
    e = np.zeros(P, dtype=np.float64)
    t0 = time.time()
    for j in range(P):
        e[:] = 0.0
        e[j] = 1.0
        H[:, j] = hvp(e)
        if log_every and j > 0 and j % log_every == 0:
            eta = (time.time() - t0) * (P - j) / j
            print(f'      dense {j}/{P}  ETA ~{eta:.0f}s', flush=True)
    return 0.5 * (H + H.T)


def torch_vec_list_to_numpy(v_list: list, P: int) -> np.ndarray:
    v = np.concatenate([x.detach().cpu().numpy().astype(np.float64).ravel() for x in v_list])
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def rel_residuals(
    hvp,
    lam: np.ndarray,
    V: np.ndarray,
    *,
    use_rayleigh: bool,
) -> tuple[np.ndarray, np.ndarray]:
    """Columns of V must be unit vectors after normalization."""
    K = lam.shape[0]
    rel = np.empty(K, dtype=np.float64)
    rq = np.empty(K, dtype=np.float64)
    Vn = np.zeros_like(V)
    for i in range(K):
        v = V[:, i].astype(np.float64, copy=False)
        n = np.linalg.norm(v)
        v = v / n if n > 0 else v
        Vn[:, i] = v
        Hv = hvp(v)
        if use_rayleigh:
            rq[i] = float(v @ Hv)
            den = max(abs(rq[i]), 1e-30)
            rel[i] = np.linalg.norm(Hv - rq[i] * v) / den
        else:
            rq[i] = float(v @ Hv)
            den = max(abs(lam[i]), 1e-30)
            rel[i] = np.linalg.norm(Hv - lam[i] * v) / den
    return rel, rq


def summarize(
    name: str,
    rel: np.ndarray,
    pair: np.ndarray,
    lam_err: np.ndarray | None,
) -> None:
    K = len(rel)
    print(f'\n── {name} ──')
    print(f'    rel_res:  median={np.median(rel):.2e}  max={rel.max():.2e}')
    for thr in (1e-3, 1e-2, 0.05, 0.1):
        cnt = int(np.sum(rel < thr))
        first_bad = next((i for i in range(K) if rel[i] >= thr), None)
        print(f'    count(rel < {thr:g}) = {cnt}/{K}   first i with rel >= {thr:g}: {first_bad}')
    print(f'    |⟨v_i,v_i^true⟩|:  median={np.median(pair):.4f}  min={pair.min():.4f}')
    if lam_err is not None:
        print(f'    |Δλ|/|λ_true|: median={np.median(lam_err):.2e}  max={lam_err.max():.2e}')
    else:
        print('    |Δλ|/|λ_true|: (skipped — QR columns are not paired with topk Ritz λᵢ)')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--hidden', type=int, default=14)
    ap.add_argument('--num-layer', type=int, default=4)
    ap.add_argument('--beta', type=float, default=30.0)
    ap.add_argument('--num-res', type=int, default=500)
    ap.add_argument('--top-k', type=int, default=50)
    ap.add_argument('--num-iter', type=int, default=100, help='Lanczos dim / lanczos_with_ritz')
    ap.add_argument('--max-p', type=int, default=8000)
    ap.add_argument('--power-max-iter', type=int, default=500)
    ap.add_argument('--power-tol', type=float, default=1e-6)
    ap.add_argument('--dense-log-every', type=int, default=0, help='0 = no progress lines')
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
    print(f'\nP={P}  hidden={args.hidden}  num_layer={args.num_layer}  top_k={args.top_k}', flush=True)
    if P > args.max_p:
        raise SystemExit(f'P={P} > --max-p={args.max_p}')

    hvp = build_hvp_fn(h, device)
    print('\n[Dense Hessian + eigh]', flush=True)
    t0 = time.time()
    H = dense_hessian(hvp, P, args.dense_log_every)
    print(f'  wall {time.time() - t0:.1f}s', flush=True)
    ew, Vw = np.linalg.eigh(H)
    e_true = ew[::-1].astype(np.float64)
    V_true = Vw[:, ::-1]

    K = min(args.top_k, P, args.num_iter)
    num_iter = max(args.num_iter, K)

    print('\n[Note] density() does not return stacked P-dimensional Ritz vectors; '
          'use lanczos_with_ritz() for that path.\n', flush=True)

    def run_power():
        torch.manual_seed(0)
        np.random.seed(0)
        e_list, v_list, _it = h.eigenvalues(
            max_num_iter=args.power_max_iter, tol=args.power_tol, top_n=K)
        lam = np.array([float(x) for x in e_list], dtype=np.float64)
        V = np.zeros((P, K), dtype=np.float64)
        for i in range(K):
            V[:, i] = torch_vec_list_to_numpy(v_list[i], P)
        return lam, V, False, 'eigenvalues() power iter'

    def run_lanczos_ritz():
        torch.manual_seed(0)
        _el, _wl, r_e, r_v = h.lanczos_with_ritz(num_iter=num_iter, num_run=1)
        lam = np.asarray(r_e[0][:K], dtype=np.float64)
        V = np.asarray(r_v[0][:, :K], dtype=np.float64)
        return lam, V, False, f'lanczos_with_ritz(num_iter={num_iter})'

    def run_topk(reorth: str, final_qr: bool):
        torch.manual_seed(0)
        eigs_l, vecs_l = h.topk_eigenpairs(
            num_iter=num_iter, top_k=K, num_run=1, reorth=reorth, final_qr=final_qr)
        lam = np.asarray(eigs_l[0], dtype=np.float64)
        V = np.asarray(vecs_l[0], dtype=np.float64)
        label = f"topk_eigenpairs(reorth='{reorth}', final_qr={final_qr})"
        return lam, V, final_qr, label

    for fn in (
        run_power,
        run_lanczos_ritz,
        lambda: run_topk('mgs', False),
        lambda: run_topk('cgs2', False),
        lambda: run_topk('cgs2', True),
    ):
        lam, V, use_rq, label = fn()
        rel, _rq = rel_residuals(hvp, lam, V, use_rayleigh=use_rq)
        pair = np.array([abs(float(V[:, i] @ V_true[:, i])) for i in range(K)])
        lam_err = None if use_rq else (
            np.abs(lam - e_true[:K]) / np.maximum(np.abs(e_true[:K]), 1e-30))
        summarize(label, rel, pair, lam_err)

    print('\nDone.\n')


if __name__ == '__main__':
    main()
