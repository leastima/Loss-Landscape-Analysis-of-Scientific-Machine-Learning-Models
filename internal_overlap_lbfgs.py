#!/usr/bin/env python3
"""
internal_overlap_lbfgs.py
=========================

For a single PINN run (here: the LBFGS final state at
``output/exp_conv_d4_midcurve/convection_beta_10.0_nf1000_w16_d4_seed0``),
compute the *internal* (within-component) Hessian-subspace overlap
between sampling points of the PDE / IC / BC losses.

Procedure
---------
1. Re-load the trained PINN weights from the last LBFGS checkpoint.
2. Re-build the same training data with the original DATA_SEED.
3. Re-use ``k_zd_pde / k_zd_bc / k_zd_ic`` from the run's history.npz
   (the per-component dominant-subspace dimension at the end of training).
4. For every sampling point ``i`` of each component, build a *per-point*
   loss (the squared residual evaluated only at point ``i``) and extract
   its top-``k`` eigenvectors via Lanczos (``topk_eigenpairs`` with
   ``final_qr=True`` for a clean orthonormal subspace basis).
   **Implementation:** each HVP uses a *compact* ``(x,t)`` slice and a
   predictor that only runs ``forward`` on that slice (cost O(1) in mesh
   size), so large ``n_f`` remains tractable.
5. For each component, compute **all unordered pairs** ``(i<j)`` of sampling
   points and the Grassmann overlap
   ``ov(Q_i, Q_j) = ‖Q_i^T Q_j‖_F^2 / k`` (same definition as before).
   Bases ``Q_i`` are written to a temporary ``numpy`` memmap of shape
   ``(N, P, k)`` so that large ``n_f`` fits on disk; pair aggregation uses
   blocked ``einsum`` over ``j`` for speed.
6. Aggregate **mean / min / max / median** over the ``N(N-1)/2`` pair overlaps.
   When the pair count exceeds ``--save-pairs-max``, the raw overlap vector
   is *not* embedded in ``.npz`` (only scalars + meta) to avoid multi‑GB files.

Outputs (under ``--cell-dir``):
  ``internal_overlap.npz``        – optional pairwise arrays + meta
  ``internal_overlap_summary.json`` – avg / min / max / median / n_pairs / timing

Add ``--components pde`` (or ``pde bc``, etc.) to restrict which loss
components get the expensive all-pairs scan; skipped components are recorded
with NaN stats and empty overlap vectors in ``.npz``.

Usage
-----
  python internal_overlap_lbfgs.py \
      --cell-dir output/exp_conv_d4_midcurve/convection_beta_10.0_nf1000_w16_d4_seed0 \
      --mode lbfgs

  python internal_overlap_lbfgs.py --cell-dir ... --components pde

Add ``--n-pde-max 32`` (etc.) for a quick smoke-test on a small subset.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Iterable, Sequence
import tempfile
import time

import numpy as np
import torch

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

from src.models import PINN
from src.pyhessian import hessian as hessian_cls
from src.train_utils import get_data, get_pde, set_random_seed


# ── compact predictors (single-point forwards; O(1) in mesh size) ───────────

def predict_pde_only(x, t, model):
    """Only ``model(x_res, t_res)``; other tuple slots are unused by PDE loss."""
    x_res = x[0]
    t_res = t[0]
    pred_res = model(x_res, t_res)
    z = pred_res * 0.0
    return pred_res, z, z, z


def predict_bc_only(x, t, model):
    x_upper, x_lower = x[2], x[3]
    t_upper, t_lower = t[2], t[3]
    pred_up = model(x_upper, t_upper)
    pred_low = model(x_lower, t_lower)
    z = pred_up * 0.0
    return z, z, pred_up, pred_low


def predict_ic_only(x, t, model):
    x_left = x[1]
    t_left = t[1]
    pred_left = model(x_left, t_left)
    z = pred_left * 0.0
    return z, pred_left, z, z


def _xt_compact_pde(x_full, t_full, i: int):
    xr = x_full[0][i:i + 1].detach().requires_grad_(True)
    tr = t_full[0][i:i + 1].detach().requires_grad_(True)
    return (xr, xr, xr, xr), (tr, tr, tr, tr)


def _xt_compact_bc(x_full, t_full, i: int):
    xu = x_full[2][i:i + 1].detach().requires_grad_(True)
    xl = x_full[3][i:i + 1].detach().requires_grad_(True)
    tu = t_full[2][i:i + 1].detach().requires_grad_(True)
    tl = t_full[3][i:i + 1].detach().requires_grad_(True)
    return (xu, xu, xu, xl), (tu, tu, tu, tl)


def _xt_compact_ic(x_full, t_full, i: int):
    xl = x_full[1][i:i + 1].detach().requires_grad_(True)
    tl = t_full[1][i:i + 1].detach().requires_grad_(True)
    return (xl, xl, xl, xl), (tl, tl, tl, tl)


# ── small helpers ────────────────────────────────────────────────────────────

def _orthonormalize(V: np.ndarray) -> np.ndarray:
    """QR-orthonormalize columns; sign-align to original first column."""
    V = np.nan_to_num(V.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    if V.shape[1] == 0:
        return V
    Q, _ = np.linalg.qr(V, mode='reduced')
    for j in range(min(V.shape[1], Q.shape[1])):
        if np.dot(Q[:, j], V[:, j]) < 0:
            Q[:, j] = -Q[:, j]
    return np.where(np.isfinite(Q), Q, 0.0).astype(np.float64)


def _subspace_overlap(Q1: np.ndarray, Q2: np.ndarray, k: int) -> float:
    """Grassmann overlap (1/k)·‖Q1^T Q2‖_F² ∈ [0, 1] for orthonormal Qs.

    Note: Apple Accelerate's BLAS occasionally emits spurious
    ``divide by zero in matmul`` warnings on tiny (~1e-12) Lanczos null-space
    entries even though the result is well-defined.  We silence those locally
    — the produced ``val`` is always validated to be finite + in [0, 1].
    """
    if k <= 0 or Q1.size == 0 or Q2.size == 0:
        return float('nan')
    with np.errstate(all='ignore'):
        A = Q1[:, :k].astype(np.float64).T @ Q2[:, :k].astype(np.float64)
        A = np.nan_to_num(A, nan=0.0, posinf=0.0, neginf=0.0)
        val = float(np.sum(A * A) / k)
    if not np.isfinite(val):
        return float('nan')
    return float(np.clip(val, 0.0, 1.0))


# ── per-point loss (single-point ``(x,t)`` tensors from *_xt_compact_*) ─────

def _make_pde_point_lf_compact(beta: float):
    """Squared PDE residual at the *only* collocation row in ``x_res``."""
    def lf(x, t, pred):
        x_res, _, _, _ = x
        t_res, _, _, _ = t
        out_res, _, _, _ = pred
        ones = torch.ones_like(out_res)
        u_x = torch.autograd.grad(
            out_res, x_res, grad_outputs=ones,
            retain_graph=True, create_graph=True)[0]
        u_t = torch.autograd.grad(
            out_res, t_res, grad_outputs=ones,
            retain_graph=True, create_graph=True)[0]
        residual = u_t + beta * u_x
        loss_res = (residual ** 2).sum()
        z = loss_res * 0.0
        return loss_res, z, z
    return lf


def _make_bc_point_lf_compact():
    def lf(x, t, pred):
        _, _, out_up, out_low = pred
        diff = out_up - out_low
        loss_bc = (diff ** 2).sum()
        z = loss_bc * 0.0
        return z, loss_bc, z
    return lf


def _make_ic_point_lf_compact():
    def lf(x, t, pred):
        _, x_left, _, _ = x
        _, out_left, _, _ = pred
        u_i = out_left[:, 0]
        target_i = torch.sin(x_left[:, 0])
        loss_ic = ((u_i - target_i) ** 2).sum()
        z = loss_ic * 0.0
        return z, z, loss_ic
    return lf


# ── Hessian top-k via Lanczos (uses pyhessian.hessian.topk_eigenpairs) ───────

def _per_point_basis(model, lf, x, t, loss_comp: str,
                     k: int, num_iter: int,
                     pred_fn) -> np.ndarray:
    """Return the (P, k) orthonormal basis of the top-k eigenspace of the
    per-point Hessian."""
    h = hessian_cls(
        model, pred_fn, lf, data=(x, t),
        device='cpu', loss_comp=loss_comp)
    _, eigvecs = h.topk_eigenpairs(
        num_iter=num_iter, top_k=k, num_run=1,
        reorth='cgs2', final_qr=True)
    Q = np.asarray(eigvecs[0], dtype=np.float64)        # (P, k)
    return _orthonormalize(Q)                             # belt & suspenders


# ── main per-component routine (all unordered pairs i<j) ───────────────────

def _all_pair_overlaps_from_Q_bank(
        Q_bank, N: int, k: int, pair_batch: int, label: str = '',
) -> tuple[np.ndarray, float]:
    """``Q_bank`` shape ``(N, P, k)`` (memmap or ndarray).  Unordered pairs
    ``i<j`` in lexicographic flat order."""
    n_pairs = N * (N - 1) // 2
    if n_pairs == 0:
        return np.array([], dtype=np.float64), 0.0

    out = np.empty(n_pairs, dtype=np.float64)
    ptr = 0
    t0 = time.time()

    for i in range(N - 1):
        Qi = np.ascontiguousarray(Q_bank[i], dtype=np.float64)
        j = i + 1
        while j < N:
            j_end = min(j + pair_batch, N)
            block = np.ascontiguousarray(Q_bank[j:j_end], dtype=np.float64)
            J = block.shape[0]
            Qb = np.transpose(block, (1, 2, 0))  # (P, k, J)
            G = np.einsum('pl,pmj->lmj', Qi, Qb, optimize=True)
            s = (G * G).sum(axis=(0, 1)) / float(k)
            out[ptr:ptr + J] = s
            ptr += J
            j = j_end

        if (i + 1) % max(1, (N - 1) // 20) == 0 or i == N - 2:
            done_pairs = ptr
            print(
                f'    [{label}] pair-scan i={i+1}/{N-1}  pairs={done_pairs}/{n_pairs}  '
                f'avg(so far)={float(np.mean(out[:done_pairs])):.4f}  '
                f'min(so far)={float(np.min(out[:done_pairs])):.4f}',
                flush=True)

    return out, time.time() - t0


def _component_all_pairs_overlaps(
        model, x_full, t_full, loss_comp: str,
        N: int, k: int, num_iter: int,
        lf, pred_fn, build_xt,
        pair_batch: int,
        save_pairs_max: int,
        progress_every: int = 50,
        label: str = '',
        tmp_dir: str | None = None,
) -> dict:
    """All unordered pairs ``(i<j)`` within one loss component.

    Phase 1 — Lanczos: write each ``Q_i ∈ ℝ^{P×k}`` to a float64 memmap
    ``(N, P, k)``.  Phase 2 — pair pass: blocked ``einsum`` overlaps.
    """
    P = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_pairs = N * (N - 1) // 2 if N >= 2 else 0

    print(f'  [{label}] N={N}  k={k}  P={P}  lanczos_iter={num_iter}  '
          f'→ {n_pairs} unordered pairs  (compact forward + memmap Q-bank)',
          flush=True)

    t_basis_total = 0.0
    overlaps = np.array([], dtype=np.float64)
    t_pair = 0.0
    fd, mmap_path = tempfile.mkstemp(
        prefix=f'_ioQ_{label}_', suffix='.dat', dir=tmp_dir or None)
    os.close(fd)

    try:
        Q_mm = np.lib.format.open_memmap(
            mmap_path, mode='w+', dtype=np.float64, shape=(N, P, k))

        for i in range(N):
            xi, ti = build_xt(x_full, t_full, i)
            t0 = time.time()
            Q = _per_point_basis(model, lf, xi, ti, loss_comp, k, num_iter, pred_fn)
            t_basis_total += time.time() - t0
            Q_mm[i, :, :] = Q

            if (i + 1) % progress_every == 0 or i + 1 == N:
                print(
                    f'    [{label}] basis {i+1:>4}/{N}  t_basis={t_basis_total:6.2f}s',
                    flush=True)

        Q_mm.flush()

        overlaps, t_pair = _all_pair_overlaps_from_Q_bank(
            Q_mm, N, k, pair_batch=pair_batch, label=label)
        del Q_mm

    finally:
        try:
            os.remove(mmap_path)
        except OSError:
            pass

    if overlaps.size == 0:
        stats = {
            'avg': float('nan'), 'min': float('nan'),
            'max': float('nan'), 'median': float('nan'),
        }
    else:
        stats = {
            'avg':        float(np.mean(overlaps)),
            'min':        float(np.min(overlaps)),
            'max':        float(np.max(overlaps)),
            'median':     float(np.median(overlaps)),
        }

    save_vec = overlaps.size > 0 and overlaps.size <= save_pairs_max

    return {
        'overlaps':   overlaps if save_vec else np.array([], dtype=np.float64),
        'overlaps_saved': bool(save_vec),
        'n_pairs':    int(n_pairs),
        'avg':        stats['avg'],
        'min':        stats['min'],
        'max':        stats['max'],
        'median':     stats['median'],
        'k':          int(k),
        'N':          int(N),
        'P':          int(P),
        'lanczos_iter': int(num_iter),
        't_basis_s':  float(t_basis_total),
        't_pair_s':   float(t_pair),
    }


# ── driver ───────────────────────────────────────────────────────────────────

def _normalize_components(
        components: Sequence[str] | Iterable[str] | None,
) -> tuple[str, ...]:
    """Subset of {'pde','bc','ic'}; default all three."""
    allowed = ('pde', 'bc', 'ic')
    if components is None:
        return allowed
    out: list[str] = []
    for c in components:
        s = str(c).lower().strip()
        if s not in allowed:
            raise ValueError(f'components must be subset of {allowed}, got {c!r}')
        if s not in out:
            out.append(s)
    if not out:
        raise ValueError('components list is empty')
    return tuple(out)


def run(cell_dir: str, mode: str = 'lbfgs',
        n_pde_max: int | None = None,
        n_bc_max: int | None = None,
        n_ic_max: int | None = None,
        lanczos_pad: int = 8,
        pair_batch: int = 128,
        save_pairs_max: int = 2_000_000,
        out_npz: str | None = None,
        out_json: str | None = None,
        components: Sequence[str] | Iterable[str] | None = None) -> dict:
    mode_dir = os.path.join(cell_dir, mode)
    cfg_path = os.path.join(mode_dir, 'model_config.json')
    hist_path = os.path.join(mode_dir, 'history.npz')
    ck_dir = os.path.join(mode_dir, 'checkpoints')
    if not (os.path.isfile(cfg_path) and os.path.isfile(hist_path)):
        raise FileNotFoundError(f'Missing model_config.json / history.npz under {mode_dir}')

    # ── 1. config + last checkpoint ────────────────────────────────────────
    with open(cfg_path) as f:
        cfg = json.load(f)
    width   = int(cfg['hidden_dim'])
    depth   = int(cfg['num_layer'])
    beta    = float(cfg['beta'])
    num_res = int(cfg['num_res'])
    seed    = int(cfg['seed'])

    ckpts = sorted(p for p in os.listdir(ck_dir) if p.endswith('.pt'))
    if not ckpts:
        raise FileNotFoundError(f'No .pt files in {ck_dir}')
    last_ck = os.path.join(ck_dir, ckpts[-1])
    print(f'[load] last ckpt = {last_ck}', flush=True)

    # ── 2. rebuild model + data ────────────────────────────────────────────
    set_random_seed(seed)
    model = PINN(in_dim=2, hidden_dim=width, out_dim=1,
                 num_layer=depth).to('cpu')
    model.load_state_dict(torch.load(last_ck, map_location='cpu'))
    model.eval()
    P = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f'[model] width={width}  depth={depth}  P={P}', flush=True)

    set_random_seed(0)  # DATA_SEED used by the training script
    x_range, t_range, _, _, _ = get_pde(
        'convection', json.dumps({'beta': beta}), 'mse')
    x, t, _ = get_data(x_range, t_range, 257, 101, random=True,
                       num_res_samples=num_res, device='cpu')

    N_pde = x[0].shape[0]
    N_bc  = x[2].shape[0]   # x_upper / t_upper
    N_ic  = x[1].shape[0]   # x_left
    print(f'[data] N_pde={N_pde}  N_bc={N_bc}  N_ic={N_ic}', flush=True)

    # ── 3. fetch end-state k_zd from history.npz ───────────────────────────
    z = np.load(hist_path)
    k_pde = int(z['k_zd_pde'][-1])
    k_bc  = int(z['k_zd_bc'][-1])
    k_ic  = int(z['k_zd_ic'][-1])
    last_step = int(z['step'][-1]) if 'step' in z.files else -1
    print(f'[k_zd @ end] pde={k_pde}  bc={k_bc}  ic={k_ic}  '
          f'(history.last_step={last_step})', flush=True)

    # ── 4. truncations for smoke tests ─────────────────────────────────────
    if n_pde_max is not None: N_pde = min(N_pde, n_pde_max)
    if n_bc_max  is not None: N_bc  = min(N_bc,  n_bc_max)
    if n_ic_max  is not None: N_ic  = min(N_ic,  n_ic_max)

    def _num_iter(k: int) -> int:
        # Lanczos needs num_iter ≥ top_k; pad for stability.
        return max(k + lanczos_pad, 16)

    def _skipped_component_stats(k_val: int, N_val: int) -> dict:
        return {
            'overlaps': np.array([], dtype=np.float64),
            'overlaps_saved': False,
            'n_pairs': 0,
            'avg': float('nan'),
            'min': float('nan'),
            'max': float('nan'),
            'median': float('nan'),
            'k': int(k_val),
            'N': int(N_val),
            'P': int(P),
            'lanczos_iter': 0,
            't_basis_s': 0.0,
            't_pair_s': 0.0,
        }

    comp_sel = _normalize_components(components)
    print(f'[components] run={list(comp_sel)}', flush=True)

    results: dict[str, dict] = {}
    t_total0 = time.time()

    if 'pde' in comp_sel:
        print('\n[component] PDE residual', flush=True)
        results['pde'] = _component_all_pairs_overlaps(
            model, x, t, loss_comp='res', N=N_pde, k=k_pde,
            num_iter=_num_iter(k_pde),
            lf=_make_pde_point_lf_compact(beta),
            pred_fn=predict_pde_only,
            build_xt=_xt_compact_pde,
            pair_batch=pair_batch,
            save_pairs_max=save_pairs_max,
            label='pde',
            tmp_dir=mode_dir)
    else:
        print('\n[component] PDE residual — skipped', flush=True)
        results['pde'] = _skipped_component_stats(k_pde, N_pde)

    if 'bc' in comp_sel:
        print('\n[component] BC (periodic)', flush=True)
        results['bc'] = _component_all_pairs_overlaps(
            model, x, t, loss_comp='bc', N=N_bc, k=k_bc,
            num_iter=_num_iter(k_bc),
            lf=_make_bc_point_lf_compact(),
            pred_fn=predict_bc_only,
            build_xt=_xt_compact_bc,
            pair_batch=pair_batch,
            save_pairs_max=save_pairs_max,
            label='bc',
            tmp_dir=mode_dir)
    else:
        print('\n[component] BC (periodic) — skipped', flush=True)
        results['bc'] = _skipped_component_stats(k_bc, N_bc)

    if 'ic' in comp_sel:
        print('\n[component] IC', flush=True)
        results['ic'] = _component_all_pairs_overlaps(
            model, x, t, loss_comp='ic', N=N_ic, k=k_ic,
            num_iter=_num_iter(k_ic),
            lf=_make_ic_point_lf_compact(),
            pred_fn=predict_ic_only,
            build_xt=_xt_compact_ic,
            pair_batch=pair_batch,
            save_pairs_max=save_pairs_max,
            label='ic',
            tmp_dir=mode_dir)
    else:
        print('\n[component] IC — skipped', flush=True)
        results['ic'] = _skipped_component_stats(k_ic, N_ic)

    t_total = time.time() - t_total0

    # ── 5. persist ─────────────────────────────────────────────────────────
    if out_npz is None:
        out_npz = os.path.join(mode_dir, 'internal_overlap.npz')
    if out_json is None:
        out_json = os.path.join(mode_dir, 'internal_overlap_summary.json')

    np.savez_compressed(
        out_npz,
        pde_overlaps=results['pde']['overlaps'],
        bc_overlaps=results['bc']['overlaps'],
        ic_overlaps=results['ic']['overlaps'],
        meta=np.array([json.dumps({
            'cell_dir': cell_dir, 'mode': mode, 'last_ckpt': last_ck,
            'beta': beta, 'width': width, 'depth': depth,
            'num_res': num_res, 'seed': seed,
            'components_run': list(comp_sel),
            'k_pde': k_pde, 'k_bc': k_bc, 'k_ic': k_ic,
            'N_pde': N_pde, 'N_bc': N_bc, 'N_ic': N_ic,
            'lanczos_pad': lanczos_pad,
            'pairwise': 'all_unordered',
            'pair_batch': pair_batch,
            'save_pairs_max': save_pairs_max,
            'pde_overlaps_saved': results['pde']['overlaps_saved'],
            'bc_overlaps_saved': results['bc']['overlaps_saved'],
            'ic_overlaps_saved': results['ic']['overlaps_saved'],
            'n_pairs_pde': results['pde']['n_pairs'],
            'n_pairs_bc': results['bc']['n_pairs'],
            'n_pairs_ic': results['ic']['n_pairs'],
            't_total_s': t_total,
        })], dtype=object),
    )

    summary = {
        'cell_dir': cell_dir, 'mode': mode, 'last_ckpt': last_ck,
        'beta': beta, 'width': width, 'depth': depth,
        'num_res': num_res, 'seed': seed,
        'components_run': list(comp_sel),
        'P': int(P),
        'last_step': last_step,
        'lanczos_pad': lanczos_pad,
        'pairwise': 'all_unordered',
        'pair_batch': int(pair_batch),
        'save_pairs_max': int(save_pairs_max),
        't_total_s': float(t_total),
        'components': {
            comp: {
                kk: (None if isinstance(vv, np.ndarray) else vv)
                for kk, vv in d.items()
                if not isinstance(vv, np.ndarray)
            }
            for comp, d in results.items()
        },
    }
    with open(out_json, 'w') as f:
        json.dump(summary, f, indent=2)

    print('\n========== summary (all unordered pairs i<j) ==========')
    for comp in ('pde', 'bc', 'ic'):
        d = results[comp]
        tag = '' if comp in comp_sel else '  [skipped]'
        print(
            f'  {comp:>3s}{tag}:  N={d["N"]:>5d}  k={d["k"]:>2d}  '
            f'n_pairs={d["n_pairs"]:>8d}  '
            f'avg={d["avg"]:.4f}  min={d["min"]:.4f}  '
            f'max={d["max"]:.4f}  median={d["median"]:.4f}  '
            f't_basis={d["t_basis_s"]:6.1f}s  t_pair={d["t_pair_s"]:6.1f}s  '
            f'saved_vec={d["overlaps_saved"]}',
        )
    print(f'  total wall = {t_total:.1f}s')
    print(f'\n[save] {out_npz}\n[save] {out_json}', flush=True)

    return summary


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--cell-dir', required=True,
                    help='e.g. output/exp_conv_d4_midcurve/convection_beta_10.0_nf1000_w16_d4_seed0')
    ap.add_argument('--mode', default='lbfgs', choices=['adam', 'lbfgs', 'soap', 'kron', 'muon'])
    ap.add_argument('--n-pde-max', type=int, default=None)
    ap.add_argument('--n-bc-max',  type=int, default=None)
    ap.add_argument('--n-ic-max',  type=int, default=None)
    ap.add_argument('--lanczos-pad', type=int, default=8,
                    help='extra Lanczos iters beyond top_k (default 8)')
    ap.add_argument('--pair-batch', type=int, default=128,
                    help='number of j indices per blocked pair pass (default 128)')
    ap.add_argument('--save-pairs-max', type=int, default=2_000_000,
                    help='if n_pairs exceeds this, do not store full overlap vector in .npz')
    ap.add_argument('--out-npz',  default=None)
    ap.add_argument('--out-json', default=None)
    ap.add_argument(
        '--components', type=str, nargs='*', default=None,
        help='Subset of {pde,bc,ic} to compute (default: all three). '
             'Example: --components pde',
    )
    args = ap.parse_args()
    run(args.cell_dir, args.mode,
        n_pde_max=args.n_pde_max,
        n_bc_max=args.n_bc_max,
        n_ic_max=args.n_ic_max,
        lanczos_pad=args.lanczos_pad,
        pair_batch=args.pair_batch,
        save_pairs_max=args.save_pairs_max,
        out_npz=args.out_npz,
        out_json=args.out_json,
        components=args.components,
    )


if __name__ == '__main__':
    main()
