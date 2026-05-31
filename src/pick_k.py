#!/usr/bin/env python3
"""
src/pick_k.py
=============
ZD (zero-density) method for choosing k* = number of "outlier" Hessian
eigenvalues to keep — i.e. the dimension of the dominant subspace.

ZD definition
-------------
Walk along the SLQ density curve from λ = 0+ rightward.  Find the first
λ where  ρ(λ) < eps_ratio · max(ρ).  Return

    k*  = #{ λ_i  :  λ_i > λ_zd },     i = 1 .. top_k_max

Choice of eps_ratio
-------------------
We use eps_ratio = 1e-10 by default — this corresponds to the visible
y-axis floor in semilogy plots (i.e. SLQ density is "essentially zero"
to the eye).  Smaller thresholds catch deeper density valleys; values
between 1e-8 and 1e-12 give nearly identical k* in practice.

Why ZD
------
After comparing MP_orig (Pennington-Bahri 1st-moment), MP_mid
(geometric-mean σ², our improved version) and ZD on a 3×3 grid of PINN
configs (varying β, n_res, width including under- and over-parametrized
regimes), ZD was the most stable and physically meaningful choice:

  • completely data-driven, no random-matrix assumption
  • robust across regimes: works whether r = N/P is < 1 or > 1
  • lands at the gap between continuous bulk and discrete outlier
    spikes in the SLQ density

Usage
-----
Recommended entry point (all-in-one):

    from src.pyhessian import Hessian
    from src.pick_k    import pick_k_zd

    h = Hessian(model, criterion=loss_fn, dataloader=...)
    out = pick_k_zd(h, top_k_max=100, final_qr=True)   # subspace work
    k         = out['k']
    eigvals   = out['eigvals']        # (k,)         descending
    eigvecs   = out['eigvecs']        # (P, k)       orthonormal columns
    eigvals_full = out['eigvals_full']  # (top_k_max,) full Lanczos pairs
    eigvecs_full = out['eigvecs_full']  # (P, top_k_max)
    slq_d, slq_g = out['slq_d'], out['slq_g']
    lam_zd       = out['lambda_zd']

Hessian backend
---------------
All eigen-decompositions go through `pyhessian.topk_eigenpairs` (Lanczos
+ CGS-2 reorth + Ritz vectors), the same routine used by `density()`
internally — empirically more accurate on PINN Hessians than
`pyhessian.eigenvalues()` (power iteration) for top-k > ~10, and
comparable to scipy.eigsh while requiring no LinearOperator scaffolding.

For pipelines that already have eigenvalues from a different solver
(e.g. scipy.eigsh on an explicit LinearOperator), use the pure-numpy
helper compute_zd_k(eigvals, slq_d, slq_g) directly.
"""
from __future__ import annotations
import numpy as np


# ─── SLQ-density helper (inlined from spectral_densities.py to avoid the
#     heavy side-effect imports that file does at module load) ────────────
def generate_density(eigenvalues, weights,
                      num_grid_points: int = int(1e5),
                      sigma_squared:   float = 1e-5,
                      boundary_margin: float = 1e-3):
    """SLQ density via Gaussian smearing of Lanczos eigenvalues + weights.
       Same convention as spectral_densities.generate_density."""
    eigenvalues = np.asarray(eigenvalues).real
    weights     = np.asarray(weights).real
    num_runs, num_eigvals = eigenvalues.shape

    lambda_max = np.mean(np.max(eigenvalues, axis=1)) + boundary_margin
    lambda_min = np.mean(np.min(eigenvalues, axis=1)) - boundary_margin

    grid_points = np.linspace(lambda_min, lambda_max, num=num_grid_points)
    grid_length = (lambda_max - lambda_min) / (num_grid_points - 1)

    sigma = sigma_squared * max(1.0, lambda_max - lambda_min)

    densities = np.zeros((num_runs, num_grid_points), dtype=np.float64)
    for i in range(num_runs):
        for j in range(num_grid_points):
            convs = np.exp(-(eigenvalues[i] - grid_points[j])**2
                           / (2.0 * sigma)) / np.sqrt(2 * np.pi * sigma)
            densities[i, j] = float(np.sum(convs * weights[i]))

    densities = densities.mean(axis=0)
    densities = densities / (np.sum(densities) * grid_length)
    return densities, grid_points


# ─── pure-numpy ZD ────────────────────────────────────────────────────────
def compute_zd_k(
    eigvals: np.ndarray,
    slq_d:   np.ndarray,
    slq_g:   np.ndarray,
    eps_ratio: float = 1e-10,
) -> tuple[int, float]:
    """First zero-density of SLQ.

    Parameters
    ----------
    eigvals    : 1D array of actual eigenvalues (e.g. top-K from Lanczos
                 or scipy.eigsh).  Sign / ordering is preserved.
    slq_d      : 1D array of SLQ density values (output of
                 spectral_densities.generate_density).
    slq_g      : 1D array of corresponding eigenvalue grid points.
    eps_ratio  : threshold ρ < eps_ratio · max(ρ) ≈ "zero".  Default 1e-10
                 = visible y-axis floor in semilogy plots.

    Returns
    -------
    k          : number of eigvals with λ > λ_zd  (∈ [0, len(eigvals)]).
    lambda_zd  : λ at which ρ first dropped below threshold.  np.nan if
                 the threshold is never reached on the positive grid.
    """
    eigvals = np.asarray(eigvals).ravel()
    slq_d   = np.asarray(slq_d).ravel()
    slq_g   = np.asarray(slq_g).ravel()

    peak = float(np.max(slq_d))
    if peak <= 0:
        return 0, float('nan')
    thr = eps_ratio * peak

    msk = slq_g > 0
    gp, dp = slq_g[msk], slq_d[msk]
    below = np.where(dp < thr)[0]
    if len(below) == 0:
        # density never becomes "zero" on the visible grid → take all eigs
        return int((eigvals > 0).sum()), float('nan')
    lam_zd = float(gp[below[0]])
    k = int((eigvals > lam_zd).sum())
    return k, lam_zd


# ─── high-level helper that drives a pyhessian.Hessian object ────────────
def pick_k_zd(
    hessian,
    top_k_max:    int   = 100,
    eps_ratio:    float = 1e-10,
    lanczos_iter: int   = None,
    slq_iter:     int   = 100,
    slq_runs:     int   = 1,
    reorth:       str   = 'cgs2',
    final_qr:     bool  = True,
):
    """End-to-end ZD pipeline driven by `pyhessian.Hessian`.

    All eigen-decompositions use `hessian.topk_eigenpairs` (Lanczos with
    CGS-2 reorthogonalization and Ritz-vector formation) — the same
    routine `density()` is built on, but with explicit eigenvectors.

    Parameters
    ----------
    hessian       : src.pyhessian.Hessian instance.
    top_k_max     : Lanczos top-K cap.  100 is plenty for the PINN
                    Hessians we have tested (k* typically falls in
                    [5, 50]).  Increase if k* hits the cap.
    eps_ratio     : ZD density threshold (ρ < eps_ratio · max(ρ) ≈ 0).
                    Default 1e-10 = visible y-axis floor.
    lanczos_iter  : Krylov dim for top-K Lanczos.  Defaults to
                    max(slq_iter, ⌈1.6·top_k_max⌉) — leaves the same
                    safety margin as `density()`.
    slq_iter      : Lanczos iters per SLQ run.  Default 100.
    slq_runs      : # of SLQ random restarts to average.  Default 1.
    reorth        : reorthogonalization scheme for topk_eigenpairs
                    ('cgs2' recommended; 'mgs' for legacy parity).
    final_qr      : if True, the top-k eigvecs are QR-orthonormalized
                    so that they form a clean subspace basis (use this
                    for overlap / Grassmannian work).  Set False if you
                    need individual (λ_i, v_i) pairs that satisfy
                    H v_i ≈ λ_i v_i (e.g. for verification).

    Returns
    -------
    dict with keys:
      'k'             int                 ZD-selected dimension
      'eigvals'       np.ndarray (k,)     top-k eigenvalues, descending
      'eigvecs'       np.ndarray (P, k)   top-k eigenvectors / basis
      'eigvals_full'  np.ndarray (top_k_max,)   full Lanczos top-K pairs
      'eigvecs_full'  np.ndarray (P, top_k_max)
      'slq_d'         np.ndarray          SLQ density values
      'slq_g'         np.ndarray          SLQ density grid
      'lambda_zd'     float               λ at which ρ first crossed thr
      'eps_ratio'     float               threshold used
    """
    if lanczos_iter is None:
        lanczos_iter = max(slq_iter, int(top_k_max * 1.6))

    # ── top-K eigenpairs (our Lanczos + CGS-2 + Ritz vectors) ────────────
    eigvals_lst, eigvecs_lst = hessian.topk_eigenpairs(
        num_iter=lanczos_iter,
        top_k=top_k_max,
        num_run=1,
        reorth=reorth,
        final_qr=final_qr,
    )
    eigvals_full = np.asarray(eigvals_lst[0]).ravel()
    eigvecs_full = np.asarray(eigvecs_lst[0])                 # (P, top_k_max)

    # ── SLQ density (same Hessian, independent random probes) ────────────
    eig_l, w_l   = hessian.density(num_iter=slq_iter, num_run=slq_runs)
    slq_eigs     = np.array([np.array(e).real for e in eig_l])
    slq_ws       = np.array([np.array(w).real for w in w_l])
    slq_d, slq_g = generate_density(slq_eigs, slq_ws)

    # ── ZD cut on positive eigvals ───────────────────────────────────────
    pos = eigvals_full[eigvals_full > 0]
    k, lam_zd = compute_zd_k(pos, slq_d, slq_g, eps_ratio=eps_ratio)

    return {
        'k':            k,
        'eigvals':      eigvals_full[:k],
        'eigvecs':      eigvecs_full[:, :k],
        'eigvals_full': eigvals_full,
        'eigvecs_full': eigvecs_full,
        'slq_d':        slq_d,
        'slq_g':        slq_g,
        'lambda_zd':    lam_zd,
        'eps_ratio':    eps_ratio,
    }


# ─── lower-level driver for codepaths that already have eigenvalues ─────
def pick_k_zd_from_eigvals(
    eigvals:   np.ndarray,
    slq_d:     np.ndarray,
    slq_g:     np.ndarray,
    eps_ratio: float = 1e-10,
):
    """Convenience wrapper when eigenvalues are computed externally
    (e.g. scipy.sparse.linalg.eigsh, or a cached array) and SLQ density
    is already in hand (pyhessian.density + spectral_densities.generate_density).
    Identical math to compute_zd_k.
    """
    return compute_zd_k(eigvals, slq_d, slq_g, eps_ratio=eps_ratio)
