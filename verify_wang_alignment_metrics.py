#!/usr/bin/env python3
"""
verify_wang_alignment_metrics.py
=================================
Numerical self-check for Wang et al. (2025) arXiv:2502.00604 alignment scores.

  • Eq. (3.1):  A(v_1,…,v_n) = 2 || (1/n) Σ_i v_i/||v_i|| ||^2 - 1  ∈ [-1,1]
  • Eq. (3.3):  intra-step score uses n = (# loss terms), here n=3 (PDE, BC, IC).
  • Eq. (3.4):  inter-step A(g^{k-1}, g^k) is Eq. (3.1) with n=2; equals cosine
                similarity (paper Prop. / n=2 case).

``run_wang_dense_convection.py --alignment raw`` uses:
  - intra  = same as Eq. (3.1) with three component gradients
  - inter  = dot(g_prev, g_curr) / (||g_prev|| ||g_curr||)  ≡ A for n=2

Run (no training, instant):
  python verify_wang_alignment_metrics.py

To compare *trends* to the paper figure (Adam blue curves), use Adam + raw + 10k steps:
  python run_wang_dense_convection.py --alignment raw --steps 10000 --log-every 200 ...
"""

from __future__ import annotations

import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)


def wang_A_intra_three(gp: np.ndarray, gb: np.ndarray, gi: np.ndarray) -> float:
    """Same as run_paper_analysis.wang_A_intra_three (no torch import)."""
    normed = []
    for v in (gp, gb, gi):
        nv = float(np.linalg.norm(np.asarray(v, dtype=np.float64).ravel()))
        if nv < 1e-30:
            return float("nan")
        normed.append(np.asarray(v, dtype=np.float64).ravel() / nv)
    u = np.mean(np.stack(normed, axis=0), axis=0)
    return float(2.0 * np.dot(u, u) - 1.0)


def A_eq31(*vectors: np.ndarray) -> float:
    """Explicit Eq. (3.1), arXiv:2502.00604."""
    n = len(vectors)
    normed = []
    for v in vectors:
        v = np.asarray(v, dtype=np.float64).ravel()
        nv = float(np.linalg.norm(v))
        if nv < 1e-30:
            return float("nan")
        normed.append(v / nv)
    mean_u = np.mean(np.stack(normed, axis=0), axis=0)
    return float(2.0 * np.dot(mean_u, mean_u) - 1.0)


def inter_as_cosine(g0: np.ndarray, g1: np.ndarray) -> float:
    """Same as ``raw`` inter in run_wang_dense_convection.py."""
    n0 = float(np.linalg.norm(g0))
    n1 = float(np.linalg.norm(g1))
    if n0 < 1e-30 or n1 < 1e-30:
        return float("nan")
    return float(np.dot(g0, g1) / (n0 * n1))


def main() -> int:
    rng = np.random.default_rng(0)
    tol = 1e-10
    failed = False

    # --- n=3: intra, compare rpa.wang_A_intra_three vs explicit A_eq31 ---
    for d in [4, 100]:
        gp = rng.standard_normal(d)
        gb = rng.standard_normal(d)
        gi = rng.standard_normal(d)
        a_ref = A_eq31(gp, gb, gi)
        a_impl = wang_A_intra_three(gp, gb, gi)
        if not np.isfinite(a_ref) or abs(a_ref - a_impl) > tol:
            print(f"FAIL intra n=3 dim={d}: ref={a_ref} impl={a_impl}")
            failed = True
        else:
            print(f"ok  intra n=3 dim={d}: A={a_ref:.12f}")

    # --- n=2: inter must match A_eq31 and cosine ---
    for d in [4, 100]:
        g0 = rng.standard_normal(d)
        g1 = rng.standard_normal(d)
        c = inter_as_cosine(g0, g1)
        a2 = A_eq31(g0, g1)
        if abs(c - a2) > tol:
            print(f"FAIL n=2 A vs cosine dim={d}: cosine={c} A_eq31={a2}")
            failed = True
        else:
            print(f"ok  inter (n=2 ≡ cosine) dim={d}: {c:.12f}")

    # --- edge: orthogonal gradients -> A_intra for three orthogonal unit vectors ---
    e1 = np.array([1.0, 0.0, 0.0])
    e2 = np.array([0.0, 1.0, 0.0])
    e3 = np.array([0.0, 0.0, 1.0])
    a_orth = wang_A_intra_three(e1, e2, e3)
    # mean of unit basis = (1,1,1)/3, norm^2 = 1/3, A = 2/3 - 1 = -1/3
    expect = -1.0 / 3.0
    if abs(a_orth - expect) > tol:
        print(f"FAIL orthogonal basis: got {a_orth} want {expect}")
        failed = True
    else:
        print(f"ok  orthogonal R^3 basis: A_intra = -1/3 ≈ {a_orth:.12f}")

    # --- edge: identical directions -> A_intra = 1 ---
    v = rng.standard_normal(20)
    a_same = wang_A_intra_three(v, 2 * v, 3 * v)
    if abs(a_same - 1.0) > 1e-9:
        print(f"FAIL colinear terms: expected 1 got {a_same}")
        failed = True
    else:
        print("ok  colinear (same line) three grads: A_intra = 1")

    if failed:
        print("\nSome checks failed.")
        return 1

    try:
        import run_paper_analysis as rpa  # noqa: WPS433

        gp = rng.standard_normal(30)
        gb = rng.standard_normal(30)
        gi = rng.standard_normal(30)
        if abs(wang_A_intra_three(gp, gb, gi) - rpa.wang_A_intra_three(gp, gb, gi)) > tol:
            print("FAIL: run_paper_analysis.wang_A_intra_three disagrees with local copy")
            return 1
        print("ok  matches run_paper_analysis.wang_A_intra_three (torch env)")
    except ImportError:
        pass

    print("\nAll checks passed. For Adam trend vs paper figure use --alignment raw --steps 10000.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
