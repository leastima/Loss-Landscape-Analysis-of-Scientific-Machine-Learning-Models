#!/usr/bin/env python3
"""
Variant of verify_overlap_zd_seed0.py that uses POWER ITERATION
(hessian.eigenvalues, from recompute_hessian_worker.py convention)
instead of Lanczos (topk_eigenpairs) for eigenvector computation.

k selection: still ZD (pick_k_zd), per component.
Eigenvectors: h.eigenvalues(top_n=k) → _renorm → QR (hessian_analysis style).
Overlap formula: same (1/k_pair)||Q1^T Q2||_F^2.

Goal: check whether ov_min still approaches 0 for LBFGS+ALM at high rho.
"""

import json, os, sys, time
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
os.environ["WANDB_MODE"] = "offline"

from src.models import PINN
from src.train_utils import (
    set_random_seed, get_pde, get_data, predict,
    l2_relative_error, get_ref_solutions,
)
from src.pyhessian import hessian as hessian_cls
from src.pick_k import pick_k_zd
from src.hessian_analysis import (
    _eigvecs_to_matrix, _renorm_columns, _orthonormalize_columns,
)

# ── Constants from original run_conv_d4_train_overlap_curve.py ───────────────

DEVICE       = "cpu"
TOP_K_MAX    = 100
LANCZOS_ITER = 160
SLQ_ITER     = 100
SLQ_RUNS     = 1
ZD_EPS       = 1e-10

COMPS         = ["total", "pde", "bc", "ic"]
COMP_LOSS_KEY = {"total": None, "pde": "res", "bc": "bc", "ic": "ic"}
OVERLAP_PAIRS = [(a, b) for i, a in enumerate(COMPS) for b in COMPS[i+1:]]

N_X, N_T  = 257, 101
NUM_RES   = 5000
OUT_BASE  = "output/reaction_lbfgs_alm"
RHO_LIST  = [2.0, 4.0, 6.0, 8.0, 10.0]

# ── Load ground truth ─────────────────────────────────────────────────────────

with open(os.path.join(OUT_BASE, "summary_all.json")) as f:
    _truth = json.load(f)["runs"]

gt = {}
for r in _truth:
    if r.get("kind") == "curriculum":
        for c in r["checkpoints"]:
            gt[("cl", float(c["stage_rho"]))] = c
    else:
        gt[("lbfgs",     float(r["rho"]))] = r["lbfgs"]
        gt[("lbfgs_alm", float(r["rho"]))] = r["lbfgs_alm"]

# ── Core: ZD overlap (mirrors original _hessian_bundle) ─────────────────────

def subspace_overlap(Q1: np.ndarray, Q2: np.ndarray, k: int) -> float:
    if k <= 0 or Q1.shape[1] == 0 or Q2.shape[1] == 0:
        return float("nan")
    k1, k2 = min(k, Q1.shape[1]), min(k, Q2.shape[1])
    kp = min(k1, k2)
    if kp == 0:
        return float("nan")
    A = Q1[:, :kp].astype(np.float64).T @ Q2[:, :kp].astype(np.float64)
    A = np.nan_to_num(A, nan=0., posinf=0., neginf=0.)
    return float(np.clip(np.sum(A**2) / kp, 0., 1.))

def compute_poweriter_overlap(model, x, t, loss_func) -> dict:
    """
    Same as compute_zd_overlap but uses power iteration (h.eigenvalues)
    instead of Lanczos (topk_eigenpairs) for eigenvector computation.

    k is still selected via ZD (first zero-density crossing).
    Eigenvectors are computed via pyhessian.eigenvalues(top_n=k) →
    _eigvecs_to_matrix → _renorm_columns → _orthonormalize_columns (QR).
    """
    # ── Step 1: determine k via ZD (same as original) ────────────────────────
    k_zd = {}
    t0 = time.time()

    for comp in COMPS:
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        xf = (xr, x[1], x[2], x[3])
        tf = (tr, t[1], t[2], t[3])

        h = hessian_cls(model, predict, loss_func, data=(xf, tf),
                        device=DEVICE, loss_comp=COMP_LOSS_KEY[comp])

        seed_val = 0 * 7919 + hash(comp) % 997
        torch.manual_seed(seed_val)
        np.random.seed(seed_val % (2**31))

        out = pick_k_zd(h, top_k_max=TOP_K_MAX, eps_ratio=ZD_EPS,
                        lanczos_iter=LANCZOS_ITER,
                        slq_iter=SLQ_ITER, slq_runs=SLQ_RUNS,
                        reorth="cgs2", final_qr=True)
        k_zd[comp] = int(out["k"])
        print(f"    {comp}: k_zd={k_zd[comp]}", flush=True)

    # ── Step 2: compute eigenvectors via POWER ITERATION ─────────────────────
    eigvecs_qi = {}   # (P, k) orthonormal columns

    for comp in COMPS:
        k = k_zd[comp]
        if k == 0:
            eigvecs_qi[comp] = np.zeros((1, 0))   # empty placeholder
            continue

        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        xf = (xr, x[1], x[2], x[3])
        tf = (tr, t[1], t[2], t[3])

        h = hessian_cls(model, predict, loss_func, data=(xf, tf),
                        device=DEVICE, loss_comp=COMP_LOSS_KEY[comp])

        # power iteration (recompute_hessian_worker convention)
        _, eigenvectors, _ = h.eigenvalues(top_n=k)

        # convert list-of-k → (P, k) matrix, renorm, QR  (hessian_analysis style)
        V = _eigvecs_to_matrix(eigenvectors)          # (P, k)
        V = _renorm_columns(V)
        V = _orthonormalize_columns(V)                # QR → orthonormal columns
        eigvecs_qi[comp] = V
        print(f"    {comp}: power-iter eigvecs shape={V.shape}", flush=True)

    # ── Step 3: overlap (same formula as original) ───────────────────────────
    flat = {f"k_zd_{c}": k_zd[c] for c in COMPS}
    flat["hess_wall_s"] = time.time() - t0

    ov_vals = []
    for a, b in OVERLAP_PAIRS:
        kp = min(k_zd[a], k_zd[b])
        ov = subspace_overlap(eigvecs_qi[a], eigvecs_qi[b], kp)
        flat[f"ov_{a}_{b}"] = ov
        flat[f"kpair_{a}_{b}"] = float(kp)
        if np.isfinite(ov):
            ov_vals.append(ov)

    arr = np.array(ov_vals)
    flat["ov_mean"] = float(np.mean(arr)) if len(arr) else float("nan")
    flat["ov_max"]  = float(np.max(arr))  if len(arr) else float("nan")
    flat["ov_min"]  = float(np.min(arr))  if len(arr) else float("nan")
    return flat

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model(path: str) -> PINN:
    m = PINN(in_dim=2, hidden_dim=64, out_dim=1, num_layer=4).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    m.eval()
    return m

def make_data(rho: float):
    set_random_seed(0)
    x_range, t_range, loss_func, pde_coefs, _ = get_pde(
        "reaction", json.dumps({"rho": rho}), "mse")
    x, t, dp = get_data(x_range, t_range, N_X, N_T,
                        random=True, num_res_samples=NUM_RES, device=DEVICE)
    return x, t, dp, loss_func, pde_coefs, x_range, t_range

def eval_test_l2re(model, pde_coefs, x_range, t_range):
    n_x_test = int((N_X - 1) / 2) + 1
    x_test, t_test, dp_test = get_data(x_range, t_range, n_x_test, N_T,
                                        random=False, device=DEVICE)
    with torch.no_grad():
        pred = torch.vstack(predict(x_test, t_test, model)).cpu().numpy()
    ref = get_ref_solutions("reaction", pde_coefs, x_test, t_test, dp_test)
    return float(l2_relative_error(pred, ref))

def compare(label: str, key: tuple, new: dict):
    g = gt.get(key, {})
    print(f"\n  {'─'*56}")
    print(f"  {label}")
    print(f"  {'─'*56}")
    metrics = {
        "ov_mean":      ("ov_mean",      1e-3),
        "ov_min":       ("ov_min",       1e-2),
        "ov_total_pde": ("ov_total_pde", 1e-2),
        "ov_total_bc":  ("ov_total_bc",  1e-2),
        "ov_total_ic":  ("ov_total_ic",  1e-2),
        "ov_pde_bc":    ("ov_pde_bc",    1e-2),
        "ov_pde_ic":    ("ov_pde_ic",    1e-2),
        "ov_bc_ic":     ("ov_bc_ic",     1e-2),
        "test_l2re":    ("test_l2re",    1e-6),
    }
    for label_m, (key_m, tol) in metrics.items():
        orig = g.get(key_m, float("nan"))
        recomp = new.get(key_m, float("nan"))
        diff = abs(recomp - orig) if (np.isfinite(orig) and np.isfinite(recomp)) else float("nan")
        flag = "OK " if (np.isfinite(diff) and diff < tol) else "DIFF"
        print(f"  {label_m:<16} orig={orig:>10.6f}  new={recomp:>10.6f}  |Δ|={diff:>8.2e}  {flag}")

# ── Main ──────────────────────────────────────────────────────────────────────

# Only test LBFGS+ALM at rho >= 6 (where ov_min → 0 is the key claim)
TEST_CASES = [
    (6.0,  "lbfgs_alm", "checkpoint_lbfgs_alm.pt"),
    (8.0,  "lbfgs_alm", "checkpoint_lbfgs_alm.pt"),
    (10.0, "lbfgs_alm", "checkpoint_lbfgs_alm.pt"),
    # control: LBFGS at high rho (should stay high)
    (6.0,  "lbfgs",     "checkpoint_lbfgs.pt"),
    (10.0, "lbfgs",     "checkpoint_lbfgs.pt"),
]

records = []
for rho, tag, ckpt_name in TEST_CASES:
    rho_dir = os.path.join(OUT_BASE, f"reaction_rho_{rho}_nf5000_w64_d4_seed0")
    x, t, dp, loss_func, pde_coefs, x_range, t_range = make_data(rho)
    print(f"\n[ρ={rho}  {tag}]  loading {ckpt_name} …", flush=True)
    model = load_model(os.path.join(rho_dir, ckpt_name))
    ov = compute_poweriter_overlap(model, x, t, loss_func)
    ov["test_l2re"] = eval_test_l2re(model, pde_coefs, x_range, t_range)
    compare(f"ρ={rho}  {tag}", (tag, rho), ov)
    records.append({"tag": tag, "rho": rho, **ov})

# ── Summary table ─────────────────────────────────────────────────────────────

print("\n\n" + "="*80)
print("SUMMARY — seed-0 recomputed (ZD) vs original")
print("="*80)
print(f"\n{'ρ':>4}  {'Method':<12}  {'test L²RE orig→new':>24}  "
      f"{'ov_mean orig→new':>22}  {'ov_min orig→new':>22}")
print("-"*88)

for r in records:
    key = (r["tag"], r["rho"])
    g = gt.get(key, {})
    label = {"lbfgs": "LBFGS", "lbfgs_alm": "LBFGS+ALM", "cl": "CL"}[r["tag"]]
    rho_col = str(int(r["rho"])) if r["tag"] == "lbfgs" else ""
    print(f"{rho_col:>4}  {label:<12}  "
          f"{g.get('test_l2re', float('nan')):>10.4f} → {r['test_l2re']:>10.4f}   "
          f"{g.get('ov_mean', float('nan')):>9.4f} → {r['ov_mean']:>9.4f}   "
          f"{g.get('ov_min', float('nan')):>9.4f} → {r['ov_min']:>9.4f}")

print("\nDone.")
