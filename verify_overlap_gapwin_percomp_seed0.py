#!/usr/bin/env python3
"""
gap-window k, but computed PER COMPONENT (like ZD's per-component k).

Pipeline:
  1. For each of {total, pde, bc, ic}:
       - SLQ density on that component's Hessian — 10 runs × 100 iter
       - find_gap(eps=1e-10, min_width=1.0) → lam_right_comp
       - k_comp = round(P × mean_weight_above_gap)   (fallback: 1)
  2. Eigenvectors — power iteration with k_comp for each component
  3. Overlap      — (1/min(k_i,k_j)) ||V_i^T V_j||_F^2 per pair

Compare with ZD results to isolate effect of k-selection method from
eigenvector solver.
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
from src.pyhessian import hessian as PyHessian
from src.hessian_analysis import (
    LOSS_COMP_NAMES, LOSS_COMPS,
    _eigvecs_to_matrix, _renorm_columns, _orthonormalize_columns,
    subspace_overlap,
)
# find_gap and generate_density (wide/narrow sigma) from plot_hessian_spectra
from plot_hessian_spectra import generate_density as gen_dens_wide, SIGMA_SQ, find_gap

# ── Constants (match recompute_hessian_worker.py) ────────────────────────────

DEVICE    = "cpu"
SLQ_RUNS  = 10
SLQ_ITER  = 100
EPS_GAP   = 1e-10
MIN_WIDTH = 1.0

N_X, N_T = 257, 101
NUM_RES  = 5000
OUT_BASE = "output/reaction_lbfgs_alm"
RHO_LIST = [2.0, 4.0, 6.0, 8.0, 10.0]

# PINN param count: 3w + (d-2)*w*(w+1) + (w+1) for w=64, d=4
W, D = 64, 4
N_PARAMS = 3 * W + (D - 2) * W * (W + 1) + (W + 1)   # = 8577

# ── Load ground truth (ZD results from summary_all.json) ─────────────────────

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

# ── Helpers ───────────────────────────────────────────────────────────────────

def load_model(path: str) -> PINN:
    m = PINN(in_dim=2, hidden_dim=W, out_dim=1, num_layer=D).to(DEVICE)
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

COMP_LOSS_KEY = {"total": None, "pde": "res", "bc": "bc", "ic": "ic"}
OV_PAIRS = [(a, b) for i, a in enumerate(["total","pde","bc","ic"])
                   for b in ["total","pde","bc","ic"][i+1:]]

# ── Core: gap-window k per component ─────────────────────────────────────────

def compute_gapwin_percomp_overlap(model, x, t, loss_func, label="") -> dict:
    t0 = time.time()
    k_comp   = {}   # per-component k
    lam_comp = {}   # per-component lam_right
    eigvecs  = {}   # (P, k) per component

    for comp in ["total", "pde", "bc", "ic"]:
        # ── SLQ density on this component's Hessian ───────────────────────────
        print(f"  {label}{comp}: SLQ ({SLQ_RUNS}×{SLQ_ITER}) …", flush=True)
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        hess = PyHessian(model, predict, loss_func,
                         data=((xr, x[1], x[2], x[3]),
                               (tr, t[1], t[2], t[3])),
                         device=DEVICE,
                         loss_comp=COMP_LOSS_KEY[comp])
        de, dw = hess.density(num_run=SLQ_RUNS, num_iter=SLQ_ITER)
        ef = np.concatenate([np.asarray(r).flatten() for r in de]).real
        wf = np.concatenate([np.asarray(r).flatten() for r in dw]).real
        ne = ef.size // SLQ_RUNS
        ev_slq = ef.reshape(SLQ_RUNS, ne)
        wt_slq = wf.reshape(SLQ_RUNS, ne)
        del hess; model.zero_grad()

        # ── gap-window k ──────────────────────────────────────────────────────
        d_wide, g_wide = gen_dens_wide(ev_slq, wt_slq, sigma_squared=SIGMA_SQ)
        _, lam_right = find_gap(d_wide, g_wide, eps_ratio=EPS_GAP, min_width=MIN_WIDTH)
        if np.isnan(lam_right):
            k = 1
        else:
            mean_w = float(np.mean([wt_slq[i][ev_slq[i] > lam_right].sum()
                                    for i in range(SLQ_RUNS)]))
            k = max(1, int(round(N_PARAMS * mean_w)))
        k_comp[comp]   = k
        lam_comp[comp] = float(lam_right)
        print(f"  {label}{comp}: lam_right={lam_right:.3g}  k={k}", flush=True)

        # ── power iteration eigenvectors ──────────────────────────────────────
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        hess2 = PyHessian(model, predict, loss_func,
                          data=((xr, x[1], x[2], x[3]),
                                (tr, t[1], t[2], t[3])),
                          device=DEVICE,
                          loss_comp=COMP_LOSS_KEY[comp])
        _, evecs, _ = hess2.eigenvalues(top_n=k)
        del hess2; model.zero_grad()

        V = _eigvecs_to_matrix(evecs)
        V = _renorm_columns(V)
        V = _orthonormalize_columns(V)
        eigvecs[comp] = V

    # ── pairwise overlap ──────────────────────────────────────────────────────
    flat = {f"k_{c}": k_comp[c] for c in k_comp}
    flat["hess_wall_s"] = time.time() - t0
    ov_vals = []
    for a, b in OV_PAIRS:
        kp = min(k_comp[a], k_comp[b])
        V1, V2 = eigvecs[a][:, :kp], eigvecs[b][:, :kp]
        ov = float(subspace_overlap(V1, V2))
        flat[f"ov_{a}_{b}"] = ov
        if np.isfinite(ov):
            ov_vals.append(ov)

    arr = np.array(ov_vals)
    flat["ov_mean"] = float(np.mean(arr)) if len(arr) else float("nan")
    flat["ov_max"]  = float(np.max(arr))  if len(arr) else float("nan")
    flat["ov_min"]  = float(np.min(arr))  if len(arr) else float("nan")
    flat["k_new"]   = k_comp  # for display
    return flat

# ── Print comparison ──────────────────────────────────────────────────────────

def compare(label: str, key: tuple, new: dict):
    g = gt.get(key, {})
    print(f"\n  {'─'*60}")
    print(f"  {label}  [k_new={new.get('k_new','?')}  lam_right={new.get('lam_right', float('nan')):.3g}]")
    print(f"  {'─'*60}")
    for metric in ["ov_mean", "ov_min", "ov_total_pde", "ov_total_bc",
                   "ov_total_ic", "ov_pde_bc", "ov_pde_ic", "ov_bc_ic", "test_l2re"]:
        orig   = g.get(metric, float("nan"))
        recomp = new.get(metric, float("nan"))
        diff   = abs(recomp - orig) if (np.isfinite(orig) and np.isfinite(recomp)) else float("nan")
        print(f"  {metric:<16} orig={orig:>10.6f}  new={recomp:>10.6f}  |Δ|={diff:>8.2e}")

# ── Main ──────────────────────────────────────────────────────────────────────

TEST_CASES = [
    (6.0,  "lbfgs_alm", "checkpoint_lbfgs_alm.pt"),
    (8.0,  "lbfgs_alm", "checkpoint_lbfgs_alm.pt"),
    (10.0, "lbfgs_alm", "checkpoint_lbfgs_alm.pt"),
    # control group
    (2.0,  "lbfgs_alm", "checkpoint_lbfgs_alm.pt"),
    (4.0,  "lbfgs_alm", "checkpoint_lbfgs_alm.pt"),
    (6.0,  "lbfgs",     "checkpoint_lbfgs.pt"),
    (10.0, "lbfgs",     "checkpoint_lbfgs.pt"),
]

records = []
for rho, tag, ckpt_name in TEST_CASES:
    rho_d = os.path.join(OUT_BASE, f"reaction_rho_{rho}_nf5000_w64_d4_seed0")
    x, t, dp, loss_func, pde_coefs, x_range, t_range = make_data(rho)
    print(f"\n{'='*64}", flush=True)
    print(f"[ρ={rho}  {tag}]", flush=True)
    model = load_model(os.path.join(rho_d, ckpt_name))
    ov = compute_gapwin_percomp_overlap(model, x, t, loss_func,
                                        label=f"ρ={rho} {tag} ")
    ov["test_l2re"] = eval_test_l2re(model, pde_coefs, x_range, t_range)
    compare(f"ρ={rho}  {tag}", (tag, rho), ov)
    records.append({"tag": tag, "rho": rho, **ov})

# ── Summary ───────────────────────────────────────────────────────────────────

print("\n\n" + "="*100)
print("SUMMARY — gap-window k PER COMPONENT vs ZD original")
print("="*100)
print(f"\n{'ρ':>4}  {'Method':<12}  {'k(tot/pde/bc/ic)':>18}  "
      f"{'ov_mean orig→new':>24}  {'ov_min orig→new':>22}")
print("-"*100)
for r in records:
    key = (r["tag"], r["rho"])
    g   = gt.get(key, {})
    lbl = {"lbfgs": "LBFGS", "lbfgs_alm": "LBFGS+ALM"}[r["tag"]]
    rho_col = str(int(r["rho"])) if r["tag"] == "lbfgs" else ""
    kd = r["k_new"]
    k_str = f"{kd['total']}/{kd['pde']}/{kd['bc']}/{kd['ic']}"
    print(f"{rho_col:>4}  {lbl:<12}  {k_str:>18}  "
          f"{g.get('ov_mean', float('nan')):>10.4f} → {r['ov_mean']:>10.4f}   "
          f"{g.get('ov_min',  float('nan')):>9.6f} → {r['ov_min']:>9.6f}")

print("\nDone.")
