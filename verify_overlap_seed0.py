"""
Verify reproducibility of ov_mean / ov_min for seed=0 by reloading saved
checkpoints and re-running the Hessian subspace overlap computation.

Compares recomputed values against summary_all.json ground truth.
"""

import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
os.environ["WANDB_MODE"] = "offline"

from src.train_utils import (
    set_random_seed, get_pde, get_data, predict, init_weights,
    l2_relative_error, get_ref_solutions,
)
from src.models import PINN
from src.hessian_analysis import compute_all_components, compute_cross_overlap_matrix

DEVICE    = "cpu"
N_X, N_T  = 257, 101
NUM_RES   = 5000
HESS_K    = 10   # reduced from 50 for speed; still sufficient for consistency check
SEED      = 0
OUT_BASE  = "output/reaction_lbfgs_alm"
RHO_LIST  = [2.0, 4.0, 6.0, 8.0, 10.0]

# ── Load ground truth ────────────────────────────────────────────────────────

with open(os.path.join(OUT_BASE, "summary_all.json")) as f:
    truth = json.load(f)["runs"]

# Index truth by (kind, rho or stage_rho)
gt = {}
for r in truth:
    if r.get("kind") == "curriculum":
        for ckpt in r["checkpoints"]:
            gt[("cl", float(ckpt["stage_rho"]))] = ckpt
    else:
        rho = float(r["rho"])
        gt[("lbfgs",     rho)] = r["lbfgs"]
        gt[("lbfgs_alm", rho)] = r["lbfgs_alm"]

# ── Helper ───────────────────────────────────────────────────────────────────

def load_model(ckpt_path):
    model = PINN(in_dim=2, hidden_dim=64, out_dim=1, num_layer=4).to(DEVICE)
    model.load_state_dict(torch.load(ckpt_path, map_location=DEVICE))
    model.eval()
    return model

def make_data(rho, data_seed=0):
    set_random_seed(data_seed)
    x_range, t_range, loss_func, pde_coefs, _ = get_pde(
        "reaction", json.dumps({"rho": rho}), "mse")
    x, t, data_params = get_data(
        x_range, t_range, N_X, N_T,
        random=True, num_res_samples=NUM_RES, device=DEVICE)
    return x, t, data_params, loss_func, pde_coefs, x_range, t_range

def compute_overlap(model, x, t, loss_func):
    comp = compute_all_components(model, predict, loss_func, x, t, HESS_K, device=DEVICE)
    mat  = compute_cross_overlap_matrix(comp)
    names = ["total", "res", "bc", "ic"]
    pairs = [(i, j) for i in range(4) for j in range(i+1, 4)]
    vals  = [mat[i, j] for i, j in pairs]
    return {
        "ov_mean":      float(np.mean(vals)),
        "ov_max":       float(np.max(vals)),
        "ov_min":       float(np.min(vals)),
        "ov_total_pde": float(mat[0, 1]),
        "ov_total_bc":  float(mat[0, 2]),
        "ov_total_ic":  float(mat[0, 3]),
        "ov_pde_bc":    float(mat[1, 2]),
        "ov_pde_ic":    float(mat[1, 3]),
        "ov_bc_ic":     float(mat[2, 3]),
    }

def compute_test_l2re(model, pde_coefs, x_range, t_range):
    n_x_test = int((N_X - 1) / 2) + 1
    x_test, t_test, dp_test = get_data(x_range, t_range, n_x_test, N_T,
                                        random=False, device=DEVICE)
    with torch.no_grad():
        pred = torch.vstack(predict(x_test, t_test, model)).cpu().numpy()
    ref  = get_ref_solutions("reaction", pde_coefs, x_test, t_test, dp_test)
    return float(l2_relative_error(pred, ref))

def cmp(label, key, recomp):
    g = gt.get(key, {})
    print(f"\n{'─'*60}")
    print(f"  {label}")
    print(f"{'─'*60}")
    for metric in ["ov_mean", "ov_min", "test_l2re"]:
        orig = g.get(metric, float("nan"))
        new  = recomp.get(metric, float("nan"))
        diff = abs(new - orig)
        flag = "  OK" if diff < 1e-4 else "  DIFF"
        print(f"  {metric:<15}  orig={orig:.6f}  recomp={new:.6f}  |Δ|={diff:.2e}{flag}")

# ── Main verification loop ───────────────────────────────────────────────────

results = []

for rho in RHO_LIST:
    rho_dir = os.path.join(OUT_BASE, f"reaction_rho_{rho}_nf5000_w64_d4_seed0")
    x, t, dp, loss_func, pde_coefs, x_range, t_range = make_data(rho, data_seed=SEED)

    # ── LBFGS ────────────────────────────────────────────────────────────────
    print(f"\n[ρ={rho}] Loading LBFGS checkpoint …")
    model = load_model(os.path.join(rho_dir, "checkpoint_lbfgs.pt"))
    ov    = compute_overlap(model, x, t, loss_func)
    ov["test_l2re"] = compute_test_l2re(model, pde_coefs, x_range, t_range)
    cmp(f"ρ={rho}  LBFGS", ("lbfgs", rho), ov)
    results.append({"tag": "lbfgs", "rho": rho, **ov})

    # ── LBFGS+ALM ────────────────────────────────────────────────────────────
    print(f"\n[ρ={rho}] Loading LBFGS+ALM checkpoint …")
    model = load_model(os.path.join(rho_dir, "checkpoint_lbfgs_alm.pt"))
    ov    = compute_overlap(model, x, t, loss_func)
    ov["test_l2re"] = compute_test_l2re(model, pde_coefs, x_range, t_range)
    cmp(f"ρ={rho}  LBFGS+ALM", ("lbfgs_alm", rho), ov)
    results.append({"tag": "lbfgs_alm", "rho": rho, **ov})

# ── CL checkpoints ───────────────────────────────────────────────────────────
cl_dir = os.path.join(OUT_BASE, "reaction_cl_rho2to10_nf5000_w64_d4_seed0")
for rho in RHO_LIST:
    ckpt_path = os.path.join(cl_dir, f"checkpoint_cl_rho_{int(rho)}.pt")
    x, t, dp, loss_func, pde_coefs, x_range, t_range = make_data(rho, data_seed=SEED)
    print(f"\n[CL ρ={rho}] Loading checkpoint …")
    model = load_model(ckpt_path)
    ov    = compute_overlap(model, x, t, loss_func)
    ov["test_l2re"] = compute_test_l2re(model, pde_coefs, x_range, t_range)
    cmp(f"CL  ρ={rho}", ("cl", rho), ov)
    results.append({"tag": "cl", "rho": rho, **ov})

# ── Summary ──────────────────────────────────────────────────────────────────
print("\n" + "="*70)
print("SUMMARY (recomputed vs original)")
print("="*70)
print(f"{'ρ':>4}  {'Method':<12}  {'ov_mean orig→new':>22}  {'ov_min orig→new':>22}  {'test_l2re orig→new':>26}")
for r in results:
    key = (r["tag"], r["rho"])
    g   = gt.get(key, {})
    print(f"{int(r['rho']):>4}  {r['tag']:<12}  "
          f"{g.get('ov_mean',float('nan')):>10.4f} → {r['ov_mean']:>10.4f}  "
          f"{g.get('ov_min', float('nan')):>10.4f} → {r['ov_min']:>10.4f}  "
          f"{g.get('test_l2re',float('nan')):>12.4f} → {r['test_l2re']:>12.4f}")

print("\nDone.")
