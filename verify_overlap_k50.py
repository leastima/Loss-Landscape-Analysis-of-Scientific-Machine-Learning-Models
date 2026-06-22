"""
Re-verify ov_mean / ov_min for the most interesting cases (rho=6,8,10)
using the original k=50, to confirm exact reproducibility.
"""

import os, sys, json
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(__file__))
os.environ["WANDB_MODE"] = "offline"

from src.train_utils import (
    set_random_seed, get_pde, get_data, predict,
    l2_relative_error, get_ref_solutions,
)
from src.models import PINN
from src.hessian_analysis import compute_all_components, compute_cross_overlap_matrix

DEVICE   = "cpu"
N_X, N_T = 257, 101
NUM_RES  = 5000
HESS_K   = 50    # same as original experiment
SEED     = 0
OUT_BASE = "output/reaction_lbfgs_alm"

# Focus on the high-rho cases where the pattern is most important
VERIFY_CASES = [
    ("lbfgs",     6.0, "reaction_rho_6.0_nf5000_w64_d4_seed0", "checkpoint_lbfgs.pt"),
    ("lbfgs_alm", 6.0, "reaction_rho_6.0_nf5000_w64_d4_seed0", "checkpoint_lbfgs_alm.pt"),
    ("cl",        6.0, "reaction_cl_rho2to10_nf5000_w64_d4_seed0", "checkpoint_cl_rho_6.pt"),
    ("lbfgs",     8.0, "reaction_rho_8.0_nf5000_w64_d4_seed0", "checkpoint_lbfgs.pt"),
    ("lbfgs_alm", 8.0, "reaction_rho_8.0_nf5000_w64_d4_seed0", "checkpoint_lbfgs_alm.pt"),
    ("cl",        8.0, "reaction_cl_rho2to10_nf5000_w64_d4_seed0", "checkpoint_cl_rho_8.pt"),
    ("lbfgs",    10.0, "reaction_rho_10.0_nf5000_w64_d4_seed0", "checkpoint_lbfgs.pt"),
    ("lbfgs_alm",10.0, "reaction_rho_10.0_nf5000_w64_d4_seed0", "checkpoint_lbfgs_alm.pt"),
    ("cl",       10.0, "reaction_cl_rho2to10_nf5000_w64_d4_seed0", "checkpoint_cl_rho_10.pt"),
]

with open(os.path.join(OUT_BASE, "summary_all.json")) as f:
    truth = json.load(f)["runs"]

gt = {}
for r in truth:
    if r.get("kind") == "curriculum":
        for ckpt in r["checkpoints"]:
            gt[("cl", float(ckpt["stage_rho"]))] = ckpt
    else:
        gt[("lbfgs",     float(r["rho"]))] = r["lbfgs"]
        gt[("lbfgs_alm", float(r["rho"]))] = r["lbfgs_alm"]

def make_data(rho):
    set_random_seed(SEED)
    x_range, t_range, loss_func, pde_coefs, _ = get_pde(
        "reaction", json.dumps({"rho": rho}), "mse")
    x, t, dp = get_data(x_range, t_range, N_X, N_T,
                        random=True, num_res_samples=NUM_RES, device=DEVICE)
    return x, t, dp, loss_func, pde_coefs, x_range, t_range

print(f"Verifying {len(VERIFY_CASES)} cases with k={HESS_K} …\n")
print(f"{'Case':<22} {'orig ov_mean':>12} {'new ov_mean':>12} {'|Δ|':>8}  "
      f"{'orig ov_min':>12} {'new ov_min':>12} {'|Δ|':>8}")
print("─" * 95)

for tag, rho, subdir, ckpt_file in VERIFY_CASES:
    x, t, dp, loss_func, pde_coefs, x_range, t_range = make_data(rho)

    model = PINN(in_dim=2, hidden_dim=64, out_dim=1, num_layer=4).to(DEVICE)
    model.load_state_dict(torch.load(
        os.path.join(OUT_BASE, subdir, ckpt_file), map_location=DEVICE))
    model.eval()

    print(f"  computing k={HESS_K} eigenvectors for {tag} ρ={rho} …", flush=True)
    comp = compute_all_components(model, predict, loss_func, x, t, HESS_K, device=DEVICE)
    mat  = compute_cross_overlap_matrix(comp)
    names = ["total", "res", "bc", "ic"]
    pairs = [(i, j) for i in range(4) for j in range(i+1, 4)]
    vals  = [mat[i, j] for i, j in pairs]
    ov_mean_new = float(np.mean(vals))
    ov_min_new  = float(np.min(vals))

    g = gt.get((tag, rho), {})
    ov_mean_orig = g.get("ov_mean", float("nan"))
    ov_min_orig  = g.get("ov_min",  float("nan"))

    label = f"{tag:<12} ρ={int(rho)}"
    dm = abs(ov_mean_new - ov_mean_orig)
    di = abs(ov_min_new  - ov_min_orig)
    fm = "OK " if dm < 1e-3 else "DIFF"
    fi = "OK " if di < 1e-3 else "DIFF"
    print(f"{label:<22} {ov_mean_orig:>12.6f} {ov_mean_new:>12.6f} {dm:>7.2e}{fm}  "
          f"{ov_min_orig:>12.6f} {ov_min_new:>12.6f} {di:>7.2e}{fi}")

print("\nDone.")
