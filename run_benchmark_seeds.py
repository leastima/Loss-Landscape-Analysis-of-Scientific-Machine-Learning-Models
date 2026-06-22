"""
Benchmark script: reproduce reaction PDE table for seeds 1 & 2 (CPU, 6 parallel workers).

Outputs:
  output/reaction_lbfgs_alm/summary_seed1.json
  output/reaction_lbfgs_alm/summary_seed2.json

Each JSON matches the schema of summary_all.json (seed 0).
"""

import os, sys, json, time, copy, itertools
import numpy as np
import torch
import torch.nn as nn
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(__file__))
os.environ["WANDB_MODE"] = "offline"

from src.train_utils import (
    set_random_seed, get_pde, get_data, predict,
    init_weights, alm, l2_relative_error, get_ref_solutions,
)
from src.models import PINN
from src.hessian_analysis import (
    compute_all_components, compute_cross_overlap_matrix, subspace_overlap,
)

# ── Config (mirrors seed-0 experiment) ───────────────────────────────────────

N_X, N_T         = 257, 101
NUM_RES          = 5000
HIDDEN_DIM       = 64
NUM_LAYER        = 4
LBFGS_EPOCHS     = 1000
ALM_ITER         = 50
ALM_L            = 1000
ALM_BETA         = 1.2
ALM_HC           = 0b11110        # BC+IC hard constraints, PDE soft
HESS_TOP_K       = 50
DEVICE           = "cpu"

RHO_LIST         = [2.0, 4.0, 6.0, 8.0, 10.0]
SEEDS            = [1, 2]
OUT_DIR          = "output/reaction_lbfgs_alm"

# ── Helpers ───────────────────────────────────────────────────────────────────

def make_model(seed):
    set_random_seed(seed)
    model = PINN(in_dim=2, hidden_dim=HIDDEN_DIM, out_dim=1, num_layer=NUM_LAYER)
    model.apply(init_weights)
    return model.to(DEVICE)


def make_data(rho, data_seed):
    set_random_seed(data_seed)
    x_range, t_range, loss_func, pde_coefs, loss_func_list = get_pde(
        "reaction", json.dumps({"rho": rho}), "mse")
    x, t, data_params = get_data(
        x_range, t_range, N_X, N_T,
        random=True, num_res_samples=NUM_RES, device=DEVICE)
    return x, t, data_params, loss_func, loss_func_list, pde_coefs, x_range, t_range


def lbfgs_train(model, x, t, loss_func):
    opt = torch.optim.LBFGS(
        model.parameters(), lr=1.0,
        history_size=100, max_iter=20,
        line_search_fn="strong_wolfe")

    for epoch in range(LBFGS_EPOCHS):
        model.train()

        def closure():
            opt.zero_grad()
            preds = predict(x, t, model)
            loss_res, loss_bc, loss_ic = loss_func(x, t, preds)
            loss = loss_res + loss_bc + loss_ic
            loss.backward()
            return loss

        opt.step(closure)

        if (epoch + 1) % 200 == 0:
            model.eval()
            preds = predict(x, t, model)
            loss_res, loss_bc, loss_ic = loss_func(x, t, preds)
            loss_total = (loss_res + loss_bc + loss_ic).item()
            print(f"  [LBFGS] epoch {epoch+1}/{LBFGS_EPOCHS}  loss={loss_total:.3e}")


def compute_metrics(tag, model, x, t, loss_func, loss_func_list, pde_coefs,
                    x_range, t_range, data_params, rho, stage_rho=None):
    """Compute train losses, test L2RE, and Hessian subspace overlap."""
    model.eval()

    # Train losses (loss_func uses autograd for PDE residuals, so no torch.no_grad())
    preds = predict(x, t, model)
    loss_res, loss_bc, loss_ic = loss_func(x, t, preds)

    train_loss_pde   = loss_res.item()
    train_loss_bc    = loss_bc.item()
    train_loss_ic    = loss_ic.item()
    train_loss_total = train_loss_pde + train_loss_bc + train_loss_ic

    # Test L2RE (coarser grid, matching original code)
    n_x_test = int((N_X - 1) / 2) + 1
    x_test, t_test, dp_test = get_data(x_range, t_range, n_x_test, N_T,
                                       random=False, device=DEVICE)
    with torch.no_grad():
        pred_test = torch.vstack(predict(x_test, t_test, model)).cpu().numpy()
    ref_test = get_ref_solutions("reaction", pde_coefs, x_test, t_test, dp_test)
    test_l2re = float(l2_relative_error(pred_test, ref_test))

    # Hessian subspace overlap
    t0 = time.time()
    comp_data = compute_all_components(
        model, predict, loss_func, x, t, HESS_TOP_K, device=DEVICE)
    hess_wall = time.time() - t0

    mat = compute_cross_overlap_matrix(comp_data)   # 4×4
    names = ["total", "res", "bc", "ic"]
    pairs = [(i, j) for i in range(4) for j in range(i+1, 4)]
    ov_vals = [mat[i, j] for i, j in pairs]

    ov_mean = float(np.mean(ov_vals))
    ov_max  = float(np.max(ov_vals))
    ov_min  = float(np.min(ov_vals))

    def ov(n1, n2):
        return float(mat[names.index(n1), names.index(n2)])

    rec = {
        "tag": tag,
        "train_loss_total": train_loss_total,
        "train_loss_pde":   train_loss_pde,
        "train_loss_bc":    train_loss_bc,
        "train_loss_ic":    train_loss_ic,
        "test_l2re":        test_l2re,
        "hess_wall_s":      hess_wall,
        "ov_mean":          ov_mean,
        "ov_max":           ov_max,
        "ov_min":           ov_min,
        "ov_total_pde":     ov("total", "res"),
        "ov_total_bc":      ov("total", "bc"),
        "ov_total_ic":      ov("total", "ic"),
        "ov_pde_bc":        ov("res",   "bc"),
        "ov_pde_ic":        ov("res",   "ic"),
        "ov_bc_ic":         ov("bc",    "ic"),
    }
    if stage_rho is not None:
        rec["stage_rho"] = stage_rho
    return rec


# ── Job: LBFGS + ALM for one (seed, rho) ─────────────────────────────────────

def job_lbfgs_alm(args):
    seed, rho = args
    label = f"[seed={seed} rho={rho}]"
    print(f"{label} START")
    t_start = time.time()

    (x, t, data_params, loss_func, loss_func_list,
     pde_coefs, x_range, t_range) = make_data(rho, data_seed=seed)

    model = make_model(seed)
    model.train_x = x
    model.train_t = t
    model.loss_func_list = loss_func_list

    # ── LBFGS ────────────────────────────────────────────────────────────────
    print(f"{label} LBFGS training...")
    lbfgs_train(model, x, t, loss_func)
    t_lbfgs = time.time() - t_start
    print(f"{label} LBFGS done ({t_lbfgs:.1f}s), computing metrics...")

    lbfgs_rec = compute_metrics(
        "lbfgs", model, x, t, loss_func, loss_func_list,
        pde_coefs, x_range, t_range, data_params, rho)
    print(f"{label} LBFGS test_l2re={lbfgs_rec['test_l2re']:.4f}")

    # ── LBFGS + ALM ──────────────────────────────────────────────────────────
    t_pre_alm = time.time() - t_start
    print(f"{label} ALM training...")

    model.opt_name   = "lbfgs"
    model.opt_params = {"lr": 1.0, "history_size": 100, "max_iter": 500}

    alm(model, DEVICE,
        alm_mu=2, alm_L=ALM_L, alm_beta=ALM_BETA,
        alm_iter=ALM_ITER, alm_hc=ALM_HC, weight_decay=0)

    t_alm = time.time() - t_start - t_pre_alm
    print(f"{label} ALM done ({t_alm:.1f}s), computing metrics...")

    alm_rec = compute_metrics(
        "lbfgs_alm", model, x, t, loss_func, loss_func_list,
        pde_coefs, x_range, t_range, data_params, rho)
    print(f"{label} ALM test_l2re={alm_rec['test_l2re']:.4f}")

    result = {
        "rho":               rho,
        "num_res":           NUM_RES,
        "width":             HIDDEN_DIM,
        "depth":             NUM_LAYER,
        "seed":              seed,
        "data_seed":         seed,
        "lbfgs_epochs":      LBFGS_EPOCHS,
        "alm_iter":          ALM_ITER,
        "lbfgs_cfg":         {"lr": 1.0, "history_size": 100, "max_iter": 20},
        "alm_cfg":           {"ALM_L": ALM_L, "ALM_BETA": ALM_BETA,
                              "alm_hc": str(bin(ALM_HC))},
        "wall_lbfgs_s":      t_lbfgs,
        "lbfgs":             lbfgs_rec,
        "wall_lbfgs_pre_alm_s": t_pre_alm,
        "wall_alm_s":        t_alm,
        "lbfgs_alm":         alm_rec,
        "wall_total_s":      time.time() - t_start,
    }
    print(f"{label} DONE  total={result['wall_total_s']:.1f}s")
    return result


# ── Job: Curriculum Learning for one seed ────────────────────────────────────

def job_cl(seed):
    label = f"[CL seed={seed}]"
    print(f"{label} START")
    t_start = time.time()

    rho_stages  = list(range(2, 11))       # 2,3,...,10
    record_at   = {2.0, 4.0, 6.0, 8.0, 10.0}
    checkpoints = []

    # Use data_seed=seed for collocation points; reinitialize each stage
    # from last model state (warm start), same as original CL
    model = make_model(seed)

    for stage_rho in rho_stages:
        print(f"{label} stage rho={stage_rho}...")
        (x, t, data_params, loss_func, loss_func_list,
         pde_coefs, x_range, t_range) = make_data(float(stage_rho), data_seed=seed)

        model.train_x = x
        model.train_t = t
        model.loss_func_list = loss_func_list

        lbfgs_train(model, x, t, loss_func)

        if float(stage_rho) in record_at:
            print(f"{label} recording at rho={stage_rho}...")
            rec = compute_metrics(
                "cl", model, x, t, loss_func, loss_func_list,
                pde_coefs, x_range, t_range, data_params,
                rho=float(stage_rho), stage_rho=float(stage_rho))
            wall_seg = time.time() - t_start
            rec["wall_lbfgs_segment_s"] = wall_seg
            print(f"{label} rho={stage_rho} test_l2re={rec['test_l2re']:.4f}")
            checkpoints.append(rec)

    result = {
        "kind":                    "curriculum",
        "rho_start":               2.0,
        "rho_end":                 10.0,
        "rho_step":                1.0,
        "stages":                  [float(r) for r in rho_stages],
        "record_at":               sorted(record_at),
        "num_res":                 NUM_RES,
        "width":                   HIDDEN_DIM,
        "depth":                   NUM_LAYER,
        "seed":                    seed,
        "data_seed":               seed,
        "lbfgs_epochs_per_stage":  LBFGS_EPOCHS,
        "lbfgs_cfg":               {"lr": 1.0, "history_size": 100, "max_iter": 20},
        "skip_overlap":            False,
        "checkpoints":             checkpoints,
        "wall_total_s":            time.time() - t_start,
    }
    print(f"{label} DONE  total={result['wall_total_s']:.1f}s")
    return result


# ── Worker dispatcher (top-level for pickling) ────────────────────────────────

def dispatch(task):
    kind = task[0]
    if kind == "lbfgs_alm":
        _, seed, rho = task
        return ("lbfgs_alm", seed, rho, job_lbfgs_alm((seed, rho)))
    else:  # cl
        _, seed = task
        return ("cl", seed, job_cl(seed))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    # Build task list
    tasks = []
    for seed in SEEDS:
        for rho in RHO_LIST:
            tasks.append(("lbfgs_alm", seed, rho))
        tasks.append(("cl", seed))
    # Total: 2*(5+1) = 12 tasks, 6 workers → 2 rounds

    print(f"Launching {len(tasks)} tasks across 6 CPU workers...")
    with mp.Pool(processes=6) as pool:
        results = pool.map(dispatch, tasks)

    # Aggregate results per seed
    seed_runs = {s: [] for s in SEEDS}
    for res in results:
        if res[0] == "lbfgs_alm":
            _, seed, rho, run_data = res
            seed_runs[seed].append(run_data)
        else:
            _, seed, run_data = res
            seed_runs[seed].insert(0, run_data)   # CL first (matches seed-0 schema)

    # Save per-seed JSON
    for seed in SEEDS:
        out_path = os.path.join(OUT_DIR, f"summary_seed{seed}.json")
        with open(out_path, "w") as f:
            json.dump({"runs": seed_runs[seed]}, f, indent=2)
        print(f"Saved {out_path}")

    # Print comparison table
    print("\n" + "="*70)
    print(f"{'ρ':>4}  {'Method':<12}  {'train loss':>12}  {'test L²RE':>10}  {'ov_mean':>8}  {'ov_min':>8}")
    print("="*70)
    for seed in SEEDS:
        print(f"\n--- seed {seed} ---")
        runs_by_rho = {r["rho"]: r for r in seed_runs[seed] if "rho" in r}
        cl_run = next((r for r in seed_runs[seed] if r.get("kind") == "curriculum"), None)

        for rho in RHO_LIST:
            r = runs_by_rho.get(rho, {})
            cl_ckpt = next((c for c in (cl_run or {}).get("checkpoints", [])
                            if c["stage_rho"] == rho), {})
            for tag, rec in [("LBFGS",      r.get("lbfgs", {})),
                             ("LBFGS+ALM",  r.get("lbfgs_alm", {})),
                             ("CL",         cl_ckpt)]:
                rho_col = f"{int(rho)}" if tag == "LBFGS" else ""
                tl = rec.get("train_loss_total", float("nan"))
                te = rec.get("test_l2re", float("nan"))
                om = rec.get("ov_mean", float("nan"))
                oi = rec.get("ov_min", float("nan"))
                print(f"{rho_col:>4}  {tag:<12}  {tl:>12.3e}  {te:>10.4f}  {om:>8.4f}  {oi:>8.4f}")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
