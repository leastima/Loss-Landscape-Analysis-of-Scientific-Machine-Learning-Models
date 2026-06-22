#!/usr/bin/env python3
"""
compute_overlap_all_seeds.py
============================
Re-compute Hessian subspace overlap for seeds 0, 1, 2 using the exact same
method as the original benchmark:
  - ZD (zero-density) adaptive k per component  [src/pick_k.py :: pick_k_zd]
  - torch.manual_seed(step*7919 + hash(comp)%997) before each Lanczos run
  - TOP_K_MAX=100, LANCZOS_ITER=160, ZD_EPS=1e-10

Seed 0 : loads saved checkpoints  (checkpoint_lbfgs.pt / checkpoint_lbfgs_alm.pt /
         checkpoint_cl_rho_*.pt)  — no retraining needed.
Seeds 1,2 : retrains from scratch (saves checkpoints), then computes overlap.

Output:
  output/reaction_lbfgs_alm/overlap_zd_seed{N}.json  for each seed
  prints a 3-seed comparison table at the end.

Run with 6 parallel workers (one per CPU job):
  .venv/bin/python -u compute_overlap_all_seeds.py
"""

from __future__ import annotations
import json, os, sys, time, copy
import numpy as np
import torch
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(__file__))
os.environ["WANDB_MODE"] = "offline"

from src.models import PINN
from src.train_utils import (
    set_random_seed, get_pde, get_data, predict, get_opt,
    l2_relative_error, get_ref_solutions, alm as alm_fn,
)
from src.pyhessian import hessian as hessian_cls
from src.pick_k import pick_k_zd

# ── Constants (mirror original run_conv_d4_train_overlap_curve.py) ────────────

DEVICE       = "cpu"
TOP_K_MAX    = 100
LANCZOS_ITER = 160
SLQ_ITER     = 100
SLQ_RUNS     = 1
ZD_EPS       = 1e-10

COMPS         = ["total", "pde", "bc", "ic"]
COMP_LOSS_KEY = {"total": None, "pde": "res", "bc": "bc", "ic": "ic"}
OVERLAP_PAIRS = [(a, b) for i, a in enumerate(COMPS)
                 for b in COMPS[i+1:]]   # 6 pairs

# ── Experiment config ─────────────────────────────────────────────────────────

N_X, N_T    = 257, 101
NUM_RES     = 5000
HIDDEN_DIM  = 64
NUM_LAYER   = 4
LBFGS_EPOCHS= 1000
ALM_ITER    = 50
ALM_L       = 1000
ALM_BETA    = 1.2
ALM_HC      = 0b11110
LBFGS_CFG   = {"lr": 1.0, "history_size": 100, "max_iter": 20}
ALM_LBFGS_CFG = {"lr": 1.0, "history_size": 100, "max_iter": 500}

RHO_LIST    = [2.0, 4.0, 6.0, 8.0, 10.0]
SEEDS       = [0, 1, 2]
OUT_BASE    = "output/reaction_lbfgs_alm"

# ── Core helpers ──────────────────────────────────────────────────────────────

def make_model(init_seed: int) -> PINN:
    set_random_seed(init_seed)
    m = PINN(in_dim=2, hidden_dim=HIDDEN_DIM, out_dim=1, num_layer=NUM_LAYER).to(DEVICE)
    torch.nn.init.xavier_normal_ and [torch.nn.init.xavier_normal_(p)
        if p.dim() > 1 else torch.nn.init.zeros_(p)
        for p in m.parameters()]
    return m

def make_data(rho: float, data_seed: int):
    set_random_seed(data_seed)
    x_range, t_range, loss_func, pde_coefs, loss_func_list = get_pde(
        "reaction", json.dumps({"rho": rho}), "mse")
    x, t, dp = get_data(x_range, t_range, N_X, N_T,
                        random=True, num_res_samples=NUM_RES, device=DEVICE)
    return x, t, dp, loss_func, loss_func_list, pde_coefs, x_range, t_range

def train_lbfgs(model, x, t, loss_func, epochs=LBFGS_EPOCHS):
    opt = get_opt("lbfgs", dict(LBFGS_CFG), model.parameters())
    model.train()
    for _ in range(epochs):
        def closure():
            opt.zero_grad()
            preds = predict(x, t, model)
            lr, lb, li = loss_func(x, t, preds)
            loss = lr + lb + li
            loss.backward()
            return loss
        opt.step(closure)

def eval_losses(model, x, t, loss_func):
    model.eval()
    preds = predict(x, t, model)
    lr, lb, li = loss_func(x, t, preds)
    lt = lr + lb + li
    return lt.item(), lr.item(), lb.item(), li.item()

def eval_test_l2re(model, pde_coefs, x_range, t_range):
    n_x_test = int((N_X - 1) / 2) + 1
    x_test, t_test, dp_test = get_data(x_range, t_range, n_x_test, N_T,
                                        random=False, device=DEVICE)
    model.eval()
    with torch.no_grad():
        pred = torch.vstack(predict(x_test, t_test, model)).cpu().numpy()
    ref = get_ref_solutions("reaction", pde_coefs, x_test, t_test, dp_test)
    return float(l2_relative_error(pred, ref))

def subspace_overlap(Q1: np.ndarray, Q2: np.ndarray, k: int) -> float:
    if k <= 0: return float("nan")
    A = Q1[:, :k].T @ Q2[:, :k]
    return float(np.sum(A**2)) / k

def compute_zd_overlap(model, x, t, loss_func) -> dict:
    """Compute ZD-adaptive overlap — mirrors original _hessian_bundle."""
    k_zd, eigvecs_full = {}, {}
    t0 = time.time()

    for comp in COMPS:
        # Detach and re-enable grad for residual inputs (same as original)
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        xf = (xr, x[1], x[2], x[3])
        tf = (tr, t[1], t[2], t[3])

        h = hessian_cls(model, predict, loss_func, data=(xf, tf),
                        device=DEVICE, loss_comp=COMP_LOSS_KEY[comp])

        # Exact same seed formula as original script (global_step=0)
        torch.manual_seed(0 * 7919 + hash(comp) % 997)
        np.random.seed(0 * 7919 + hash(comp) % 997)

        out = pick_k_zd(h, top_k_max=TOP_K_MAX, eps_ratio=ZD_EPS,
                        lanczos_iter=LANCZOS_ITER,
                        slq_iter=SLQ_ITER, slq_runs=SLQ_RUNS,
                        reorth="cgs2", final_qr=True)
        k_zd[comp] = int(out["k"])
        eigvecs_full[comp] = np.asarray(out["eigvecs_full"])
        print(f"    [{comp}] k_zd={k_zd[comp]}", flush=True)

    flat: dict = {f"k_zd_{c}": k_zd[c] for c in COMPS}
    flat["hess_wall_s"] = time.time() - t0

    ov_vals = []
    for a, b in OVERLAP_PAIRS:
        kp = min(k_zd[a], k_zd[b])
        ov = subspace_overlap(eigvecs_full[a], eigvecs_full[b], kp)
        flat[f"ov_{a}_{b}"] = ov
        flat[f"kpair_{a}_{b}"] = float(kp)
        ov_vals.append(ov)

    arr = np.array([v for v in ov_vals if np.isfinite(v)])
    flat["ov_mean"] = float(np.mean(arr)) if len(arr) else float("nan")
    flat["ov_max"]  = float(np.max(arr))  if len(arr) else float("nan")
    flat["ov_min"]  = float(np.min(arr))  if len(arr) else float("nan")
    return flat

def build_record(tag, model, x, t, loss_func, pde_coefs, x_range, t_range,
                 stage_rho=None) -> dict:
    lt, lr, lb, li = eval_losses(model, x, t, loss_func)
    te = eval_test_l2re(model, pde_coefs, x_range, t_range)
    print(f"  [{tag}] train={lt:.3e}  test={te:.4f}  computing ZD overlap …", flush=True)
    ov = compute_zd_overlap(model, x, t, loss_func)
    rec = {"tag": tag, "train_loss_total": lt, "train_loss_pde": lr,
           "train_loss_bc": lb, "train_loss_ic": li, "test_l2re": te}
    rec.update(ov)
    if stage_rho is not None:
        rec["stage_rho"] = stage_rho
    return rec

# ── Seed-0: load existing checkpoints ─────────────────────────────────────────

def job_seed0_rho(rho: float) -> dict:
    print(f"\n[seed=0 ρ={rho}] loading checkpoints …", flush=True)
    ckpt_dir = os.path.join(OUT_BASE, f"reaction_rho_{rho}_nf5000_w64_d4_seed0")
    x, t, dp, loss_func, loss_func_list, pde_coefs, x_range, t_range = make_data(rho, data_seed=0)

    model = PINN(in_dim=2, hidden_dim=HIDDEN_DIM, out_dim=1, num_layer=NUM_LAYER).to(DEVICE)

    model.load_state_dict(torch.load(os.path.join(ckpt_dir, "checkpoint_lbfgs.pt"), map_location=DEVICE))
    lbfgs_rec = build_record("lbfgs", model, x, t, loss_func, pde_coefs, x_range, t_range)

    model.load_state_dict(torch.load(os.path.join(ckpt_dir, "checkpoint_lbfgs_alm.pt"), map_location=DEVICE))
    alm_rec = build_record("lbfgs_alm", model, x, t, loss_func, pde_coefs, x_range, t_range)

    return {"rho": rho, "seed": 0, "lbfgs": lbfgs_rec, "lbfgs_alm": alm_rec}

def job_seed0_cl(rho: float) -> dict:
    print(f"\n[seed=0 CL ρ={rho}] loading checkpoint …", flush=True)
    ckpt_dir = os.path.join(OUT_BASE, "reaction_cl_rho2to10_nf5000_w64_d4_seed0")
    x, t, dp, loss_func, loss_func_list, pde_coefs, x_range, t_range = make_data(rho, data_seed=0)

    model = PINN(in_dim=2, hidden_dim=HIDDEN_DIM, out_dim=1, num_layer=NUM_LAYER).to(DEVICE)
    model.load_state_dict(torch.load(
        os.path.join(ckpt_dir, f"checkpoint_cl_rho_{int(rho)}.pt"), map_location=DEVICE))
    rec = build_record("cl", model, x, t, loss_func, pde_coefs, x_range, t_range, stage_rho=rho)
    return {"rho": rho, "seed": 0, "cl": rec}

# ── Seeds 1,2: retrain + save + compute overlap ───────────────────────────────

def job_seed_rho(args):
    seed, rho = args
    print(f"\n[seed={seed} ρ={rho}] training …", flush=True)
    x, t, dp, loss_func, loss_func_list, pde_coefs, x_range, t_range = make_data(rho, data_seed=seed)

    # save checkpoints
    ckpt_dir = os.path.join(OUT_BASE, f"reaction_rho_{rho}_nf5000_w64_d4_seed{seed}")
    os.makedirs(ckpt_dir, exist_ok=True)

    model = make_model(seed)
    init_sd = copy.deepcopy(model.state_dict())

    # LBFGS branch
    model.load_state_dict(copy.deepcopy(init_sd))
    train_lbfgs(model, x, t, loss_func)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "checkpoint_lbfgs.pt"))
    lbfgs_rec = build_record("lbfgs", model, x, t, loss_func, pde_coefs, x_range, t_range)

    # LBFGS+ALM branch (retrain LBFGS from same init, then ALM)
    model.load_state_dict(copy.deepcopy(init_sd))
    train_lbfgs(model, x, t, loss_func)
    model.train_x = x; model.train_t = t; model.loss_func_list = loss_func_list
    model.opt_name = "lbfgs"; model.opt_params = dict(ALM_LBFGS_CFG)
    alm_fn(model, DEVICE, alm_mu=2, alm_L=ALM_L, alm_beta=ALM_BETA,
           alm_iter=ALM_ITER, alm_hc=ALM_HC, weight_decay=0)
    torch.save(model.state_dict(), os.path.join(ckpt_dir, "checkpoint_lbfgs_alm.pt"))
    alm_rec = build_record("lbfgs_alm", model, x, t, loss_func, pde_coefs, x_range, t_range)

    return {"rho": rho, "seed": seed, "lbfgs": lbfgs_rec, "lbfgs_alm": alm_rec}

def job_seed_cl(seed: int) -> dict:
    print(f"\n[CL seed={seed}] training curriculum ρ=2→10 …", flush=True)
    ckpt_dir = os.path.join(OUT_BASE, f"reaction_cl_rho2to10_nf5000_w64_d4_seed{seed}")
    os.makedirs(ckpt_dir, exist_ok=True)

    model = make_model(seed)
    checkpoints = []

    for stage_rho in range(2, 11):
        x, t, dp, loss_func, loss_func_list, pde_coefs, x_range, t_range = make_data(float(stage_rho), data_seed=seed)
        model.train_x = x; model.train_t = t; model.loss_func_list = loss_func_list
        train_lbfgs(model, x, t, loss_func)

        if float(stage_rho) in {2., 4., 6., 8., 10.}:
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f"checkpoint_cl_rho_{stage_rho}.pt"))
            rec = build_record("cl", model, x, t, loss_func, pde_coefs, x_range, t_range,
                               stage_rho=float(stage_rho))
            checkpoints.append(rec)

    return {"seed": seed, "kind": "curriculum", "checkpoints": checkpoints}


# ── Dispatcher ────────────────────────────────────────────────────────────────

def dispatch(task):
    kind = task[0]
    if kind == "s0_rho":
        return ("s0_rho", task[1], job_seed0_rho(task[1]))
    elif kind == "s0_cl":
        return ("s0_cl", task[1], job_seed0_cl(task[1]))
    elif kind == "seed_rho":
        return ("seed_rho", task[1], task[2], job_seed_rho((task[1], task[2])))
    elif kind == "seed_cl":
        return ("seed_cl", task[1], job_seed_cl(task[1]))


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_BASE, exist_ok=True)

    tasks = []
    # Seed 0: 5 LBFGS+ALM + 5 CL = 10 tasks
    for rho in RHO_LIST:
        tasks.append(("s0_rho", rho))
        tasks.append(("s0_cl",  rho))
    # Seeds 1,2: 5 LBFGS+ALM + 1 CL each = 12 tasks
    for seed in [1, 2]:
        for rho in RHO_LIST:
            tasks.append(("seed_rho", seed, rho))
        tasks.append(("seed_cl", seed))

    print(f"Total {len(tasks)} tasks, 6 parallel workers …", flush=True)

    with mp.Pool(processes=6) as pool:
        results = pool.map(dispatch, tasks)

    # Aggregate per seed
    seed_data: dict[int, dict] = {s: {"runs": [], "cl": {}} for s in SEEDS}

    for r in results:
        if r[0] == "s0_rho":
            _, rho, d = r
            seed_data[0]["runs"].append(d)
        elif r[0] == "s0_cl":
            _, rho, d = r
            seed_data[0]["cl"].setdefault("checkpoints", []).append(d["cl"])
        elif r[0] == "seed_rho":
            _, seed, rho, d = r
            seed_data[seed]["runs"].append(d)
        elif r[0] == "seed_cl":
            _, seed, d = r
            seed_data[seed]["cl"] = d

    # Save JSONs
    for seed in SEEDS:
        out = {"seed": seed, "runs": seed_data[seed]["runs"],
               "curriculum": seed_data[seed]["cl"]}
        path = os.path.join(OUT_BASE, f"overlap_zd_seed{seed}.json")
        with open(path, "w") as f:
            json.dump(out, f, indent=2)
        print(f"Saved {path}", flush=True)

    # Print 3-seed table
    print("\n" + "="*90)
    print("3-SEED COMPARISON  (ZD adaptive k, fixed seed)")
    print("="*90)

    # Load original seed-0 ground truth
    with open(os.path.join(OUT_BASE, "summary_all.json")) as f:
        gt_runs = json.load(f)["runs"]
    gt = {}
    for r in gt_runs:
        if r.get("kind") == "curriculum":
            for c in r["checkpoints"]:
                gt[("cl", float(c["stage_rho"]))] = c
        else:
            gt[("lbfgs",     float(r["rho"]))] = r["lbfgs"]
            gt[("lbfgs_alm", float(r["rho"]))] = r["lbfgs_alm"]

    print(f"\n{'ρ':>3}  {'Method':<12}  {'s0 orig':>9}  {'s0 zd':>9}  {'s1 zd':>9}  {'s2 zd':>9}  ← test L²RE")
    print(f"     {'':12}  {'s0 orig':>9}  {'s0 zd':>9}  {'s1 zd':>9}  {'s2 zd':>9}  ← ov_min")
    print("-"*90)

    for rho in RHO_LIST:
        for tag in ["lbfgs", "lbfgs_alm", "cl"]:
            # Ground truth
            go = gt.get((tag, rho), {})
            te_orig = go.get("test_l2re", float("nan"))
            ov_orig = go.get("ov_min",    float("nan"))

            # Per-seed new results
            te_s, ov_s = {}, {}
            for seed in SEEDS:
                sd = seed_data[seed]
                if tag == "cl":
                    cks = sd["cl"].get("checkpoints", [])
                    rec = next((c for c in cks if c.get("stage_rho") == rho), {})
                else:
                    run = next((r for r in sd["runs"] if r.get("rho") == rho), {})
                    rec = run.get(tag, {})
                te_s[seed] = rec.get("test_l2re", float("nan"))
                ov_s[seed] = rec.get("ov_min",    float("nan"))

            rho_col = str(int(rho)) if tag == "lbfgs" else ""
            label = {"lbfgs": "LBFGS", "lbfgs_alm": "LBFGS+ALM", "cl": "CL"}[tag]
            print(f"{rho_col:>3}  {label:<12}  "
                  f"{te_orig:>9.4f}  {te_s[0]:>9.4f}  {te_s[1]:>9.4f}  {te_s[2]:>9.4f}")
            print(f"     {'':<12}  "
                  f"{ov_orig:>9.4f}  {ov_s[0]:>9.4f}  {ov_s[1]:>9.4f}  {ov_s[2]:>9.4f}")

    print("\nDone.")


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
