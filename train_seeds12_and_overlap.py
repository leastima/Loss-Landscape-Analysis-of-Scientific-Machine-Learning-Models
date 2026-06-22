#!/usr/bin/env python3
"""
Phase 1 – Train/complete models for seeds 1 & 2 (6 parallel workers).
  - seed=1: loads existing LBFGS ckpts, only runs missing ALM / CL stages
  - seed=2: trains everything from scratch
  - Saves all checkpoints to disk.

Phase 2 – Compute ZD overlap (pick_k_zd) for seeds 0, 1, 2 (serial, CPU).

Phase 3 – Print 3-seed comparison table.
"""

import json, os, sys, time
import numpy as np
import torch
import multiprocessing as mp

sys.path.insert(0, os.path.dirname(__file__))
os.environ["WANDB_MODE"] = "offline"

from src.models import PINN
from src.train_utils import (
    set_random_seed, get_pde, get_data, predict,
    init_weights, alm, l2_relative_error, get_ref_solutions,
)
from src.pyhessian import hessian as hessian_cls
from src.pick_k import pick_k_zd

# ── Config ────────────────────────────────────────────────────────────────────

N_X, N_T     = 257, 101
NUM_RES      = 5000
HIDDEN_DIM   = 64
NUM_LAYER    = 4
LBFGS_EPOCHS = 1000
ALM_ITER     = 50
ALM_L        = 1000
ALM_BETA     = 1.2
ALM_HC       = 0b11110
DEVICE       = "cpu"
N_WORKERS    = 6

RHO_LIST     = [2.0, 4.0, 6.0, 8.0, 10.0]
CL_STAGES    = list(range(2, 11))          # 2,3,...,10
CL_RECORD    = {2.0, 4.0, 6.0, 8.0, 10.0}
SEEDS_TRAIN  = [1, 2]
SEEDS_ALL    = [0, 1, 2]
OUT_BASE     = "output/reaction_lbfgs_alm"

# ZD constants (mirror original)
TOP_K_MAX    = 100
LANCZOS_ITER = 160
SLQ_ITER     = 100
SLQ_RUNS     = 1
ZD_EPS       = 1e-10
COMPS        = ["total", "pde", "bc", "ic"]
COMP_KEY     = {"total": None, "pde": "res", "bc": "bc", "ic": "ic"}
OV_PAIRS     = [(a, b) for i, a in enumerate(COMPS) for b in COMPS[i+1:]]

# ── Path helpers ──────────────────────────────────────────────────────────────

def rho_dir(seed, rho):
    return os.path.join(OUT_BASE, f"reaction_rho_{rho}_nf5000_w64_d4_seed{seed}")

def cl_dir(seed):
    return os.path.join(OUT_BASE, f"reaction_cl_rho2to10_nf5000_w64_d4_seed{seed}")

def exists(path):
    return os.path.exists(path)

# ── Data & model helpers ──────────────────────────────────────────────────────

def make_data(rho, seed):
    """Returns (x, t, dp, loss_func, loss_func_list, pde_coefs, x_range, t_range)."""
    set_random_seed(seed)
    x_range, t_range, loss_func, pde_coefs, loss_func_list = get_pde(
        "reaction", json.dumps({"rho": float(rho)}), "mse")
    x, t, dp = get_data(x_range, t_range, N_X, N_T,
                        random=True, num_res_samples=NUM_RES, device=DEVICE)
    return x, t, dp, loss_func, loss_func_list, pde_coefs, x_range, t_range

def make_fresh_model(seed):
    set_random_seed(seed)
    m = PINN(in_dim=2, hidden_dim=HIDDEN_DIM, out_dim=1, num_layer=NUM_LAYER)
    m.apply(init_weights)
    return m.to(DEVICE)

def load_model(path):
    m = PINN(in_dim=2, hidden_dim=HIDDEN_DIM, out_dim=1, num_layer=NUM_LAYER).to(DEVICE)
    m.load_state_dict(torch.load(path, map_location=DEVICE))
    return m

def save_model(model, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    torch.save(model.state_dict(), path)

# ── Training primitives ───────────────────────────────────────────────────────

def lbfgs_train(model, x, t, loss_func, label=""):
    opt = torch.optim.LBFGS(model.parameters(), lr=1.0,
                             history_size=100, max_iter=20,
                             line_search_fn="strong_wolfe")
    for epoch in range(LBFGS_EPOCHS):
        model.train()
        def closure():
            opt.zero_grad()
            loss_r, loss_b, loss_i = loss_func(x, t, predict(x, t, model))
            (loss_r + loss_b + loss_i).backward()
            return loss_r + loss_b + loss_i
        opt.step(closure)
        if (epoch + 1) % 200 == 0:
            model.eval()
            lr, lb, li = loss_func(x, t, predict(x, t, model))
            print(f"  {label}[LBFGS] ep {epoch+1}/{LBFGS_EPOCHS} "
                  f"loss={(lr+lb+li).item():.3e}", flush=True)

def alm_train(model, x, t, loss_func_list, label=""):
    model.train_x      = x
    model.train_t      = t
    model.loss_func_list = loss_func_list
    model.opt_name     = "lbfgs"
    model.opt_params   = {"lr": 1.0, "history_size": 100, "max_iter": 500}
    alm(model, DEVICE,
        alm_mu=2, alm_L=ALM_L, alm_beta=ALM_BETA,
        alm_iter=ALM_ITER, alm_hc=ALM_HC, weight_decay=0)

# ── Job: one (seed, rho) LBFGS + ALM ─────────────────────────────────────────

def job_lbfgs_alm(seed, rho):
    label = f"[s{seed} ρ{rho}] "
    d = rho_dir(seed, rho)
    os.makedirs(d, exist_ok=True)
    p_lbfgs     = os.path.join(d, "checkpoint_lbfgs.pt")
    p_lbfgs_alm = os.path.join(d, "checkpoint_lbfgs_alm.pt")

    x, t, dp, loss_func, loss_func_list, pde_coefs, x_range, t_range = make_data(rho, seed)

    # LBFGS
    if exists(p_lbfgs):
        print(f"{label}LBFGS ckpt found, loading.", flush=True)
        model = load_model(p_lbfgs)
    else:
        print(f"{label}LBFGS training…", flush=True)
        model = make_fresh_model(seed)
        lbfgs_train(model, x, t, loss_func, label)
        save_model(model, p_lbfgs)
        print(f"{label}LBFGS saved.", flush=True)

    # ALM
    if exists(p_lbfgs_alm):
        print(f"{label}LBFGS+ALM ckpt found, skipping.", flush=True)
    else:
        print(f"{label}ALM training…", flush=True)
        model_alm = load_model(p_lbfgs)
        alm_train(model_alm, x, t, loss_func_list, label)
        save_model(model_alm, p_lbfgs_alm)
        print(f"{label}LBFGS+ALM saved.", flush=True)

    print(f"{label}DONE", flush=True)

# ── Job: CL for one seed ──────────────────────────────────────────────────────

def job_cl(seed):
    label = f"[CL s{seed}] "
    d = cl_dir(seed)
    os.makedirs(d, exist_ok=True)

    # Find last saved record checkpoint
    last_saved_rho = None
    for stage_rho in CL_STAGES:
        if float(stage_rho) in CL_RECORD:
            p = os.path.join(d, f"checkpoint_cl_rho_{stage_rho}.pt")
            if exists(p):
                last_saved_rho = stage_rho

    if last_saved_rho is not None:
        p_resume = os.path.join(d, f"checkpoint_cl_rho_{last_saved_rho}.pt")
        # Check if all CL record checkpoints exist
        all_done = all(
            exists(os.path.join(d, f"checkpoint_cl_rho_{int(r)}.pt"))
            for r in CL_RECORD
        )
        if all_done:
            print(f"{label}All CL ckpts exist, skipping.", flush=True)
            return
        print(f"{label}Resuming from rho={last_saved_rho}", flush=True)
        model = load_model(p_resume)
        start_from = last_saved_rho + 1
    else:
        print(f"{label}Fresh start", flush=True)
        model = make_fresh_model(seed)
        start_from = CL_STAGES[0]

    for stage_rho in CL_STAGES:
        if stage_rho < start_from:
            continue
        p = os.path.join(d, f"checkpoint_cl_rho_{stage_rho}.pt")
        if float(stage_rho) in CL_RECORD and exists(p):
            print(f"{label}rho={stage_rho} ckpt exists, loading for warm-start.", flush=True)
            model = load_model(p)
            continue
        print(f"{label}stage rho={stage_rho}…", flush=True)
        x, t, dp, loss_func, loss_func_list, pde_coefs, x_range, t_range = make_data(
            float(stage_rho), seed)
        lbfgs_train(model, x, t, loss_func, label)
        if float(stage_rho) in CL_RECORD:
            save_model(model, p)
            print(f"{label}Saved rho={stage_rho}", flush=True)

    print(f"{label}DONE", flush=True)

# ── Dispatcher ────────────────────────────────────────────────────────────────

def dispatch(task):
    kind = task[0]
    if kind == "lbfgs_alm":
        job_lbfgs_alm(task[1], task[2])
    elif kind == "cl":
        job_cl(task[1])

# ── ZD overlap computation ────────────────────────────────────────────────────

def _subspace_overlap(Q1, Q2, k):
    if k <= 0 or Q1.shape[1] == 0 or Q2.shape[1] == 0:
        return float("nan")
    kp = min(k, Q1.shape[1], Q2.shape[1])
    A = Q1[:, :kp].astype(np.float64).T @ Q2[:, :kp].astype(np.float64)
    A = np.nan_to_num(A)
    return float(np.clip(np.sum(A**2) / kp, 0., 1.))

def compute_zd_overlap(model, x, t, loss_func, global_step=0, label=""):
    model.eval()
    k_zd, eigvecs = {}, {}
    t0 = time.time()
    for comp in COMPS:
        xr = x[0].detach().requires_grad_(True)
        tr = t[0].detach().requires_grad_(True)
        h = hessian_cls(model, predict, loss_func,
                        data=((xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3])),
                        device=DEVICE, loss_comp=COMP_KEY[comp])
        sv = global_step * 7919 + hash(comp) % 997
        torch.manual_seed(sv); np.random.seed(sv % (2**31))
        out = pick_k_zd(h, top_k_max=TOP_K_MAX, eps_ratio=ZD_EPS,
                        lanczos_iter=LANCZOS_ITER,
                        slq_iter=SLQ_ITER, slq_runs=SLQ_RUNS,
                        reorth="cgs2", final_qr=True)
        k_zd[comp] = int(out["k"])
        eigvecs[comp] = np.asarray(out["eigvecs_full"])
        print(f"  {label}{comp}: k_zd={k_zd[comp]}", flush=True)

    flat = {f"k_zd_{c}": k_zd[c] for c in COMPS}
    flat["hess_wall_s"] = time.time() - t0
    ov_vals = []
    for a, b in OV_PAIRS:
        kp = min(k_zd[a], k_zd[b])
        ov = _subspace_overlap(eigvecs[a], eigvecs[b], kp)
        flat[f"ov_{a}_{b}"] = ov
        if np.isfinite(ov):
            ov_vals.append(ov)
    arr = np.array(ov_vals)
    flat["ov_mean"] = float(np.mean(arr)) if len(arr) else float("nan")
    flat["ov_max"]  = float(np.max(arr))  if len(arr) else float("nan")
    flat["ov_min"]  = float(np.min(arr))  if len(arr) else float("nan")
    return flat

def eval_l2re(model, pde_coefs, x_range, t_range):
    n_x = int((N_X - 1) / 2) + 1
    x_t, t_t, dp_t = get_data(x_range, t_range, n_x, N_T, random=False, device=DEVICE)
    with torch.no_grad():
        pred = torch.vstack(predict(x_t, t_t, model)).cpu().numpy()
    ref = get_ref_solutions("reaction", pde_coefs, x_t, t_t, dp_t)
    return float(l2_relative_error(pred, ref))

def phase2_overlap():
    all_recs = {s: {"lbfgs": {}, "lbfgs_alm": {}, "cl": {}} for s in SEEDS_ALL}

    for seed in SEEDS_ALL:
        print(f"\n{'='*60}", flush=True)
        print(f"Seed {seed} — computing ZD overlap", flush=True)
        print(f"{'='*60}", flush=True)

        for rho in RHO_LIST:
            x, t, dp, loss_func, _, pde_coefs, x_range, t_range = make_data(rho, seed)
            d = rho_dir(seed, rho)
            for tag, ckpt_name in [("lbfgs", "checkpoint_lbfgs.pt"),
                                    ("lbfgs_alm", "checkpoint_lbfgs_alm.pt")]:
                p = os.path.join(d, ckpt_name)
                if not exists(p):
                    print(f"  [s{seed} ρ{rho} {tag}] missing, skip", flush=True)
                    continue
                print(f"\n[s{seed} ρ{rho} {tag}]", flush=True)
                m = load_model(p)
                ov = compute_zd_overlap(m, x, t, loss_func,
                                        label=f"s{seed}ρ{rho}{tag} ")
                ov["test_l2re"] = eval_l2re(m, pde_coefs, x_range, t_range)
                all_recs[seed][tag][rho] = ov
                print(f"  → ov_mean={ov['ov_mean']:.4f}  ov_min={ov['ov_min']:.6f}  "
                      f"l2re={ov['test_l2re']:.4f}", flush=True)

        d_cl = cl_dir(seed)
        for rho in RHO_LIST:
            p = os.path.join(d_cl, f"checkpoint_cl_rho_{int(rho)}.pt")
            if not exists(p):
                print(f"  [CL s{seed} ρ{rho}] missing, skip", flush=True)
                continue
            x, t, dp, loss_func, _, pde_coefs, x_range, t_range = make_data(rho, seed)
            print(f"\n[CL s{seed} ρ{rho}]", flush=True)
            m = load_model(p)
            ov = compute_zd_overlap(m, x, t, loss_func,
                                    label=f"CL s{seed}ρ{rho} ")
            ov["test_l2re"] = eval_l2re(m, pde_coefs, x_range, t_range)
            all_recs[seed]["cl"][rho] = ov
            print(f"  → ov_mean={ov['ov_mean']:.4f}  ov_min={ov['ov_min']:.6f}  "
                  f"l2re={ov['test_l2re']:.4f}", flush=True)

    return all_recs

def print_table(all_recs):
    print("\n\n" + "="*110)
    print("3-SEED COMPARISON  (ZD adaptive k,  seed 0/1/2)")
    print("="*110)
    hdr = f"{'ρ':>4}  {'Method':<12}"
    for s in SEEDS_ALL:
        hdr += f"  {'s'+str(s)+' L²RE':>9}  {'ov_mean':>7}  {'ov_min':>7}"
    print(hdr)
    print("-"*110)
    for rho in RHO_LIST:
        for tag, lbl in [("lbfgs","LBFGS"), ("lbfgs_alm","LBFGS+ALM"), ("cl","CL")]:
            row = f"{str(int(rho)) if tag=='lbfgs' else '':>4}  {lbl:<12}"
            for s in SEEDS_ALL:
                rec = all_recs[s][tag].get(rho, {})
                row += (f"  {rec.get('test_l2re',float('nan')):>9.4f}"
                        f"  {rec.get('ov_mean',  float('nan')):>7.4f}"
                        f"  {rec.get('ov_min',   float('nan')):>7.4f}")
            print(row)
    print("\nZD OVERLAP DONE")

# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    os.makedirs(OUT_BASE, exist_ok=True)

    # ── Phase 1: train / resume ────────────────────────────────────────────────
    tasks = []
    for seed in SEEDS_TRAIN:
        for rho in RHO_LIST:
            tasks.append(("lbfgs_alm", seed, rho))
        tasks.append(("cl", seed))

    print(f"=== Phase 1: {len(tasks)} training tasks, {N_WORKERS} workers ===", flush=True)
    with mp.Pool(processes=N_WORKERS) as pool:
        pool.map(dispatch, tasks)
    print("=== Phase 1 complete ===\n", flush=True)

    # ── Phase 2: ZD overlap (serial) ───────────────────────────────────────────
    print("=== Phase 2: ZD overlap for seeds 0/1/2 ===", flush=True)
    all_recs = phase2_overlap()

    # ── Phase 3: save + print ──────────────────────────────────────────────────
    out_path = os.path.join(OUT_BASE, "overlap_3seeds.json")
    with open(out_path, "w") as f:
        json.dump(
            {str(s): {tag: {str(r): v for r, v in d.items()}
                      for tag, d in all_recs[s].items()}
             for s in all_recs},
            f, indent=2)
    print(f"Saved {out_path}", flush=True)
    print_table(all_recs)


if __name__ == "__main__":
    mp.set_start_method("spawn", force=True)
    main()
