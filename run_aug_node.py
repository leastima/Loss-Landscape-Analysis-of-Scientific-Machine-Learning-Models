#!/usr/bin/env python3
"""Augmented NeuralODE single-cell training.

Combines the original NeuralODE design (full-trajectory rollout for the data
loss) with the PINN residual format (pointwise residual on the predicted
trajectory). Same JSON schema as the v5 sweep so plotting code is unchanged.

L_total = (1/K) * MSE( odeint(f_θ, x*(t_0), [t_0..t_K]) ,  x*(t_1..t_K) )
        + λ  * (1/K) * MSE( f_θ(z_pred(t_k)) , f*(z_pred(t_k)) )

ALM variant treats g(z) = f_θ(z) - f*(z) as the equality constraint.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from pathlib import Path

import numpy as np
import torch
import torchdiffeq
from scipy.integrate import solve_ivp

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from run_sweep_horizon_physics import (
    ShallowODE,
    pendulum,
    rollout_l2_per_step,
    rollout_metrics,
    trajectory_metrics,
)


# ─── data ──────────────────────────────────────────────────────────────────

def time_grid(tmax: float, dt: float):
    if tmax <= dt + 1e-12:
        return np.array([0.0, tmax], dtype=np.float64)
    return np.arange(0, tmax + 0.5 * dt, dt)


def build_trajectory(b: float, theta0: float, dt: float, tmax: float):
    grid = time_grid(tmax, dt)
    sol = solve_ivp(pendulum, (0, grid[-1]), y0=np.array([theta0, 0.0]),
                    args=(b, 0.0), t_eval=grid, rtol=1e-9, atol=1e-12)
    return sol.y, sol.t  # (state, T+1)


def f_true(z: torch.Tensor, b: float) -> torch.Tensor:
    """RHS of damped pendulum:  (theta_dot, omega_dot)."""
    theta = z[..., 0]
    omega = z[..., 1]
    return torch.stack([omega, -b * omega - torch.sin(theta)], dim=-1)


# ─── training ──────────────────────────────────────────────────────────────

def train_one(args, *, log_prefix=""):
    device = torch.device(args.device)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # ── ground-truth trajectory (train + test) ─────────────────────────────
    xtrain_np, t_train = build_trajectory(args.b, args.train_theta,
                                          args.dt, args.train_horizon)
    xtest_np,  t_test  = build_trajectory(args.b, args.test_theta,
                                          args.dt, args.test_horizon)
    K = xtrain_np.shape[1] - 1                      # num integration steps

    print(f"{log_prefix}b={args.b}  T_train={args.train_horizon}  K={K}  "
          f"dt={args.dt}  device={device}")

    z_train = torch.from_numpy(xtrain_np.T).to(dtype=torch.float32, device=device)
    z_test  = torch.from_numpy(xtest_np.T ).to(dtype=torch.float32, device=device)
    t_train_torch = torch.from_numpy(t_train).to(dtype=torch.float32, device=device)
    t_test_torch  = torch.from_numpy(t_test ).to(dtype=torch.float32, device=device)

    # ── model ──────────────────────────────────────────────────────────────
    net = ShallowODE(in_dim=2, out_dim=2, hidden=args.hidden,
                     Act=torch.nn.Tanh).to(device)
    opt = torch.optim.Adam(net.parameters(), lr=args.learning_rate)

    # ── ALM dual: one λ per rollout step (per residual dim) ────────────────
    use_alm = (args.constraint_method == "alm")
    if use_alm:
        # constraint g_k ∈ R²  for k=1..K   →  λ shape (K, 2)
        lam = torch.zeros(K, 2, dtype=torch.float32, device=device)
        rho = float(args.alm_penalty)
        rho_growth = float(args.alm_penalty_growth)

    # ── loss helpers ───────────────────────────────────────────────────────
    def forward_loss():
        z0 = z_train[0:1]                                    # (1, 2)
        preds = torchdiffeq.odeint(net, z0, t_train_torch,
                                   method=args.solver)[:, 0, :]   # (K+1, 2)
        # data loss over all K predicted points (skip t0 since it's the IC)
        L_data = torch.mean((preds[1:] - z_train[1:]) ** 2)

        # PINN residual at predicted points along rollout
        zk = preds[1:]                                       # (K, 2)
        f_nn = net(torch.tensor(0.0, device=device), zk)     # (K, 2)
        g = f_nn - f_true(zk, args.b)                        # (K, 2)
        L_phys = torch.mean(g ** 2)
        return L_data, L_phys, g, preds

    # ── training loop ──────────────────────────────────────────────────────
    epoch_log = {"L_data": [], "L_phys": [], "L_total": []}

    if use_alm:
        # ALM outer iters; each outer iter does inner_epochs Adam steps.
        for outer in range(args.alm_outer):
            for it in range(args.alm_inner):
                opt.zero_grad()
                L_data, L_phys, g, _ = forward_loss()
                dual_term = torch.mean(torch.sum(lam.detach() * g, dim=1))
                h_sq      = torch.mean(torch.sum(g ** 2, dim=1))
                penalty   = 0.5 * rho * h_sq
                L = args.lamb * L_data + dual_term + penalty
                L.backward()
                opt.step()
            with torch.no_grad():
                _, _, g_now, _ = forward_loss()
                lam = lam + rho * g_now.detach()
            rho = rho * rho_growth
            epoch_log["L_data"].append(float(L_data.detach()))
            epoch_log["L_phys"].append(float(L_phys.detach()))
            epoch_log["L_total"].append(float(L.detach()))
            if (outer + 1) % max(1, args.alm_outer // 10) == 0:
                print(f"{log_prefix}  alm outer {outer+1}/{args.alm_outer}  "
                      f"L_data={epoch_log['L_data'][-1]:.3e}  "
                      f"L_phys={epoch_log['L_phys'][-1]:.3e}  "
                      f"rho={rho:.2e}")
    else:
        for ep in range(args.epochs):
            opt.zero_grad()
            L_data, L_phys, _, _ = forward_loss()
            L = L_data + args.lamb * L_phys
            L.backward()
            opt.step()
            if (ep + 1) % max(1, args.epochs // 10) == 0:
                print(f"{log_prefix}  ep {ep+1}/{args.epochs}  "
                      f"L_data={float(L_data):.3e}  "
                      f"L_phys={float(L_phys):.3e}")
            epoch_log["L_data"].append(float(L_data.detach()))
            epoch_log["L_phys"].append(float(L_phys.detach()))
            epoch_log["L_total"].append(float(L.detach()))

    # ── eval ───────────────────────────────────────────────────────────────
    net.eval()
    dt_train_arr = torch.from_numpy(np.diff(t_train).reshape(-1, 1)).to(
        dtype=torch.float32, device=device)
    dt_test_arr  = torch.from_numpy(np.diff(t_test ).reshape(-1, 1)).to(
        dtype=torch.float32, device=device)

    with torch.no_grad():
        # train: full rollout MSE / per-step L2 (this is what we trained on)
        z0 = z_train[0:1]
        preds_train = torchdiffeq.odeint(net, z0, t_train_torch,
                                         method=args.solver)[:, 0, :]
        train_rollout_mse = float(torch.mean((preds_train[1:] - z_train[1:])**2))
        train_per_step_l2 = torch.norm(preds_train[1:] - z_train[1:], dim=1).cpu().numpy()
        train_rollout_l2_avg = float(np.mean(train_per_step_l2))

        # 1-step teacher-forced trajectory MSE on train (for cross-comparison)
        train_mse, train_sse, _ = trajectory_metrics(z_train.T, model=net,
                                                     dt=dt_train_arr,
                                                     method=args.solver)

        # test: same K=399, dt=0.05 evaluation as v5 unified metric
        test_mse, test_sse, _ = trajectory_metrics(z_test.T, model=net,
                                                   dt=dt_test_arr,
                                                   method=args.solver)
        test_rollout_mse, test_rollout_sse, test_rollout_per_step_rel = rollout_metrics(
            z_test.T, model=net, dt=dt_test_arr, method=args.solver
        )
        test_rollout_per_step_l2 = rollout_l2_per_step(
            z_test.T, model=net, dt=dt_test_arr, method=args.solver
        )
        test_rel_l2_avg = float(np.mean(test_rollout_per_step_l2))

    metrics = {
        "b": args.b,
        "train_horizon": args.train_horizon,
        "test_horizon": args.test_horizon,
        "fixed_dt": args.dt,
        "lamb": args.lamb,
        "constraint_method": args.constraint_method,
        "alm_penalty": args.alm_penalty,
        "alm_penalty_growth": args.alm_penalty_growth,
        "physics_mode": "pinn",
        "optimizer": "adam",
        "augmented_node": True,
        "rollout_steps": K,
        "collocation": "rollout",
        "solver_method": args.solver,
        "epochs": args.epochs if not use_alm else None,
        "alm_outer": args.alm_outer if use_alm else None,
        "alm_inner": args.alm_inner if use_alm else None,
        "num_steps": K,
        "train_data_loss": epoch_log["L_data"][-1],
        "train_physics_loss": epoch_log["L_phys"][-1],
        "train_total_loss": epoch_log["L_total"][-1],
        "train_mse": float(train_mse),
        "train_sse": float(train_sse),
        "train_rollout_mse": train_rollout_mse,
        "train_rollout_l2_avg": train_rollout_l2_avg,
        "train_rollout_per_step_l2": train_per_step_l2.tolist(),
        "test_mse": float(test_mse),
        "test_sse": float(test_sse),
        "test_rollout_mse": float(test_rollout_mse),
        "test_rollout_sse": float(test_rollout_sse),
        "test_rel_l2_avg": test_rel_l2_avg,
        "test_rollout_per_step_l2": test_rollout_per_step_l2.tolist(),
        "test_rollout_per_step_rel": test_rollout_per_step_rel.tolist(),
        "test_horizon_unified": args.test_horizon,
        "test_dt_unified": args.dt,
    }
    print(f"{log_prefix}DONE  train_rollout_l2_avg={train_rollout_l2_avg:.3e}  "
          f"test_rel_l2_avg={test_rel_l2_avg:.3f}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    case = f"b{fmt_tag(args.b)}_hor{fmt_tag(args.train_horizon)}.json"
    with (out_dir / case).open("w") as f:
        json.dump(metrics, f, indent=2)
    ckpt_dir = out_dir / "ckpts"
    ckpt_dir.mkdir(exist_ok=True)
    torch.save(net.state_dict(),
               ckpt_dir / f"b{fmt_tag(args.b)}_hor{fmt_tag(args.train_horizon)}.pt")
    return metrics


def fmt_tag(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--b", type=float, required=True)
    p.add_argument("--train-horizon", type=float, required=True)
    p.add_argument("--test-horizon", type=float, default=20.0)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--train-theta", type=float, default=1.7)
    p.add_argument("--test-theta", type=float, default=2.8)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--lamb", type=float, default=1.0)
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--solver", type=str, default="euler",
                   choices=["euler", "rk4", "midpoint"])
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--constraint-method", type=str, default="penalty",
                   choices=["penalty", "alm"])
    p.add_argument("--alm-outer", type=int, default=20)
    p.add_argument("--alm-inner", type=int, default=30)
    p.add_argument("--alm-penalty", type=float, default=1.0)
    p.add_argument("--alm-penalty-growth", type=float, default=1.05)
    args = p.parse_args()
    train_one(args)


if __name__ == "__main__":
    main()
