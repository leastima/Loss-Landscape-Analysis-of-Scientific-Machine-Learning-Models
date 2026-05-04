#!/usr/bin/env python3
"""Train a vanilla NeuralODE on the damped pendulum and plot rollout
relative error vs time, mimicking the standard-model curve in the
PCL paper figure.

Standard model = data-only Neural-ODE (no physics term).
"""
from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torchdiffeq

_HERE = os.path.dirname(os.path.abspath(__file__))
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

from run_sweep_horizon_physics import (  # noqa: E402
    ShallowODE,
    build_data,
    build_loader,
    numpy_to_torch,
    set_seed,
    train_odenet,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--b", type=float, default=0.05,
                   help="Damping coefficient (1/b = 20 -> lightly damped, hard).")
    p.add_argument("--train-horizon", type=float, default=20.0)
    p.add_argument("--rollout-horizon", type=float, default=30.0)
    p.add_argument("--fixed-dt", type=float, default=0.05)
    p.add_argument("--rollout-dt", type=float, default=0.05)
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--learning-rate", type=float, default=1e-3)
    p.add_argument("--epochs", type=int, default=600)
    p.add_argument("--updates-per-epoch", type=int, default=13)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=str,
                   default="neuralode_rollout_error.png")
    return p.parse_args()


def rollout_per_step_relerr(model, data, dt_step, method="euler"):
    """Autoregressive rollout from x[:,0]; return per-step relative error
    aligned with t = dt, 2*dt, ... (length T-1)."""
    model.eval()
    device = data.device
    with torch.no_grad():
        pred_states = [data[:, 0]]
        time_grid = torch.tensor([0.0, dt_step], dtype=data.dtype, device=device)
        for _ in range(data.shape[1] - 1):
            x = pred_states[-1].unsqueeze(0)
            nxt = torchdiffeq.odeint(model, x, time_grid, method=method)[-1, 0, :]
            pred_states.append(nxt)
        preds = torch.stack(pred_states, dim=1)
        err = preds[:, 1:] - data[:, 1:]
        rel = torch.norm(err.T, dim=1) / torch.clamp(
            torch.norm(data[:, 1:].T, dim=1), min=1e-12
        )
    return rel.cpu().numpy()


def main():
    args = parse_args()
    device = torch.device(args.device)
    set_seed(args.seed)

    print(f"[setup] b={args.b}  T_train={args.train_horizon}  "
          f"T_test={args.rollout_horizon}  dt={args.fixed_dt}  device={device}")

    # 1) Training data: damped pendulum at the SAME b on a short horizon.
    xtrain, _, dt_train, _ = build_data(
        b=args.b,
        dt=args.fixed_dt,
        dt_test=args.rollout_dt,
        tmax=args.train_horizon,
        train_theta=1.7,
        test_theta=2.8,
        representation="state",
    )
    loader = build_loader(xtrain, dt_train, args.batch_size)
    loader_dev = [
        (inp.to(device), tgt.to(device), dt_b.to(device), idx)
        for inp, tgt, dt_b, idx in loader
    ]

    # 2) Vanilla Neural-ODE (data MSE only).
    net = ShallowODE(in_dim=2, out_dim=2, hidden=args.hidden).to(device)
    print(f"[train] vanilla NeuralODE for {args.epochs} epochs ...")
    net, l1, _, _, _ = train_odenet(
        loader_dev,
        model=net,
        method="euler",
        learning_rate=args.learning_rate,
        weight_decay=0.0,
        epochs=args.epochs,
        optimizer_name="Adam",
        lamb=0.0,
        rho=0.0,
        physics_mode="pinn",
        constraint_method="penalty",
        damp_b=args.b,
        updates_per_epoch=args.updates_per_epoch,
    )
    print(f"[train] final L1 (data MSE) = {l1[-1]:.3e}")

    # 3) Long rollout test trajectory (test theta differs from train).
    _, xtest_long, _, dt_test_long = build_data(
        b=args.b,
        dt=args.fixed_dt,
        dt_test=args.rollout_dt,
        tmax=args.rollout_horizon,
        train_theta=1.7,
        test_theta=2.8,
        representation="state",
    )
    data = numpy_to_torch(xtest_long, dtype=torch.float32, device=device)
    dt_step = float(dt_test_long[0])
    rel = rollout_per_step_relerr(net, data, dt_step, method="euler")
    n_steps = data.shape[1] - 1
    times = np.arange(1, n_steps + 1) * dt_step
    print(f"[rollout] {n_steps} steps, dt={dt_step}, "
          f"final rel err = {rel[-1]:.3f}, mean = {rel.mean():.3f}")

    # 4) Plot.
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(times, rel, color="tab:blue", linewidth=2.0, label="NeuralODE")
    ax.set_xlabel("time, t")
    ax.set_ylabel("Forecasting Relative Error")
    ax.legend(loc="upper left", frameon=False)
    ax.grid(alpha=0.3)
    ax.set_xlim(0, times[-1])
    ymax = max(rel.max() * 1.1, 0.5)
    ax.set_ylim(0, ymax)
    fig.tight_layout()

    out_path = Path(args.out).resolve()
    fig.savefig(out_path, dpi=150)
    np.save(out_path.with_suffix(".npy"),
            np.stack([times, rel], axis=0))
    print(f"[saved] {out_path}\n        {out_path.with_suffix('.npy')}")


if __name__ == "__main__":
    main()
