#!/usr/bin/env python3
"""Pilot NNCG hyperparameter search on a few grid cells (from LBFGS pretrain)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_sweep_horizon_physics import (  # noqa: E402
    ShallowODE,
    build_data,
    build_loader,
    fmt_tag,
    numpy_to_torch,
    rollout_metrics,
    set_seed,
    train_odenet,
    trajectory_metrics,
)

PRETRAIN = ROOT / "sweep_horizon_physics_lbfgs1000_5seeds"
PILOT_CELLS = [
    (1.0, 2.0, 0),
    (1.0, 10.0, 0),
    (1.0, 20.0, 0),
    (0.5, 10.0, 0),
]

CONFIGS = [
    {
        "name": "old_baseline",
        "lr": 1e-3,
        "mu": 1e-2,
        "line_search": "armijo",
        "armijo_alpha": 0.1,
        "use_double": False,
    },
    {
        "name": "relaxed_armijo",
        "lr": 1e-2,
        "mu": 1e-2,
        "line_search": "armijo",
        "armijo_alpha": 0.01,
        "use_double": False,
    },
    {
        "name": "large_lr_armijo",
        "lr": 0.5,
        "mu": 0.05,
        "line_search": "armijo",
        "armijo_alpha": 0.01,
        "use_double": False,
    },
    {
        "name": "large_mu_fixed",
        "lr": 0.1,
        "mu": 0.5,
        "line_search": "none",
        "armijo_alpha": 0.01,
        "use_double": False,
    },
    {
        "name": "fixed_lr1_mu01",
        "lr": 1.0,
        "mu": 0.1,
        "line_search": "none",
        "armijo_alpha": 0.01,
        "use_double": False,
    },
]


def weight_delta(pre_sd, post_sd):
    return max(
        (pre_sd[k] - post_sd[k]).abs().max().item()
        for k in pre_sd
    )


def run_cell(cfg, b, horizon, seed, epochs=50):
    pre_ckpt = PRETRAIN / f"checkpoints/b{fmt_tag(b)}_hor{fmt_tag(horizon)}_seed{seed}.pt"
    pre = torch.load(pre_ckpt, map_location="cpu", weights_only=False)
    hidden = int(pre["hidden"])
    state_dim = int(pre["state_dim"])
    rep = pre.get("state_representation", "state")

    set_seed(seed)
    xtrain, _, dt_train, _ = build_data(
        b=b, dt=0.05, dt_test=0.05, tmax=horizon,
        train_theta=1.7, test_theta=2.8, representation=rep,
    )
    _, xtest, _, dt_test = build_data(
        b=b, dt=0.05, dt_test=0.05, tmax=20.0,
        train_theta=1.7, test_theta=2.8, representation=rep,
    )
    loader = build_loader(xtrain, dt_train, 32)
    net = ShallowODE(in_dim=state_dim, hidden=hidden, out_dim=state_dim, Act=torch.nn.Tanh)
    net.load_state_dict(pre["state_dict"])
    pre_sd = {k: v.clone() for k, v in net.state_dict().items()}

    net, *_ = train_odenet(
        loader,
        model=net,
        optimizer_name="NNCG",
        epochs=epochs,
        learning_rate=cfg["lr"],
        lamb=1.0,
        rho=1.0,
        physics_mode="pinn",
        damp_b=b,
        nncg_mu=cfg["mu"],
        nncg_line_search=cfg["line_search"],
        nncg_armijo_alpha=cfg["armijo_alpha"],
        nncg_use_double=cfg["use_double"],
    )

    xt = numpy_to_torch(xtrain, dtype=torch.float32)
    xte = numpy_to_torch(xtest, dtype=torch.float32)
    train_mse, _, _ = trajectory_metrics(xt, net, dt_train, method="euler")
    _, _, _, test_l2 = rollout_metrics(xte, net, dt_test, method="euler")
    d_w = weight_delta(pre_sd, net.state_dict())
    return {
        "train_mse": train_mse,
        "test_global_l2": test_l2,
        "max_weight_delta": d_w,
        "moved": d_w > 1e-12,
    }


def main():
    epochs = int(sys.argv[1]) if len(sys.argv) > 1 else 50
    results = []
    for cfg in CONFIGS:
        row = {"config": cfg["name"], **{k: cfg[k] for k in cfg if k != "name"}}
        cell_metrics = []
        for b, hor, seed in PILOT_CELLS:
            m = run_cell(cfg, b, hor, seed, epochs=epochs)
            m["b"] = b
            m["horizon"] = hor
            m["seed"] = seed
            cell_metrics.append(m)
            print(
                f"[{cfg['name']}] b={b} T={hor}  dW={m['max_weight_delta']:.2e}  "
                f"test_L2={m['test_global_l2']:.4f}  train_mse={m['train_mse']:.2e}"
            )
        row["cells"] = cell_metrics
        row["n_moved"] = sum(1 for c in cell_metrics if c["moved"])
        row["mean_test_l2"] = sum(c["test_global_l2"] for c in cell_metrics) / len(cell_metrics)
        results.append(row)

    out = ROOT / "sweep_horizon_physics_nncg_tune_pilot.json"
    with out.open("w") as f:
        json.dump({"epochs": epochs, "configs": results}, f, indent=2)
    print(f"\nWrote {out}")
    print("Summary (configs with most weight updates):")
    for r in sorted(results, key=lambda x: -x["n_moved"]):
        print(f"  {r['config']:20s}  moved={r['n_moved']}/4  mean_test_L2={r['mean_test_l2']:.4f}")


if __name__ == "__main__":
    main()
