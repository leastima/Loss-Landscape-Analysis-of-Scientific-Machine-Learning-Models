#!/usr/bin/env python3
"""
Train Neural ODE (Adam, 600 epochs) for data-only vs PINN loss at one or more 1/b,
then plot 3D loss landscapes (Hessian top-2 directions, Li et al. filter norm).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_sweep_horizon_physics import (
    ShallowODE,
    build_data,
    build_loader,
    compute_batch_losses,
    fmt_tag,
    loader_to_full_batch,
    save_cell_checkpoint,
    set_seed,
    train_odenet,
)
from visualize_landscape import loss_landscape_3d

plt.show = lambda *a, **k: None


def dummy_predict(x, t, model):
    p = next(model.parameters())
    return (p.reshape(-1)[0] * 0.0,)


def make_ode_loss_func(
    model,
    inputs,
    targets,
    dt_step,
    batch_idx,
    physics_mode: str,
    damp_b: float,
    lamb: float,
):
    def loss_func(x, t, outputs):
        L1, _, L3, _, _ = compute_batch_losses(
            model,
            inputs,
            targets,
            batch_idx,
            dt_step,
            method="euler",
            physics_mode=physics_mode,
            damp_b=damp_b,
            lamb=lamb,
            rho=0.0,
            region_samples=1,
            region_max_radius=0.0,
            region_gradient_variance=1.0,
            constraint_method="penalty",
        )
        z = torch.zeros((), dtype=L1.dtype, device=L1.device)
        if physics_mode == "none":
            return z, L1, z
        return lamb * L3, L1, z

    return loss_func


def train_one(
    physics_mode: str,
    lamb: float,
    damp_b: float,
    train_horizon: float,
    seed: int,
    epochs: int,
    learning_rate: float,
    hidden: int,
    batch_size: int,
    fixed_dt: float,
    ckpt_path: Path,
    device: str,
):
    set_seed(seed)
    b = damp_b
    xtrain, _, dt_train, _ = build_data(
        b=b,
        dt=fixed_dt,
        dt_test=fixed_dt,
        tmax=train_horizon,
        train_theta=1.7,
        test_theta=2.8,
        representation="state",
    )
    loader = build_loader(xtrain, dt_train, batch_size)
    model = ShallowODE(in_dim=2, hidden=hidden, out_dim=2, Act=torch.nn.Tanh).to(device)
    model, loss_l1, _, loss_l3, loss_total = train_odenet(
        loader,
        model=model,
        method="euler",
        learning_rate=learning_rate,
        epochs=epochs,
        optimizer_name="Adam",
        lamb=lamb,
        physics_mode=physics_mode,
        damp_b=damp_b,
        updates_per_epoch=len(loader),
    )
    meta = {
        "physics_mode": physics_mode,
        "lamb": lamb,
        "b": b,
        "inv_b": 1.0 / b,
        "train_horizon": train_horizon,
        "seed": seed,
        "epochs": epochs,
        "hidden": hidden,
        "state_representation": "state",
        "final_data_loss": float(loss_l1[-1]),
        "final_physics_loss": float(loss_l3[-1]),
        "final_total_loss": float(loss_total[-1]),
    }
    save_cell_checkpoint(ckpt_path, model, meta)
    return model, meta


def load_or_train(
    label: str,
    physics_mode: str,
    lamb: float,
    inv_b: float,
    args,
    out_dir: Path,
    device: str,
):
    tag = fmt_tag(inv_b)
    ckpt_path = out_dir / "checkpoints" / f"{label}_invb{tag}_seed{args.seed}.pt"
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    if ckpt_path.is_file() and not args.retrain:
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        hidden = int(ckpt.get("hidden", args.hidden))
        model = ShallowODE(in_dim=2, hidden=hidden, out_dim=2, Act=torch.nn.Tanh).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        meta = {k: ckpt.get(k) for k in ckpt if k != "state_dict"}
        print(f"[load] {ckpt_path}")
        return model, meta, physics_mode, lamb

    print(f"[train] {label}  physics_mode={physics_mode}  lamb={lamb}")
    model, meta = train_one(
        physics_mode=physics_mode,
        lamb=lamb,
        damp_b=1.0 / inv_b,
        train_horizon=args.train_horizon,
        seed=args.seed,
        epochs=args.epochs,
        learning_rate=args.learning_rate,
        hidden=args.hidden,
        batch_size=args.batch_size,
        fixed_dt=args.fixed_dt,
        ckpt_path=ckpt_path,
        device=device,
    )
    return model, meta, physics_mode, lamb


def plot_landscape(
    model,
    physics_mode: str,
    lamb: float,
    damp_b: float,
    train_horizon: float,
    fixed_dt: float,
    batch_size: int,
    device: str,
    save_path: Path,
    radius: float,
    grid: int,
    loss_comp_hint: str,
):
    b = damp_b
    xtrain, _, dt_train, _ = build_data(
        b=b,
        dt=fixed_dt,
        dt_test=fixed_dt,
        tmax=train_horizon,
        train_theta=1.7,
        test_theta=2.8,
        representation="state",
    )
    loader = build_loader(xtrain, dt_train, batch_size)
    inputs, targets, dt_tensor, batch_idx = loader_to_full_batch(loader)
    inputs = inputs.to(device)
    targets = targets.to(device)
    batch_idx = batch_idx.to(device).long()
    dt_step = float(dt_tensor.reshape(-1)[0].item())
    model = model.to(device)

    loss_func = make_ode_loss_func(
        model, inputs, targets, dt_step, batch_idx, physics_mode, damp_b, lamb
    )
    dummy_x = torch.zeros(1, device=device)
    dummy_t = torch.zeros(1, device=device)
    print(f"[landscape] {save_path.name}  grid={grid}  radius={radius}  ({loss_comp_hint})")
    loss_landscape_3d(
        model=model,
        predict=dummy_predict,
        loss_func=loss_func,
        x=dummy_x,
        t=dummy_t,
        radius=radius,
        grid=grid,
        log_scale=True,
        device=device,
        save_path=str(save_path),
        elev=30,
        azim=135,
    )
    plt.close("all")


def run_inv_b(inv_b: float, args, base_out: Path, device: str) -> None:
    tag = fmt_tag(inv_b)
    out_dir = base_out / f"invb{tag}"
    out_dir.mkdir(parents=True, exist_ok=True)
    damp_b = 1.0 / inv_b

    configs = [
        ("data_only", "none", 0.0),
        ("pinn", "pinn", args.lamb),
    ]
    records = []
    for label, physics_mode, lamb in configs:
        model, meta, pm, lam = load_or_train(
            label, physics_mode, lamb, inv_b, args, out_dir, device
        )
        records.append({"label": label, "inv_b": inv_b, "physics_mode": pm, "lamb": lam, **meta})

    with (out_dir / "train_summary.json").open("w") as f:
        json.dump(records, f, indent=2)

    if args.skip_landscape:
        return

    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    for label, physics_mode, lamb in configs:
        ckpt_path = out_dir / "checkpoints" / f"{label}_invb{tag}_seed{args.seed}.pt"
        ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
        model = ShallowODE(
            in_dim=2, hidden=int(ckpt["hidden"]), out_dim=2, Act=torch.nn.Tanh
        ).to(device)
        model.load_state_dict(ckpt["state_dict"])
        model.eval()
        title = (
            f"1/b={inv_b:g} data only"
            if physics_mode == "none"
            else f"1/b={inv_b:g} PINN (λ={lamb})"
        )
        save_path = plot_dir / f"loss_landscape_3d_{label}.png"
        plot_landscape(
            model,
            physics_mode,
            lamb,
            damp_b,
            args.train_horizon,
            args.fixed_dt,
            args.batch_size,
            device,
            save_path,
            args.radius,
            args.grid,
            title,
        )

    print(f"[done] 1/b={inv_b:g} -> {out_dir}")


def main():
    parser = argparse.ArgumentParser(
        description="Neural ODE loss landscape: data vs PINN for one or more 1/b."
    )
    parser.add_argument(
        "--inv-b",
        type=float,
        nargs="+",
        default=[1.0, 15.0],
        help="One or more 1/b values (e.g. 1 15).",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=int, default=600)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--hidden", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--fixed-dt", type=float, default=0.05)
    parser.add_argument("--train-horizon", type=float, default=1.0, help="Training trajectory length (s).")
    parser.add_argument("--lamb", type=float, default=1.0, help="Physics weight for PINN mode.")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="landscape_neuralode",
        help="Base output dir; each 1/b writes to <out-dir>/invb<tag>/",
    )
    parser.add_argument("--radius", type=float, default=0.4)
    parser.add_argument("--grid", type=int, default=81, help="Grid points per axis for 3D surface.")
    parser.add_argument("--retrain", action="store_true", help="Force retrain even if checkpoints exist.")
    parser.add_argument("--skip-landscape", action="store_true", help="Only train / save checkpoints.")
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    base_out = Path(args.out_dir)
    base_out.mkdir(parents=True, exist_ok=True)

    for inv_b in args.inv_b:
        print(f"\n=== 1/b = {inv_b:g} (b = {1.0 / inv_b:g}) ===")
        run_inv_b(inv_b, args, base_out, device)

    print(f"\n[all done] base output: {base_out}")


if __name__ == "__main__":
    main()
