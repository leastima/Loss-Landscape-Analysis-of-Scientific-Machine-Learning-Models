#!/usr/bin/env python3
"""
Train (or load) a 1D convection PINN at beta=5 and plot 3D loss landscape
(Hessian top-2 directions + filter-wise norm), matching visualize_landscape.py / paper Fig. 21 style.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.models import PINN
from src.train_utils import get_pde, init_weights, predict, set_random_seed
from visualize_landscape import loss_landscape_2d, loss_landscape_3d

plt.show = lambda *a, **k: None


def load_training_data(dataset_path: Path, set_idx: int, device: str):
    training_set = dataset_path / f"train_{set_idx}.pt"
    if not training_set.is_file():
        raise FileNotFoundError(f"Missing dataset: {training_set}")
    data = torch.load(training_set, map_location=device, weights_only=False)
    x = (data["x_res"], data["x_left"], data["x_upper"], data["x_lower"])
    t = (data["t_res"], data["t_left"], data["t_upper"], data["t_lower"])
    return x, t


def train_pinn(
    model,
    x,
    t,
    loss_func,
    device: str,
    epochs: int,
    lr: float,
    log_every: int = 500,
):
    model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = []
    for epoch in range(1, epochs + 1):
        model.train()
        opt.zero_grad()
        preds = predict(x, t, model)
        loss_res, loss_bc, loss_ic = loss_func(x, t, preds)
        loss = loss_res + loss_bc + loss_ic
        loss.backward()
        opt.step()
        total = float(loss.item())
        history.append(total)
        if epoch == 1 or epoch % log_every == 0 or epoch == epochs:
            print(
                f"  epoch {epoch:5d}/{epochs}  total={total:.4e}  "
                f"res={loss_res.item():.4e}  bc={loss_bc.item():.4e}  ic={loss_ic.item():.4e}"
            )
    return history


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--beta", type=float, default=5.0)
    parser.add_argument("--num-res", type=int, default=100, help="N_f collocation count.")
    parser.add_argument("--set-idx", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num-layers", type=int, default=4)
    parser.add_argument("--num-neurons", type=int, default=50)
    parser.add_argument("--epochs", type=int, default=10000, help="Adam epochs before landscape.")
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--radius", type=float, default=0.4)
    parser.add_argument("--grid-3d", type=int, default=81)
    parser.add_argument("--grid-2d", type=int, default=51)
    parser.add_argument("--retrain", action="store_true")
    parser.add_argument("--skip-landscape", action="store_true")
    parser.add_argument(
        "--out-dir",
        type=str,
        default="loss_landscape/convection_beta5_nf100",
    )
    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = (
        ROOT / "dataset" / "system_convection" / f"N_f_{args.num_res}" / f"beta_{float(args.beta)}"
    )
    ckpt_path = out_dir / f"seed_{args.seed}.pt"
    meta_path = out_dir / "meta.json"

    pde_params = json.dumps({"beta": args.beta})
    x_range, t_range, loss_func, pde_coefs, _ = get_pde("convection", pde_params, "mse")

    set_random_seed(args.seed)
    model = PINN(
        in_dim=2,
        hidden_dim=args.num_neurons,
        out_dim=1,
        num_layer=args.num_layers,
    ).to(device)
    model.apply(init_weights)

    if ckpt_path.is_file() and not args.retrain:
        model.load_state_dict(torch.load(ckpt_path, map_location=device, weights_only=True))
        print(f"[load] {ckpt_path}")
    else:
        print(
            f"[train] convection beta={args.beta}  N_f={args.num_res}  "
            f"Adam {args.epochs} epochs  seed={args.seed}"
        )
        x, t = load_training_data(dataset_path, args.set_idx, device)
        history = train_pinn(model, x, t, loss_func, device, args.epochs, args.lr)
        torch.save(model.state_dict(), ckpt_path)
        meta = {
            "beta": args.beta,
            "num_res": args.num_res,
            "seed": args.seed,
            "epochs": args.epochs,
            "final_loss": history[-1] if history else None,
            "num_layers": args.num_layers,
            "num_neurons": args.num_neurons,
        }
        with meta_path.open("w") as f:
            json.dump(meta, f, indent=2)
        print(f"[saved] {ckpt_path}")

    if args.skip_landscape:
        return

    x, t = load_training_data(dataset_path, args.set_idx, device)
    plot_dir = out_dir / "plots"
    plot_dir.mkdir(parents=True, exist_ok=True)

    tag = f"beta{args.beta:g}_nf{args.num_res}"
    path_3d = plot_dir / f"loss_landscape_3d_{tag}.png"
    path_2d = plot_dir / f"loss_landscape_2d_{tag}.png"

    print(f"[landscape 3D] grid={args.grid_3d} radius={args.radius}")
    loss_landscape_3d(
        model=model,
        predict=predict,
        loss_func=loss_func,
        x=x,
        t=t,
        radius=args.radius,
        grid=args.grid_3d,
        log_scale=True,
        device=device,
        save_path=str(path_3d),
        elev=30,
        azim=135,
    )
    plt.close("all")

    print(f"[landscape 2D] grid={args.grid_2d}")
    loss_landscape_2d(
        model=model,
        predict=predict,
        loss_func=loss_func,
        x=x,
        t=t,
        radius=args.radius,
        grid=args.grid_2d,
        log_scale=True,
        device=device,
        save_path=str(path_2d),
    )
    plt.close("all")

    print(f"[done] {path_3d}\n       {path_2d}")


if __name__ == "__main__":
    main()
