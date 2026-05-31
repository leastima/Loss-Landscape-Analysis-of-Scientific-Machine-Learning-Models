#!/usr/bin/env python3
"""
Single-cell wave: LBFGS (run_experiment / train_utils) vs RoPINN region optimization.

Same PDE as run_experiment (beta=2, c configurable), num_res collocation, seed 0.
RoPINN logic adapted from RoPINN/1d_wave_region_optimization.py with matching c, beta, and
network width (50x5) aligned to run_experiment defaults.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from torch.optim import LBFGS
from tqdm import tqdm

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "RoPINN"))

from src.models import PINN
from src.train_utils import (
    get_data,
    get_pde,
    init_weights,
    predict,
    set_random_seed,
)

ROPINN_DIR = ROOT / "RoPINN"


def wave_exact(x: np.ndarray, t: np.ndarray, c: float, beta: float) -> np.ndarray:
    return (
        np.sin(np.pi * x) * np.cos(c * np.pi * t)
        + 0.5 * np.sin(beta * np.pi * x) * np.cos(c * beta * np.pi * t)
    )


def eval_test_l2re(model, device, c: float, beta: float, n_x: int = 257, n_t: int = 101) -> float:
    x = np.linspace(0, 1, n_x)
    t = np.linspace(0, 1, n_t)
    xx, tt = np.meshgrid(x, t)
    pts = np.stack([xx.ravel(), tt.ravel()], axis=1).astype(np.float32)
    u_true = wave_exact(pts[:, 0], pts[:, 1], c, beta)
    xt = torch.tensor(pts, device=device)
    with torch.no_grad():
        pred = model(xt[:, 0:1], xt[:, 1:2])[:, 0].cpu().numpy()
    num = np.linalg.norm(pred - u_true)
    den = np.linalg.norm(u_true)
    return float(num / max(den, 1e-30))


def train_lbfgs(
    *,
    c: float,
    beta: float,
    num_res: int,
    seed: int,
    set_idx: int,
    device: torch.device,
    num_epochs: int,
    max_iter: int,
    L: float,
    n_x: int,
    n_t: int,
) -> dict:
    pde_params = json.dumps({"beta": beta, "c": c})
    set_random_seed(seed)
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=5).to(device)
    model.apply(init_weights)
    x_range, t_range, loss_func, _, _ = get_pde("wave", pde_params, "mse")
    opt = LBFGS(
        model.parameters(),
        lr=1.0,
        max_iter=max_iter,
        history_size=50,
        line_search_fn="strong_wolfe",
    )
    set_random_seed(set_idx)
    x, t, _ = get_data(
        x_range, t_range, n_x, n_t, random=True, num_res_samples=num_res, device=str(device)
    )

    loss_hist = []
    for _ in range(num_epochs):
        model.train()

        def closure():
            opt.zero_grad()
            out = predict(x, t, model)
            lr_, lb_, li_ = loss_func(x, t, out)
            loss = L * lr_ + lb_ + li_
            loss_hist.append(float(loss.detach().item()))
            loss.backward()
            return loss

        opt.step(closure)

    model.eval()
    out = predict(x, t, model)
    lr_, lb_, li_ = loss_func(x, t, out)
    train_loss = float((L * lr_ + lb_ + li_).detach().item())
    test_l2 = eval_test_l2re(model, device, c, beta)
    return {
        "method": "lbfgs",
        "train_loss": train_loss,
        "test_l2re": test_l2,
        "loss_history": loss_hist[-20:],
        "n_params": sum(p.numel() for p in model.parameters()),
        "model": model,
    }


def train_ropinn_region(
    *,
    c: float,
    beta: float,
    num_res: int,
    seed: int,
    set_idx: int,
    device: torch.device,
    n_iters: int,
    max_iter: int,
    L: float,
    n_x: int,
    n_t: int,
    initial_region: float,
    sample_num: int,
    past_iterations: int,
) -> dict:
    pde_params = json.dumps({"beta": beta, "c": c})
    c2 = float(c) ** 2
    x_range, t_range, _, _, _ = get_pde("wave", pde_params, "mse")
    set_random_seed(seed)
    model = PINN(in_dim=2, hidden_dim=50, out_dim=1, num_layer=5).to(device)
    model.apply(init_weights)

    set_random_seed(set_idx)
    x, t, _ = get_data(
        x_range, t_range, n_x, n_t, random=True, num_res_samples=num_res, device=str(device)
    )
    x_res, x_left, x_upper, x_lower = x[0], x[1], x[2], x[3]
    t_res, t_left, t_upper, t_lower = t[0], t[1], t[2], t[3]

    optim = LBFGS(model.parameters(), lr=1.0, max_iter=max_iter, line_search_fn="strong_wolfe")
    pi = torch.tensor(np.pi, dtype=torch.float32, device=device)

    gradient_list_overall: list[np.ndarray] = []
    gradient_list_temp: list[np.ndarray] = []
    gradient_variance = 1.0
    loss_track: list[list[float]] = []

    for _ in tqdm(range(n_iters), desc="RoPINN"):
        def closure():
            nonlocal gradient_list_temp
            x_samp, t_samp = [], []
            for _ in range(sample_num):
                scale = np.clip(initial_region / gradient_variance, 0.0, 0.01)
                x_samp.append(
                    x_res
                    + (torch.rand_like(x_res) * scale)
                )
                t_samp.append(
                    t_res
                    + (torch.rand_like(t_res) * scale)
                )
            x_region = torch.clamp(torch.cat(x_samp, dim=0), 0.0, 1.0)
            t_region = torch.clamp(torch.cat(t_samp, dim=0), 0.0, 1.0)

            pred_res = model(x_region, t_region)
            pred_left = model(x_left, t_left)
            pred_upper = model(x_upper, t_upper)
            pred_lower = model(x_lower, t_lower)

            u_x = torch.autograd.grad(
                pred_res, x_region, torch.ones_like(pred_res), create_graph=True, retain_graph=True
            )[0]
            u_xx = torch.autograd.grad(
                u_x, x_region, torch.ones_like(pred_res), create_graph=True, retain_graph=True
            )[0]
            u_t = torch.autograd.grad(
                pred_res, t_region, torch.ones_like(pred_res), create_graph=True, retain_graph=True
            )[0]
            u_tt = torch.autograd.grad(
                u_t, t_region, torch.ones_like(pred_res), create_graph=True, retain_graph=True
            )[0]

            loss_res = torch.mean((u_tt - c2 * u_xx) ** 2)
            loss_bc = torch.mean(pred_upper**2) + torch.mean(pred_lower**2)
            u_t_left = torch.autograd.grad(
                pred_left, t_left, torch.ones_like(pred_left), create_graph=True, retain_graph=True
            )[0]
            ic_target = torch.sin(pi * x_left[:, 0]) + 0.5 * torch.sin(beta * pi * x_left[:, 0])
            loss_ic = torch.mean((pred_left[:, 0] - ic_target) ** 2) + torch.mean(u_t_left**2)

            loss_track.append([loss_res.item(), loss_ic.item(), loss_bc.item()])
            loss = L * loss_res + loss_ic + loss_bc
            optim.zero_grad()
            loss.backward(retain_graph=True)
            gradient_list_temp.append(
                torch.cat(
                    [
                        (p.grad.view(-1) if p.grad is not None else torch.zeros(1, device=device))
                        for p in model.parameters()
                    ]
                )
                .detach()
                .cpu()
                .numpy()
            )
            return loss

        loss_val = optim.step(closure)
        if loss_val is not None and not torch.isfinite(loss_val):
            print(f"RoPINN: non-finite loss at outer iter, stopping early")
            break
        gradient_list_overall.append(np.mean(np.array(gradient_list_temp), axis=0))
        gradient_list_overall = gradient_list_overall[-past_iterations:]
        g_arr = np.array(gradient_list_overall)
        gradient_variance = float(
            (np.std(g_arr, axis=0) / (np.mean(np.abs(g_arr), axis=0) + 1e-6)).mean()
        )
        if gradient_variance == 0:
            gradient_variance = 1.0
        gradient_list_temp = []

    finite = [e for e in loss_track if all(np.isfinite(e))]
    last = finite[-1] if finite else [np.nan, np.nan, np.nan]
    train_loss = float(L * last[0] + last[1] + last[2])
    test_l2 = eval_test_l2re(model, device, c, beta)
    return {
        "method": "ropinn_region",
        "train_loss": train_loss,
        "test_l2re": test_l2,
        "loss_res": float(last[0]),
        "loss_ic": float(last[1]),
        "loss_bc": float(last[2]),
        "final_gradient_variance": gradient_variance,
        "n_params": sum(p.numel() for p in model.parameters()),
        "model": model,
    }


def plot_error_fields(
    models: dict[str, nn.Module],
    device: torch.device,
    c: float,
    beta: float,
    out_path: Path,
) -> None:
    n_x, n_t = 257, 101
    x = np.linspace(0, 1, n_x)
    t = np.linspace(0, 1, n_t)
    xx, tt = np.meshgrid(x, t)
    u_true = wave_exact(xx, tt, c, beta)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))
    for ax, (label, model) in zip(axes, models.items()):
        pts = np.stack([xx.ravel(), tt.ravel()], axis=1).astype(np.float32)
        xt = torch.tensor(pts, device=device)
        with torch.no_grad():
            pred = model(xt[:, 0:1], xt[:, 1:2])[:, 0].cpu().numpy().reshape(n_t, n_x)
        err = np.abs(pred - u_true)
        im = ax.imshow(err, origin="lower", aspect="auto", extent=[0, 1, 0, 1], cmap="magma")
        ax.set_title(f"{label}\nrel-L2={eval_test_l2re(model, device, c, beta):.4g}")
        ax.set_xlabel("x")
        ax.set_ylabel("t")
        fig.colorbar(im, ax=ax, fraction=0.046)
    fig.suptitle(f"|u_pred - u_exact|  (c={c}, beta={beta})", fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def plot_comparison(metrics: dict, out_path: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 4))
    methods = ["lbfgs", "ropinn_region"]
    labels = ["LBFGS", "RoPINN region"]
    colors = ["#4c72b0", "#dd8452"]
    for ax, key, ylab in zip(
        axes,
        ["train_loss", "test_l2re"],
        ["Train loss (PINN total)", "Test rel-L2 error"],
    ):
        vals = [metrics[m][key] for m in methods]
        bars = ax.bar(labels, vals, color=colors)
        ax.set_ylabel(ylab)
        ax.set_title(ylab)
        for b, v in zip(bars, vals):
            ax.text(b.get_x() + b.get_width() / 2, v, f"{v:.4g}", ha="center", va="bottom", fontsize=9)
    fig.suptitle(title, fontsize=12)
    fig.tight_layout()
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--c", type=float, default=4.0)
    ap.add_argument("--beta", type=float, default=2.0)
    ap.add_argument("--num-res", type=int, default=100)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--set-idx", type=int, default=0)
    ap.add_argument("--device", type=str, default="cpu")
    ap.add_argument("--lbfgs-epochs", type=int, default=1)
    ap.add_argument("--lbfgs-max-iter", type=int, default=1000)
    ap.add_argument("--ropinn-iters", type=int, default=1000)
    ap.add_argument("--ropinn-max-iter", type=int, default=20)
    ap.add_argument("--initial-region", type=float, default=1e-4)
    ap.add_argument("--sample-num", type=int, default=1)
    ap.add_argument("--past-iterations", type=int, default=10)
    ap.add_argument("--L", type=float, default=1.0)
    ap.add_argument("--out-dir", type=str, default="output_wave_lbfgs_vs_ropinn_cell")
    args = ap.parse_args()

    device = torch.device(args.device if torch.cuda.is_available() or args.device == "cpu" else "cpu")
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"device={device}  c={args.c}  beta={args.beta}  num_res={args.num_res}  seed={args.seed}")
    print("LBFGS: standard PINN + LBFGS on random collocation (train_utils)")
    print("RoPINN: region MC sampling + trust calibration (RoPINN/1d_wave_region_optimization.py)")

    lbfgs_m = train_lbfgs(
        c=args.c,
        beta=args.beta,
        num_res=args.num_res,
        seed=args.seed,
        set_idx=args.set_idx,
        device=device,
        num_epochs=args.lbfgs_epochs,
        max_iter=args.lbfgs_max_iter,
        L=args.L,
        n_x=257,
        n_t=101,
    )
    print("LBFGS:", lbfgs_m)

    ropinn_m = train_ropinn_region(
        c=args.c,
        beta=args.beta,
        num_res=args.num_res,
        seed=args.seed,
        set_idx=args.set_idx,
        device=device,
        n_iters=args.ropinn_iters,
        max_iter=args.ropinn_max_iter,
        L=args.L,
        n_x=257,
        n_t=101,
        initial_region=args.initial_region,
        sample_num=args.sample_num,
        past_iterations=args.past_iterations,
    )
    print("RoPINN:", ropinn_m)

    def _json_metrics(m: dict) -> dict:
        return {k: v for k, v in m.items() if k != "model"}

    payload = {
        "c": args.c,
        "beta": args.beta,
        "num_res": args.num_res,
        "seed": args.seed,
        "set_idx": args.set_idx,
        "network": "PINN 50x5",
        "lbfgs": _json_metrics(lbfgs_m),
        "ropinn": _json_metrics(ropinn_m),
        "note": (
            "RoPINN implementation in repo under RoPINN/; not wired into run_experiment.py. "
            "This script matches PDE coefficients and collocation count to train_utils."
        ),
    }
    json_path = out_dir / "metrics.json"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    plot_comparison(
        {"lbfgs": _json_metrics(lbfgs_m), "ropinn_region": _json_metrics(ropinn_m)},
        out_dir / "compare_bar.png",
        f"Wave c={args.c}  N_f={args.num_res}  seed={args.seed}",
    )
    plot_error_fields(
        {"LBFGS": lbfgs_m["model"], "RoPINN": ropinn_m["model"]},
        device,
        args.c,
        args.beta,
        out_dir / "error_fields.png",
    )
    print(f"wrote {json_path}, {out_dir / 'compare_bar.png'}, {out_dir / 'error_fields.png'}")


if __name__ == "__main__":
    main()
