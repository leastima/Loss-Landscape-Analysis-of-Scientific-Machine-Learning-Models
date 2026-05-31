#!/usr/bin/env python3
"""
run_wang_dense_convection.py
============================
Convection PINN + **Adam**, logging **Wang et al. (2025)** metrics **every step**
and periodic **test relative L²**, 3-panel figure (inter / intra / L² vs step).

``--alignment raw``
  * **Intra**  𝒜(g_pde, g_bc, g_ic) on **raw** autograd gradients (pre-step).
  * **Inter**  cosine of consecutive **raw** total-loss gradients (pre-step).

``--alignment adam`` (paper-style, matches default PyTorch Adam **non-capturable** branch)
  After each ``optimizer.step()``, read ``exp_avg``, ``exp_avg_sq``, ``step`` from
  ``optimizer.state[p]`` and build the same **denom** as ``torch.optim.adam``:
  ``denom = sqrt(exp_avg_sq) / sqrt(bias_correction2) + eps``,
  **U = exp_avg / denom** (same direction as ``addcdiv_(exp_avg, denom, -lr/bias_correction1)``).
  * **Inter**: cosine between **U** at step t−1 and **U** at step t (first step: NaN).
  * **Intra**: 𝒜( g̃_pde, g̃_bc, g̃_ic ) with **g̃_i = g_i / denom** per parameter (``g_i``
    from component backward **before** that step; ``denom`` from state **after** step).

Uses **torch.optim.Adam** only for updates — no custom optimizer.

Example
-------
  .venv/bin/python3 run_wang_dense_convection.py --alignment adam --beta 30 --steps 40000 \\
      --seeds 0 --eval-every 200 --out-dir output/wang_dense_convection
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time

import numpy as np
import torch
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, ROOT)

import run_paper_analysis as rpa
from src.models import PINN
from src.train_utils import (
    get_data,
    get_pde,
    get_ref_solutions,
    l2_relative_error,
    parse_params_list,
    predict,
    set_random_seed,
)


def _init_model(model, init_type: str) -> None:
    for m in model.modules():
        if isinstance(m, torch.nn.Linear):
            if init_type == "kaiming":
                torch.nn.init.kaiming_normal_(m.weight, mode="fan_in", nonlinearity="relu")
            else:
                torch.nn.init.xavier_normal_(m.weight)
            torch.nn.init.zeros_(m.bias)


def _flat_grad_total_padded(model, x, t, loss_func):
    model.eval()
    model.zero_grad()
    xr = x[0].detach().requires_grad_(True)
    tr = t[0].detach().requires_grad_(True)
    xf, tf = (xr, x[1], x[2], x[3]), (tr, t[1], t[2], t[3])
    out = predict(xf, tf, model)
    lr, lb, li = loss_func(xf, tf, out)
    (lr + lb + li).backward()
    g = np.concatenate(
        [
            p.grad.detach().cpu().numpy().flatten()
            if p.grad is not None
            else np.zeros(p.numel(), dtype=np.float32)
            for p in model.parameters()
        ]
    )
    model.zero_grad()
    model.train()
    return g.astype(np.float64)


def _chunks_from_flat_np(flat_np: np.ndarray, model: torch.nn.Module, device: str):
    """Split flat numpy grad into per-parameter tensors (same order as model.parameters())."""
    chunks = []
    off = 0
    for p in model.parameters():
        n = p.numel()
        block = flat_np[off : off + n].reshape(p.shape).astype(np.float32)
        chunks.append(torch.from_numpy(block).to(device=p.device, dtype=p.dtype))
        off += n
    return chunks


def _step_int(step_t) -> int:
    if torch.is_tensor(step_t):
        return int(step_t.item())
    return int(step_t)


def _adam_U_flat_after_step(model: torch.nn.Module, optimizer: torch.optim.Adam) -> np.ndarray:
    """
    Direction parallel to PyTorch Adam update: U = exp_avg / denom
    (denom = sqrt(exp_avg_sq)/sqrt(bias_correction2) + eps), after step().
    """
    beta2 = optimizer.param_groups[0]["betas"][1]
    eps = optimizer.param_groups[0]["eps"]
    parts = []
    for p in model.parameters():
        st = optimizer.state[p]
        if not st:
            continue
        exp_avg = st["exp_avg"]
        exp_avg_sq = st["exp_avg_sq"]
        step = _step_int(st["step"])
        bias_correction2 = 1.0 - beta2**step
        denom = exp_avg_sq.sqrt() / math.sqrt(bias_correction2) + eps
        u = exp_avg / denom
        parts.append(u.detach().float().cpu().numpy().flatten())
    if not parts:
        return np.zeros(0, dtype=np.float64)
    return np.concatenate(parts).astype(np.float64)


def _adam_scaled_component_flat(
    model: torch.nn.Module,
    optimizer: torch.optim.Adam,
    comp_chunks: list[torch.Tensor],
) -> np.ndarray:
    """g̃ = g_comp / denom with denom from Adam state (same as inter)."""
    beta2 = optimizer.param_groups[0]["betas"][1]
    eps = optimizer.param_groups[0]["eps"]
    parts = []
    for p, g_comp in zip(model.parameters(), comp_chunks):
        st = optimizer.state[p]
        if not st:
            parts.append(np.zeros(p.numel(), dtype=np.float64))
            continue
        exp_avg_sq = st["exp_avg_sq"]
        step = _step_int(st["step"])
        bias_correction2 = 1.0 - beta2**step
        denom = exp_avg_sq.sqrt() / math.sqrt(bias_correction2) + eps
        gtilde = g_comp / denom
        parts.append(gtilde.detach().float().cpu().numpy().flatten())
    return np.concatenate(parts).astype(np.float64)


def _make_test_grid(x_range, t_range, data_params, device):
    n_x_tr = int(data_params["x_num"])
    n_t_tr = int(data_params["t_num"])
    n_x_test = int((n_x_tr - 1) / 2) + 1
    x_test, t_test, dp_test = get_data(
        x_range,
        t_range,
        n_x_test,
        n_t_tr,
        random=False,
        num_res_samples=1,
        device=device,
    )
    return x_test, t_test, dp_test


@torch.no_grad()
def _test_relative_l2(model, x_test, t_test, pde_type, param_key, param_value, dp_test, device):
    model.eval()
    pde_coefs = parse_params_list(json.dumps({param_key: float(param_value)}))
    preds = torch.vstack(predict(x_test, t_test, model)).cpu().detach().numpy()
    tgt = get_ref_solutions(pde_type, pde_coefs, x_test, t_test, dp_test)
    return float(l2_relative_error(preds, tgt))


def run_one_seed(
    beta: float,
    seed: int,
    init: str,
    num_steps: int,
    nf: int,
    hidden_dim: int,
    num_layers: int,
    lr: float,
    eval_every: int,
    log_every: int,
    device: str,
    data_seed: int,
    alignment: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    set_random_seed(seed)
    model = PINN(in_dim=2, hidden_dim=hidden_dim, out_dim=1, num_layer=num_layers).to(device)
    _init_model(model, init)

    set_random_seed(data_seed)
    x_range, t_range, loss_func, _, _ = get_pde(
        "convection", json.dumps({"beta": float(beta)}), "mse"
    )
    x, t, data_params = get_data(
        x_range, t_range, 257, 101, random=True, num_res_samples=nf, device=device
    )
    x_test, t_test, dp_test = _make_test_grid(x_range, t_range, data_params, device)

    opt = torch.optim.Adam(
        model.parameters(),
        lr=lr,
        betas=(0.9, 0.999),
        eps=1e-8,
        foreach=False,
        fused=False,
    )

    A_intra = np.full(num_steps, np.nan, dtype=np.float64)
    A_inter = np.full(num_steps, np.nan, dtype=np.float64)
    l2_test = np.full(num_steps, np.nan, dtype=np.float64)

    prev_g_tot: np.ndarray | None = None
    prev_U: np.ndarray | None = None
    t0 = time.time()

    for step in range(num_steps):
        gp = rpa._flat_grad_component(model, x, t, loss_func, "pde", device=device)
        gb = rpa._flat_grad_component(model, x, t, loss_func, "bc", device=device)
        gi = rpa._flat_grad_component(model, x, t, loss_func, "ic", device=device)

        if alignment == "raw":
            A_intra[step] = rpa.wang_A_intra_three(gp, gb, gi)
            g_tot = _flat_grad_total_padded(model, x, t, loss_func)
            if prev_g_tot is not None:
                n0 = float(np.linalg.norm(prev_g_tot))
                n1 = float(np.linalg.norm(g_tot))
                A_inter[step] = (
                    float(np.dot(prev_g_tot, g_tot) / (n0 * n1))
                    if n0 > 1e-30 and n1 > 1e-30
                    else np.nan
                )
            prev_g_tot = g_tot.copy()
        else:
            gp_ch = _chunks_from_flat_np(gp, model, device)
            gb_ch = _chunks_from_flat_np(gb, model, device)
            gi_ch = _chunks_from_flat_np(gi, model, device)

        if eval_every > 0 and (step % eval_every == 0 or step == num_steps - 1):
            l2_test[step] = _test_relative_l2(
                model, x_test, t_test, "convection", "beta", beta, dp_test, device
            )

        model.train()
        opt.zero_grad()
        out = predict(x, t, model)
        lr_, lb_, li_ = loss_func(x, t, out)
        loss_total = float((lr_ + lb_ + li_).item())
        (lr_ + lb_ + li_).backward()
        opt.step()

        if alignment == "adam":
            U = _adam_U_flat_after_step(model, opt)
            gtilde_p = _adam_scaled_component_flat(model, opt, gp_ch)
            gtilde_b = _adam_scaled_component_flat(model, opt, gb_ch)
            gtilde_i = _adam_scaled_component_flat(model, opt, gi_ch)
            A_intra[step] = rpa.wang_A_intra_three(gtilde_p, gtilde_b, gtilde_i)
            if prev_U is not None and U.size and prev_U.size:
                n0 = float(np.linalg.norm(prev_U))
                n1 = float(np.linalg.norm(U))
                A_inter[step] = (
                    float(np.dot(prev_U, U) / (n0 * n1))
                    if n0 > 1e-30 and n1 > 1e-30
                    else np.nan
                )
            prev_U = U.copy()

        if log_every > 0 and (
            (step + 1) % log_every == 0 or step == 0 or step == num_steps - 1
        ):
            l2s = l2_test[step]
            l2_str = f"{l2s:.4e}" if np.isfinite(l2s) else "-"
            ae = A_inter[step]
            ae_str = f"{ae:+.4f}" if np.isfinite(ae) else "nan"
            dt = time.time() - t0
            print(
                f"  step {step + 1:6d}/{num_steps}  loss={loss_total:.4e}  "
                f"A_intra={A_intra[step]:+.4f}  A_inter={ae_str}  "
                f"test_L2={l2_str}  ({dt:.1f}s)",
                flush=True,
            )

    elapsed = time.time() - t0
    return A_intra, A_inter, l2_test, elapsed


def plot_three_panel(
    steps: np.ndarray,
    A_inter_m: np.ndarray,
    A_inter_s: np.ndarray,
    A_intra_m: np.ndarray,
    A_intra_s: np.ndarray,
    l2_m: np.ndarray,
    l2_s: np.ndarray,
    beta: float,
    alignment: str,
    out_pdf: str,
):
    fig, axes = plt.subplots(1, 3, figsize=(12.5, 3.8))

    def band(ax, y, yerr, color, label):
        ax.plot(steps, y, color=color, lw=1.8, label=label)
        lo = y - yerr
        hi = y + yerr
        ax.fill_between(steps, lo, hi, color=color, alpha=0.25)

    band(axes[0], A_inter_m, A_inter_s, "#c0392b", r"$\mathcal{A}_{\mathrm{inter}}$ (mean±std)")
    axes[0].axhline(0.0, color="gray", lw=0.6, ls="--")
    axes[0].set_ylim(-1.05, 1.05)
    axes[0].set_xlabel("Step")
    axes[0].set_ylabel("Inter-step alignment")
    axes[0].set_title("Inter-step alignment")
    axes[0].grid(True, alpha=0.3)

    band(axes[1], A_intra_m, A_intra_s, "#2980b9", r"$\mathcal{A}_{\mathrm{intra}}$ (mean±std)")
    axes[1].axhline(0.0, color="gray", lw=0.6, ls="--")
    axes[1].set_ylim(-1.05, 1.05)
    axes[1].set_xlabel("Step")
    axes[1].set_ylabel("Intra-step alignment")
    axes[1].set_title("Intra-step alignment")
    axes[1].grid(True, alpha=0.3)

    valid = np.isfinite(l2_m) & (l2_m > 0)
    axes[2].semilogy(steps[valid], l2_m[valid], color="#27ae60", lw=1.8, label="mean")
    if np.any(valid):
        lo = np.clip(l2_m[valid] - l2_s[valid], 1e-16, None)
        hi = l2_m[valid] + l2_s[valid]
        axes[2].fill_between(steps[valid], lo, hi, color="#27ae60", alpha=0.25)
    axes[2].set_xlabel("Step")
    axes[2].set_ylabel(r"Relative $L^2$ error")
    axes[2].set_title("Test relative $L^2$ error")
    axes[2].grid(True, alpha=0.3, which="both")

    alabel = "Adam-preconditioned (state after step)" if alignment == "adam" else "Raw autograd (pre-step)"
    fig.suptitle(
        f"Convection PINN (Adam) — Wang metrics vs step  |  $\\beta={beta}$\n"
        f"{alabel}; shaded = std over seeds",
        fontsize=10,
        y=1.02,
    )
    plt.tight_layout()
    fig.savefig(out_pdf, bbox_inches="tight", dpi=150)
    fig.savefig(out_pdf.replace(".pdf", ".png"), bbox_inches="tight", dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--beta", type=float, default=30.0)
    ap.add_argument("--steps", type=int, default=10000)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--nf", type=int, default=10000)
    ap.add_argument("--hidden-dim", type=int, default=64)
    ap.add_argument("--num-layers", type=int, default=4)
    ap.add_argument("--init", choices=["xavier", "kaiming", "original"], default="original")
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--eval-every", type=int, default=100)
    ap.add_argument(
        "--log-every",
        type=int,
        default=10,
        help="Print progress every N steps (0=quiet). Also prints step 1 and last.",
    )
    ap.add_argument(
        "--alignment",
        choices=["raw", "adam"],
        default="adam",
        help="raw: pre-step ∇L; adam: U=exp_avg/denom after step (PyTorch Adam)",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default=os.path.join(ROOT, "output", "wang_dense_convection"),
    )
    ap.add_argument("--device", type=str, default=None)
    args = ap.parse_args()

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")

    tag = f"beta{args.beta:g}_steps{args.steps}_w{args.hidden_dim}_d{args.num_layers}_{args.alignment}"
    od = os.path.join(args.out_dir, tag)
    os.makedirs(od, exist_ok=True)

    meta = {
        "beta": args.beta,
        "steps": args.steps,
        "lr": args.lr,
        "nf": args.nf,
        "hidden_dim": args.hidden_dim,
        "num_layers": args.num_layers,
        "init": args.init,
        "seeds": seeds,
        "eval_every": args.eval_every,
        "log_every": args.log_every,
        "alignment": args.alignment,
        "device": device,
        "data_seed": rpa.DATA_SEED,
        "adam_note": "Inter: cosine(U); U=exp_avg/denom per torch.optim.adam non-fused branch. "
        "Intra: A on (g_i/denom) with same denom.",
    }
    with open(os.path.join(od, "meta.json"), "w") as f:
        json.dump(meta, f, indent=2)

    stacks_intra = []
    stacks_inter = []
    stacks_l2 = []
    times = []

    for s in seeds:
        print(f"\n[seed {s}] {args.steps} steps, alignment={args.alignment}, device={device}…", flush=True)
        ai, ae, l2, elapsed = run_one_seed(
            args.beta,
            s,
            args.init,
            args.steps,
            args.nf,
            args.hidden_dim,
            args.num_layers,
            args.lr,
            args.eval_every,
            args.log_every,
            device,
            rpa.DATA_SEED,
            args.alignment,
        )
        stacks_intra.append(ai)
        stacks_inter.append(ae)
        stacks_l2.append(l2)
        times.append(elapsed)
        print(f"  done in {elapsed:.1f}s", flush=True)

    AI = np.stack(stacks_intra, axis=0)
    AE = np.stack(stacks_inter, axis=0)
    L2 = np.stack(stacks_l2, axis=0)

    steps = np.arange(args.steps, dtype=np.int32)
    np.savez_compressed(
        os.path.join(od, "wang_dense_trace.npz"),
        steps=steps,
        A_intra=AI,
        A_inter=AE,
        test_l2_rel=L2,
        seeds=np.array(seeds, dtype=np.int32),
        alignment=np.array(args.alignment),
    )

    A_intra_m = np.nanmean(AI, axis=0)
    A_intra_s = np.nanstd(AI, axis=0)
    A_inter_m = np.nanmean(AE, axis=0)
    A_inter_s = np.nanstd(AE, axis=0)
    l2_m = np.nanmean(L2, axis=0)
    l2_s = np.nanstd(L2, axis=0)

    out_fig = os.path.join(od, "wang_dense_three_panel.pdf")
    plot_three_panel(
        steps.astype(float),
        A_inter_m,
        A_inter_s,
        A_intra_m,
        A_intra_s,
        l2_m,
        l2_s,
        args.beta,
        args.alignment,
        out_fig,
    )

    print(f"\n[OK] trace → {od}/wang_dense_trace.npz", flush=True)
    print(f"[OK] figure → {out_fig}", flush=True)
    print(f"     total wall time (all seeds): {sum(times):.1f}s", flush=True)


if __name__ == "__main__":
    main()
