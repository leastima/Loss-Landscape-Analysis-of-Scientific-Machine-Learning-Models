"""NNCG refinement on a NeuralODE pendulum cell.

Loads an Adam-trained checkpoint + its sidecar JSON (produced by
`run_ode_demo_pendulum.py`) and runs Nystrom Newton-CG steps against a
deterministic full-batch loss closure that mirrors the training loss
(rollout L1 over all valid (start_idx, ic) pairs, plus PINN residual MSE
at all truth-trajectory states). Test metrics are evaluated at a
configurable cadence and the final refined model is saved alongside an
extended JSON record.

Smoke-test invocation example (1/b=1, n_traj=1, ms=0, 50 NNCG steps):

    python run_neuralode_nncg_refine.py \
        --init-from-json /pscratch/.../invb1_ntraj1_hor5_ts0_ms0_lam10_n10000_bt10.json \
        --out-dir       /pscratch/.../odepinn_nncg_smoke \
        --tag           invb1_ntraj1_ms0_nncg \
        --nncg-iters 50 --nncg-rank 20 --nncg-mu 1e-4 \
        --update-precond-every 5 --test-every 5 \
        --device cuda
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from torchdiffeq import odeint
from neuralode_nncg_chunked import (
    build_ode_chunked_fns,
    eval_train_loss_no_grad_chunked,
)
from src.opts.nys_newton_cg import NysNewtonCG
from src.opts.nys_newton_cg_chunked import ChunkedNysNewtonCG

CHUNK_INCOMPATIBLE_PHYS = frozenset(
    {"rollout", "rollout_detach", "rollout_tube", "multiscale"}
)


# ---------- dynamics + arch (re-imported equivalents from ode_demo) ----------

def pendulum_rhs(_t, z, b: float):
    theta, vel = z[..., 0], z[..., 1]
    return torch.stack([vel, -b * vel - torch.sin(theta)], dim=-1)


class TrueODE(nn.Module):
    def __init__(self, b: float):
        super().__init__()
        self.b = b
    def forward(self, t, z):
        return pendulum_rhs(t, z, self.b)


class ShallowODE(nn.Module):
    def __init__(self, hidden: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )
    def forward(self, t, z):
        return self.net(z)


class OdeDemoNet(nn.Module):
    def __init__(self, hidden: int = 50):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(2, hidden), nn.Tanh(),
            nn.Linear(hidden, 2),
        )
        for m in self.net.modules():
            if isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.1)
                nn.init.constant_(m.bias, val=0)
    def forward(self, t, z):
        return self.net(z ** 3)


def set_seed(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


# ---------- helpers ----------

def _load_state_dict(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def _read_sidecar_json(p: Path) -> dict:
    with open(p) as f:
        return json.load(f)


def _flat_grad_tuple(grad_tuple):
    return torch.cat([g.reshape(-1) for g in grad_tuple if g is not None])


# ---------- deterministic full-batch loss / closures ----------

class FullBatchLoss:
    """Pre-builds the deterministic full-batch tensors for a cell and exposes
    a `compute()` method that returns the differentiable scalar training loss
    using the SAME formula as Adam training (rollout L1 + lambda * PINN MSE).

    Determinism: every valid (start_idx, ic) pair in the truth grid is rolled
    out exactly once; collocation points are *all* discrete truth states (so
    no RNG between NNCG steps).
    """

    def __init__(
        self,
        model: nn.Module,
        b: float,
        horizon: float,
        dt: float,
        batch_time: int,
        train_y0_list: list[list[float]],
        phys_weight: float,
        phys_collocation: str,
        phys_dt_scale: bool,
        phys_tube_radius: float,
        phys_points: int,
        phys_total_samples,
        adam_penalty_swap: bool,
        solver: str,
        rk4_step: float,
        device: torch.device,
        traj_seed: int = 0,
    ):
        self.model = model
        self.b = float(b)
        self.device = device
        self.adam_penalty_swap = bool(adam_penalty_swap)
        self.phys_weight = float(phys_weight)
        self.phys_dt_scale = bool(phys_dt_scale)
        self.phys_collocation = str(phys_collocation)
        self.phys_tube_radius = float(phys_tube_radius)

        n_train = int(round(horizon / dt)) + 1
        t_train = torch.linspace(0.0, horizon, n_train, device=device)
        self.t_train = t_train

        y0_all = torch.tensor(train_y0_list, device=device, dtype=torch.float32)  # (n_ics, 2)
        self.y0_all = y0_all
        self.n_ics = int(y0_all.shape[0])

        # truth trajectory on the full training grid for every IC
        with torch.no_grad():
            true_y_all = odeint(TrueODE(self.b).to(device), y0_all, t_train, method="dopri5")  # (T, n_ics, 2)
        self.true_y_all = true_y_all

        # batch_time clamp identical to ode_demo training
        bt = min(int(batch_time), max(2, n_train - 1))
        self.bt = bt
        max_start = max(1, n_train - bt)

        # build full-batch start indices: every (s, ic) pair, deterministic ordering
        s_idx = torch.arange(max_start, device=device).repeat_interleave(self.n_ics)
        ic_idx = torch.arange(self.n_ics, device=device).repeat(max_start)
        self.bY0 = true_y_all[s_idx, ic_idx]                                   # (M, 2)
        # bY: (bt, M, 2)
        self.bY = torch.stack([true_y_all[s_idx + i, ic_idx] for i in range(bt)], dim=0)
        self.bT = t_train[:bt]

        # collocation pool: all discrete truth trajectory states
        pool_flat = true_y_all.reshape(-1, 2).detach().clone()                  # (T*n_ics, 2)
        self.pool_flat = pool_flat
        self.n_pool = int(pool_flat.shape[0])
        self.phys_points = int(max(1, phys_points))
        self.phys_total_samples = phys_total_samples
        self.phys_scale = float(dt ** 2) if phys_dt_scale else 1.0

        # solver kwargs
        self.odeint_kwargs = {"method": str(solver)}
        if solver in ("rk4", "euler"):
            self.odeint_kwargs["options"] = {"step_size": float(rk4_step)}

        # for non-deterministic phys collocations we need a generator; we keep
        # determinism by using a fixed-seed generator each `compute()` call.
        self.traj_seed = int(traj_seed)

    def _phys_xc(self):
        """Deterministic collocation points.

        For ``trajectory_sample`` (the smoke target's mode) we use the FULL
        truth pool (no replacement, no RNG); this matches the training loss
        in expectation while removing inter-step variance.

        Other modes mirror training but with a fixed-seed generator so the
        same xc is produced on every closure call within a step.
        """
        m = self.phys_collocation
        if m in ("trajectory_sample", "truth_on"):
            return self.pool_flat
        if m == "uniform":
            # not really exercised for our smoke target; deterministic full-pool
            # fallback keeps things stable.
            return self.pool_flat
        if m == "rollout":
            # collocation derived from current pred (depends on weights). Build
            # the rollout once and use it directly so gradient flows through
            # both data and phys terms via the same pred_y.
            return None  # signal to compute() to use pred_y reshape
        if m == "rollout_detach":
            return None
        if m == "truth_tube":
            g = torch.Generator(device=self.device); g.manual_seed(self.traj_seed)
            base = self.pool_flat
            noise = (torch.rand(base.shape, device=self.device, generator=g) * 2.0 - 1.0) * self.phys_tube_radius
            return base + noise
        if m == "rollout_tube":
            return None  # compute() handles rollout_tube specially
        if m == "energy_bbox":
            g = torch.Generator(device=self.device); g.manual_seed(self.traj_seed)
            energy_lo = torch.tensor([-math.pi, -2.5], device=self.device)
            energy_hi = torch.tensor([math.pi, 2.5], device=self.device)
            u = torch.rand(self.phys_points, 2, device=self.device, generator=g)
            return energy_lo + u * (energy_hi - energy_lo)
        # "multiscale" / others not supported deterministically for now
        return self.pool_flat

    def compute(self) -> torch.Tensor:
        """Build the differentiable scalar loss using ALL data (no RNG)."""
        pred_y = odeint(self.model, self.bY0, self.bT, **self.odeint_kwargs)   # (bt, M, 2)
        loss_data = torch.mean(torch.abs(pred_y - self.bY))

        # physics term
        if self.phys_weight > 0.0:
            xc = self._phys_xc()
            if xc is None:
                # rollout / rollout_detach / rollout_tube -> derive from pred_y
                base = pred_y.reshape(-1, 2)
                if self.phys_collocation == "rollout":
                    xc = base
                elif self.phys_collocation == "rollout_detach":
                    xc = base.detach()
                else:  # rollout_tube
                    g = torch.Generator(device=self.device); g.manual_seed(self.traj_seed)
                    base_d = base.detach()
                    noise = (torch.rand(base_d.shape, device=self.device, generator=g) * 2.0 - 1.0) * self.phys_tube_radius
                    xc = base_d + noise
            t0 = torch.tensor(0.0, device=self.device)
            f = self.model(t0, xc)
            theta_c, omega_c = xc[:, 0], xc[:, 1]
            res = torch.stack([f[:, 0] - omega_c,
                               f[:, 1] + self.b * omega_c + torch.sin(theta_c)], dim=1)
            loss_phys = self.phys_scale * torch.mean(res ** 2)
            if self.adam_penalty_swap:
                loss = loss_phys + self.phys_weight * loss_data
            else:
                loss = loss_data + self.phys_weight * loss_phys
        else:
            loss_phys = torch.tensor(0.0, device=self.device)
            loss = loss_data
        # stash diagnostics for the caller
        self._last_loss_data = float(loss_data.detach().item())
        self._last_loss_phys = float(loss_phys.detach().item()) if torch.is_tensor(loss_phys) else float(loss_phys)
        return loss


# ---------- test rollout (mirror of run_ode_demo_pendulum.py reporting) ----------

def eval_test(
    model: nn.Module,
    b: float,
    test_horizon: float,
    test_dt: float,
    test_y0,
    test_y0_thetas,
    device: torch.device,
):
    n_test = int(round(test_horizon / test_dt)) + 1
    t_test = torch.linspace(0.0, test_horizon, n_test, device=device)
    if test_y0_thetas:
        per_traj_l2, per_traj_mae, per_traj_mse = [], [], []
        per_step_by_traj = []
        with torch.no_grad():
            for th in test_y0_thetas:
                y0v = torch.tensor([float(th), 0.0], device=device, dtype=torch.float32)
                true_y_test = odeint(TrueODE(b).to(device), y0v, t_test, method="dopri5")
                pred_y_test = odeint(model, y0v, t_test, method="dopri5")
                diff = pred_y_test - true_y_test
                ps = torch.norm(diff[1:], dim=-1).cpu().numpy().tolist()
                per_step_by_traj.append(ps)
                per_traj_l2.append(float(np.mean(ps)))
                per_traj_mae.append(float(torch.mean(torch.abs(diff)).item()))
                per_traj_mse.append(float(torch.mean(diff ** 2).item()))
        out = {
            "test_mae": float(np.mean(per_traj_mae)),
            "test_mse": float(np.mean(per_traj_mse)),
            "test_rel_l2_avg": float(np.mean(per_traj_l2)),
            "per_step_l2": per_step_by_traj[0] if len(per_step_by_traj) == 1 else [],
            "per_traj_l2": per_traj_l2,
            "per_step_by_traj": per_step_by_traj,
        }
    else:
        y0v = torch.tensor(test_y0, device=device, dtype=torch.float32)
        with torch.no_grad():
            true_y_test = odeint(TrueODE(b).to(device), y0v, t_test, method="dopri5")
            pred_y_test = odeint(model, y0v, t_test, method="dopri5")
            diff = pred_y_test - true_y_test
            per_step_l2 = torch.norm(diff[1:], dim=-1).cpu().numpy().tolist()
            out = {
                "test_mae": float(torch.mean(torch.abs(diff)).item()),
                "test_mse": float(torch.mean(diff ** 2).item()),
                "test_rel_l2_avg": float(np.mean(per_step_l2)),
                "per_step_l2": per_step_l2,
                "per_traj_l2": None,
                "per_step_by_traj": None,
            }
    return out


# ---------- main ----------

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--init-from-json", type=str, required=True,
                   help="Sidecar JSON from run_ode_demo_pendulum.py. Used to "
                        "reconstruct b/horizon/arch/phys_* and to locate the "
                        ".ckpt next to it (same basename).")
    p.add_argument("--init-from-ckpt", type=str, default=None,
                   help="Override ckpt path (default: same basename as the JSON).")
    p.add_argument("--out-dir", type=str, required=True)
    p.add_argument("--tag", type=str, required=True)

    # NNCG knobs
    p.add_argument("--nncg-iters", type=int, default=50)
    p.add_argument("--nncg-rank", type=int, default=20)
    p.add_argument("--nncg-mu", type=float, default=1e-4)
    p.add_argument("--nncg-lr", type=float, default=1.0)
    p.add_argument("--nncg-cg-tol", type=float, default=1e-7)
    p.add_argument("--nncg-cg-max-iters", type=int, default=200)
    p.add_argument("--nncg-chunk-size", type=int, default=1,
                   help="Dense NNCG only: HVP vmap chunk size (see NysNewtonCG).")
    p.add_argument(
        "--fb-chunk",
        type=int,
        default=0,
        help="If >0, use chunked-HVP NNCG over rollout windows (fixes OOM on "
             "large n_traj). Independent of --nncg-chunk-size.",
    )
    p.add_argument("--nncg-line-search", type=str, default="armijo",
                   choices=["armijo", "none"])
    p.add_argument("--update-precond-every", type=int, default=5,
                   help="Recompute the Nystrom preconditioner every K NNCG steps.")
    p.add_argument("--use-double", action="store_true",
                   help="Run NNCG (and the closure) in float64. Generally more stable.")

    # logging cadence
    p.add_argument("--test-every", type=int, default=5,
                   help="Eval test rollout every K NNCG steps (also at step 0 and end).")

    p.add_argument(
        "--batch-time-override",
        type=int,
        default=0,
        help="If >0, override the rollout window length (batch_time) used for "
             "the NNCG full-batch loss surrogate. Default 0 = use the value "
             "from the sidecar JSON (matches Adam training). Smaller bt makes "
             "each odeint forward/backward cheaper, at the cost of a different "
             "(but still PDE-aware) training surrogate. Test rollout is "
             "always over the full --test-horizon and is unaffected.",
    )
    p.add_argument("--device", type=str,
                   default=os.environ.get("DEVICE", "cpu"))
    p.add_argument("--seed", type=int, default=0)

    args = p.parse_args()

    set_seed(int(args.seed))
    device = torch.device(args.device)

    # ---- load sidecar JSON + ckpt ----
    json_path = Path(args.init_from_json)
    if not json_path.is_file():
        raise SystemExit(f"--init-from-json not found: {json_path}")
    cfg = _read_sidecar_json(json_path)
    ckpt_path = Path(args.init_from_ckpt) if args.init_from_ckpt else json_path.with_suffix(".ckpt")
    if not ckpt_path.is_file():
        raise SystemExit(f"checkpoint not found: {ckpt_path}")

    arch = cfg.get("arch", "shallow")
    hidden = int(cfg.get("hidden", 16))
    if arch == "ode_demo":
        model = OdeDemoNet(hidden=hidden).to(device)
    else:
        model = ShallowODE(hidden=hidden).to(device)
    if args.use_double:
        model = model.double()
    sd = _load_state_dict(ckpt_path, device)
    model.load_state_dict(sd)
    n_params = sum(p.numel() for p in model.parameters())
    print(f"[init] arch={arch} hidden={hidden} params={n_params}", flush=True)
    print(f"[init] loaded weights from {ckpt_path.name}", flush=True)

    # ---- reconstruct training config (with safe defaults) ----
    b = float(cfg["b"])
    horizon = float(cfg["train_horizon"])
    dt = float(cfg["dt"])
    batch_time_orig = int(cfg.get("batch_time", 10))
    batch_time = (
        int(args.batch_time_override) if int(args.batch_time_override) > 0
        else batch_time_orig
    )
    if int(args.batch_time_override) > 0 and batch_time != batch_time_orig:
        print(
            f"[init] batch_time override: {batch_time_orig} -> {batch_time}",
            flush=True,
        )
    train_y0_list = cfg.get("train_y0_list") or [[float(cfg["train_y0"][0]), float(cfg["train_y0"][1])]]
    phys_weight = float(cfg.get("phys_weight", 0.0))
    phys_points = int(cfg.get("phys_points", 64))
    phys_total_samples = cfg.get("phys_total_samples", None)
    phys_collocation = str(cfg.get("phys_collocation", "uniform"))
    phys_dt_scale = bool(cfg.get("phys_dt_scale", False))
    phys_tube_radius = float(cfg.get("phys_tube_radius", 0.05))
    adam_penalty_swap = bool(cfg.get("adam_penalty_swap", False))
    solver = str(cfg.get("solver", "dopri5"))
    test_horizon = float(cfg.get("test_horizon", 20.0))
    test_dt = float(cfg.get("test_dt", 0.05))
    test_y0 = cfg.get("test_y0") or train_y0_list[0]
    test_y0_thetas = cfg.get("test_y0_thetas")
    traj_seed = int(cfg.get("traj_seed", cfg.get("seed", 0)))

    fb = FullBatchLoss(
        model=model, b=b, horizon=horizon, dt=dt, batch_time=batch_time,
        train_y0_list=train_y0_list, phys_weight=phys_weight,
        phys_collocation=phys_collocation, phys_dt_scale=phys_dt_scale,
        phys_tube_radius=phys_tube_radius, phys_points=phys_points,
        phys_total_samples=phys_total_samples, adam_penalty_swap=adam_penalty_swap,
        solver=solver, rk4_step=0.05, device=device, traj_seed=traj_seed,
    )
    if args.use_double:
        fb.bY0 = fb.bY0.double(); fb.bY = fb.bY.double()
        fb.true_y_all = fb.true_y_all.double()
        fb.pool_flat = fb.pool_flat.double()
        fb.t_train = fb.t_train.double(); fb.bT = fb.bT.double()

    if int(args.fb_chunk) > 0:
        if phys_weight > 0 and phys_collocation in CHUNK_INCOMPATIBLE_PHYS:
            raise SystemExit(
                "chunked NNCG (--fb-chunk>0): physics collocation must not depend "
                "on the full stacked rollout (use trajectory_sample / truth_on / "
                "uniform bbox pool). Got phys_collocation="
                f"{phys_collocation!r}"
            )

    # ---- baseline test eval (= Adam ckpt's test, recomputed locally for sanity) ----
    base_test = eval_test(model, b, test_horizon, test_dt, test_y0,
                          test_y0_thetas, device)
    if int(args.fb_chunk) > 0:
        base_loss, base_ld, base_lp = eval_train_loss_no_grad_chunked(
            model, fb.bY0, fb.bY, fb.bT, fb.pool_flat, b,
            phys_weight, fb.phys_scale, adam_penalty_swap,
            fb.odeint_kwargs, int(args.fb_chunk),
        )
        fb._last_loss_data = float(base_ld)
        fb._last_loss_phys = float(base_lp)
    else:
        base_loss = float(fb.compute().detach().item())
    print(
        f"[base] full_batch_loss={base_loss:.6e} "
        f"train_data={fb._last_loss_data:.6e} train_phys={fb._last_loss_phys:.6e} | "
        f"test_mae={base_test['test_mae']:.6e} test_mse={base_test['test_mse']:.6e} "
        f"test_l2={base_test['test_rel_l2_avg']:.6e}",
        flush=True,
    )

    # also load json's reported numbers for reference
    json_test = {
        "test_mae": cfg.get("test_mae"),
        "test_mse": cfg.get("test_mse"),
        "test_rel_l2_avg": cfg.get("test_rel_l2_avg"),
        "train_loss_final": cfg.get("train_loss_final"),
        "train_data_loss_final": cfg.get("train_data_loss_final"),
        "train_phys_loss_final": cfg.get("train_phys_loss_final"),
    }

    params_list = list(model.parameters())
    ls_fn = None if args.nncg_line_search == "none" else args.nncg_line_search
    use_chunked = int(args.fb_chunk) > 0

    if use_chunked:
        grad_fn, hvp_fn, loss_fn_armijo = build_ode_chunked_fns(
            model,
            params_list,
            fb.bY0,
            fb.bY,
            fb.bT,
            fb.pool_flat,
            b,
            phys_weight,
            fb.phys_scale,
            adam_penalty_swap,
            fb.odeint_kwargs,
            int(args.fb_chunk),
        )
        nncg = ChunkedNysNewtonCG(
            params_list,
            lr=args.nncg_lr,
            rank=args.nncg_rank,
            mu=args.nncg_mu,
            chunk_size=1,
            cg_tol=args.nncg_cg_tol,
            cg_max_iters=args.nncg_cg_max_iters,
            line_search_fn=ls_fn,
            verbose=False,
            use_double=args.use_double,
            dynamic_damping=True,
        )
        nncg.attach_callbacks(
            grad_fn=grad_fn,
            hvp_fn=hvp_fn,
            loss_fn=loss_fn_armijo if ls_fn == "armijo" else None,
        )
        nncg.update_preconditioner_chunked()
        closure = None  # unused
    else:
        def closure():
            loss = fb.compute()
            grad_tuple = torch.autograd.grad(loss, params_list, create_graph=True)
            return loss, grad_tuple

        nncg = NysNewtonCG(
            params_list, lr=args.nncg_lr, rank=args.nncg_rank, mu=args.nncg_mu,
            chunk_size=args.nncg_chunk_size, cg_tol=args.nncg_cg_tol,
            cg_max_iters=args.nncg_cg_max_iters, line_search_fn=ls_fn,
            verbose=False, use_double=args.use_double, dynamic_damping=True,
        )
        _, gt0 = closure()
        nncg.update_preconditioner(gt0)

    # log buffers
    train_loss_hist: list[float] = [base_loss]
    train_data_hist: list[float] = [fb._last_loss_data]
    train_phys_hist: list[float] = [fb._last_loss_phys]
    test_steps: list[int] = [0]
    test_mae_hist: list[float] = [base_test["test_mae"]]
    test_mse_hist: list[float] = [base_test["test_mse"]]
    test_l2_hist: list[float] = [base_test["test_rel_l2_avg"]]
    armijo_t_hist: list[float] = []

    # ---- NNCG loop ----
    out_dir = Path(args.out_dir); out_dir.mkdir(parents=True, exist_ok=True)
    t_start = time.time()
    for step_i in range(1, args.nncg_iters + 1):
        if step_i > 1 and (step_i - 1) % max(1, args.update_precond_every) == 0:
            if use_chunked:
                nncg.update_preconditioner_chunked()
            else:
                with torch.enable_grad():
                    _, gt = closure()
                nncg.update_preconditioner(gt)

        if use_chunked:
            loss_now = nncg.step_chunked()
        else:
            loss_now, _ = nncg.step(closure)
        loss_val = float(loss_now.detach().item())
        if use_chunked:
            post, ld_e, lp_e = eval_train_loss_no_grad_chunked(
                model, fb.bY0, fb.bY, fb.bT, fb.pool_flat, b,
                phys_weight, fb.phys_scale, adam_penalty_swap,
                fb.odeint_kwargs, int(args.fb_chunk),
            )
            fb._last_loss_data = float(ld_e)
            fb._last_loss_phys = float(lp_e)
        else:
            with torch.no_grad():
                post = fb.compute().detach().item()
        train_loss_hist.append(float(post))
        train_data_hist.append(fb._last_loss_data)
        train_phys_hist.append(fb._last_loss_phys)
        try:
            armijo_t_hist.append(float(nncg.state[0].get("t", float("nan"))))
        except Exception:
            armijo_t_hist.append(float("nan"))

        if (step_i % max(1, args.test_every) == 0) or (step_i == args.nncg_iters):
            ev = eval_test(model, b, test_horizon, test_dt, test_y0,
                           test_y0_thetas, device)
            test_steps.append(step_i)
            test_mae_hist.append(ev["test_mae"])
            test_mse_hist.append(ev["test_mse"])
            test_l2_hist.append(ev["test_rel_l2_avg"])
            print(
                f"[nncg {step_i:4d}/{args.nncg_iters}] "
                f"L={post:.6e} L_data={fb._last_loss_data:.6e} L_phys={fb._last_loss_phys:.6e} "
                f"t={armijo_t_hist[-1]:.3e} | "
                f"test_mae={ev['test_mae']:.6e} test_mse={ev['test_mse']:.6e} "
                f"test_l2={ev['test_rel_l2_avg']:.6e}",
                flush=True,
            )
        else:
            print(
                f"[nncg {step_i:4d}/{args.nncg_iters}] "
                f"L={post:.6e} L_data={fb._last_loss_data:.6e} L_phys={fb._last_loss_phys:.6e} "
                f"t={armijo_t_hist[-1]:.3e}",
                flush=True,
            )

    train_time = time.time() - t_start

    # final test eval
    final_test = eval_test(model, b, test_horizon, test_dt, test_y0,
                           test_y0_thetas, device)

    rec = {
        "method": f"neuralode_{arch}_nncg_refine",
        "arch": arch,
        "hidden": hidden,
        "n_params": int(n_params),
        "init_from_ckpt": str(ckpt_path),
        "init_from_json": str(json_path),
        "b": b,
        "train_horizon": horizon,
        "test_horizon": test_horizon,
        "dt": dt, "test_dt": test_dt,
        "batch_time": int(fb.bt), "n_ics": int(fb.n_ics),
        "phys_weight": phys_weight, "phys_points": phys_points,
        "phys_collocation": phys_collocation,
        "phys_dt_scale": phys_dt_scale,
        "phys_tube_radius": phys_tube_radius,
        "batch_time_orig": int(batch_time_orig),
        "batch_time_override": int(args.batch_time_override),
        "adam_penalty_swap": adam_penalty_swap,
        "solver": solver,
        "test_y0": test_y0,
        "test_y0_thetas": test_y0_thetas,
        # nncg knobs
        "nncg_iters": int(args.nncg_iters),
        "nncg_rank": int(args.nncg_rank),
        "nncg_mu": float(args.nncg_mu),
        "nncg_lr": float(args.nncg_lr),
        "nncg_cg_tol": float(args.nncg_cg_tol),
        "nncg_cg_max_iters": int(args.nncg_cg_max_iters),
        "nncg_chunk_size": int(args.nncg_chunk_size),
        "fb_chunk": int(args.fb_chunk),
        "chunked_hvp": bool(use_chunked),
        "nncg_line_search": args.nncg_line_search,
        "update_precond_every": int(args.update_precond_every),
        "test_every": int(args.test_every),
        "use_double": bool(args.use_double),
        # baseline (from sidecar JSON)
        "json_test_mae": json_test["test_mae"],
        "json_test_mse": json_test["test_mse"],
        "json_test_rel_l2_avg": json_test["test_rel_l2_avg"],
        "json_train_loss_final": json_test["train_loss_final"],
        "json_train_data_loss_final": json_test["train_data_loss_final"],
        "json_train_phys_loss_final": json_test["train_phys_loss_final"],
        # baseline (recomputed full-batch on the loaded ckpt)
        "base_full_batch_loss": float(base_loss),
        "base_test_mae": float(base_test["test_mae"]),
        "base_test_mse": float(base_test["test_mse"]),
        "base_test_rel_l2_avg": float(base_test["test_rel_l2_avg"]),
        # nncg histories
        "train_loss_history": train_loss_hist,
        "train_data_loss_history": train_data_hist,
        "train_phys_loss_history": train_phys_hist,
        "armijo_t_history": armijo_t_hist,
        "test_eval_steps": test_steps,
        "test_mae_history": test_mae_hist,
        "test_mse_history": test_mse_hist,
        "test_rel_l2_history": test_l2_hist,
        # final test
        "test_mae": float(final_test["test_mae"]),
        "test_mse": float(final_test["test_mse"]),
        "test_rel_l2_avg": float(final_test["test_rel_l2_avg"]),
        "test_rollout_per_step_l2": final_test["per_step_l2"],
        "test_eval_traj_l2_mean_per_traj": final_test["per_traj_l2"],
        "test_rollout_per_step_l2_per_traj": final_test["per_step_by_traj"],
        "train_time_sec": float(train_time),
        # diagnostics
        "nncg_diagnostics": nncg.get_diagnostics(),
    }
    json_out = out_dir / f"{args.tag}.json"
    with open(json_out, "w") as f:
        json.dump(rec, f, indent=2)
    ckpt_out = out_dir / f"{args.tag}.ckpt"
    torch.save(model.state_dict(), ckpt_out)

    # final summary line
    delta_mae = (rec["test_mae"] - rec["base_test_mae"]) / max(rec["base_test_mae"], 1e-30)
    delta_l2 = (rec["test_rel_l2_avg"] - rec["base_test_rel_l2_avg"]) / max(rec["base_test_rel_l2_avg"], 1e-30)
    print(
        f"[done] {args.tag}: "
        f"base_loss={base_loss:.3e} -> final_loss={train_loss_hist[-1]:.3e} | "
        f"base_test_mae={rec['base_test_mae']:.4e} -> final={rec['test_mae']:.4e} "
        f"({100.0*delta_mae:+.1f}%) | "
        f"base_test_l2={rec['base_test_rel_l2_avg']:.4e} -> final={rec['test_rel_l2_avg']:.4e} "
        f"({100.0*delta_l2:+.1f}%) | "
        f"{train_time:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
