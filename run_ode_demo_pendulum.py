"""Pendulum NeuralODE training in the style of torchdiffeq's `ode_demo.py`.

Training:
- Generate a single ground-truth trajectory of θ̈ + b θ̇ + sinθ = 0 over [0, T_train]
  with fixed dt=0.05 (data_size = T_train/dt + 1).
- Each iteration: sample `batch_size` random start indices, integrate the NN
  ODE for `batch_time` steps (default 128, capped by train horizon) with `torchdiffeq.odeint`, compute mean absolute
  error against the ground-truth window. Optimiser: Adam (default 1e-3).

Test:
- Roll out from the fixed IC over [0, T_test] with dt=0.05, report
  per-step ‖pred-true‖₂ and full-trajectory L1 (matching ode_demo.py).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import re
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

# Use the repo's ShallowODE for fair comparison with v5/v7.
SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from torchdiffeq import odeint


# ---------- ground-truth dynamics ----------

def pendulum_rhs(_t, z, b: float):
    theta, vel = z[..., 0], z[..., 1]
    return torch.stack([vel, -b * vel - torch.sin(theta)], dim=-1)


class TrueODE(nn.Module):
    def __init__(self, b: float):
        super().__init__()
        self.b = b
    def forward(self, t, z):
        return pendulum_rhs(t, z, self.b)


# ---------- learned NN dynamics ----------

class ShallowODE(nn.Module):
    """Same arch as the v5/v7 sweep (Tanh, 4 layers)."""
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
    """Strictly faithful reproduction of torchdiffeq/ode_demo.py ODEFunc:
    2 Linear layers, hidden=50, Tanh, cubic feature input (y**3),
    normal_(0, 0.1) weight init, bias zero.
    """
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


# ---------- helpers ----------

def set_seed(s: int):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)


def fmt_tag(v: float) -> str:
    return f"{v:.3f}".rstrip("0").rstrip(".")


def _invb_fname_token(invb: float) -> str:
    """Stable token for filenames (avoid raw dots)."""
    return f"{float(invb):.12g}".replace(".", "p").replace("-", "m")


def _parse_invb_fname_token(tok: str) -> float:
    return float(tok.replace("m", "-").replace("p", "."))


def _is_integer_invb(invb: float, tol: float = 1e-6) -> bool:
    return abs(float(invb) - round(float(invb))) < tol


def _cl_stage_ckpt_path(out_dir: Path, tag: str, k: int, invb: float) -> Path:
    tok = _invb_fname_token(invb)
    return out_dir / f"{tag}_cl_stage_k{k:04d}_invb{tok}.ckpt"


def _find_latest_cl_stage_ckpt(out_dir: Path, tag: str) -> tuple[int, Path | None]:
    best_k = -1
    best_p: Path | None = None
    for p in out_dir.glob(f"{tag}_cl_stage_k*_invb*.ckpt"):
        m = re.search(r"_cl_stage_k(\d+)_invb", p.name)
        if not m:
            continue
        kk = int(m.group(1))
        if kk > best_k:
            best_k = kk
            best_p = p
    return best_k, best_p


def _cleanup_fractional_cl_stage_ckpts(out_dir: Path, tag: str) -> int:
    """Remove per-stage CL ckpts whose 1/b is not (approximately) an integer."""
    n = 0
    for p in out_dir.glob(f"{tag}_cl_stage_k*_invb*.ckpt"):
        name = p.name
        if "_invb" not in name:
            continue
        try:
            part = name.split("_invb", 1)[1].replace(".ckpt", "")
            invb = _parse_invb_fname_token(part)
        except Exception:
            continue
        if not _is_integer_invb(invb):
            p.unlink(missing_ok=True)
            n += 1
    return n


def _read_cl_progress(out_dir: Path, tag: str) -> dict | None:
    path = out_dir / f"{tag}_cl_progress.json"
    if not path.is_file():
        return None
    try:
        with open(path) as f:
            return json.load(f)
    except Exception:
        return None


def _write_cl_progress(out_dir: Path, tag: str, schedule: list[float], last_completed_k: int) -> None:
    path = out_dir / f"{tag}_cl_progress.json"
    with open(path, "w") as f:
        json.dump(
            {
                "cl_invb_schedule": [float(x) for x in schedule],
                "last_completed_k": int(last_completed_k),
            },
            f,
            indent=2,
        )


def _schedules_match(a: list[float], b: list[float], tol: float = 1e-5) -> bool:
    if len(a) != len(b):
        return False
    return all(abs(float(x) - float(y)) < tol for x, y in zip(a, b))


def _load_state_dict(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def _adam_resume_pt_path(out_dir: Path, tag: str) -> Path:
    return out_dir / f"{tag}_adam_resume.pt"


def _save_adam_resume_pt(
    path: Path,
    model,
    opt,
    completed_iters: int,
    train_loss: list,
    train_data: list,
    train_phys: list,
) -> None:
    """Atomic replace so a crash mid-write does not leave a corrupt resume file."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "completed_iters": int(completed_iters),
            "train_loss": list(train_loss),
            "train_data": list(train_data),
            "train_phys": list(train_phys),
        },
        tmp,
    )
    tmp.replace(path)


def _cl_chunk_resume_pt_path(out_dir: Path, tag: str) -> Path:
    return out_dir / f"{tag}_cl_chunk_resume.pt"


def _save_cl_chunk_resume_pt(
    path: Path,
    model,
    opt,
    train_loss: list,
    train_data: list,
    train_phys: list,
    stage_k: int,
    completed_in_stage: int,
    cl_invb_schedule: list[float],
) -> None:
    """Mid-stage CL resume (same idea as Adam resume). Atomic replace on write."""
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(
        {
            "model": model.state_dict(),
            "opt": opt.state_dict(),
            "train_loss": list(train_loss),
            "train_data": list(train_data),
            "train_phys": list(train_phys),
            "stage_k": int(stage_k),
            "completed_in_stage": int(completed_in_stage),
            "cl_invb_schedule": [float(x) for x in cl_invb_schedule],
        },
        tmp,
    )
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--b",          type=float, required=True)
    p.add_argument("--horizon",    type=float, required=True, help="train T_max (s)")
    p.add_argument("--dt",         type=float, default=0.05)
    p.add_argument("--y0",         type=float, nargs=2, default=[2.0, 0.0],
                   help="Training initial condition (theta, omega). "
                        "Ignored if --train-y0-list is provided.")
    p.add_argument("--train-y0-list", type=str, default=None,
                   help="Multi-IC training: comma-separated list of theta values "
                        "(omega defaults to 0 for all), e.g. '0.5,1.0,1.5,2.0,2.5'. "
                        "When set, overrides --y0 and the model is trained jointly "
                        "on truth trajectories from all listed ICs.")
    p.add_argument("--test-y0",    type=float, nargs=2, default=None,
                   help="Test initial condition (theta, omega). Defaults to --y0. "
                        "Ignored when --test-y0-thetas is set (non-empty).")
    p.add_argument(
        "--test-y0-thetas",
        type=str,
        default=None,
        help="Comma-separated test θ values (ω=0 for each). Evaluates each trajectory on "
             "[0, test_horizon]; test_rel_l2_avg is the mean over trajectories of "
             "(mean per-step Euclidean ‖pred−truth‖₂ on interior time steps). "
             "When unset, a single IC from --test-y0 / --y0 is used.",
    )

    p.add_argument(
        "--batch-time",
        type=int,
        default=128,
        help="Rollout length (in time-grid steps) for each data minibatch; capped at n_train-1. "
             "Larger windows expose longer trajectories per step (more global credit assignment) "
             "but cost more per backward through odeint. Default 128 (capped by horizon).",
    )
    p.add_argument("--batch-size", type=int,   default=128)
    p.add_argument("--niters",     type=int,   default=2000)
    p.add_argument("--solver",     type=str,   default="euler",
                   choices=["dopri5", "rk4", "euler"])
    p.add_argument("--rk4-step",   type=float, default=0.05)
    p.add_argument("--lr",         type=float, default=1e-3)
    p.add_argument("--hidden",     type=int,   default=16)
    p.add_argument("--optimizer",  type=str,   default="adam",
                   choices=["adam", "rmsprop"])
    p.add_argument("--arch",       type=str,   default="shallow",
                   choices=["shallow", "ode_demo"],
                   help="'shallow'=4-layer Tanh h=16 (v5/v7 compat); "
                        "'ode_demo'=2-layer h=50 + y**3 + N(0,0.1) init (faithful to torchdiffeq).")

    p.add_argument("--test-horizon", type=float, default=20.0)
    p.add_argument("--test-dt",      type=float, default=0.05)

    p.add_argument("--phys-weight",  type=float, default=0.0,
                   help="Coefficient lambda for PINN-residual loss "
                        "L_phys = mean(res^2). 0 disables physics loss "
                        "(=> pure ode_demo paradigm).")
    p.add_argument("--phys-points",  type=int,   default=64,
                   help="Collocation count per iteration. For 'uniform' (and most modes): "
                        "exactly this many points. For 'trajectory_sample': total points = "
                        "n_ics * phys_points (sample with replacement from all discrete truth "
                        "trajectory states), unless --phys-total-samples is set.")
    p.add_argument(
        "--phys-total-samples",
        type=int,
        default=None,
        help="If set (e.g. 64), trajectory_sample uses exactly this many samples per train step "
             "instead of n_ics * phys_points. Ignored for other phys_collocation modes.",
    )
    p.add_argument("--phys-dt-scale", action="store_true",
                   help="Scale physics loss by dt^2 (matches v7's normalisation).")
    p.add_argument("--phys-collocation", type=str, default="uniform",
                   choices=["uniform", "trajectory_sample", "rollout", "rollout_detach",
                            "truth_on", "truth_tube", "rollout_tube",
                            "energy_bbox", "multiscale"],
                   help="Where to place collocation points for the physics residual: "
                        "'uniform' = uniform sampling in the training trajectory bbox (legacy); "
                        "'trajectory_sample' = with replacement, draw n_ics*phys_points samples "
                        "from the discrete pool of all true training trajectory states (T×n_ics points); "
                        "'rollout' = use the model's predicted batch trajectory (gradient flows through pred_y); "
                        "'rollout_detach' = same as rollout but detach pred_y so gradient only flows through f_theta; "
                        "'truth_on' = use truth-trajectory points bY (no perturbation); "
                        "'truth_tube' = bY + uniform noise of given radius (eps-tube around truth); "
                        "'rollout_tube' = pred_y.detach() + uniform noise of given radius; "
                        "'energy_bbox' = uniform in fixed phase-space prior bbox "
                        "(theta in [-pi, pi], omega in [-2.5, 2.5]); "
                        "'multiscale' = mix of 4 sources (truth_tube + uniform train_bbox "
                        "+ energy_bbox + rollout_tube), each contributing 1/4 of phys_points.")
    p.add_argument("--phys-tube-radius", type=float, default=0.05,
                   help="Half-width of the uniform noise added in truth_tube / rollout_tube. "
                        "Noise is drawn from U(-r, +r)^2 in (theta, omega) space.")
    p.add_argument("--phys-warmup-frac", type=float, default=0.0,
                   help="Fraction of total niters to train with data-only (phys-weight=0). "
                        "After warmup, switch on physics (PINO-style pretrain-then-refine). "
                        "0.0 = joint training from step 1 (legacy); "
                        "1.0 = pure data, no physics ever. "
                        "Typical values: 0.5, 0.8, 0.95.")
    p.add_argument("--phys-refine-lr", type=float, default=None,
                   help="Learning rate during the physics-refine phase (after warmup). "
                        "If None, keep --lr unchanged. Recommended: 0.1 * lr ~ 0.01 * lr.")
    p.add_argument(
        "--adam-penalty-swap",
        action="store_true",
        help="Adam/CL penalty training only: use loss = L_phys + (phys_weight) * L_data instead "
             "of L_data + (phys_weight) * L_phys. Same L_data (rollout L1) and L_phys (collocation "
             "MSE); phys_weight now penalizes data misfit while L_phys is the primary term. "
             "Warmup (phys_weight off) unchanged: optimize L_data only.",
    )

    # ----- training method: penalty (adam) / ALM / curriculum-on-coef (CL) -----
    p.add_argument("--method", type=str, default="adam",
                   choices=["adam", "alm", "cl"],
                   help="adam = penalty (default loss = L_data + lambda * L_phys; see --adam-penalty-swap). "
                        "alm  = augmented Lagrangian on the rollout-collocation residual "
                        "g = f_theta(z_pred) - f_true(z_pred), with per-rollout-step persistent "
                        "dual lambda and quadratic penalty rho doubling each outer iter "
                        "(matches run_aug_node.py canonical impl in this repo). "
                        "cl   = curriculum on the PDE coefficient 1/b: stages from "
                        "cl_init_invb up to 1/args.b, each stage retrains for --niters Adam "
                        "iters (matches src/train_utils.py:curriculum_learning).")
    # ----- ALM (run_aug_node.py canonical: outer-inner, rho doubling) -----
    p.add_argument("--alm-outer", type=int, default=10,
                   help="ALM outer iterations. Default 10. Inner = niters // outer.")
    p.add_argument("--alm-inner", type=int, default=None,
                   help="ALM inner Adam steps per outer. If None, set to niters // alm_outer "
                        "so total inner steps = niters (apples-to-apples vs. adam).")
    p.add_argument("--alm-rho-init",   type=float, default=1.0,
                   help="Initial quadratic penalty rho. Default 1.0.")
    p.add_argument("--alm-rho-growth", type=float, default=2.0,
                   help="rho multiplier per outer iter. Default 2.0 -> with outer=10, "
                        "final rho = 2^10 = 1024 (matches the user's '~2^10' reference).")
    p.add_argument(
        "--alm-inner-no-data",
        action="store_true",
        help="ALM only: inner loss is L = λᵀg + ½ρ‖g‖² (no added rollout L1 term). "
             "Rollout L1 is still logged each step as train_data_loss for monitoring.",
    )
    p.add_argument(
        "--alm-constraint",
        type=str,
        default="dynamics",
        choices=["dynamics", "data"],
        help="ALM only: which residual g enters the augmented Lagrangian (dual + ½ρ‖g‖²). "
             "'dynamics' (default): g = f_theta(z_pred)-f_true(z_pred) at rollout points; "
             "inner loss adds rollout L1 unless --alm-inner-no-data. "
             "'data': merit is Adam-style uniform-bbox L_phys (MSE residual); constraint is "
             "g = pred_y[1:]-truth[1:] (same tensor layout as dynamics g). Requires "
             "--phys-collocation uniform. "
             "Project default for NeuralODE pendulum sweeps: --alm-constraint data "
             "with --alm-merit-weight 1000 and --alm-rho-init 1024 (see "
             "scripts/run_neuralode_alm_inv4_nt8_constraint_compare.sh).",
    )
    p.add_argument(
        "--alm-merit-weight",
        type=float,
        default=1.0,
        help="ALM only: scale on the non-augmented merit term (L_data for dynamics; L_phys "
             "for alm-constraint data). Augmented term λᵀg + ½ρ‖g‖² is unchanged. Default 1.0.",
    )
    p.add_argument(
        "--alm-no-reset-optimizer",
        action="store_true",
        help="ALM only: keep one inner Adam/RMSprop across all outer iterations (legacy). "
             "Default: recreate the inner optimizer at the start of each outer (fresh state).",
    )
    # ----- CL (curriculum on 1/b, src/train_utils.py:curriculum_learning analogue) -----
    p.add_argument("--cl-num-stages", type=int, default=10,
                   help="Number of curriculum stages on 1/b. Schedule is linspace("
                        "cl_init_invb, 1/args.b, cl_num_stages). Each stage retrains "
                        "for --niters iters from the previous stage's weights. "
                        "Default 10. (User-suggested 0.1 step would give up to 300 "
                        "stages for 1/b=30; 10 is a tractable analogue.)")
    p.add_argument("--cl-init-invb", type=float, default=1.0,
                   help="Initial 1/b for the curriculum schedule (default 1.0 = strong "
                        "damping, easy regime).")
    p.add_argument("--cl-stage-iters", type=int, default=None,
                   help="Per-stage Adam iters during CL. If None, equals --niters "
                        "(matches user's '每次重新训练轮次和原本adam的轮次保持一致'). "
                        "Total compute = num_stages * stage_iters. "
                        "When --cl-first-stage-iters / --cl-rest-stage-iters are set, each "
                        "overrides the uniform base for the matching stages.")
    p.add_argument(
        "--cl-first-stage-iters",
        type=int,
        default=None,
        help="CL only: Adam steps for curriculum stage k=0 (first 1/b). "
             "If both this and --cl-rest-stage-iters are set, stages k≥1 use the latter; "
             "otherwise an unset side falls back to --cl-stage-iters / --niters.",
    )
    p.add_argument(
        "--cl-rest-stage-iters",
        type=int,
        default=None,
        help="CL only: Adam steps for curriculum stages k≥1.",
    )
    p.add_argument(
        "--cl-inv-step",
        type=float,
        default=None,
        help="If set (>0), curriculum on 1/b uses arange(cl_init_invb, target_1/b, step) "
             "instead of linspace with --cl-num-stages. Target is 1/(--b). "
             "When the schedule would exceed --cl-max-stages, it is subsampled uniformly "
             "(endpoints kept).",
    )
    p.add_argument(
        "--cl-max-stages",
        type=int,
        default=2000,
        help="Cap for number of CL stages when using --cl-inv-step (safety for large 1/b).",
    )
    p.add_argument(
        "--no-cl-stage-checkpoints",
        action="store_true",
        help="When --method cl: disable per-stage .ckpt files, resume, and integer-triggered "
             "cleanup of fractional stage ckpts (default: feature enabled).",
    )
    p.add_argument(
        "--no-cl-resume",
        action="store_true",
        help="If set, ignore existing CL stage checkpoints and train the CL schedule from "
             "scratch (still applies --init-from-ckpt for the first weight load).",
    )
    p.add_argument(
        "--no-adam-resume",
        action="store_true",
        help="When --method adam: ignore {tag}_adam_resume.pt (no mid-run resume). "
             "Resume is automatic when that file exists and {tag}.json is missing. "
             "Checkpoint frequency: env ODE_ADAM_CKPT_EVERY (default 500).",
    )
    p.add_argument(
        "--no-cl-chunk-resume",
        action="store_true",
        help="When --method cl: ignore {tag}_cl_chunk_resume.pt (no mid-stage resume). "
             "Checkpoint frequency: env ODE_CL_CHUNK_CKPT_EVERY, else ODE_ADAM_CKPT_EVERY (default 500).",
    )

    p.add_argument("--seed", type=int, default=0,
                   help="Legacy single seed (model init + training RNG). "
                        "Overridden for init/sampling when --model-seed / --traj-seed are set.")
    p.add_argument("--model-seed", type=int, default=None,
                   help="Weight/init seed; default: same as --seed.")
    p.add_argument("--traj-seed", type=int, default=None,
                   help="RNG seed for minibatch sampling & physics collocation noise "
                        "(distinct from model init). Default: same as --seed.")
    p.add_argument(
        "--device",
        type=str,
        default=os.environ.get("DEVICE", "cpu"),
        help="Torch device (e.g. cpu, cuda). Default: env DEVICE if set, else cpu. "
             "GPU batch jobs should export DEVICE=cuda or pass --device cuda.",
    )
    p.add_argument("--out-dir",    type=str,   required=True)
    p.add_argument("--tag",        type=str,   default=None)
    p.add_argument("--init-from-ckpt", type=str, default=None,
                   help="Path to a saved state_dict (.ckpt) to warm-start the model. "
                        "Standard ALM practice: load an ADAM-pretrained checkpoint and "
                        "let ALM refine from there.")

    args = p.parse_args()
    if args.alm_inner_no_data and args.method != "alm":
        raise SystemExit("--alm-inner-no-data requires --method alm")
    if args.adam_penalty_swap and args.method == "alm":
        raise SystemExit("--adam-penalty-swap is for --method adam or cl, not alm")
    if args.method == "alm" and args.alm_constraint == "data":
        if args.phys_collocation not in ("uniform", "trajectory_sample"):
            raise SystemExit(
                "--alm-constraint data currently requires --phys-collocation uniform or trajectory_sample"
            )
    model_seed = args.model_seed if args.model_seed is not None else args.seed
    traj_seed = args.traj_seed if args.traj_seed is not None else args.seed
    set_seed(model_seed)
    device = torch.device(args.device)
    g_traj = torch.Generator(device=device)
    g_traj.manual_seed(traj_seed)
    rng_traj_np = np.random.default_rng(traj_seed)

    # ---- training-trajectory grid (T_train horizon, fixed dt) ----
    n_train = int(round(args.horizon / args.dt)) + 1
    t_train = torch.linspace(0.0, args.horizon, n_train, device=device)

    # Build training IC list: either single (legacy) or multi-IC.
    if args.train_y0_list is not None:
        thetas = [float(x) for x in args.train_y0_list.split(",") if x.strip()]
        train_y0_list = [[th, 0.0] for th in thetas]
    else:
        train_y0_list = [list(args.y0)]
    n_ics = len(train_y0_list)
    y0_all = torch.tensor(train_y0_list, device=device, dtype=torch.float32)  # (n_ics, 2)
    y0 = y0_all[0]

    # batch_time/batch_size adjusted for short trajectories
    bt = min(args.batch_time, max(2, n_train - 1))
    bs = min(args.batch_size, max(1, n_train - bt))

    # ---- model + opt ----
    if args.arch == "ode_demo":
        model = OdeDemoNet(hidden=args.hidden).to(device)
    else:
        model = ShallowODE(hidden=args.hidden).to(device)
    if args.init_from_ckpt is not None:
        sd = _load_state_dict(Path(args.init_from_ckpt), device)
        model.load_state_dict(sd)
        print(f"[init] loaded warm-start weights from {args.init_from_ckpt}")
    if args.optimizer == "rmsprop":
        opt = torch.optim.RMSprop(model.parameters(), lr=args.lr)
    else:
        opt = torch.optim.Adam(model.parameters(), lr=args.lr)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = args.tag or f"b{fmt_tag(args.b)}_hor{fmt_tag(args.horizon)}"

    odeint_kwargs = {"method": args.solver}
    if args.solver in ("rk4", "euler"):
        odeint_kwargs["options"] = {"step_size": args.rk4_step}

    phys_scale = (args.dt ** 2) if args.phys_dt_scale else 1.0

    # ---- helper: build truth trajectory + bbox samplers for a given b_cur -----
    def build_truth_and_samplers(b_cur: float):
        true_ode = TrueODE(b_cur).to(device)
        with torch.no_grad():
            true_y_all_ = odeint(true_ode, y0_all, t_train, method="dopri5")  # (T, n_ics, 2)
        # bbox over union of training trajectories
        theta_lo, theta_hi = float(true_y_all_[..., 0].min()), float(true_y_all_[..., 0].max())
        omega_lo, omega_hi = float(true_y_all_[..., 1].min()), float(true_y_all_[..., 1].max())
        pad_th = 0.2 * (theta_hi - theta_lo + 1e-6)
        pad_om = 0.2 * (omega_hi - omega_lo + 1e-6)
        phys_lo = torch.tensor([theta_lo - pad_th, omega_lo - pad_om], device=device)
        phys_hi = torch.tensor([theta_hi + pad_th, omega_hi + pad_om], device=device)

        def get_phys_points(n: int):
            u = torch.rand(n, 2, device=device, generator=g_traj)
            return phys_lo + u * (phys_hi - phys_lo)

        energy_lo = torch.tensor([-math.pi,  -2.5], device=device)
        energy_hi = torch.tensor([ math.pi,   2.5], device=device)

        def get_energy_bbox_points(n: int):
            u = torch.rand(n, 2, device=device, generator=g_traj)
            return energy_lo + u * (energy_hi - energy_lo)

        pool_flat = true_y_all_.reshape(-1, 2)
        n_pool = int(pool_flat.shape[0])

        def get_phys_points_from_trajectory(n: int):
            """Sample n states with replacement from discrete truth trajectory points (T * n_ics pool)."""
            idx = torch.randint(0, n_pool, (n,), device=device, generator=g_traj)
            return pool_flat[idx]

        def get_batch():
            max_start = max(1, n_train - bt)
            s = torch.from_numpy(rng_traj_np.integers(0, max_start, size=bs)).long()
            if n_ics == 1:
                ic = torch.zeros(bs, dtype=torch.long)
            else:
                ic = torch.from_numpy(rng_traj_np.integers(0, n_ics, size=bs)).long()
            batch_y0 = true_y_all_[s, ic]
            batch_t  = t_train[:bt]
            batch_y  = torch.stack([true_y_all_[s + i, ic] for i in range(bt)], 0)
            return batch_y0.to(device), batch_t.to(device), batch_y.to(device)

        return true_y_all_, get_batch, get_phys_points, get_energy_bbox_points, get_phys_points_from_trajectory

    # f_true (analytic RHS) used by ALM constraint at predicted rollout points.
    def f_true_torch(z, b_cur: float):
        # z: (..., 2). Returns (..., 2).
        theta = z[..., 0]; omega = z[..., 1]
        return torch.stack([omega, -b_cur * omega - torch.sin(theta)], dim=-1)

    # ---- core "one chunk of training" used by adam / cl ----
    # Default penalty: L_data + lambda * L_phys. With --adam-penalty-swap: L_phys + lambda * L_data.
    # global_iter_offset: steps already completed before this chunk (Adam resume).
    # prior_hist: (train_loss_prefix, data_prefix, phys_prefix) lists of length global_iter_offset.
    # adam_resume_cfg: {"path": Path, "every": int} for periodic Adam checkpoint (method adam only).
    def train_chunk_penalty(
        b_cur,
        niters_chunk,
        get_batch,
        get_phys_points,
        get_energy_bbox_points,
        get_phys_points_from_trajectory,
        warmup_iters_chunk,
        global_iter_offset: int = 0,
        prior_hist: tuple[list, list, list] | None = None,
        adam_resume_cfg: dict | None = None,
        cl_chunk_resume_cfg: dict | None = None,
        train_log_total: int | None = None,
    ):
        nonlocal_losses = {"loss": [], "data": [], "phys": []}
        pt0, pd0, pp0 = prior_hist if prior_hist else ([], [], [])
        _log_den = int(train_log_total) if train_log_total is not None else int(niters_chunk)
        for k in range(1, niters_chunk + 1):
            global_it = global_iter_offset + k
            in_phys_phase = (args.phys_weight > 0.0) and (global_it > warmup_iters_chunk)
            opt.zero_grad()
            bY0, bT, bY = get_batch()
            pred_y = odeint(model, bY0, bT, **odeint_kwargs)
            loss_data = torch.mean(torch.abs(pred_y - bY))
            if in_phys_phase:
                if args.phys_collocation == "uniform":
                    xc = get_phys_points(args.phys_points)
                elif args.phys_collocation == "trajectory_sample":
                    if args.phys_total_samples is not None:
                        n_phys = max(1, int(args.phys_total_samples))
                    else:
                        n_phys = max(1, n_ics * args.phys_points)
                    xc = get_phys_points_from_trajectory(n_phys)
                elif args.phys_collocation == "rollout":
                    xc = pred_y.reshape(-1, 2)
                elif args.phys_collocation == "rollout_detach":
                    xc = pred_y.reshape(-1, 2).detach()
                elif args.phys_collocation == "truth_on":
                    xc = bY.reshape(-1, 2)
                elif args.phys_collocation == "truth_tube":
                    base = bY.reshape(-1, 2)
                    noise = (torch.rand(base.shape, device=device, generator=g_traj) * 2.0 - 1.0) * args.phys_tube_radius
                    xc = base + noise
                elif args.phys_collocation == "rollout_tube":
                    base = pred_y.reshape(-1, 2).detach()
                    noise = (torch.rand(base.shape, device=device, generator=g_traj) * 2.0 - 1.0) * args.phys_tube_radius
                    xc = base + noise
                elif args.phys_collocation == "energy_bbox":
                    xc = get_energy_bbox_points(args.phys_points)
                elif args.phys_collocation == "multiscale":
                    np_ = args.phys_points
                    n0 = np_ // 4; n1 = np_ // 4; n2 = np_ // 4
                    n3 = np_ - (n0 + n1 + n2)
                    base0 = bY.reshape(-1, 2)
                    idx0 = torch.randint(0, base0.shape[0], (n0,), device=device, generator=g_traj)
                    noise0 = (torch.rand((n0, 2), device=device, generator=g_traj) * 2.0 - 1.0) * args.phys_tube_radius
                    xc0 = base0[idx0] + noise0
                    xc1 = get_phys_points(n1)
                    xc2 = get_energy_bbox_points(n2)
                    base3 = pred_y.reshape(-1, 2).detach()
                    idx3 = torch.randint(0, base3.shape[0], (n3,), device=device, generator=g_traj)
                    noise3 = (torch.rand((n3, 2), device=device, generator=g_traj) * 2.0 - 1.0) * args.phys_tube_radius
                    xc3 = base3[idx3] + noise3
                    xc = torch.cat([xc0, xc1, xc2, xc3], dim=0)
                else:
                    raise ValueError(args.phys_collocation)
                f  = model(torch.tensor(0.0, device=device), xc)
                theta_c, omega_c = xc[:, 0], xc[:, 1]
                res = torch.stack([f[:, 0] - omega_c,
                                   f[:, 1] + b_cur * omega_c + torch.sin(theta_c)], dim=1)
                loss_phys = phys_scale * torch.mean(res ** 2)
                if args.adam_penalty_swap:
                    loss = loss_phys + args.phys_weight * loss_data
                else:
                    loss = loss_data + args.phys_weight * loss_phys
            else:
                loss_phys = torch.tensor(0.0, device=device)
                loss = loss_data
            loss.backward()
            opt.step()
            nonlocal_losses["loss"].append(float(loss.item()))
            nonlocal_losses["data"].append(float(loss_data.item()))
            nonlocal_losses["phys"].append(float(loss_phys.item()))
            if adam_resume_cfg is not None:
                ev = int(adam_resume_cfg.get("every", 0) or 0)
                rpath: Path = adam_resume_cfg["path"]
                if ev > 0 and global_it % ev == 0:
                    full_t = pt0 + nonlocal_losses["loss"]
                    full_d = pd0 + nonlocal_losses["data"]
                    full_p = pp0 + nonlocal_losses["phys"]
                    _save_adam_resume_pt(rpath, model, opt, global_it, full_t, full_d, full_p)
            if cl_chunk_resume_cfg is not None:
                ev_c = int(cl_chunk_resume_cfg.get("every", 0) or 0)
                rpath_c: Path = cl_chunk_resume_cfg["path"]
                sk = int(cl_chunk_resume_cfg["stage_k"])
                sched = cl_chunk_resume_cfg["cl_invb_schedule"]
                if ev_c > 0 and global_it % ev_c == 0:
                    full_t = pt0 + nonlocal_losses["loss"]
                    full_d = pd0 + nonlocal_losses["data"]
                    full_p = pp0 + nonlocal_losses["phys"]
                    cin_s = global_iter_offset + len(nonlocal_losses["loss"])
                    _save_cl_chunk_resume_pt(
                        rpath_c, model, opt, full_t, full_d, full_p, sk, cin_s, sched
                    )
            _log_every = int(os.environ.get("ODE_TRAIN_LOG_EVERY", "0"))
            if _log_every > 0 and (
                global_it % _log_every == 0 or k == niters_chunk
            ):
                print(
                    f"[train] it={global_it}/{_log_den} "
                    f"L_data={float(loss_data.item()):.6e} "
                    f"L_tot={float(loss.item()):.6e}",
                    flush=True,
                )
        if (
            adam_resume_cfg is not None
            and int(adam_resume_cfg.get("every", 0) or 0) > 0
            and niters_chunk > 0
        ):
            rpath = adam_resume_cfg["path"]
            ev = int(adam_resume_cfg.get("every", 0) or 0)
            g_end = global_iter_offset + niters_chunk
            if g_end % ev != 0:
                full_t = pt0 + nonlocal_losses["loss"]
                full_d = pd0 + nonlocal_losses["data"]
                full_p = pp0 + nonlocal_losses["phys"]
                _save_adam_resume_pt(rpath, model, opt, g_end, full_t, full_d, full_p)
        if (
            cl_chunk_resume_cfg is not None
            and int(cl_chunk_resume_cfg.get("every", 0) or 0) > 0
            and niters_chunk > 0
        ):
            rpath_c = cl_chunk_resume_cfg["path"]
            ev_c = int(cl_chunk_resume_cfg.get("every", 0) or 0)
            sk = int(cl_chunk_resume_cfg["stage_k"])
            sched = cl_chunk_resume_cfg["cl_invb_schedule"]
            g_end = global_iter_offset + niters_chunk
            if g_end % ev_c != 0:
                full_t = pt0 + nonlocal_losses["loss"]
                full_d = pd0 + nonlocal_losses["data"]
                full_p = pp0 + nonlocal_losses["phys"]
                cin_s = global_iter_offset + len(nonlocal_losses["loss"])
                _save_cl_chunk_resume_pt(
                    rpath_c, model, opt, full_t, full_d, full_p, sk, cin_s, sched
                )
        return nonlocal_losses

    # ---- ALM state (only used when method=='alm') ----
    alm_state = {
        "lambda": None,                  # (bt-1, 2) per-rollout-step persistent dual
        "rho":    float(args.alm_rho_init),
        "alm_dual_updates": 0,
    }
    alm_inner = args.alm_inner if args.alm_inner is not None else max(1, args.niters // max(1, args.alm_outer))

    def train_alm_outer_inner(b_cur, get_batch, get_phys_points, get_energy_bbox_points,
                              get_phys_points_from_trajectory):
        """Outer-inner ALM. ``--alm-constraint`` selects the residual g for the aug. term.

        * dynamics (default): g = f_theta(z)-f_true(z) on rollout; optional +L_data.
        * data: merit = uniform-bbox L_phys (same as Adam); g = pred_y[1:]-truth[1:] (data).
        """
        _ = get_energy_bbox_points  # uniform L_phys only for alm-constraint data

        def uniform_L_phys_mse():
            if args.phys_collocation == "trajectory_sample":
                if args.phys_total_samples is not None:
                    n_phys = max(1, int(args.phys_total_samples))
                else:
                    n_phys = max(1, n_ics * args.phys_points)
                xc = get_phys_points_from_trajectory(n_phys)
            else:
                xc = get_phys_points(args.phys_points)
            t0 = torch.tensor(0.0, device=device)
            f = model(t0, xc)
            theta_c, omega_c = xc[:, 0], xc[:, 1]
            res = torch.stack(
                [f[:, 0] - omega_c, f[:, 1] + b_cur * omega_c + torch.sin(theta_c)], dim=1
            )
            return phys_scale * torch.mean(res**2)

        if alm_state["lambda"] is None:
            alm_state["lambda"] = torch.zeros(bt - 1, 2, device=device)

        nonlocal opt
        nonlocal_losses = {"loss": [], "data": [], "phys": []}
        for outer in range(args.alm_outer):
            if not args.alm_no_reset_optimizer:
                if args.optimizer == "rmsprop":
                    opt = torch.optim.RMSprop(model.parameters(), lr=args.lr)
                else:
                    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
            rho = alm_state["rho"]
            lam = alm_state["lambda"]                                    # (bt-1, 2)
            for it_in in range(alm_inner):
                opt.zero_grad()
                bY0, bT, bY = get_batch()
                pred_y = odeint(model, bY0, bT, **odeint_kwargs)         # (bt, M, 2)
                loss_data = torch.mean(torch.abs(pred_y - bY))

                mw = float(args.alm_merit_weight)
                if args.alm_constraint == "data":
                    loss_phys = uniform_L_phys_mse()
                    g = pred_y[1:] - bY[1:]                               # (bt-1, M, 2)
                    lin = (lam[:, None, :] * g).sum(dim=-1).mean()
                    quad = (g**2).sum(dim=-1).mean()
                    loss_aug = lin + 0.5 * rho * quad
                    loss = mw * loss_phys + loss_aug
                    quad_log = float(quad.detach().item())
                    phys_log = float(loss_phys.detach().item())
                else:
                    zk = pred_y[1:]                                      # (bt-1, M, 2)
                    f_nn = model(torch.tensor(0.0, device=device), zk)
                    g = f_nn - f_true_torch(zk, b_cur)
                    lin = (lam[:, None, :] * g).sum(dim=-1).mean()
                    quad = (g**2).sum(dim=-1).mean()
                    loss_aug = lin + 0.5 * rho * quad
                    if args.alm_inner_no_data:
                        loss = loss_aug
                    else:
                        loss = mw * loss_data + loss_aug
                    quad_log = float(quad.detach().item())
                    phys_log = quad_log

                loss.backward()
                opt.step()
                nonlocal_losses["loss"].append(float(loss.item()))
                nonlocal_losses["data"].append(float(loss_data.item()))
                nonlocal_losses["phys"].append(phys_log)
                _log_every = int(os.environ.get("ODE_TRAIN_LOG_EVERY", "0"))
                if _log_every > 0 and (
                    (it_in + 1) % _log_every == 0 or (it_in + 1) == alm_inner
                ):
                    print(
                        f"[alm-inner] outer={outer + 1}/{args.alm_outer} "
                        f"it_in={it_in + 1}/{alm_inner} "
                        f"L_tot={float(loss.item()):.6e} L_data={float(loss_data.item()):.6e}",
                        flush=True,
                    )
            # ----- dual update + rho growth (after the inner loop) -----
            with torch.no_grad():
                bY0, bT, bY = get_batch()
                pred_y = odeint(model, bY0, bT, **odeint_kwargs)
                if args.alm_constraint == "data":
                    g_now = pred_y[1:] - bY[1:]
                else:
                    zk = pred_y[1:]
                    f_nn = model(torch.tensor(0.0, device=device), zk)
                    g_now = f_nn - f_true_torch(zk, b_cur)
                alm_state["lambda"] = lam + rho * g_now.mean(dim=1)
                alm_state["rho"] = rho * float(args.alm_rho_growth)
                alm_state["alm_dual_updates"] += 1
            rho_next = float(alm_state["rho"])
            lam_norm = float(torch.linalg.norm(alm_state["lambda"]).item())
            last_tot = nonlocal_losses["loss"][-1] if nonlocal_losses["loss"] else float("nan")
            last_dat = nonlocal_losses["data"][-1] if nonlocal_losses["data"] else float("nan")
            if int(os.environ.get("ODE_ALM_LOG_OUTER", "1")):
                print(
                    f"[alm-outer] {outer + 1}/{args.alm_outer} "
                    f"rho_next={rho_next:.6e} |lambda|_2={lam_norm:.6e} "
                    f"end_inner L_tot={last_tot:.6e} L_data={last_dat:.6e}",
                    flush=True,
                )
        return nonlocal_losses

    # =================== run training ====================
    t_start = time.time()
    train_losses, train_data_losses, train_phys_losses = [], [], []
    cl_invb_schedule: list[float] = []
    cl_iters_schedule_list: list[int] = []
    cl_stage_iters_used = 0

    if args.method == "alm":
        true_y_all, get_batch, get_phys_points, get_energy_bbox_points, get_phys_points_from_trajectory = (
            build_truth_and_samplers(args.b)
        )
        out = train_alm_outer_inner(
            args.b, get_batch, get_phys_points, get_energy_bbox_points, get_phys_points_from_trajectory
        )
        train_losses     += out["loss"];  train_data_losses += out["data"];  train_phys_losses += out["phys"]

    elif args.method == "cl":
        # Curriculum on 1/b: either fixed step (--cl-inv-step) or linspace num-stages.
        target_invb = 1.0 / args.b
        if args.cl_inv_step is not None and float(args.cl_inv_step) > 0:
            step = float(args.cl_inv_step)
            xs = np.arange(args.cl_init_invb, target_invb + 1e-9, step, dtype=np.float64)
            cl_invb_schedule = [float(round(x, 12)) for x in xs]
            if not cl_invb_schedule or cl_invb_schedule[-1] < target_invb - 1e-9:
                cl_invb_schedule.append(float(target_invb))
            # dedupe sorted
            seen = []
            for x in cl_invb_schedule:
                if not seen or abs(x - seen[-1]) > 1e-9:
                    seen.append(x)
            cl_invb_schedule = seen
            max_st = max(1, int(args.cl_max_stages))
            if len(cl_invb_schedule) > max_st:
                idx = np.linspace(0, len(cl_invb_schedule) - 1, max_st).round().astype(int)
                cl_invb_schedule = [cl_invb_schedule[i] for i in sorted(set(idx.tolist()))]
                if cl_invb_schedule[-1] < target_invb - 1e-9:
                    cl_invb_schedule[-1] = float(target_invb)
                print(
                    f"[CL] subsampled 1/b schedule to {len(cl_invb_schedule)} stages "
                    f"(cl-max-stages={max_st})",
                    flush=True,
                )
        else:
            K = max(1, int(args.cl_num_stages))
            if K == 1 or target_invb <= args.cl_init_invb + 1e-9:
                cl_invb_schedule = [target_invb]
            else:
                cl_invb_schedule = list(np.linspace(args.cl_init_invb, target_invb, K).tolist())

        def cl_iters_for_stage_idx(k: int) -> int:
            base = args.cl_stage_iters if args.cl_stage_iters is not None else args.niters
            f = args.cl_first_stage_iters
            r = args.cl_rest_stage_iters
            if f is not None and r is not None:
                return int(f if k == 0 else r)
            if f is not None:
                return int(f if k == 0 else base)
            if r is not None:
                return int(base if k == 0 else r)
            return int(base)

        cl_iters_schedule_list = [cl_iters_for_stage_idx(k) for k in range(len(cl_invb_schedule))]
        json_final = out_dir / f"{tag}.json"
        cl_chunk_path = _cl_chunk_resume_pt_path(out_dir, tag)
        _raw_ce = os.environ.get("ODE_CL_CHUNK_CKPT_EVERY", os.environ.get("ODE_ADAM_CKPT_EVERY", "500"))
        cl_ckpt_every = int(_raw_ce) if str(_raw_ce).strip() else 500
        if cl_ckpt_every < 1:
            cl_ckpt_every = 500

        cl_start_k = 0
        cl_intra: dict | None = None
        chunk_loaded = False
        if (
            not args.no_cl_chunk_resume
            and cl_chunk_path.is_file()
            and not json_final.is_file()
        ):
            try:
                cb = torch.load(cl_chunk_path, map_location=device, weights_only=False)
            except TypeError:
                cb = torch.load(cl_chunk_path, map_location=device)
            sched_cb = [float(x) for x in cb.get("cl_invb_schedule", [])]
            if _schedules_match(sched_cb, cl_invb_schedule):
                model.load_state_dict(cb["model"])
                opt.load_state_dict(cb["opt"])
                train_losses = list(cb.get("train_loss", []))
                train_data_losses = list(cb.get("train_data", []))
                train_phys_losses = list(cb.get("train_phys", []))
                sk = int(cb["stage_k"])
                cin = int(cb["completed_in_stage"])
                cl_start_k = sk
                cl_intra = {"stage_k": sk, "completed": cin}
                chunk_loaded = True
                print(
                    f"[cl-chunk-resume] stage={sk} completed_in_stage={cin}/{cl_iters_for_stage_idx(sk)} "
                    f"from {cl_chunk_path.name}",
                    flush=True,
                )
            else:
                print("[cl-chunk-resume] schedule mismatch — ignoring chunk file", flush=True)

        if (
            not chunk_loaded
            and not args.no_cl_stage_checkpoints
            and not args.no_cl_resume
        ):
            prog = _read_cl_progress(out_dir, tag)
            if prog is not None and not _schedules_match(list(prog.get("cl_invb_schedule", [])), cl_invb_schedule):
                print(
                    "[cl-resume] cl_progress.json schedule mismatch vs current args — not resuming from disk",
                    flush=True,
                )
            else:
                best_k, best_path = _find_latest_cl_stage_ckpt(out_dir, tag)
                if best_path is not None and best_k >= 0:
                    if best_k >= len(cl_invb_schedule):
                        print("[cl-resume] saved stage index >= schedule length — not resuming", flush=True)
                    else:
                        try:
                            part = best_path.name.split("_invb", 1)[1].replace(".ckpt", "")
                            invb_ckpt = _parse_invb_fname_token(part)
                        except Exception:
                            invb_ckpt = None
                        invb_sched = cl_invb_schedule[best_k]
                        if invb_ckpt is None or abs(invb_ckpt - invb_sched) > 1e-4:
                            print(
                                f"[cl-resume] ckpt invb vs schedule[{best_k}] mismatch — not resuming",
                                flush=True,
                            )
                        else:
                            sd = _load_state_dict(best_path, device)
                            model.load_state_dict(sd)
                            cl_start_k = best_k + 1
                            if args.optimizer == "rmsprop":
                                opt = torch.optim.RMSprop(model.parameters(), lr=args.lr)
                            else:
                                opt = torch.optim.Adam(model.parameters(), lr=args.lr)
                            print(
                                f"[cl-resume] loaded stage k={best_k} from {best_path.name}; "
                                f"starting at stage index {cl_start_k}",
                                flush=True,
                            )

        cc_sched = cl_invb_schedule
        for k, invb_cur in enumerate(cl_invb_schedule):
            if k < cl_start_k:
                continue
            stage_iters = cl_iters_for_stage_idx(k)
            warmup_iters_chunk = int(round(args.phys_warmup_frac * stage_iters))
            b_cur = 1.0 / max(invb_cur, 1e-12)
            true_y_all, get_batch, get_phys_points, get_energy_bbox_points, get_phys_points_from_trajectory = (
                build_truth_and_samplers(b_cur)
            )
            chunk_cfg = {
                "path": cl_chunk_path,
                "every": cl_ckpt_every,
                "stage_k": k,
                "cl_invb_schedule": cc_sched,
            }
            if cl_intra is not None and k == cl_intra["stage_k"]:
                cin = int(cl_intra["completed"])
                remaining = stage_iters - cin
                if remaining <= 0:
                    print("[cl-chunk-resume] warning: completed_in_stage >= stage iters; skipping stage train", flush=True)
                    cl_intra = None
                    continue
                prior_hist = (
                    list(train_losses),
                    list(train_data_losses),
                    list(train_phys_losses),
                )
                out = train_chunk_penalty(
                    b_cur,
                    remaining,
                    get_batch,
                    get_phys_points,
                    get_energy_bbox_points,
                    get_phys_points_from_trajectory,
                    warmup_iters_chunk,
                    global_iter_offset=cin,
                    prior_hist=prior_hist,
                    cl_chunk_resume_cfg=chunk_cfg,
                    train_log_total=stage_iters,
                )
                train_losses += out["loss"]
                train_data_losses += out["data"]
                train_phys_losses += out["phys"]
                cl_intra = None
            else:
                out = train_chunk_penalty(
                    b_cur,
                    stage_iters,
                    get_batch,
                    get_phys_points,
                    get_energy_bbox_points,
                    get_phys_points_from_trajectory,
                    warmup_iters_chunk,
                    cl_chunk_resume_cfg=chunk_cfg,
                    train_log_total=stage_iters,
                )
                train_losses += out["loss"]
                train_data_losses += out["data"]
                train_phys_losses += out["phys"]
            print(f"  [CL stage {k+1}/{len(cl_invb_schedule)}] 1/b={invb_cur:.3f}  "
                  f"b={b_cur:.4f}  iters={stage_iters}  "
                  f"data_loss_end={train_data_losses[-1]:.3e}")
            if not args.no_cl_stage_checkpoints:
                ckpt_p = _cl_stage_ckpt_path(out_dir, tag, k, invb_cur)
                torch.save(model.state_dict(), ckpt_p)
                _write_cl_progress(out_dir, tag, cl_invb_schedule, k)
                if _is_integer_invb(invb_cur):
                    n_del = _cleanup_fractional_cl_stage_ckpts(out_dir, tag)
                    print(
                        f"  [CL ckpt] integer 1/b={invb_cur:.6g} → removed {n_del} non-integer stage ckpt(s); "
                        f"kept {ckpt_p.name}",
                        flush=True,
                    )
                else:
                    print(f"  [CL ckpt] saved {ckpt_p.name}", flush=True)
            try:
                cl_chunk_path.unlink(missing_ok=True)
            except OSError:
                pass
        cl_stage_iters_used = (
            max(cl_iters_schedule_list)
            if cl_iters_schedule_list
            else (args.cl_stage_iters if args.cl_stage_iters is not None else args.niters)
        )
        # rebuild truth at the FINAL (target) b for downstream metrics
        true_y_all, get_batch, get_phys_points, get_energy_bbox_points, get_phys_points_from_trajectory = (
            build_truth_and_samplers(args.b)
        )

    else:  # adam (penalty baseline)
        true_y_all, get_batch, get_phys_points, get_energy_bbox_points, get_phys_points_from_trajectory = (
            build_truth_and_samplers(args.b)
        )
        warmup_iters_chunk = int(round(args.phys_warmup_frac * args.niters))
        adam_resume_path = _adam_resume_pt_path(out_dir, tag)
        json_final = out_dir / f"{tag}.json"
        adam_ckpt_every = int(os.environ.get("ODE_ADAM_CKPT_EVERY", "500"))
        if adam_ckpt_every < 1:
            adam_ckpt_every = 500
        completed = 0
        if (
            not args.no_adam_resume
            and adam_resume_path.is_file()
            and not json_final.is_file()
        ):
            try:
                blob = torch.load(adam_resume_path, map_location=device, weights_only=False)
            except TypeError:
                blob = torch.load(adam_resume_path, map_location=device)
            model.load_state_dict(blob["model"])
            opt.load_state_dict(blob["opt"])
            tl = list(blob.get("train_loss", []))
            td = list(blob.get("train_data", []))
            tp = list(blob.get("train_phys", []))
            completed = len(tl)
            if len(td) < completed:
                td.extend([float("nan")] * (completed - len(td)))
            else:
                td = td[:completed]
            if len(tp) < completed:
                tp.extend([float("nan")] * (completed - len(tp)))
            else:
                tp = tp[:completed]
            train_losses = tl
            train_data_losses = td
            train_phys_losses = tp
            print(
                f"[adam-resume] loaded {completed}/{args.niters} steps from {adam_resume_path.name}",
                flush=True,
            )
        remaining = max(0, args.niters - completed)
        if remaining > 0:
            prior_hist = (
                list(train_losses),
                list(train_data_losses),
                list(train_phys_losses),
            ) if completed > 0 else None
            out = train_chunk_penalty(
                args.b,
                remaining,
                get_batch,
                get_phys_points,
                get_energy_bbox_points,
                get_phys_points_from_trajectory,
                warmup_iters_chunk,
                global_iter_offset=completed,
                prior_hist=prior_hist,
                adam_resume_cfg={"path": adam_resume_path, "every": adam_ckpt_every},
                train_log_total=args.niters,
            )
            train_losses += out["loss"]
            train_data_losses += out["data"]
            train_phys_losses += out["phys"]

    if args.method == "cl" and len(train_losses) == 0:
        train_losses = [float("nan")]
        train_data_losses = [float("nan")]
        train_phys_losses = [float("nan")]

    train_time = time.time() - t_start

    # name kept for downstream JSON fields
    warmup_iters = int(round(args.phys_warmup_frac * args.niters))
    refined_lr_applied = False  # legacy field; pretrain-then-refine LR-switch was per-chunk only

    # ---- final training MAE on the full training trajectory ----
    # When n_ics > 1, average across all training trajectories (each rolled out from its own IC).
    with torch.no_grad():
        full_pred_train_all = odeint(model, y0_all, t_train, method="dopri5")  # (T, n_ics, 2)
        train_mae_full  = float(torch.mean(torch.abs(full_pred_train_all - true_y_all)).item())
        train_mse_full  = float(torch.mean((full_pred_train_all - true_y_all) ** 2).item())

    # ---- test rollout(s) over [0, T_test] ----
    n_test = int(round(args.test_horizon / args.test_dt)) + 1
    t_test = torch.linspace(0.0, args.test_horizon, n_test, device=device)
    test_thetas: list[float] | None = None
    if args.test_y0_thetas:
        test_thetas = [float(x.strip()) for x in args.test_y0_thetas.split(",") if x.strip()]
    if test_thetas:
        per_traj_l2: list[float] = []
        per_traj_mae: list[float] = []
        per_traj_mse: list[float] = []
        per_step_by_traj: list[list[float]] = []
        with torch.no_grad():
            for th in test_thetas:
                test_y0_vec = torch.tensor([th, 0.0], device=device, dtype=torch.float32)
                true_y_test = odeint(TrueODE(args.b).to(device), test_y0_vec, t_test, method="dopri5")
                pred_y_test = odeint(model, test_y0_vec, t_test, method="dopri5")
                diff = pred_y_test - true_y_test
                ps = torch.norm(diff[1:], dim=-1).cpu().numpy().tolist()
                per_step_by_traj.append(ps)
                per_traj_l2.append(float(np.mean(ps)))
                per_traj_mae.append(float(torch.mean(torch.abs(diff)).item()))
                per_traj_mse.append(float(torch.mean(diff**2).item()))
        test_l2_avg = float(np.mean(per_traj_l2))
        test_mae = float(np.mean(per_traj_mae))
        test_mse = float(np.mean(per_traj_mse))
        per_step_l2 = per_step_by_traj[0] if len(per_step_by_traj) == 1 else []
        per_traj_l2_all = per_traj_l2
        per_step_by_traj_all = per_step_by_traj
    else:
        test_y0_vec = torch.tensor(
            args.test_y0 if args.test_y0 is not None else args.y0,
            device=device,
            dtype=torch.float32,
        )
        with torch.no_grad():
            true_y_test = odeint(TrueODE(args.b).to(device), test_y0_vec, t_test, method="dopri5")
            pred_y_test = odeint(model, test_y0_vec, t_test, method="dopri5")
            diff = pred_y_test - true_y_test
            per_step_l2 = torch.norm(diff[1:], dim=-1).cpu().numpy().tolist()
            test_mae = float(torch.mean(torch.abs(diff)).item())
            test_l2_avg = float(np.mean(per_step_l2))
            test_mse = float(torch.mean(diff**2).item())
        per_step_by_traj_all = None
        per_traj_l2_all = None

    # ---- save ----
    out_dir.mkdir(parents=True, exist_ok=True)
    rec = {
        "method": f"ode_demo_{args.arch}_{args.optimizer}",
        "arch": args.arch,
        "optimizer": args.optimizer,
        "b": args.b,
        "train_horizon": args.horizon,
        "test_horizon":  args.test_horizon,
        "train_y0":      list(args.y0),
        "train_y0_list": train_y0_list,
        "n_ics":         n_ics,
        "test_y0":       (
            [float(x) for x in (args.test_y0 if args.test_y0 is not None else args.y0)]
            if not test_thetas
            else [[th, 0.0] for th in test_thetas]
        ),
        "test_y0_thetas": test_thetas if test_thetas else None,
        "test_eval_traj_l2_mean_per_traj": per_traj_l2_all,
        "test_rollout_per_step_l2_per_traj": per_step_by_traj_all,
        "dt": args.dt, "test_dt": args.test_dt,
        "batch_time": bt, "batch_size": bs,
        "niters": args.niters, "lr": args.lr, "hidden": args.hidden,
        "solver": args.solver,
        "seed": model_seed,
        "model_seed": model_seed,
        "traj_seed": traj_seed,
        # training metrics
        "train_loss_final":      train_losses[-1],
        "train_data_loss_final": train_data_losses[-1],
        "train_phys_loss_final": train_phys_losses[-1],
        "phys_weight":           args.phys_weight,
        "phys_points":           args.phys_points,
        "phys_total_samples":    args.phys_total_samples,
        "phys_points_effective": (
            int(max(1, int(args.phys_total_samples)))
            if (
                args.phys_collocation == "trajectory_sample"
                and args.phys_total_samples is not None
            )
            else (
                int(max(1, n_ics * args.phys_points))
                if args.phys_collocation == "trajectory_sample"
                else int(args.phys_points)
            )
        ),
        "training_method":       args.method,
        "adam_penalty_swap":     bool(args.adam_penalty_swap) if args.method in ("adam", "cl") else False,
        "init_from_ckpt":        args.init_from_ckpt,
        "alm_outer":             int(args.alm_outer)         if args.method == "alm" else 0,
        "alm_inner":             int(alm_inner)              if args.method == "alm" else 0,
        "alm_rho_init":          float(args.alm_rho_init)    if args.method == "alm" else 0.0,
        "alm_rho_final":         float(alm_state["rho"])     if args.method == "alm" else 0.0,
        "alm_rho_growth":        float(args.alm_rho_growth)  if args.method == "alm" else 1.0,
        "alm_inner_no_data":   bool(args.alm_inner_no_data) if args.method == "alm" else False,
        "alm_constraint":        str(args.alm_constraint) if args.method == "alm" else "",
        "alm_merit_weight":      float(args.alm_merit_weight) if args.method == "alm" else 0.0,
        "alm_dual_updates":      int(alm_state["alm_dual_updates"]) if args.method == "alm" else 0,
        "cl_num_stages":         int(args.cl_num_stages)    if args.method == "cl"  else 0,
        "cl_init_invb":          float(args.cl_init_invb)   if args.method == "cl"  else 0.0,
        "cl_first_stage_iters":  args.cl_first_stage_iters if args.method == "cl" else None,
        "cl_rest_stage_iters":   args.cl_rest_stage_iters if args.method == "cl" else None,
        "cl_stage_iters":        int(cl_stage_iters_used)   if args.method == "cl"  else 0,
        "cl_stage_iters_schedule": list(cl_iters_schedule_list) if args.method == "cl" else [],
        "cl_invb_schedule":      list(cl_invb_schedule)     if args.method == "cl"  else [],
        "cl_stage_checkpoints":  (not args.no_cl_stage_checkpoints) if args.method == "cl" else False,
        "phys_dt_scale":         bool(args.phys_dt_scale),
        "phys_collocation":      args.phys_collocation,
        "phys_tube_radius":      args.phys_tube_radius,
        "phys_warmup_frac":      args.phys_warmup_frac,
        "phys_warmup_iters":     warmup_iters,
        "phys_refine_lr":        args.phys_refine_lr,
        "train_mae_full":        train_mae_full,
        "train_mse_full":        train_mse_full,
        "train_loss_history":    train_losses,
        # test metrics
        "test_mae":          test_mae,
        "test_mse":          test_mse,
        "test_rel_l2_avg":   test_l2_avg,
        "test_rollout_per_step_l2": per_step_l2,
        "train_time_sec":    train_time,
    }

    json_path = out_dir / f"{tag}.json"
    with open(json_path, "w") as f:
        json.dump(rec, f, indent=2)
    if args.method == "adam":
        _adam_resume_pt_path(out_dir, tag).unlink(missing_ok=True)
    if args.method == "cl":
        _cl_chunk_resume_pt_path(out_dir, tag).unlink(missing_ok=True)
    ckpt_path = out_dir / f"{tag}.ckpt"
    torch.save(model.state_dict(), ckpt_path)
    print(f"[done] {tag}: train_L1={train_losses[-1]:.3e} "
          f"test_MAE={test_mae:.3f} test_L2_avg={test_l2_avg:.3f} "
          f"({train_time:.1f}s, {bt}-step batches × {bs})")


if __name__ == "__main__":
    main()
