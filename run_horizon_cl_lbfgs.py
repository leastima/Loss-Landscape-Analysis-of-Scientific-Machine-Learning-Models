#!/usr/bin/env python3
"""
Neural ODE CL sweep (recommended workflow):

  train-max — Only run CL to max 1/b (default 15) per (T_train, seed); save invb_*.pt each stage.
  eval      — Load stage checkpoints for each plot-column 1/b; build full phase heatmaps (no training).
  full      — Legacy: independent CL per grid column (slow).

LBFGS max_iter per stage (default 500). PINN: lamb=1, fixed_dt=0.05.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
if str(SCRIPT_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPT_DIR))

from run_sweep_horizon_physics import (  # noqa: E402
    ShallowODE,
    build_data,
    cl_stage_ckpt_path,
    curriculum_inv_b_schedule,
    fmt_tag,
    numpy_to_torch,
    render_horizon_sweep_plots,
    rollout_metrics,
    save_cell_checkpoint,
    set_seed,
    train_odenet_curriculum_inv_b,
    trajectory_metrics,
)


def _nanmean(vals):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.nanmean(arr)) if arr.size else float("nan")


def cl_stage_dir(out_dir: Path, horizon: float, seed: int, max_inv_b: float) -> Path:
    return out_dir / "checkpoints" / "stages" / f"hor{fmt_tag(horizon)}_maxinvb{fmt_tag(max_inv_b)}_seed{seed}"


def resolve_stage_ckpt(stage_dir: Path, plot_inv_b: float, tol: float = 1e-6) -> Path | None:
    """Pick saved stage file for a heatmap column 1/b (exact match on schedule grid)."""
    p = cl_stage_ckpt_path(stage_dir, plot_inv_b)
    if p.is_file():
        return p
    manifest = stage_dir / "manifest.json"
    if not manifest.is_file():
        return None
    with manifest.open() as f:
        sched = json.load(f).get("schedule", [])
    for v in sched:
        if abs(float(v) - float(plot_inv_b)) <= tol:
            q = cl_stage_ckpt_path(stage_dir, float(v))
            if q.is_file():
                return q
    return None


def load_net_from_ckpt(ckpt_path: Path, state_dim: int, default_hidden: int):
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    hidden = int(ckpt.get("hidden", default_hidden))
    net = ShallowODE(in_dim=state_dim, hidden=hidden, out_dim=state_dim, Act=torch.nn.Tanh)
    net.load_state_dict(ckpt["state_dict"])
    return net, ckpt


def evaluate_cell(
    net,
    *,
    b: float,
    horizon: float,
    test_horizon: float,
    fixed_dt: float,
    fixed_test_dt: float,
    state_representation: str,
):
    xtrain, _, dt_train, _ = build_data(
        b=b,
        dt=fixed_dt,
        dt_test=fixed_test_dt,
        tmax=horizon,
        train_theta=1.7,
        test_theta=2.8,
        representation=state_representation,
    )
    _, xtest, _, dt_test = build_data(
        b=b,
        dt=fixed_dt,
        dt_test=fixed_test_dt,
        tmax=test_horizon,
        train_theta=1.7,
        test_theta=2.8,
        representation=state_representation,
    )
    net.eval()
    xt = numpy_to_torch(xtrain, dtype=torch.float32)
    train_mse, train_sse, _ = trajectory_metrics(xt, net, dt_train, method="euler")
    xte = numpy_to_torch(xtest, dtype=torch.float32)
    test_mse, test_sse, _ = trajectory_metrics(xte, net, dt_test, method="euler")
    test_rollout_mse, test_rollout_sse, per_step, test_global_l2 = rollout_metrics(
        xte, net, dt_test, method="euler"
    )
    perstep = float(np.mean(per_step)) if per_step.size else float("nan")
    return {
        "train_mse": train_mse,
        "train_sse": train_sse,
        "test_global_l2": test_global_l2,
        "test_perstep": perstep,
        "test_sse": test_sse,
        "test_rollout_mse": test_rollout_mse,
        "test_rollout_sse": test_rollout_sse,
    }


def run_train_max(args, out_dir: Path, horizon_values, seeds, max_inv_b: float):
    state_dim = 2
    state_representation = "state"
    n_jobs = len(horizon_values) * len(seeds)
    print(f"[train-max] jobs={n_jobs}  CL 1/b: {args.curriculum_start_inv_b} -> {max_inv_b:g}")
    sched_len = len(
        curriculum_inv_b_schedule(
            max_inv_b, start=args.curriculum_start_inv_b, step=args.curriculum_step_inv_b
        )
    )
    print(f"[train-max] stages per job ≈ {sched_len}  LBFGS iter/stage={args.lbfgs_max_iter}")

    job = 0
    for horizon in horizon_values:
        for run_seed in seeds:
            if args.max_cells > 0 and job >= args.max_cells:
                return
            job += 1
            stage_dir = cl_stage_dir(out_dir, horizon, run_seed, max_inv_b)
            final_ckpt = cl_stage_ckpt_path(stage_dir, max_inv_b)
            if args.skip_existing and final_ckpt.is_file():
                print(f"[skip] hor={horizon:g} seed={run_seed}  (final stage ckpt exists)")
                continue

            print(f"[train-max] hor={horizon:g} seed={run_seed} -> {stage_dir}")
            set_seed(run_seed)
            net = ShallowODE(
                in_dim=state_dim, hidden=args.hidden, out_dim=state_dim, Act=torch.nn.Tanh
            )
            meta = {
                "hidden": args.hidden,
                "state_dim": state_dim,
                "state_representation": state_representation,
                "physics_mode": args.physics_mode,
                "training": "curriculum_lbfgs_train_max",
                "lamb": args.lamb,
                "rho": args.rho,
                "train_horizon": horizon,
                "test_horizon": args.test_horizon,
                "fixed_dt": args.fixed_dt,
                "fixed_test_dt": args.fixed_test_dt,
                "seed": run_seed,
                "optimizer": "LBFGS",
                "lbfgs_max_iter": args.lbfgs_max_iter,
            }
            train_odenet_curriculum_inv_b(
                net,
                target_inv_b=max_inv_b,
                train_horizon=horizon,
                fixed_dt=args.fixed_dt,
                curriculum_start=args.curriculum_start_inv_b,
                curriculum_step=args.curriculum_step_inv_b,
                state_representation=state_representation,
                batch_size=args.batch_size,
                lamb=args.lamb,
                rho=args.rho,
                physics_mode=args.physics_mode,
                lbfgs_max_iter=args.lbfgs_max_iter,
                lbfgs_lr=args.lbfgs_lr,
                lbfgs_history_size=args.lbfgs_history_size,
                stage_ckpt_dir=stage_dir,
                stage_ckpt_meta=meta,
                skip_existing_stages=args.skip_existing,
                fixed_collocation=args.fixed_collocation,
                collocation_ref_inv_b=args.collocation_ref_inv_b,
            )


def run_eval_from_stages(
    args,
    out_dir: Path,
    inv_b_list: list[float],
    horizon_values,
    seeds,
    max_inv_b: float,
):
    b_values = [1.0 / x for x in inv_b_list]
    state_dim = 2
    state_representation = "state"

    train_loss_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    test_error_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    train_sse_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    test_sse_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    train_data_loss_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    train_physics_loss_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    train_total_loss_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    test_rollout_error_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    test_rollout_sse_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    test_perstep_rel_l2_matrix = np.full((len(horizon_values), len(b_values)), np.nan)

    missing = []
    for i, horizon in enumerate(horizon_values):
        for j, plot_inv_b in enumerate(inv_b_list):
            b = b_values[j]
            train_mse_l, test_l2_l, test_ps_l = [], [], []
            train_sse_l, test_sse_l = [], []
            tr_mse_l, tr_sse_l = [], []
            data_l, phys_l, tot_l = [], [], []

            for run_seed in seeds:
                stage_dir = cl_stage_dir(out_dir, horizon, run_seed, max_inv_b)
                ckpt_path = resolve_stage_ckpt(stage_dir, plot_inv_b)
                if ckpt_path is None:
                    missing.append((horizon, plot_inv_b, run_seed))
                    continue
                net, ckpt = load_net_from_ckpt(ckpt_path, state_dim, args.hidden)
                m = evaluate_cell(
                    net,
                    b=b,
                    horizon=horizon,
                    test_horizon=args.test_horizon,
                    fixed_dt=args.fixed_dt,
                    fixed_test_dt=args.fixed_test_dt,
                    state_representation=state_representation,
                )
                rec = ckpt.get("stage_record", {})
                data_l.append(float(rec.get("train_mse_proxy", np.nan)))
                phys_l.append(float(rec.get("physics_loss", np.nan)))
                tot_l.append(float(rec.get("total_loss", np.nan)))
                train_mse_l.append(m["train_mse"])
                train_sse_l.append(m["train_sse"])
                test_l2_l.append(m["test_global_l2"])
                test_ps_l.append(m["test_perstep"])
                test_sse_l.append(m["test_sse"])
                tr_mse_l.append(m["test_rollout_mse"])
                tr_sse_l.append(m["test_rollout_sse"])

                # symlink-style flat ckpt for compatibility
                flat = out_dir / "checkpoints" / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}_seed{run_seed}.pt"
                if not flat.is_file():
                    save_cell_checkpoint(
                        flat,
                        net,
                        {**{k: ckpt[k] for k in ckpt if k != "state_dict"}, "inv_b": plot_inv_b, "b": b},
                    )

            train_loss_matrix[i, j] = _nanmean(train_mse_l)
            test_error_matrix[i, j] = _nanmean(test_l2_l)
            test_perstep_rel_l2_matrix[i, j] = _nanmean(test_ps_l)
            train_sse_matrix[i, j] = _nanmean(train_sse_l)
            test_sse_matrix[i, j] = _nanmean(test_sse_l)
            test_rollout_error_matrix[i, j] = _nanmean(tr_mse_l)
            test_rollout_sse_matrix[i, j] = _nanmean(tr_sse_l)
            train_data_loss_matrix[i, j] = _nanmean(data_l)
            train_physics_loss_matrix[i, j] = _nanmean(phys_l)
            train_total_loss_matrix[i, j] = _nanmean(tot_l)

            with (out_dir / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}.json").open("w") as f:
                json.dump(
                    {
                        "inv_b": plot_inv_b,
                        "b": b,
                        "train_horizon": horizon,
                        "eval_from_stage_ckpt": True,
                        "max_train_inv_b": max_inv_b,
                        "train_mse_mean": train_loss_matrix[i, j],
                        "test_rollout_global_l2": test_error_matrix[i, j],
                    },
                    f,
                    indent=2,
                )

    if missing:
        print(f"[warn] missing stage ckpts: {len(missing)} (first 5): {missing[:5]}")

    render_horizon_sweep_plots(
        out_dir,
        b_values=b_values,
        horizon_values=horizon_values,
        fixed_dt=args.fixed_dt,
        fixed_test_dt=args.fixed_test_dt,
        test_horizon=args.test_horizon,
        seed_list=seeds,
        train_loss_matrix=train_loss_matrix,
        test_error_matrix=test_error_matrix,
        train_sse_matrix=train_sse_matrix,
        test_sse_matrix=test_sse_matrix,
        train_data_loss_matrix=train_data_loss_matrix,
        train_physics_loss_matrix=train_physics_loss_matrix,
        train_total_loss_matrix=train_total_loss_matrix,
        test_rollout_error_matrix=test_rollout_error_matrix,
        test_rollout_sse_matrix=test_rollout_sse_matrix,
        test_perstep_rel_l2_matrix=test_perstep_rel_l2_matrix,
        optimizer="CL-LBFGS",
        epochs=1,
        lamb=args.lamb,
        rho=args.rho,
        physics_mode=args.physics_mode,
        constraint_method="penalty",
        alm_penalty=1.0,
        alm_penalty_growth=1.0,
        boundary_percentile=args.boundary_percentile,
        lbfgs_max_iter=args.lbfgs_max_iter,
        lbfgs_lr=args.lbfgs_lr,
        lbfgs_history_size=args.lbfgs_history_size,
        extra_results_fields={
            "stage": "curriculum_lbfgs_train_max",
            "plot_inv_b_values": inv_b_list,
            "max_train_inv_b": max_inv_b,
            "curriculum_start_inv_b": args.curriculum_start_inv_b,
            "curriculum_step_inv_b": args.curriculum_step_inv_b,
            "fixed_collocation": args.fixed_collocation,
            "collocation_ref_inv_b": args.collocation_ref_inv_b,
            "eval_from_saved_stages": True,
        },
    )
    print(f"[eval] phase plots written under {out_dir}")


def run_full_legacy(args, out_dir: Path, inv_b_list, horizon_values, seeds):
    """Independent CL per column (original behavior)."""
    b_values = [1.0 / x for x in inv_b_list]
    state_dim = 2
    state_representation = "state"
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    train_loss_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    test_error_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    train_sse_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    test_sse_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    train_data_loss_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    train_physics_loss_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    train_total_loss_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    test_rollout_error_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    test_rollout_sse_matrix = np.full((len(horizon_values), len(b_values)), np.nan)
    test_perstep_rel_l2_matrix = np.full((len(horizon_values), len(b_values)), np.nan)

    job_count = 0
    for i, horizon in enumerate(horizon_values):
        for j, plot_inv_b in enumerate(inv_b_list):
            b = b_values[j]
            lists = {k: [] for k in ("mse", "l2", "ps", "tsse", "trsse", "dsse", "d", "p", "t")}
            for run_seed in seeds:
                if args.max_cells > 0 and job_count >= args.max_cells:
                    break
                job_count += 1
                ckpt_path = ckpt_dir / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}_seed{run_seed}.pt"
                if args.skip_existing and ckpt_path.is_file():
                    net, ckpt = load_net_from_ckpt(ckpt_path, state_dim, args.hidden)
                else:
                    set_seed(run_seed)
                    net = ShallowODE(
                        in_dim=state_dim, hidden=args.hidden, out_dim=state_dim, Act=torch.nn.Tanh
                    )
                    net, _, recs = train_odenet_curriculum_inv_b(
                        net,
                        target_inv_b=plot_inv_b,
                        train_horizon=horizon,
                        fixed_dt=args.fixed_dt,
                        curriculum_start=args.curriculum_start_inv_b,
                        curriculum_step=args.curriculum_step_inv_b,
                        batch_size=args.batch_size,
                        lamb=args.lamb,
                        physics_mode=args.physics_mode,
                        lbfgs_max_iter=args.lbfgs_max_iter,
                    )
                    save_cell_checkpoint(
                        ckpt_path,
                        net,
                        {"hidden": args.hidden, "inv_b": plot_inv_b, "seed": run_seed},
                    )
                    ckpt = {"stage_record": recs[-1] if recs else {}}
                m = evaluate_cell(
                    net,
                    b=b,
                    horizon=horizon,
                    test_horizon=args.test_horizon,
                    fixed_dt=args.fixed_dt,
                    fixed_test_dt=args.fixed_test_dt,
                    state_representation=state_representation,
                )
                rec = ckpt.get("stage_record", {}) if isinstance(ckpt, dict) else {}
                lists["d"].append(float(rec.get("train_mse_proxy", np.nan)))
                lists["p"].append(float(rec.get("physics_loss", np.nan)))
                lists["t"].append(float(rec.get("total_loss", np.nan)))
                lists["mse"].append(m["train_mse"])
                lists["l2"].append(m["test_global_l2"])
                lists["ps"].append(m["test_perstep"])
                lists["tsse"].append(m["train_sse"])
                lists["dsse"].append(m["test_sse"])
                lists["trsse"].append(m["test_rollout_mse"])

            train_loss_matrix[i, j] = _nanmean(lists["mse"])
            test_error_matrix[i, j] = _nanmean(lists["l2"])
            test_perstep_rel_l2_matrix[i, j] = _nanmean(lists["ps"])
            train_sse_matrix[i, j] = _nanmean(lists["tsse"])
            test_sse_matrix[i, j] = _nanmean(lists["dsse"])
            test_rollout_error_matrix[i, j] = _nanmean(lists["trsse"])
            train_data_loss_matrix[i, j] = _nanmean(lists["d"])
            train_physics_loss_matrix[i, j] = _nanmean(lists["p"])
            train_total_loss_matrix[i, j] = _nanmean(lists["t"])

    render_horizon_sweep_plots(
        out_dir,
        b_values=b_values,
        horizon_values=horizon_values,
        fixed_dt=args.fixed_dt,
        fixed_test_dt=args.fixed_test_dt,
        test_horizon=args.test_horizon,
        seed_list=seeds,
        train_loss_matrix=train_loss_matrix,
        test_error_matrix=test_error_matrix,
        train_sse_matrix=train_sse_matrix,
        test_sse_matrix=test_sse_matrix,
        train_data_loss_matrix=train_data_loss_matrix,
        train_physics_loss_matrix=train_physics_loss_matrix,
        train_total_loss_matrix=train_total_loss_matrix,
        test_rollout_error_matrix=test_rollout_error_matrix,
        test_rollout_sse_matrix=test_rollout_sse_matrix,
        test_perstep_rel_l2_matrix=test_perstep_rel_l2_matrix,
        optimizer="CL-LBFGS-full",
        epochs=1,
        lamb=args.lamb,
        rho=args.rho,
        physics_mode=args.physics_mode,
        constraint_method="penalty",
        alm_penalty=1.0,
        alm_penalty_growth=1.0,
        boundary_percentile=args.boundary_percentile,
        lbfgs_max_iter=args.lbfgs_max_iter,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--mode",
        choices=("train-max", "eval", "both", "full"),
        default="both",
        help="train-max: CL to max 1/b only; eval: plot from stage ckpts; both; full: per-column CL.",
    )
    ap.add_argument("--out-dir", type=str, default="sweep_horizon_physics_cl_lbfgs500_5seeds")
    ap.add_argument("--inv-b", type=float, nargs="+", default=[1, 2, 4, 6, 8, 10, 12, 15])
    ap.add_argument(
        "--max-train-inv-b",
        type=float,
        default=None,
        help="CL training target (default: max of --inv-b).",
    )
    ap.add_argument("--train-horizon", type=float, nargs="+", dest="train_horizons", default=None)
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--fixed-dt", type=float, default=0.05)
    ap.add_argument("--fixed-test-dt", type=float, default=0.05)
    ap.add_argument("--test-horizon", type=float, default=20.0)
    ap.add_argument("--lamb", type=float, default=1.0)
    ap.add_argument("--rho", type=float, default=0.0)
    ap.add_argument("--physics-mode", type=str, default="pinn")
    ap.add_argument("--curriculum-start-inv-b", type=float, default=1.0)
    ap.add_argument("--curriculum-step-inv-b", type=float, default=0.25)
    ap.add_argument("--lbfgs-max-iter", type=int, default=500)
    ap.add_argument("--lbfgs-lr", type=float, default=1.0)
    ap.add_argument("--lbfgs-history-size", type=int, default=50)
    ap.add_argument("--boundary-percentile", type=float, default=75.0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument("--max-cells", type=int, default=0)
    ap.add_argument(
        "--fixed-collocation",
        choices=("none", "physics", "all"),
        default="none",
        help=(
            "none: trajectory moves each stage; "
            "physics: fix (theta,omega) for L3 from ref 1/b, data loss uses current b; "
            "all: fix data+physics collocation, only damp_b changes."
        ),
    )
    ap.add_argument(
        "--collocation-ref-inv-b",
        type=float,
        default=None,
        help="Reference 1/b for fixed collocation (default: curriculum-start-inv-b).",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    inv_b_list = [float(x) for x in args.inv_b]
    max_inv_b = float(args.max_train_inv_b) if args.max_train_inv_b is not None else max(inv_b_list)
    horizon_values = args.train_horizons or [1, 2, 5, 8, 10, 12, 15, 20]
    seeds = list(args.seeds)

    if args.mode in ("train-max", "both"):
        run_train_max(args, out_dir, horizon_values, seeds, max_inv_b)
    if args.mode in ("eval", "both"):
        run_eval_from_stages(args, out_dir, inv_b_list, horizon_values, seeds, max_inv_b)
    if args.mode == "full":
        run_full_legacy(args, out_dir, inv_b_list, horizon_values, seeds)
    print(f"Done ({args.mode}): {out_dir}")


if __name__ == "__main__":
    main()
