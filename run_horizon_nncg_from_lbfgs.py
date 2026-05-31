#!/usr/bin/env python3
"""
Second stage: NNCG fine-tuning from LBFGS checkpoints (same PINN loss / grid).

Reads lbfgs_phase_metrics.json for grid + pretrain paths; writes sweep_results.json
and phase heatmaps under --out-dir.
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
    build_loader,
    fmt_tag,
    numpy_to_torch,
    render_horizon_sweep_plots,
    rollout_metrics,
    save_cell_checkpoint,
    set_seed,
    train_odenet,
    trajectory_metrics,
)


def _nanmean(vals):
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    return float(np.nanmean(arr)) if arr.size else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--lbfgs-metrics",
        type=str,
        default="sweep_horizon_physics_lbfgs1000_5seeds/lbfgs_phase_metrics.json",
    )
    ap.add_argument(
        "--pretrain-dir",
        type=str,
        default="",
        help="LBFGS sweep dir (default: parent of lbfgs_phase_metrics.json)",
    )
    ap.add_argument(
        "--out-dir",
        type=str,
        default="sweep_horizon_physics_nncg200_from_lbfgs",
    )
    ap.add_argument("--epochs", type=int, default=200)
    ap.add_argument("--learning-rate", type=float, default=1e-3)
    ap.add_argument("--hidden", type=int, default=16)
    ap.add_argument("--batch-size", type=int, default=32)
    ap.add_argument("--nncg-rank", type=int, default=10)
    ap.add_argument("--nncg-mu", type=float, default=1e-2)
    ap.add_argument("--nncg-cg-tol", type=float, default=1e-5)
    ap.add_argument("--nncg-cg-max-iters", type=int, default=100)
    ap.add_argument("--nncg-precond-update-freq", type=int, default=1)
    ap.add_argument(
        "--nncg-line-search",
        type=str,
        default="armijo",
        choices=["armijo", "none"],
        help="armijo: relaxed Armijo; none: fixed step lr.",
    )
    ap.add_argument("--nncg-armijo-alpha", type=float, default=0.01)
    ap.add_argument("--nncg-armijo-beta", type=float, default=0.5)
    ap.add_argument("--nncg-armijo-max-iters", type=int, default=40)
    ap.add_argument("--nncg-use-double", action="store_true")
    ap.add_argument("--boundary-percentile", type=float, default=75.0)
    ap.add_argument("--skip-existing", action="store_true")
    ap.add_argument(
        "--max-cells",
        type=int,
        default=0,
        help="If > 0, only run first N (b,horizon,seed) jobs (smoke test).",
    )
    args = ap.parse_args()

    metrics_path = Path(args.lbfgs_metrics)
    with metrics_path.open() as f:
        lbfgs = json.load(f)

    pretrain_dir = Path(args.pretrain_dir) if args.pretrain_dir else Path(lbfgs["source_sweep_dir"])
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    b_values = lbfgs["b_values"]
    horizon_values = lbfgs["horizon_values"]
    seeds = lbfgs["seeds"]
    fixed_dt = float(lbfgs["fixed_dt"])
    fixed_test_dt = float(lbfgs["fixed_test_dt"])
    test_horizon = float(lbfgs["test_horizon"])
    physics_mode = lbfgs.get("physics_mode", "pinn")
    lamb = float(lbfgs.get("lamb", 1.0))
    rho = float(lbfgs.get("rho", 1.0))
    constraint_method = lbfgs.get("constraint_method", "penalty")

    state_representation = "state" if physics_mode in {"pinn", "pinn_region"} else "embedded"
    state_dim = 2 if state_representation == "state" else 3

    n_h, n_b = len(horizon_values), len(b_values)
    train_loss_matrix = np.zeros((n_h, n_b))
    test_error_matrix = np.zeros((n_h, n_b))
    train_sse_matrix = np.zeros((n_h, n_b))
    test_sse_matrix = np.zeros((n_h, n_b))
    train_data_loss_matrix = np.zeros((n_h, n_b))
    train_physics_loss_matrix = np.zeros((n_h, n_b))
    train_total_loss_matrix = np.zeros((n_h, n_b))
    test_rollout_error_matrix = np.zeros((n_h, n_b))
    test_rollout_sse_matrix = np.zeros((n_h, n_b))
    test_perstep_rel_l2_matrix = np.zeros((n_h, n_b))

    max_pairs = max(1, len(np.arange(0, max(horizon_values), fixed_dt)) - 1)
    sweep_updates = max(1, int(np.ceil(max_pairs / args.batch_size)))

    job_count = 0
    for i, horizon in enumerate(horizon_values):
        for j, b in enumerate(b_values):
            inv_b_here = (1.0 / b) if b != 0 else float("inf")
            lists = {k: [] for k in (
                "train_mse", "train_sse", "test_global", "test_perstep", "test_sse",
                "rollout_mse", "rollout_sse", "data", "phys", "total",
            )}

            for run_seed in seeds:
                if args.max_cells > 0 and job_count >= args.max_cells:
                    break
                job_count += 1

                pre_ckpt = pretrain_dir / f"checkpoints/b{fmt_tag(b)}_hor{fmt_tag(horizon)}_seed{run_seed}.pt"
                out_ckpt = ckpt_dir / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}_seed{run_seed}.pt"
                skip_train = args.skip_existing and out_ckpt.is_file()

                if not pre_ckpt.is_file():
                    print(f"[skip] missing pretrain {pre_ckpt}")
                    continue

                print(
                    f"{'[skip train]' if skip_train else '[NNCG]'} "
                    f"1/b={inv_b_here:g} T_train={horizon:g} seed={run_seed}"
                )

                pre = torch.load(pre_ckpt, map_location="cpu", weights_only=False)
                hidden = int(pre.get("hidden", args.hidden))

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

                if skip_train:
                    ckpt = torch.load(out_ckpt, map_location="cpu", weights_only=False)
                    net = ShallowODE(
                        in_dim=state_dim, hidden=int(ckpt.get("hidden", hidden)),
                        out_dim=state_dim, Act=torch.nn.Tanh,
                    )
                    net.load_state_dict(ckpt["state_dict"])
                    net.eval()
                    loss_l1 = [float("nan")]
                    loss_l3 = [float("nan")]
                    loss_total = [float("nan")]
                else:
                    set_seed(run_seed)
                    train_loader = build_loader(xtrain, dt_train, args.batch_size)
                    net = ShallowODE(
                        in_dim=state_dim, hidden=hidden, out_dim=state_dim, Act=torch.nn.Tanh
                    )
                    net.load_state_dict(pre["state_dict"])
                    net, loss_l1, _, loss_l3, loss_total = train_odenet(
                        train_loader,
                        model=net,
                        method="euler",
                        learning_rate=args.learning_rate,
                        weight_decay=0.0,
                        epochs=args.epochs,
                        optimizer_name="NNCG",
                        lamb=lamb,
                        rho=rho,
                        physics_mode=physics_mode,
                        constraint_method=constraint_method,
                        damp_b=b,
                        updates_per_epoch=sweep_updates,
                        nncg_rank=args.nncg_rank,
                        nncg_mu=args.nncg_mu,
                        nncg_cg_tol=args.nncg_cg_tol,
                        nncg_cg_max_iters=args.nncg_cg_max_iters,
                        nncg_precond_update_freq=args.nncg_precond_update_freq,
                        nncg_line_search=args.nncg_line_search,
                        nncg_armijo_alpha=args.nncg_armijo_alpha,
                        nncg_armijo_beta=args.nncg_armijo_beta,
                        nncg_armijo_max_iters=args.nncg_armijo_max_iters,
                        nncg_use_double=args.nncg_use_double,
                    )
                    save_cell_checkpoint(
                        out_ckpt,
                        net,
                        {
                            "hidden": hidden,
                            "state_dim": state_dim,
                            "state_representation": state_representation,
                            "physics_mode": physics_mode,
                            "constraint_method": constraint_method,
                            "lamb": lamb,
                            "rho": rho,
                            "b": b,
                            "inv_b": inv_b_here,
                            "train_horizon": horizon,
                            "test_horizon": test_horizon,
                            "fixed_dt": fixed_dt,
                            "fixed_test_dt": fixed_test_dt,
                            "seed": run_seed,
                            "optimizer": "NNCG",
                            "epochs": args.epochs,
                            "pretrain_checkpoint": str(pre_ckpt.relative_to(pretrain_dir)),
                            "pretrain_optimizer": pre.get("optimizer", "LBFGS"),
                        },
                    )

                xt = numpy_to_torch(xtrain, dtype=torch.float32)
                xte = numpy_to_torch(xtest, dtype=torch.float32)
                train_mse, train_sse, _ = trajectory_metrics(xt, net, dt_train, method="euler")
                _, test_sse, _ = trajectory_metrics(xte, net, dt_test, method="euler")
                rollout_mse, rollout_sse, per_step, test_global = rollout_metrics(
                    xte, net, dt_test, method="euler"
                )
                perstep_mean = float(np.mean(per_step)) if per_step.size else float("nan")

                lists["train_mse"].append(train_mse)
                lists["train_sse"].append(train_sse)
                lists["test_global"].append(test_global)
                lists["test_perstep"].append(perstep_mean)
                lists["test_sse"].append(test_sse)
                lists["rollout_mse"].append(rollout_mse)
                lists["rollout_sse"].append(rollout_sse)
                lists["data"].append(float(loss_l1[-1]))
                lists["phys"].append(float(loss_l3[-1]))
                lists["total"].append(float(loss_total[-1]))

            train_loss_matrix[i, j] = _nanmean(lists["train_mse"])
            train_sse_matrix[i, j] = _nanmean(lists["train_sse"])
            test_error_matrix[i, j] = _nanmean(lists["test_global"])
            test_perstep_rel_l2_matrix[i, j] = _nanmean(lists["test_perstep"])
            test_sse_matrix[i, j] = _nanmean(lists["test_sse"])
            test_rollout_error_matrix[i, j] = _nanmean(lists["rollout_mse"])
            test_rollout_sse_matrix[i, j] = _nanmean(lists["rollout_sse"])
            train_data_loss_matrix[i, j] = _nanmean(lists["data"])
            train_physics_loss_matrix[i, j] = _nanmean(lists["phys"])
            train_total_loss_matrix[i, j] = _nanmean(lists["total"])

            metrics = {
                "b": b,
                "inv_b": inv_b_here,
                "train_horizon": horizon,
                "test_horizon": test_horizon,
                "seeds": seeds,
                "train_mse_mean": train_loss_matrix[i, j],
                "test_rollout_global_l2": test_error_matrix[i, j],
                "lbfgs_pretrain_test_global_l2": float(
                    np.array(lbfgs["matrices"]["test_rollout_global_l2"], dtype=float)[i, j]
                ),
                "lbfgs_pretrain_train_loss_mse": float(
                    np.array(lbfgs["matrices"]["train_loss_mse"], dtype=float)[i, j]
                ),
            }
            with (out_dir / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}.json").open("w") as f:
                json.dump(metrics, f, indent=2)

        if args.max_cells > 0 and job_count >= args.max_cells:
            break

    render_horizon_sweep_plots(
        out_dir,
        b_values=b_values,
        horizon_values=horizon_values,
        fixed_dt=fixed_dt,
        fixed_test_dt=fixed_test_dt,
        test_horizon=test_horizon,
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
        optimizer="NNCG",
        epochs=args.epochs,
        lamb=lamb,
        rho=rho,
        physics_mode=physics_mode,
        constraint_method=constraint_method,
        alm_penalty=1.0,
        alm_penalty_growth=1.0,
        boundary_percentile=args.boundary_percentile,
        pretrain_source_dir=str(pretrain_dir.resolve()),
        extra_results_fields={
            "stage": "nncg_from_lbfgs",
            "lbfgs_metrics_json": str(metrics_path.resolve()),
            "nncg_rank": args.nncg_rank,
            "nncg_mu": args.nncg_mu,
            "nncg_line_search": args.nncg_line_search,
            "nncg_armijo_alpha": args.nncg_armijo_alpha,
            "learning_rate": args.learning_rate,
            "lbfgs_train_loss_matrix": lbfgs["matrices"]["train_loss_mse"],
            "lbfgs_test_global_l2_matrix": lbfgs["matrices"]["test_rollout_global_l2"],
        },
    )
    print(f"Saved NNCG sweep to: {out_dir}")


if __name__ == "__main__":
    main()
