#!/usr/bin/env python3
"""Adam-style L_data / L_phys on a saved NeuralODE ckpt; optional JSON merge.

Matches run_ode_demo_pendulum.py: rollout L1 data loss + uniform-bbox MSE residual
with phys_scale=dt^2 when phys_dt_scale is on.

  python eval_neuralode_adam_style_losses.py --ckpt PATH.ckpt --from-json PATH.json \\
      --num-batches 512 --label adam --merge-into-json PATH.json
"""
from __future__ import annotations

import argparse
import json
import math
import random
import sys
from pathlib import Path

import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPT_DIR))
from torchdiffeq import odeint

from run_ode_demo_pendulum import OdeDemoNet, ShallowODE, TrueODE, set_seed


def _load_sd(path: Path, device: torch.device):
    try:
        return torch.load(path, map_location=device, weights_only=True)
    except TypeError:
        return torch.load(path, map_location=device)


def build_truth_and_samplers(b_cur, y0_all, t_train, bt, bs, device):
    n_train = t_train.shape[0]
    true_ode = TrueODE(b_cur).to(device)
    with torch.no_grad():
        true_y_all_ = odeint(true_ode, y0_all, t_train, method="dopri5")

    theta_lo = float(true_y_all_[..., 0].min())
    theta_hi = float(true_y_all_[..., 0].max())
    omega_lo = float(true_y_all_[..., 1].min())
    omega_hi = float(true_y_all_[..., 1].max())
    pad_th = 0.2 * (theta_hi - theta_lo + 1e-6)
    pad_om = 0.2 * (omega_hi - omega_lo + 1e-6)
    phys_lo = torch.tensor([theta_lo - pad_th, omega_lo - pad_om], device=device)
    phys_hi = torch.tensor([theta_hi + pad_th, omega_hi + pad_om], device=device)

    def get_phys_points(n: int):
        u = torch.rand(n, 2, device=device)
        return phys_lo + u * (phys_hi - phys_lo)

    def get_batch():
        max_start = max(1, n_train - bt)
        s = torch.from_numpy(np.random.randint(0, max_start, bs)).long()
        n_ics = y0_all.shape[0]
        if n_ics == 1:
            ic = torch.zeros(bs, dtype=torch.long)
        else:
            ic = torch.from_numpy(np.random.randint(0, n_ics, bs)).long()
        batch_y0 = true_y_all_[s, ic]
        batch_t = t_train[:bt]
        batch_y = torch.stack([true_y_all_[s + i, ic] for i in range(bt)], 0)
        return batch_y0.to(device), batch_t.to(device), batch_y.to(device)

    return get_batch, get_phys_points


def adam_style_uniform_losses(model, b_cur, get_batch, get_phys_points, phys_scale, lam, phys_points, odeint_kwargs):
    bY0, bT, bY = get_batch()
    pred_y = odeint(model, bY0, bT, **odeint_kwargs)
    loss_data = torch.mean(torch.abs(pred_y - bY))
    xc = get_phys_points(phys_points)
    z = torch.tensor(0.0, device=bY0.device)
    f = model(z, xc)
    theta_c, omega_c = xc[:, 0], xc[:, 1]
    res = torch.stack(
        [f[:, 0] - omega_c, f[:, 1] + b_cur * omega_c + torch.sin(theta_c)], dim=1
    )
    loss_phys = phys_scale * torch.mean(res**2)
    total = loss_data + float(lam) * loss_phys
    return float(loss_data.item()), float(loss_phys.item()), float(total.item())


def full_batch_adam_style_losses(
    model: torch.nn.Module,
    b_cur: float,
    y0_all: torch.Tensor,
    t_train: torch.Tensor,
    phys_scale: float,
    device: torch.device,
    odeint_kwargs: dict,
    phys_grid_per_axis: int,
):
    """Deterministic 'full batch' analogue of training losses (no window / collocation minibatch).

    - L_data_full: mean |pred - truth| over **all** train times and training ICs (full ``odeint``).
    - L_phys_full: same residual as Adam ``uniform`` mode, averaged over a **dense 2D grid**
      in the padded train-bbox (``phys_grid_per_axis`` points per axis inclusive endpoints).
    """
    model.eval()
    true_ode = TrueODE(b_cur).to(device)
    with torch.no_grad():
        true_y = odeint(true_ode, y0_all, t_train, **odeint_kwargs)
        pred_y = odeint(model, y0_all, t_train, **odeint_kwargs)
        L_data_full = float(torch.mean(torch.abs(pred_y - true_y)).item())

        theta_lo = float(true_y[..., 0].min())
        theta_hi = float(true_y[..., 0].max())
        omega_lo = float(true_y[..., 1].min())
        omega_hi = float(true_y[..., 1].max())
        pad_th = 0.2 * (theta_hi - theta_lo + 1e-6)
        pad_om = 0.2 * (omega_hi - omega_lo + 1e-6)
        phys_lo = torch.tensor([theta_lo - pad_th, omega_lo - pad_om], device=device, dtype=torch.float32)
        phys_hi = torch.tensor([theta_hi + pad_th, omega_hi + pad_om], device=device, dtype=torch.float32)
        g = max(2, int(phys_grid_per_axis))
        th = torch.linspace(0.0, 1.0, g, device=device, dtype=torch.float32)
        om = torch.linspace(0.0, 1.0, g, device=device, dtype=torch.float32)
        Gth, Gom = torch.meshgrid(th, om, indexing="ij")
        xc = phys_lo[None, :] + torch.stack([Gth.reshape(-1), Gom.reshape(-1)], dim=1) * (phys_hi - phys_lo)[None, :]
        z = torch.tensor(0.0, device=device, dtype=xc.dtype)
        f = model(z, xc)
        theta_c, omega_c = xc[:, 0], xc[:, 1]
        res = torch.stack(
            [f[:, 0] - omega_c, f[:, 1] + b_cur * omega_c + torch.sin(theta_c)], dim=1
        )
        L_phys_full = float((phys_scale * torch.mean(res**2)).item())

    return L_data_full, L_phys_full, g * g


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--from-json", type=str, default=None)
    p.add_argument("--b", type=float, default=None)
    p.add_argument("--horizon", type=float, default=None)
    p.add_argument("--dt", type=float, default=0.05)
    p.add_argument("--y0", type=float, nargs=2, default=None)
    p.add_argument("--train-y0-list", type=str, default=None)
    p.add_argument("--batch-time", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--phys-weight", type=float, default=None)
    p.add_argument("--phys-dt-scale", action="store_true")
    p.add_argument("--phys-points", type=int, default=64)
    p.add_argument("--solver", type=str, default="dopri5")
    p.add_argument("--rk4-step", type=float, default=0.05)
    p.add_argument("--arch", type=str, default="shallow", choices=["shallow", "ode_demo"])
    p.add_argument("--hidden", type=int, default=16)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--num-batches", type=int, default=512)
    p.add_argument("--label", type=str, default="")
    p.add_argument("--jsonl-out", type=str, default=None)
    p.add_argument("--merge-into-json", type=str, default=None)
    p.add_argument(
        "--full-batch-phys-grid",
        type=int,
        default=128,
        help="Per-axis grid size for full-batch L_phys in the train-bbox (inclusive); "
             "total points = N^2. Set 0 to skip full-batch block.",
    )
    p.add_argument(
        "--dump-json",
        type=str,
        default=None,
        help="If set, write one JSON line of all eval_* metrics to this path, or '-' for stdout, then exit (no other output).",
    )
    args = p.parse_args()

    rec_in = {}
    if args.from_json:
        with open(args.from_json) as f:
            rec_in = json.load(f)

    def pick(key, arg, cast=None, required=False):
        if arg is not None:
            return arg
        if key in rec_in:
            v = rec_in[key]
            return cast(v) if cast else v
        if required:
            raise SystemExit("missing %s: pass CLI or --from-json" % key)
        return None

    b = pick("b", args.b, float, required=True)
    horizon = pick("train_horizon", args.horizon, float, required=True)
    dt = pick("dt", args.dt, float) or 0.05
    phys_weight = pick("phys_weight", args.phys_weight, float, required=True)
    phys_points = pick("phys_points", args.phys_points, int) or 64
    batch_time = pick("batch_time", args.batch_time, int)
    batch_size = pick("batch_size", args.batch_size, int)
    arch = pick("arch", args.arch, str) or "shallow"
    hidden = pick("hidden", args.hidden, int) or 16
    solver = pick("solver", args.solver, str) or "dopri5"
    seed = pick("seed", args.seed, int) or 0

    train_y0_list_arg = args.train_y0_list
    if train_y0_list_arg is None and rec_in.get("train_y0_list"):
        yl = rec_in["train_y0_list"]
        train_y0_list_arg = ",".join(str(row[0]) for row in yl) if yl else None

    phys_dt_scale = args.phys_dt_scale or bool(rec_in.get("phys_dt_scale", False))

    device = torch.device(args.device)
    set_seed(seed)

    if train_y0_list_arg:
        thetas = [float(x) for x in train_y0_list_arg.split(",") if x.strip()]
        train_y0_list = [[th, 0.0] for th in thetas]
    else:
        y0_cli = pick("train_y0", args.y0, None)
        if y0_cli is None:
            y0_cli = rec_in.get("train_y0")
        if y0_cli is None:
            raise SystemExit("need --y0 or train_y0 in json or --train-y0-list")
        train_y0_list = [list(y0_cli)]

    y0_all = torch.tensor(train_y0_list, device=device, dtype=torch.float32)

    n_train = int(round(horizon / dt)) + 1
    t_train = torch.linspace(0.0, horizon, n_train, device=device)
    bt_default = min(10, max(2, n_train - 1))
    bs_default = min(20, max(1, n_train - bt_default))
    bt = min(batch_time or bt_default, max(2, n_train - 1))
    bs = min(batch_size or bs_default, max(1, n_train - bt))

    if arch == "ode_demo":
        model = OdeDemoNet(hidden=hidden).to(device)
    else:
        model = ShallowODE(hidden=hidden).to(device)
    model.load_state_dict(_load_sd(Path(args.ckpt), device))
    model.eval()

    odeint_kwargs = {"method": solver}
    if solver in ("rk4", "euler"):
        odeint_kwargs["options"] = {"step_size": args.rk4_step}

    phys_scale = (dt**2) if phys_dt_scale else 1.0
    get_batch, get_phys_points = build_truth_and_samplers(b, y0_all, t_train, bt, bs, device)

    ds, ps, tots = [], [], []
    for _ in range(args.num_batches):
        ld, lp, tt = adam_style_uniform_losses(
            model, b, get_batch, get_phys_points, phys_scale, phys_weight, phys_points, odeint_kwargs
        )
        ds.append(ld)
        ps.append(lp)
        tots.append(tt)

    out = {
        "eval_notes": (
            "L_data = rollout L1 (minibatch); L_phys = uniform-bbox MSE residual * phys_scale (Adam penalty). "
            "For ALM runs, JSON train_phys_loss_final is ALM quad mean(||g||^2), not L_phys."
        ),
        "eval_label": args.label or Path(args.ckpt).stem,
        "eval_ckpt": str(Path(args.ckpt).resolve()),
        "eval_from_json": str(Path(args.from_json).resolve()) if args.from_json else None,
        "eval_num_batches": int(args.num_batches),
        "eval_seed": int(seed),
        "eval_adam_style_L_data_mean": float(np.mean(ds)),
        "eval_adam_style_L_data_std": float(np.std(ds)),
        "eval_adam_style_L_phys_mean": float(np.mean(ps)),
        "eval_adam_style_L_phys_std": float(np.std(ps)),
        "eval_adam_style_penalty_total_mean": float(np.mean(tots)),
        "eval_adam_style_penalty_total_std": float(np.std(tots)),
        "eval_adam_style_lambda_times_L_phys_mean": float(phys_weight * np.mean(ps)),
        "eval_b": float(b),
        "eval_horizon": float(horizon),
        "eval_phys_weight": float(phys_weight),
        "eval_phys_dt_scale": bool(phys_dt_scale),
        "eval_phys_points": int(phys_points),
        "eval_batch_time": int(bt),
        "eval_batch_size": int(bs),
    }

    if int(args.full_batch_phys_grid) > 0:
        L_df, L_pf, npts = full_batch_adam_style_losses(
            model, b, y0_all, t_train, phys_scale, device, odeint_kwargs, int(args.full_batch_phys_grid)
        )
        out["eval_fullbatch_L_data"] = float(L_df)
        out["eval_fullbatch_L_phys"] = float(L_pf)
        out["eval_fullbatch_L_phys_num_points"] = int(npts)
        out["eval_fullbatch_penalty_total"] = float(L_df + float(phys_weight) * L_pf)
    else:
        out["eval_fullbatch_L_data"] = float("nan")
        out["eval_fullbatch_L_phys"] = float("nan")
        out["eval_fullbatch_L_phys_num_points"] = 0
        out["eval_fullbatch_penalty_total"] = float("nan")

    ld_m = out["eval_adam_style_L_data_mean"]
    lp_m = out["eval_adam_style_L_phys_mean"]
    lam_f = float(phys_weight)
    if ld_m > 1e-30:
        out["eval_ratio_L_phys_over_L_data_MC"] = float(lp_m / ld_m)
        out["eval_ratio_lambda_L_phys_over_L_data_MC"] = float((lam_f * lp_m) / ld_m)
    else:
        out["eval_ratio_L_phys_over_L_data_MC"] = float("nan")
        out["eval_ratio_lambda_L_phys_over_L_data_MC"] = float("nan")

    td_json_raw = rec_in.get("train_data_loss_final")
    td_json = None
    if td_json_raw is not None:
        td_json = float(td_json_raw)
        if lp_m > 1e-30:
            out["eval_ratio_json_train_data_over_MC_L_phys"] = float(td_json / lp_m)
        else:
            out["eval_ratio_json_train_data_over_MC_L_phys"] = float("nan")
        if ld_m > 1e-30:
            out["eval_ratio_json_train_data_over_MC_L_data"] = float(td_json / ld_m)
        else:
            out["eval_ratio_json_train_data_over_MC_L_data"] = float("nan")

    if rec_in.get("test_mae") is not None:
        out["eval_test_mae"] = float(rec_in["test_mae"])
    else:
        out["eval_test_mae"] = float("nan")

    if args.dump_json is not None:
        line = json.dumps(out, sort_keys=True)
        if args.dump_json.strip() == "-":
            sys.stdout.write(line + "\n")
        else:
            Path(args.dump_json).parent.mkdir(parents=True, exist_ok=True)
            Path(args.dump_json).write_text(line + "\n")
        return

    print("===", out["eval_label"], "===")
    print("ckpt:", out["eval_ckpt"])
    if rec_in.get("training_method"):
        print("training_method (from json):", rec_in["training_method"])
    if rec_in.get("train_data_loss_final") is not None:
        td = float(rec_in["train_data_loss_final"])
        tl = float(rec_in.get("train_loss_final", float("nan")))
        print("JSON train_data_loss_final (last train iter): %.6e" % td)
        if math.isfinite(tl):
            print("JSON train_loss_final:                      %.6e" % tl)
            print("JSON train_loss - train_data (aug part):   %.6e" % (tl - td))
        if rec_in.get("training_method") == "alm":
            print("JSON train_phys_loss_final (ALM quad):", rec_in.get("train_phys_loss_final"))
            print("JSON alm_rho_final:", rec_in.get("alm_rho_final"))
    print("Adam-style MC mean L_data:             %.6e (std %.3e)" % (out["eval_adam_style_L_data_mean"], out["eval_adam_style_L_data_std"]))
    print("Adam-style MC mean L_phys (MSE res):  %.6e (std %.3e)" % (out["eval_adam_style_L_phys_mean"], out["eval_adam_style_L_phys_std"]))
    print("Adam-style MC mean L_data + L*L_phys: %.6e (std %.3e)" % (out["eval_adam_style_penalty_total_mean"], out["eval_adam_style_penalty_total_std"]))
    print("  (lambda * L_phys) MC mean:           %.6e" % out["eval_adam_style_lambda_times_L_phys_mean"])

    print("--- L_phys vs L_data (Adam-style, this ckpt; MC means) ---")
    print("  L_phys / L_data:                    %.6g" % out["eval_ratio_L_phys_over_L_data_MC"])
    print("  (lambda * L_phys) / L_data:         %.6g" % out["eval_ratio_lambda_L_phys_over_L_data_MC"])
    if td_json is not None:
        print("  JSON train_data_loss_final / MC L_data:  %.6g" % out["eval_ratio_json_train_data_over_MC_L_data"])
        print("  JSON train_data_loss_final / MC L_phys: %.6g" % out["eval_ratio_json_train_data_over_MC_L_phys"])
        if rec_in.get("training_method") == "alm":
            print("  (ALM: last-iter data loss vs Adam-style L_phys on same ALM weights)")

    if int(args.full_batch_phys_grid) > 0:
        print("--- Full-batch style (no train minibatch) ---")
        print(
            "  L_data_full (all t, all train ICs):  %.6e" % out["eval_fullbatch_L_data"]
        )
        print(
            "  L_phys_full (bbox grid N=%d pts):    %.6e"
            % (out["eval_fullbatch_L_phys_num_points"], out["eval_fullbatch_L_phys"])
        )
        print("  L_data_full + lambda * L_phys_full: %.6e" % out["eval_fullbatch_penalty_total"])

    if args.jsonl_out:
        Path(args.jsonl_out).parent.mkdir(parents=True, exist_ok=True)
        with open(args.jsonl_out, "a") as f:
            f.write(json.dumps(out, sort_keys=True) + "\n")
        print("[wrote line]", args.jsonl_out)

    if args.merge_into_json:
        path = Path(args.merge_into_json)
        with open(path) as f:
            base = json.load(f)
        base.update(out)
        tmp = path.with_suffix(path.suffix + ".tmp")
        with open(tmp, "w") as f:
            json.dump(base, f, indent=2)
        tmp.replace(path)
        print("[merged keys into]", path)


if __name__ == "__main__":
    main()
