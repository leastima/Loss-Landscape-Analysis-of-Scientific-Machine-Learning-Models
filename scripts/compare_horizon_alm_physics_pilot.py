#!/usr/bin/env python3
"""Compare pilot cells: LBFGS vs ALM(data) vs ALM(physics) on test rollout rel-L2."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def b_tag(b: float) -> str:
    s = f"{b:g}"
    return s.replace(".", "p") if "." in s else s


def inv_b_to_b(inv_b: float) -> float:
    return 1.0 / float(inv_b)


def load_lbfgs_cell(lbfgs_dir: Path, b: float, horizon: float) -> dict | None:
    p = lbfgs_dir / f"b{b:g}_hor{horizon:g}.json"
    if not p.is_file():
        p2 = lbfgs_dir / f"b{b}_hor{int(horizon) if horizon == int(horizon) else horizon}.json"
        p = p2 if p2.is_file() else p
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def load_alm_seeds(alm_dir: Path, b: float, horizon: float, seeds: list[int]) -> list[dict]:
    out = []
    for s in seeds:
        for pat in (
            f"b{b:g}_hor{horizon:g}_seed{s}.json",
            f"b{b}_hor{int(horizon) if horizon == int(horizon) else horizon}_seed{s}.json",
        ):
            p = alm_dir / pat
            if p.is_file():
                out.append(json.loads(p.read_text()))
                break
    return out


def metric(d: dict) -> float:
    for key in (
        "test_rollout_global_l2",
        "test_rollout_l2_mean_rel_dt005_t0_20",
        "test_rollout_l2",
    ):
        v = d.get(key)
        if v is not None:
            return float(v)
    if d.get("test_error") is not None:
        return float(d["test_error"])
    return float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alm-dir", type=str, required=True, help="pinn_alm physics pilot out dir")
    ap.add_argument("--lbfgs-dir", type=str, default="sweep_horizon_physics_lbfgs1000_5seeds")
    ap.add_argument("--alm-data-dir", type=str, default="sweep_horizon_physics_pinn_alm_lbfgs_data_5seeds")
    ap.add_argument("--out", type=str, default=None)
    ap.add_argument(
        "--cells",
        type=str,
        default="10:10,8:5,1:20,4:2",
        help="inv_b:horizon pairs comma-separated",
    )
    ap.add_argument("--seeds", type=str, default="0,1,2")
    args = ap.parse_args()

    alm_dir = ROOT / args.alm_dir
    lbfgs_dir = ROOT / args.lbfgs_dir
    alm_data_dir = ROOT / args.alm_data_dir
    seeds = [int(x) for x in args.seeds.split(",")]

    cells = []
    for part in args.cells.split(","):
        ib, h = part.strip().split(":")
        cells.append((float(ib), float(h)))

    rows = []
    for inv_b, hor in cells:
        b = inv_b_to_b(inv_b)
        lbfgs = load_lbfgs_cell(lbfgs_dir, b, hor)
        alm_p = load_alm_seeds(alm_dir, b, hor, seeds)
        alm_d = load_alm_seeds(alm_data_dir, b, hor, seeds)

        te_lbfgs = metric(lbfgs) if lbfgs else float("nan")
        te_p = [metric(x) for x in alm_p]
        te_d = [metric(x) for x in alm_d]

        row = {
            "inv_b": inv_b,
            "b": b,
            "train_horizon": hor,
            "test_rollout_global_l2": {
                "lbfgs_pinn": te_lbfgs,
                "alm_data_mean": float(np.nanmean(te_d)) if te_d else float("nan"),
                "alm_data_per_seed": te_d,
                "alm_physics_mean": float(np.nanmean(te_p)) if te_p else float("nan"),
                "alm_physics_per_seed": te_p,
            },
            "n_seeds_alm_physics": len(alm_p),
            "n_seeds_alm_data": len(alm_d),
        }
        if te_d and np.isfinite(te_lbfgs):
            row["alm_data_vs_lbfgs_ratio"] = row["test_rollout_global_l2"]["alm_data_mean"] / te_lbfgs
        if te_p and np.isfinite(te_lbfgs):
            row["alm_physics_vs_lbfgs_ratio"] = row["test_rollout_global_l2"]["alm_physics_mean"] / te_lbfgs
        if te_p and te_d:
            row["alm_physics_vs_alm_data_ratio"] = (
                row["test_rollout_global_l2"]["alm_physics_mean"]
                / row["test_rollout_global_l2"]["alm_data_mean"]
            )
        rows.append(row)

    payload = {
        "metric": "test_rollout_global_l2 (lower is better)",
        "alm_physics_dir": str(alm_dir),
        "lbfgs_dir": str(lbfgs_dir),
        "alm_data_dir": str(alm_data_dir),
        "seeds": seeds,
        "rows": rows,
    }
    out_path = Path(args.out) if args.out else alm_dir / "pilot_comparison.json"
    out_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n{'inv_b':>6} {'T_tr':>5}  {'LBFGS':>10}  {'ALM-data':>10}  {'ALM-phys':>10}  phys/data  phys/lbfgs")
    print("-" * 72)
    for r in rows:
        t = r["test_rollout_global_l2"]
        ratio_pd = r.get("alm_physics_vs_alm_data_ratio", float("nan"))
        ratio_pl = r.get("alm_physics_vs_lbfgs_ratio", float("nan"))
        print(
            f"{r['inv_b']:6g} {r['train_horizon']:5g}  "
            f"{t['lbfgs_pinn']:10.4g}  {t['alm_data_mean']:10.4g}  {t['alm_physics_mean']:10.4g}  "
            f"{ratio_pd:8.3f}  {ratio_pl:8.3f}"
        )
    print(f"\nwrote {out_path}")


if __name__ == "__main__":
    main()
