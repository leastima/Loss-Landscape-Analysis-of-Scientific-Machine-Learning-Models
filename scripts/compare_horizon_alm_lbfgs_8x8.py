#!/usr/bin/env python3
"""Compare 8×8 sweeps: LBFGS baseline vs ALM(data) vs ALM(physics) on test rollout rel-L2."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]


def metric(d: dict) -> float:
    for key in (
        "test_rollout_global_l2",
        "test_rollout_l2_mean_rel_dt005_t0_20",
        "test_rollout_l2",
    ):
        v = d.get(key)
        if v is not None:
            return float(v)
    return float("nan")


def load_sweep_matrix(sweep_dir: Path) -> tuple[np.ndarray, list[float], list[float]] | None:
    p = sweep_dir / "sweep_results.json"
    if not p.is_file():
        return None
    data = json.loads(p.read_text())
    te = np.array(data["test_error_matrix"], dtype=float)
    inv_b = [float(x) for x in data.get("inv_b_values", [])]
    if not inv_b:
        inv_b = [1.0 / float(x) for x in data["b_values"]]
    horizons = [float(x) for x in data["horizon_values"]]
    return te, inv_b, horizons


def aggregate_cells(
    sweep_dir: Path,
    inv_bs: list[float],
    horizons: list[float],
    seeds: list[int],
) -> np.ndarray:
    """Build [n_horizon, n_inv_b] matrix from per-cell JSON (nanmean over seeds)."""
    out = np.full((len(horizons), len(inv_bs)), np.nan, dtype=float)
    for i, hor in enumerate(horizons):
        for j, ib in enumerate(inv_bs):
            b = 1.0 / ib
            vals = []
            for s in seeds:
                for pat in (
                    f"b{b:g}_hor{hor:g}_seed{s}.json",
                    f"b{b}_hor{int(hor) if hor == int(hor) else hor}_seed{s}.json",
                ):
                    p = sweep_dir / pat
                    if p.is_file():
                        vals.append(metric(json.loads(p.read_text())))
                        break
            if vals:
                out[i, j] = float(np.nanmean(vals))
    return out


def summarize(name: str, te: np.ndarray, te_ref: np.ndarray) -> dict:
    ratio = te / te_ref
    finite = np.isfinite(ratio) & np.isfinite(te) & np.isfinite(te_ref)
    wins = int((ratio < 1.0)[finite].sum()) if finite.any() else 0
    n = int(finite.sum())
    return {
        "name": name,
        "cells_finite": n,
        "better_than_lbfgs": wins,
        "worse_than_lbfgs": n - wins,
        "win_rate": wins / n if n else float("nan"),
        "median_ratio_vs_lbfgs": float(np.nanmedian(ratio)),
        "mean_ratio_vs_lbfgs": float(np.nanmean(ratio)),
        "median_test_rollout_l2": float(np.nanmedian(te)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--lbfgs-dir", type=str, default="sweep_horizon_physics_lbfgs1000_5seeds")
    ap.add_argument("--alm-data-dir", type=str, default="sweep_horizon_physics_pinn_alm_lbfgs_data_5seeds")
    ap.add_argument("--alm-physics-dir", type=str, default=None)
    ap.add_argument("--seeds", type=str, default="0,1,2,3,4")
    ap.add_argument("--out", type=str, default=None)
    args = ap.parse_args()

    lbfgs_dir = ROOT / args.lbfgs_dir
    alm_data_dir = ROOT / args.alm_data_dir
    alm_phys_dir = ROOT / args.alm_physics_dir if args.alm_physics_dir else None
    seeds = [int(x) for x in args.seeds.split(",")]

    lbfgs_pack = load_sweep_matrix(lbfgs_dir)
    if lbfgs_pack is None:
        raise SystemExit(f"missing sweep_results.json under {lbfgs_dir}")
    te_lbfgs, inv_bs, horizons = lbfgs_pack

    data_pack = load_sweep_matrix(alm_data_dir)
    if data_pack is not None:
        te_data, _, _ = data_pack
    else:
        te_data = aggregate_cells(alm_data_dir, inv_bs, horizons, seeds)

    te_phys = None
    if alm_phys_dir is not None and alm_phys_dir.is_dir():
        phys_pack = load_sweep_matrix(alm_phys_dir)
        if phys_pack is not None:
            te_phys, _, _ = phys_pack
        else:
            te_phys = aggregate_cells(alm_phys_dir, inv_bs, horizons, seeds)

    # Optional smoke / partial dirs
    smoke_dir = ROOT / "sweep_horizon_physics_pinn_alm_smoke"
    smoke_cells = []
    if smoke_dir.is_dir():
        for p in sorted(smoke_dir.glob("b*_hor*.json")):
            d = json.loads(p.read_text())
            if d.get("alm_target") == "physics":
                smoke_cells.append(
                    {
                        "file": p.name,
                        "test_rollout_l2": metric(d),
                        "train_data_loss": d.get("train_data_loss"),
                        "train_physics_loss": d.get("train_physics_loss"),
                    }
                )

    summary = {
        "metric": "test_rollout rel-L2 (lower is better)",
        "lbfgs_dir": str(lbfgs_dir),
        "alm_data_dir": str(alm_data_dir),
        "alm_physics_dir": str(alm_phys_dir) if alm_phys_dir else None,
        "inv_b_values": inv_bs,
        "horizon_values": horizons,
        "seeds": seeds,
        "lbfgs": summarize("LBFGS_pinn", te_lbfgs, te_lbfgs),
        "alm_data": summarize("ALM_data", te_data, te_lbfgs),
    }
    if te_phys is not None:
        summary["alm_physics"] = summarize("ALM_physics", te_phys, te_lbfgs)
        summary["ratio_matrix_alm_physics_over_lbfgs"] = (te_phys / te_lbfgs).tolist()
    summary["ratio_matrix_alm_data_over_lbfgs"] = (te_data / te_lbfgs).tolist()

    # T_train=20 row
    i20 = horizons.index(20.0) if 20.0 in horizons else -1
    if i20 >= 0:
        row = []
        for j, ib in enumerate(inv_bs):
            row.append(
                {
                    "inv_b": ib,
                    "lbfgs": float(te_lbfgs[i20, j]),
                    "alm_data": float(te_data[i20, j]),
                    "alm_physics": float(te_phys[i20, j]) if te_phys is not None else None,
                }
            )
        summary["row_T_train_20"] = row

    if smoke_cells:
        summary["smoke_physics_cells"] = smoke_cells

    out_path = Path(args.out) if args.out else ROOT / "comparison_8x8_lbfgs_alm.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(summary, indent=2))
    print(f"[wrote] {out_path}")
    for key in ("lbfgs", "alm_data", "alm_physics"):
        if key not in summary:
            continue
        s = summary[key]
        print(
            f"{s['name']:12}  win vs LBFGS {s['better_than_lbfgs']}/{s['cells_finite']} "
            f"({100*s['win_rate']:.1f}%)  median ratio={s['median_ratio_vs_lbfgs']:.4f}"
        )


if __name__ == "__main__":
    main()
