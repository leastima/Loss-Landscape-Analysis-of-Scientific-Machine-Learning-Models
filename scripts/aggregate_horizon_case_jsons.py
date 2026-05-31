#!/usr/bin/env python3
"""Build sweep_results.json by nanmean over seeds from per-cell case JSON files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
CASE_RE = re.compile(
    r"^b(?P<b>[\d.p]+)_hor(?P<hor>[\d.p]+)_seed(?P<seed>\d+)\.json$"
)


def parse_b(s: str) -> float:
    return float(s.replace("p", "."))


def cell_metrics(d: dict) -> dict:
    te = d.get("test_rollout_l2")
    if te is None:
        te = d.get("test_rollout_global_l2")
    return {
        "train_mse": float(d.get("train_mse", np.nan)),
        "test_rollout_l2": float(te) if te is not None else np.nan,
        "train_sse": float(d.get("train_sse", np.nan)),
        "test_sse": float(d.get("test_sse", np.nan)),
        "train_data_loss": float(d.get("train_data_loss", np.nan)),
        "train_physics_loss": float(d.get("train_physics_loss", np.nan)),
        "train_total_loss": float(d.get("train_total_loss", np.nan)),
        "test_rollout_mse": float(d.get("test_rollout_mse", np.nan)),
        "test_rollout_sse": float(d.get("test_rollout_sse", np.nan)),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument(
        "--inv-b-values",
        type=str,
        default="1,2,4,6,8,10,12,15",
    )
    ap.add_argument(
        "--horizon-values",
        type=str,
        default="1,2,5,8,10,12,15,20",
    )
    ap.add_argument("--fixed-dt", type=float, default=0.05)
    ap.add_argument("--test-horizon", type=float, default=20.0)
    ap.add_argument("--physics-mode", type=str, default="pinn_alm")
    ap.add_argument("--alm-target", type=str, default="physics")
    ap.add_argument("--optimizer", type=str, default="LBFGS")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    inv_bs = [float(x) for x in args.inv_b_values.split(",") if x.strip()]
    horizons = [float(x) for x in args.horizon_values.split(",") if x.strip()]
    b_values = [1.0 / ib for ib in inv_bs]
    shape = (len(horizons), len(b_values))

    buckets: dict[tuple[int, int], list[dict]] = {}
    for p in sorted(out_dir.glob("b*_hor*_seed*.json")):
        m = CASE_RE.match(p.name)
        if not m:
            continue
        b = parse_b(m.group("b"))
        hor = parse_b(m.group("hor"))
        j = min(range(len(b_values)), key=lambda k: abs(b_values[k] - b))
        i = min(range(len(horizons)), key=lambda k: abs(horizons[k] - hor))
        if abs(b_values[j] - b) > 5e-3 or abs(horizons[i] - hor) > 1e-4:
            print(f"[warn] skip {p.name}: grid mismatch")
            continue
        buckets.setdefault((i, j), []).append(cell_metrics(json.loads(p.read_text())))

    def mat(key: str) -> np.ndarray:
        arr = np.full(shape, np.nan, dtype=float)
        for (i, j), rows in buckets.items():
            arr[i, j] = float(np.nanmean([r[key] for r in rows]))
        return arr

    train_loss_matrix = mat("train_mse")
    test_error_matrix = mat("test_rollout_l2")
    payload = {
        "b_values": b_values,
        "inv_b_values": inv_bs,
        "horizon_values": horizons,
        "y_axis_num_samples": [h / args.fixed_dt for h in horizons],
        "fixed_dt": args.fixed_dt,
        "test_horizon": args.test_horizon,
        "physics_mode": args.physics_mode,
        "alm_target": args.alm_target,
        "optimizer": args.optimizer,
        "test_error_definition": (
            "nanmean over seeds of test_rollout_l2 from case JSON files"
        ),
        "seeds_used_for_average": "from filenames",
        "multi_seed_averaged": True,
        "train_loss_matrix": train_loss_matrix.tolist(),
        "test_error_matrix": test_error_matrix.tolist(),
        "train_sse_matrix": mat("train_sse").tolist(),
        "test_sse_matrix": mat("test_sse").tolist(),
        "train_data_loss_matrix": mat("train_data_loss").tolist(),
        "train_physics_loss_matrix": mat("train_physics_loss").tolist(),
        "train_total_loss_matrix": mat("train_total_loss").tolist(),
        "test_rollout_error_matrix": mat("test_rollout_mse").tolist(),
        "test_rollout_sse_matrix": mat("test_rollout_sse").tolist(),
    }

    n_cells = len(buckets)
    out_path = out_dir / "sweep_results.json"
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[aggregate] {n_cells}/{shape[0]*shape[1]} cells with data -> {out_path}")
    if n_cells < shape[0] * shape[1]:
        print("[aggregate] incomplete grid; re-run sweep or plot partial matrices")


if __name__ == "__main__":
    main()
