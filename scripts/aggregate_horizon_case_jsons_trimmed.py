#!/usr/bin/env python3
"""Build sweep_results_trimmed.json: per-cell mean over seeds after dropping min & max."""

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

METRIC_KEYS = (
    "train_mse",
    "test_rollout_l2",
    "train_sse",
    "test_sse",
    "train_data_loss",
    "train_physics_loss",
    "train_total_loss",
    "test_rollout_mse",
    "test_rollout_sse",
)


def parse_b(s: str) -> float:
    return float(s.replace("p", "."))


def trimmed_mean(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    if arr.size < 3:
        return float(np.mean(arr))
    s = np.sort(arr)
    return float(np.mean(s[1:-1]))


def nanmean(vals: list[float]) -> float:
    arr = np.asarray(vals, dtype=float)
    if arr.size == 0:
        return float("nan")
    return float(np.nanmean(arr))


def cell_metrics(d: dict) -> dict:
    te = d.get("test_rollout_l2")
    if te is None:
        te = d.get("test_rollout_global_l2")
    out = {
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
    if not np.isfinite(out["train_mse"]) and np.isfinite(out["train_total_loss"]):
        out["train_mse"] = out["train_total_loss"]
    return out


def load_grid_from_sweep_results(sweep_dir: Path) -> dict | None:
    p = sweep_dir / "sweep_results.json"
    if not p.is_file():
        return None
    return json.loads(p.read_text())


def collect_buckets(
    out_dir: Path,
    b_values: list[float],
    horizons: list[float],
) -> tuple[dict[tuple[int, int], list[dict]], list[int]]:
    buckets: dict[tuple[int, int], list[dict]] = {}
    seeds_seen: set[int] = set()
    for p in sorted(out_dir.glob("b*_hor*_seed*.json")):
        m = CASE_RE.match(p.name)
        if not m:
            continue
        b = parse_b(m.group("b"))
        hor = parse_b(m.group("hor"))
        seed = int(m.group("seed"))
        seeds_seen.add(seed)
        j = min(range(len(b_values)), key=lambda k: abs(b_values[k] - b))
        i = min(range(len(horizons)), key=lambda k: abs(horizons[k] - hor))
        if abs(b_values[j] - b) > 5e-3 or abs(horizons[i] - hor) > 1e-4:
            print(f"[warn] skip {p.name}: grid mismatch")
            continue
        buckets.setdefault((i, j), []).append(cell_metrics(json.loads(p.read_text())))
    return buckets, sorted(seeds_seen)


def build_matrix(
    buckets: dict[tuple[int, int], list[dict]],
    shape: tuple[int, int],
    key: str,
    reducer,
) -> np.ndarray:
    arr = np.full(shape, np.nan, dtype=float)
    for (i, j), rows in buckets.items():
        vals = [r[key] for r in rows]
        arr[i, j] = reducer(vals)
    return arr


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=str, required=True)
    ap.add_argument("--output-name", type=str, default="sweep_results_trimmed.json")
    ap.add_argument(
        "--inv-b-values",
        type=str,
        default="",
        help="Override grid; default: read from sweep_results.json in --out-dir",
    )
    ap.add_argument("--horizon-values", type=str, default="")
    ap.add_argument("--fixed-dt", type=float, default=None)
    ap.add_argument("--test-horizon", type=float, default=None)
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    if not out_dir.is_absolute():
        out_dir = ROOT / out_dir

    base = load_grid_from_sweep_results(out_dir)
    if args.inv_b_values.strip():
        inv_bs = [float(x) for x in args.inv_b_values.split(",") if x.strip()]
        horizons = [float(x) for x in args.horizon_values.split(",") if x.strip()]
        b_values = [1.0 / ib for ib in inv_bs]
    elif base is not None:
        b_values = [float(x) for x in base["b_values"]]
        horizons = [float(x) for x in base["horizon_values"]]
        inv_bs = base.get("inv_b_values") or [1.0 / b for b in b_values]
    else:
        raise SystemExit("Need sweep_results.json in out-dir or --inv-b-values/--horizon-values")

    shape = (len(horizons), len(b_values))
    buckets, seeds_list = collect_buckets(out_dir, b_values, horizons)

    trim_mats = {
        key: build_matrix(buckets, shape, key, trimmed_mean) for key in METRIC_KEYS
    }
    mean_mats = {key: build_matrix(buckets, shape, key, nanmean) for key in METRIC_KEYS}

    fixed_dt = (
        float(args.fixed_dt)
        if args.fixed_dt is not None
        else float(base.get("fixed_dt", 0.05) if base else 0.05)
    )
    test_horizon = (
        float(args.test_horizon)
        if args.test_horizon is not None
        else float(base.get("test_horizon", 20.0) if base else 20.0)
    )

    payload: dict = {
        "b_values": b_values,
        "inv_b_values": inv_bs,
        "horizon_values": horizons,
        "y_axis_num_samples": [h / fixed_dt for h in horizons],
        "y_axis_definition": "T_train / fixed_dt (Number of Samples on heatmap y-axis)",
        "fixed_dt": fixed_dt,
        "test_horizon": test_horizon,
        "seeds_used": seeds_list,
        "seed_aggregation": "trimmed_mean: per cell drop min & max seed then mean",
        "seed_aggregation_fallback": "if n_seeds<3 use nanmean",
        "multi_seed_averaged": len(seeds_list) > 1,
        "test_error_definition": (
            "test_error_matrix: trimmed mean of test_rollout_l2 (global rollout rel-L2)"
        ),
        "test_rollout_error_matrix_note": (
            "test_rollout_error_matrix stores test_rollout_mse (same as standard sweep)"
        ),
        # Primary (trimmed) matrices — same keys as sweep_results.json
        "train_loss_matrix": trim_mats["train_mse"].tolist(),
        "test_error_matrix": trim_mats["test_rollout_l2"].tolist(),
        "train_sse_matrix": trim_mats["train_sse"].tolist(),
        "test_sse_matrix": trim_mats["test_sse"].tolist(),
        "train_data_loss_matrix": trim_mats["train_data_loss"].tolist(),
        "train_physics_loss_matrix": trim_mats["train_physics_loss"].tolist(),
        "train_total_loss_matrix": trim_mats["train_total_loss"].tolist(),
        "test_rollout_error_matrix": trim_mats["test_rollout_mse"].tolist(),
        "test_rollout_sse_matrix": trim_mats["test_rollout_sse"].tolist(),
        # Reference: standard nanmean (for diff / debugging)
        "nanmean_reference": {
            "train_loss_matrix": mean_mats["train_mse"].tolist(),
            "test_error_matrix": mean_mats["test_rollout_l2"].tolist(),
            "train_total_loss_matrix": mean_mats["train_total_loss"].tolist(),
            "train_data_loss_matrix": mean_mats["train_data_loss"].tolist(),
            "train_physics_loss_matrix": mean_mats["train_physics_loss"].tolist(),
        },
    }

    if base:
        for k in (
            "physics_mode",
            "optimizer",
            "lamb",
            "constraint_method",
            "alm_penalty",
            "alm_penalty_growth",
            "alm_target",
            "alm_uncon_weight",
            "alm_outer_iters",
            "alm_inner_step",
            "rho",
            "alm_warmup_epochs",
            "nncg_switch_epoch",
        ):
            if k in base:
                payload[k] = base[k]
        payload["source_sweep_results"] = str(out_dir / "sweep_results.json")

    n_cells = len(buckets)
    out_path = out_dir / args.output_name
    out_path.write_text(json.dumps(payload, indent=2))
    print(f"[trimmed] {n_cells}/{shape[0]*shape[1]} cells -> {out_path}")
    if n_cells < shape[0] * shape[1]:
        print("[trimmed] warning: incomplete grid")


if __name__ == "__main__":
    main()
