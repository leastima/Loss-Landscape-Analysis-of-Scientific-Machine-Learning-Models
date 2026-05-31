#!/usr/bin/env python3
"""Consolidate Neural ODE horizon sweep results into one JSON per method."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from run_sweep_horizon_physics import fmt_tag  # noqa: E402


METHOD_DEFAULTS = {
    "neuralode_lbfgs": "sweep_horizon_physics_lbfgs1000_5seeds",
    "neuralode_adam600": "sweep_horizon_physics_adam600_5seeds",
    "neuralode_nncg": "sweep_horizon_physics_nncg500_fixedlr05",
    "neuralode_cl": "sweep_horizon_physics_cl_physcoll_b15_3seeds",
}


def _load_sweep(sweep_dir: Path) -> dict:
    p = sweep_dir / "sweep_results.json"
    if not p.is_file():
        raise FileNotFoundError(p)
    with p.open() as f:
        return json.load(f)


def _build_cells(sweep_dir: Path, meta: dict) -> list[dict]:
    b_values = meta["b_values"]
    horizon_values = meta["horizon_values"]
    seeds = meta.get("seeds", [])
    fixed_dt = float(meta["fixed_dt"])
    ckpt_dir = sweep_dir / "checkpoints"

    train_loss = np.array(meta.get("train_loss_matrix", []), dtype=float)
    test_err = np.array(meta.get("test_error_matrix", []), dtype=float)
    train_data = np.array(meta.get("train_data_loss_matrix", []), dtype=float)
    train_phys = np.array(meta.get("train_physics_loss_matrix", []), dtype=float)
    train_total = np.array(meta.get("train_total_loss_matrix", []), dtype=float)

    cells = []
    for i, horizon in enumerate(horizon_values):
        for j, b in enumerate(b_values):
            inv_b = 1.0 / b if b != 0 else float("inf")
            cell = {
                "train_horizon": float(horizon),
                "num_samples": int(round(horizon / fixed_dt)),
                "b": float(b),
                "inv_b": float(inv_b),
                "matrix_index": {"horizon_i": i, "b_j": j},
            }
            if train_loss.size:
                cell["train_loss_mse_mean"] = float(train_loss[i, j])
            if test_err.size:
                cell["test_rollout_global_l2_mean"] = float(test_err[i, j])
            if train_data.size:
                cell["train_data_loss_mean"] = float(train_data[i, j])
            if train_phys.size:
                cell["train_physics_loss_mean"] = float(train_phys[i, j])
            if train_total.size:
                cell["train_total_loss_mean"] = float(train_total[i, j])

            per_seed = []
            for seed in seeds:
                ckpt = ckpt_dir / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}_seed{seed}.pt"
                per_seed.append({
                    "seed": int(seed),
                    "checkpoint": str(ckpt.relative_to(sweep_dir)),
                    "checkpoint_exists": ckpt.is_file(),
                })
            cell["per_seed"] = per_seed

            stage_dir = ckpt_dir / f"b{fmt_tag(b)}_hor{fmt_tag(horizon)}_cl_stages"
            manifest = stage_dir / "manifest.json"
            if manifest.is_file():
                with manifest.open() as f:
                    cell["curriculum_manifest"] = json.load(f)

            cells.append(cell)
    return cells


def consolidate_method(method: str, sweep_dir: Path) -> dict:
    meta = _load_sweep(sweep_dir)
    out = {
        "method": method,
        "problem": "nonlinear_pendulum_neural_ode",
        "source_sweep_dir": str(sweep_dir.resolve()),
        "source_file": "sweep_results.json",
        **meta,
        "cells": _build_cells(sweep_dir, meta),
    }
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--out-dir",
        type=str,
        default="consolidated_neuralode",
        help="Directory for per-method JSON files",
    )
    ap.add_argument("--lbfgs-dir", type=str, default=METHOD_DEFAULTS["neuralode_lbfgs"])
    ap.add_argument("--adam600-dir", type=str, default=METHOD_DEFAULTS["neuralode_adam600"])
    ap.add_argument("--nncg-dir", type=str, default=METHOD_DEFAULTS["neuralode_nncg"])
    ap.add_argument("--cl-dir", type=str, default=METHOD_DEFAULTS["neuralode_cl"])
    ap.add_argument(
        "--methods",
        nargs="+",
        default=None,
        help="Subset to export (default: all available under METHOD_DEFAULTS)",
    )
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    sources = {
        "neuralode_lbfgs": Path(args.lbfgs_dir),
        "neuralode_adam600": Path(args.adam600_dir),
        "neuralode_nncg": Path(args.nncg_dir),
        "neuralode_cl": Path(args.cl_dir),
    }
    if args.methods:
        sources = {k: sources[k] for k in args.methods if k in sources}

    manifest = {"methods": {}, "output_dir": str(out_dir.resolve())}

    for method, sweep_dir in sources.items():
        if not sweep_dir.is_dir():
            print(f"[skip] {method}: missing dir {sweep_dir}")
            continue
        payload = consolidate_method(method, sweep_dir)
        out_path = out_dir / f"{method}.json"
        with out_path.open("w") as f:
            json.dump(payload, f, indent=2)
        n_cells = len(payload.get("cells", []))
        n_seeds = len(payload.get("seeds", []))
        print(f"wrote {out_path} ({n_cells} cells, {n_seeds} seeds)")
        manifest["methods"][method] = {
            "json": str(out_path.name),
            "source_sweep_dir": str(sweep_dir.resolve()),
            "optimizer": payload.get("optimizer"),
            "epochs": payload.get("epochs"),
            "seeds": payload.get("seeds"),
            "grid": {
                "b_values": payload.get("b_values"),
                "horizon_values": payload.get("horizon_values"),
            },
        }

    with (out_dir / "manifest.json").open("w") as f:
        json.dump(manifest, f, indent=2)
    print(f"wrote {out_dir / 'manifest.json'}")


if __name__ == "__main__":
    main()
