#!/usr/bin/env python3
"""Rebuild sweep_results.json from per-cell JSON (correct rollout test error + grid order)."""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "opts"))
sys.path.insert(0, str(ROOT))

from run_sweep_horizon_physics_cl import (  # noqa: E402
    build_regime_overlay_from_shape,
    plot_heatmap,
)

REF_GRID = ROOT / "sweep_horizon_physics_adam600_5seeds" / "sweep_results.json"

FIELD_MAP = {
    "train_loss_matrix": "train_mse",
    "train_sse_matrix": "train_sse",
    "test_sse_matrix": "test_sse",
    "train_data_loss_matrix": "train_data_loss",
    "train_physics_loss_matrix": "train_physics_loss",
    "train_total_loss_matrix": "train_total_loss",
    "test_rollout_error_matrix": "test_rollout_mse",
    "test_rollout_sse_matrix": "test_rollout_sse",
    "test_error_matrix": "test_rollout_l2",
}


def _load_grid(ref_path: Path) -> tuple[list[float], list[float], list[int]]:
    ref = json.loads(ref_path.read_text())
    return (
        [float(x) for x in ref["b_values"]],
        [float(x) for x in ref["horizon_values"]],
        list(ref.get("seeds") or ref.get("seeds_used_for_average") or [0]),
    )


def _cell_matrix(
    out_dir: Path,
    b_values: list[float],
    horizon_values: list[float],
    seeds: list[int],
    field: str,
) -> np.ndarray:
    shape = (len(horizon_values), len(b_values))
    stacks = []
    for seed in seeds:
        mat = np.full(shape, np.nan, dtype=float)
        for path in sorted(out_dir.glob(f"b*_hor*_seed{seed}.json")):
            d = json.loads(path.read_text())
            if field not in d:
                raise KeyError(f"{path.name}: missing {field}")
            i = horizon_values.index(float(d["train_horizon"]))
            j = b_values.index(float(d["b"]))
            mat[i, j] = float(d[field])
        stacks.append(mat)
    return np.nanmean(np.stack(stacks, axis=0), axis=0)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument(
        "--ref-grid",
        type=Path,
        default=REF_GRID,
        help="Reference sweep_results.json for b/horizon axis order.",
    )
    args = ap.parse_args()
    out_dir = args.out_dir.resolve()
    b_values, horizon_values, seeds = _load_grid(args.ref_grid.resolve())

    sample = json.loads(next(out_dir.glob("b*_hor*_seed*.json")).read_text())
    sweep = {
        "b_values": b_values,
        "inv_b_values": [1.0 / b for b in b_values],
        "horizon_values": horizon_values,
        "y_axis_num_samples": [t / float(sample.get("fixed_dt", 0.05)) for t in horizon_values],
        "y_axis_definition": "T_train / fixed_dt (Number of Samples on heatmap y-axis)",
        "fixed_dt": sample.get("fixed_dt", 0.05),
        "fixed_test_dt": sample.get("fixed_test_dt", 0.05),
        "test_horizon": sample.get("test_horizon", 20.0),
        "lamb": sample.get("lamb", 1.0),
        "constraint_method": sample.get("constraint_method", "penalty"),
        "alm_penalty": sample.get("alm_penalty", 1.0),
        "alm_penalty_growth": sample.get("alm_penalty_growth", 1.0),
        "alm_target": sample.get("alm_target"),
        "alm_uncon_weight": sample.get("alm_uncon_weight", 1.0),
        "alm_outer_iters": sample.get("alm_outer_iters"),
        "alm_inner_step": sample.get("alm_inner_step"),
        "alm_warmup_epochs": sample.get("alm_warmup_epochs", 0),
        "rho": sample.get("rho", 1.0),
        "physics_mode": sample.get("physics_mode", "pinn"),
        "optimizer": sample.get("optimizer", "Adam"),
        "nncg_switch_epoch": None,
        "seeds_used_for_average": seeds,
        "multi_seed_averaged": len(seeds) > 1,
        "curriculum_warmup": False,
        "test_error_definition": (
            "test_error_matrix: nanmean over seeds of global relative L2 on rollout "
            f"(||pred-true||/||true||, test_horizon={sample.get('test_horizon', 20.0)}, "
            f"test_dt={sample.get('fixed_test_dt', 0.05)})"
        ),
    }

    for matrix_key, cell_field in FIELD_MAP.items():
        sweep[matrix_key] = _cell_matrix(
            out_dir, b_values, horizon_values, seeds, cell_field
        ).tolist()
        np.save(out_dir / f"{matrix_key}.npy", np.array(sweep[matrix_key]))

    sweep_path = out_dir / "sweep_results.json"
    sweep_path.write_text(json.dumps(sweep, indent=2) + "\n")

    dt = float(sweep["fixed_dt"])
    nt_values = [t / dt for t in horizon_values]
    inv_b_values = 1.0 / np.array(b_values, dtype=float)
    x_order = np.argsort(inv_b_values)
    inv_b_sorted = inv_b_values[x_order].tolist()
    te = np.array(sweep["test_error_matrix"], dtype=float)[:, x_order]
    regime = build_regime_overlay_from_shape(te.shape)
    plot_heatmap(
        te,
        inv_b_sorted,
        nt_values,
        "Test Error",
        out_dir / "test_error_heatmap.png",
        "1/b",
        "Number of Samples",
        regime_overlay=regime,
    )
    phase_plot = out_dir / "phase_plot"
    phase_plot.mkdir(parents=True, exist_ok=True)
    import shutil

    shutil.copy2(out_dir / "test_error_heatmap.png", phase_plot / "test_error.png")
    tl = np.array(sweep["train_total_loss_matrix"], dtype=float)[:, x_order]
    plot_heatmap(
        tl,
        inv_b_sorted,
        nt_values,
        "Train Total Loss",
        out_dir / "train_total_loss_heatmap.png",
        "1/b",
        "Number of Samples",
        regime_overlay=regime,
    )
    shutil.copy2(out_dir / "train_total_loss_heatmap.png", phase_plot / "training_loss.png")

    te_arr = np.array(sweep["test_error_matrix"], dtype=float)
    print(f"wrote {sweep_path}")
    print(f"test_error (rollout global rel-L2): min={np.nanmin(te_arr):.4g} max={np.nanmax(te_arr):.4g}")


if __name__ == "__main__":
    main()
