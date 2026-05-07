#!/usr/bin/env python3
"""Shared helpers for Poisson post-hoc model diagnostics."""

from __future__ import annotations

import csv
import json
import math
import re
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from src.models import PINN


DEFAULT_ORACLE_LABEL_CSV = Path(
    "fig2/dimension_transfer_v1/poisson_oracle_v1/poisson_oracle_label_table_v1.csv"
)
DEFAULT_OUTPUT_DIR = Path("fig2/model_diagnostics_poisson_v1")

RUN_RE = re.compile(
    r"N_f_(?P<num_colloc>\d+)/"
    r"dim_(?P<dimension>\d+)_freq_(?P<frequency_scale>[0-9.]+)_len_(?P<domain_length>[0-9.]+)/"
    r"set_(?P<set_idx>\d+)/(?P<hc>[^/]+)/seed_(?P<seed>\d+)/final_metrics\.json$"
)


INVENTORY_FIELDNAMES = [
    "pde_family",
    "source_root",
    "config_id",
    "dimension",
    "frequency_scale",
    "domain_length",
    "num_colloc",
    "set_idx",
    "seed",
    "sample_seed",
    "optimizer",
    "num_epochs",
    "model_path",
    "run_dir",
    "metrics_path",
    "run_config_path",
    "density_path",
    "stdout_log",
    "stderr_log",
    "training_loss",
    "train_l1re",
    "train_l2re",
    "test_l1re",
    "test_l2re",
    "test_error",
    "hessian_trace",
    "hessian_top_eigenvalue",
    "log_frequency_scale",
    "log_num_colloc",
    "effective_resolution_gap",
    "resolution_ratio_dimensional",
    "target_mean",
    "target_std",
    "log_target_mean",
    "log_target_std",
    "current_log_error",
    "best_colloc_log_error",
    "best_frequency_log_error",
    "best_colloc_error",
    "best_frequency_error",
    "RFI_colloc",
    "RFI_frequency",
    "reachable_colloc_count",
    "reachable_frequency_count",
    "oracle_label",
    "binary_label",
    "exclusion_reason",
]


def finite_float(value: Any) -> Optional[float]:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def safe_log10(value: Any, floor: float = 1e-30) -> float:
    numeric = finite_float(value)
    if numeric is None:
        return float("nan")
    return math.log10(max(float(numeric), floor))


def read_json(path: Path) -> Dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, sort_keys=True)


def write_csv(path: Path, rows: Sequence[Dict[str, Any]], fieldnames: Sequence[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            writer.writerow({key: row.get(key, "") for key in fieldnames})


def make_config_id(dimension: int, frequency_scale: float, num_colloc: int) -> str:
    return f"d{int(dimension)}_f{float(frequency_scale):g}_n{int(num_colloc)}"


def base_config_features(dimension: int, frequency_scale: float, num_colloc: int) -> Dict[str, float]:
    log_frequency = math.log10(float(frequency_scale))
    log_num_colloc = math.log10(int(num_colloc))
    effective_gap = log_num_colloc - int(dimension) * log_frequency
    return {
        "log_frequency_scale": log_frequency,
        "log_num_colloc": log_num_colloc,
        "effective_resolution_gap": effective_gap,
        "resolution_ratio_dimensional": int(num_colloc) / (float(frequency_scale) ** int(dimension)),
    }


def normalize_metric_payload(payload: Dict[str, Any]) -> Dict[str, float]:
    def metric(key: str) -> float:
        value = payload.get(key)
        return float(value) if value is not None else float("nan")

    return {
        "training_loss": metric("loss"),
        "train_l1re": metric("train/l1re"),
        "train_l2re": metric("train/l2re"),
        "test_l1re": metric("test/l1re"),
        "test_l2re": metric("test/l2re"),
        "test_error": metric("test/l2re"),
        "hessian_trace": metric("hessian_trace"),
        "hessian_top_eigenvalue": metric("hessian_top_eigenvalue"),
    }


def load_oracle_rows(path: Path) -> Dict[str, Dict[str, Any]]:
    oracle: Dict[str, Dict[str, Any]] = {}
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            dimension = int(float(raw["dimension"]))
            frequency_scale = float(raw["frequency_scale"])
            num_colloc = int(float(raw["num_colloc"]))
            row = dict(raw)
            row.update(
                {
                    "dimension": dimension,
                    "frequency_scale": frequency_scale,
                    "num_colloc": num_colloc,
                    "target_mean": float(raw["target_mean"]),
                    "target_std": float(raw.get("target_std", 0.0) or 0.0),
                    "log_target_mean": float(raw["log_target_mean"]),
                    "log_target_std": float(raw.get("log_target_std", 0.0) or 0.0),
                    "current_log_error": float(raw["current_log_error"]),
                    "best_colloc_log_error": float(raw["best_colloc_log_error"]),
                    "best_frequency_log_error": float(raw["best_frequency_log_error"]),
                    "best_colloc_error": float(raw["best_colloc_error"]),
                    "best_frequency_error": float(raw["best_frequency_error"]),
                    "RFI_colloc": float(raw["RFI_colloc"]),
                    "RFI_frequency": float(raw["RFI_frequency"]),
                    "reachable_colloc_count": int(float(raw["reachable_colloc_count"])),
                    "reachable_frequency_count": int(float(raw["reachable_frequency_count"])),
                }
            )
            oracle[make_config_id(dimension, frequency_scale, num_colloc)] = row
    if not oracle:
        raise SystemExit(f"No oracle rows found in {path}")
    return oracle


def resolve_existing_path(path: Path) -> Path:
    return path.resolve() if path.exists() else path


def build_inventory_rows(
    input_roots: Sequence[Path],
    oracle_csv: Path,
) -> List[Dict[str, Any]]:
    oracle_rows = load_oracle_rows(oracle_csv)
    rows: List[Dict[str, Any]] = []
    for root in input_roots:
        root = root.resolve()
        for metrics_path in sorted(root.glob("**/final_metrics.json")):
            match = RUN_RE.search(metrics_path.as_posix())
            if not match:
                continue
            groups = match.groupdict()
            dimension = int(groups["dimension"])
            frequency_scale = float(groups["frequency_scale"])
            num_colloc = int(groups["num_colloc"])
            config_id = make_config_id(dimension, frequency_scale, num_colloc)
            oracle = oracle_rows.get(config_id)
            if oracle is None:
                raise KeyError(f"Missing oracle row for {config_id}")

            run_dir = metrics_path.parent
            config_path = run_dir / "run_config.json"
            metrics = read_json(metrics_path)
            config = read_json(config_path)
            model_path = Path(str(metrics.get("final_model_path") or config.get("final_model_path") or (run_dir / f"seed_{groups['seed']}.pt")))
            if not model_path.is_absolute():
                model_path = (Path.cwd() / model_path).resolve()
            density_path = resolve_existing_path(run_dir / "density_data.npz")

            row: Dict[str, Any] = {
                "pde_family": "poisson",
                "source_root": root.as_posix(),
                "config_id": config_id,
                "dimension": dimension,
                "frequency_scale": frequency_scale,
                "domain_length": float(groups["domain_length"]),
                "num_colloc": num_colloc,
                "set_idx": int(groups["set_idx"]),
                "seed": int(groups["seed"]),
                "sample_seed": int(config.get("sample_seed", -1)),
                "optimizer": str(metrics.get("opt_name", config.get("opt_name", ""))),
                "num_epochs": int(metrics.get("num_epochs", config.get("num_epochs", -1))),
                "model_path": model_path.as_posix(),
                "run_dir": run_dir.resolve().as_posix(),
                "metrics_path": metrics_path.resolve().as_posix(),
                "run_config_path": config_path.resolve().as_posix(),
                "density_path": density_path.as_posix(),
                "stdout_log": resolve_existing_path(run_dir / "stdout.log").as_posix(),
                "stderr_log": resolve_existing_path(run_dir / "stderr.log").as_posix(),
                "target_mean": oracle["target_mean"],
                "target_std": oracle["target_std"],
                "log_target_mean": oracle["log_target_mean"],
                "log_target_std": oracle["log_target_std"],
                "current_log_error": oracle["current_log_error"],
                "best_colloc_log_error": oracle["best_colloc_log_error"],
                "best_frequency_log_error": oracle["best_frequency_log_error"],
                "best_colloc_error": oracle["best_colloc_error"],
                "best_frequency_error": oracle["best_frequency_error"],
                "RFI_colloc": oracle["RFI_colloc"],
                "RFI_frequency": oracle["RFI_frequency"],
                "reachable_colloc_count": oracle["reachable_colloc_count"],
                "reachable_frequency_count": oracle["reachable_frequency_count"],
                "oracle_label": oracle["oracle_label"],
                "binary_label": oracle["binary_label"],
                "exclusion_reason": oracle["exclusion_reason"],
            }
            row.update(base_config_features(dimension, frequency_scale, num_colloc))
            row.update(normalize_metric_payload(metrics))
            rows.append(row)

    rows.sort(key=lambda row: (row["dimension"], row["frequency_scale"], row["num_colloc"], row["seed"]))
    return rows


def inventory_summary(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    label_counts = Counter(str(row["oracle_label"]) for row in rows)
    binary_rows = [row for row in rows if row["binary_label"]]
    config_ids = {str(row["config_id"]) for row in rows}
    return {
        "row_count": len(rows),
        "config_count": len(config_ids),
        "binary_row_count": len(binary_rows),
        "binary_config_count": len({str(row["config_id"]) for row in binary_rows}),
        "label_counts": dict(sorted(label_counts.items())),
        "dimension_counts": dict(sorted(Counter(int(row["dimension"]) for row in rows).items())),
        "seed_counts": dict(sorted(Counter(int(row["seed"]) for row in rows).items())),
    }


def load_inventory_csv(path: Path) -> List[Dict[str, Any]]:
    typed_rows: List[Dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            row = dict(raw)
            for key in [
                "dimension",
                "num_colloc",
                "set_idx",
                "seed",
                "sample_seed",
                "num_epochs",
                "reachable_colloc_count",
                "reachable_frequency_count",
            ]:
                row[key] = int(float(row[key])) if raw.get(key, "") != "" else -1
            for key in [
                "frequency_scale",
                "domain_length",
                "training_loss",
                "train_l1re",
                "train_l2re",
                "test_l1re",
                "test_l2re",
                "test_error",
                "hessian_trace",
                "hessian_top_eigenvalue",
                "log_frequency_scale",
                "log_num_colloc",
                "effective_resolution_gap",
                "resolution_ratio_dimensional",
                "target_mean",
                "target_std",
                "log_target_mean",
                "log_target_std",
                "current_log_error",
                "best_colloc_log_error",
                "best_frequency_log_error",
                "best_colloc_error",
                "best_frequency_error",
                "RFI_colloc",
                "RFI_frequency",
            ]:
                row[key] = float(row[key]) if raw.get(key, "") != "" else float("nan")
            typed_rows.append(row)
    return typed_rows


def infer_pinn_architecture(state_dict: Dict[str, torch.Tensor]) -> Tuple[int, int, int, int]:
    weight_items: List[Tuple[int, torch.Tensor]] = []
    for key, value in state_dict.items():
        if key.startswith("linear.") and key.endswith(".weight"):
            layer_idx = int(key.split(".")[1])
            weight_items.append((layer_idx, value))
    if not weight_items:
        raise ValueError("Could not infer PINN architecture from state_dict.")
    weight_items.sort(key=lambda item: item[0])
    in_dim = int(weight_items[0][1].shape[1])
    hidden_dim = int(weight_items[0][1].shape[0])
    out_dim = int(weight_items[-1][1].shape[0])
    num_layer = len(weight_items)
    return in_dim, hidden_dim, out_dim, num_layer


def load_pinn_model(model_path: Path, device: torch.device) -> PINN:
    state_dict = torch.load(model_path, map_location=device)
    in_dim, hidden_dim, out_dim, num_layer = infer_pinn_architecture(state_dict)
    model = PINN(in_dim=in_dim, hidden_dim=hidden_dim, out_dim=out_dim, num_layer=num_layer).to(device)
    model.load_state_dict(state_dict)
    model.eval()
    return model


def penultimate_hidden_activations(model: PINN, points: torch.Tensor) -> torch.Tensor:
    hidden = points
    modules = list(model.linear.children())
    for module in modules[:-1]:
        hidden = module(hidden)
    return hidden


def deterministic_interior_probe_points(
    *,
    dim: int,
    num_points: int,
    domain_length: float = 1.0,
) -> np.ndarray:
    if dim <= 0:
        raise ValueError("dim must be positive")
    if num_points <= 0:
        return np.zeros((0, dim), dtype=np.float32)
    per_axis = max(2, int(np.ceil(num_points ** (1.0 / dim))))
    eps = domain_length / max(10 * per_axis, 1000)
    axis = np.linspace(eps, domain_length - eps, per_axis, dtype=np.float32)
    mesh = np.meshgrid(*([axis] * dim), indexing="ij")
    points = np.stack(mesh, axis=-1).reshape(-1, dim)
    mask = np.all((points > 0.0) & (points < domain_length), axis=1)
    points = points[mask]
    if len(points) >= num_points:
        return points[:num_points].astype(np.float32)
    repeats = int(np.ceil(num_points / max(len(points), 1)))
    tiled = np.tile(points, (repeats, 1))
    return tiled[:num_points].astype(np.float32)


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    x = x - x.mean(axis=0, keepdims=True)
    y = y - y.mean(axis=0, keepdims=True)
    cross = x.T @ y
    x_cov = x.T @ x
    y_cov = y.T @ y
    numerator = float(np.sum(cross * cross))
    denom = math.sqrt(float(np.sum(x_cov * x_cov)) * float(np.sum(y_cov * y_cov)))
    if denom <= 1e-30:
        return 0.0
    return numerator / denom


def density_summary_features(density_path: Path) -> Dict[str, float]:
    payload = np.load(density_path)
    eigen = np.asarray(payload["eigen"]).real.reshape(-1)
    weight = np.asarray(payload["weight"]).real.reshape(-1)
    weight = np.clip(weight, 0.0, None)
    if weight.sum() <= 0:
        weight = np.ones_like(weight, dtype=np.float64)
    weight = weight / weight.sum()

    positive = eigen > 1e-12
    if np.any(positive):
        pos_weight = weight[positive]
        pos_weight = pos_weight / pos_weight.sum()
        log_eigen = np.log10(np.clip(eigen[positive], 1e-12, None))
        log_mean = float(np.sum(pos_weight * log_eigen))
        log_std = float(np.sqrt(np.sum(pos_weight * (log_eigen - log_mean) ** 2)))
    else:
        log_mean = -12.0
        log_std = 0.0

    if len(eigen) == 0:
        upper_tail_mass = 0.0
    else:
        order = np.argsort(eigen)
        top_k = max(1, int(math.ceil(0.1 * len(order))))
        upper_tail_mass = float(weight[order[-top_k:]].sum())

    return {
        "density_log_eigen_mean": log_mean,
        "density_log_eigen_std": log_std,
        "density_upper_tail_mass_fraction": upper_tail_mass,
    }


def device_from_arg(device_arg: str) -> torch.device:
    if device_arg == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device_arg)
