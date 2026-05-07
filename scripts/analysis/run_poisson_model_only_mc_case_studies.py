#!/usr/bin/env python3
"""Run same-config MC case studies for Poisson model-only diagnostics V2."""

from __future__ import annotations

import argparse
import csv
import itertools
import json
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.poisson_model_diagnostics_lib import (
    DEFAULT_OUTPUT_DIR,
    deterministic_interior_probe_points,
    device_from_arg,
    linear_cka,
    load_pinn_model,
    penultimate_hidden_activations,
    write_csv,
)
from src.curves import Bezier, CurveNet
from src.models import PINN, PINNCurve
from src.train_utils import get_pde, get_poisson_data, get_ref_solutions, l2_relative_error


DEFAULT_OUTPUT_DIR_V2 = Path("fig2/model_diagnostics_poisson_v2")
DEFAULT_LABEL_TABLE_CSV = DEFAULT_OUTPUT_DIR_V2 / "poisson_model_only_label_table_v2.csv"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-table-csv", type=Path, default=DEFAULT_LABEL_TABLE_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR_V2)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--probe-points", type=int, default=4096)
    parser.add_argument("--num-path-points", type=int, default=21)
    parser.add_argument("--num-bends", type=int, default=3)
    parser.add_argument("--curve-train-points", type=int, default=7)
    parser.add_argument("--curve-lbfgs-max-iter", type=int, default=80)
    parser.add_argument("--max-case-configs", type=int, default=None)
    return parser.parse_args()


def load_label_rows(path: Path) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            row = dict(raw)
            for key in [
                "dimension",
                "num_colloc",
                "set_idx",
                "seed",
                "num_epochs",
                "within_config_rank",
                "within_config_clear_flag",
                "within_config_best_seed",
                "within_config_worst_seed",
            ]:
                if raw.get(key, "") != "":
                    row[key] = int(float(raw[key]))
            for key in [
                "frequency_scale",
                "domain_length",
                "test_error",
                "within_config_gap_dex",
                "within_config_best_test_error",
                "within_config_worst_test_error",
                "log_frequency_scale",
                "log_num_colloc",
                "effective_resolution_gap",
            ]:
                if raw.get(key, "") != "":
                    row[key] = float(raw[key])
            rows.append(row)
    return rows


def infer_architecture(model: PINN) -> Tuple[int, int, int, int]:
    first = model.linear[0]
    last = model.linear[-1]
    linear_count = sum(isinstance(module, torch.nn.Linear) for module in model.linear)
    return int(first.in_features), int(first.out_features), int(last.out_features), int(linear_count)


def build_curve_model(model_a: PINN, model_b: PINN, *, num_bends: int, device: torch.device) -> CurveNet:
    in_dim, hidden_dim, out_dim, num_layer = infer_architecture(model_a)
    curve_model = CurveNet(
        in_dim=in_dim,
        hidden_dim=hidden_dim,
        out_dim=out_dim,
        num_layer=num_layer,
        curve=Bezier,
        architecture=PINNCurve,
        num_bends=num_bends,
        fix_start=True,
        fix_end=True,
        architecture_kwargs={},
    ).to(device)
    curve_model.import_base_parameters(model_a, 0)
    curve_model.import_base_parameters(model_b, num_bends - 1)
    curve_model.init_linear()
    curve_model.eval()
    return curve_model


def train_curve(
    curve_model: CurveNet,
    x,
    t,
    loss_func,
    *,
    lbfgs_max_iter: int,
    num_train_points: int,
) -> None:
    curve_model.train()
    optimizer = torch.optim.LBFGS(
        filter(lambda p: p.requires_grad, curve_model.parameters()),
        lr=1.0,
        max_iter=lbfgs_max_iter,
        history_size=50,
        tolerance_grad=1e-7,
        tolerance_change=1e-9,
        line_search_fn="strong_wolfe",
    )
    alphas = torch.linspace(0.0, 1.0, num_train_points, device=x[0].device)

    def closure():
        optimizer.zero_grad()
        total = torch.tensor(0.0, dtype=torch.float32, device=x[0].device)
        for alpha in alphas:
            preds = curve_model.predict(x, t, alpha.reshape(1))
            loss_res, loss_bc, loss_ic = loss_func(x, t, preds)
            total = total + loss_res + loss_bc + loss_ic
        total = total / len(alphas)
        total.backward()
        return total

    optimizer.step(closure)
    curve_model.eval()


def evaluate_curve_loss(curve_model: CurveNet, x, t, loss_func, alpha: float) -> float:
    alpha_t = torch.tensor([alpha], dtype=torch.float32, device=x[0].device)
    preds = curve_model.predict(x, t, alpha_t)
    loss_res, loss_bc, loss_ic = loss_func(x, t, preds)
    return float((loss_res + loss_bc + loss_ic).item())


def evaluate_curve_test_error(curve_model: CurveNet, x_test, t_test, targets, alpha: float) -> float:
    alpha_t = torch.tensor([alpha], dtype=torch.float32, device=x_test[0].device)
    with torch.no_grad():
        preds = torch.vstack(curve_model.predict(x_test, t_test, alpha_t)).cpu().numpy()
    return float(l2_relative_error(preds, targets))


def write_curve_svg(values: Sequence[float], path: Path, *, title: str, y_label: str) -> None:
    width, height = 720, 420
    ml, mr, mt, mb = 70, 20, 40, 60
    xs = np.linspace(0.0, 1.0, len(values))
    ys = np.array(values, dtype=float)
    y_min = float(np.min(ys))
    y_max = float(np.max(ys))
    if abs(y_max - y_min) < 1e-12:
        y_max = y_min + 1.0

    def sx(x: float) -> float:
        return ml + x * (width - ml - mr)

    def sy(y: float) -> float:
        return height - mb - (y - y_min) / (y_max - y_min) * (height - mt - mb)

    points = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in zip(xs, ys))
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="24" text-anchor="middle" font-family="Arial" font-size="17">{title}</text>',
        f'<line x1="{ml}" y1="{height-mb}" x2="{width-mr}" y2="{height-mb}" stroke="#222"/>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{height-mb}" stroke="#222"/>',
        f'<polyline fill="none" stroke="#4c78a8" stroke-width="2.5" points="{points}"/>',
        f'<text x="{width/2}" y="{height-18}" text-anchor="middle" font-family="Arial" font-size="12">Bezier path parameter t</text>',
        f'<text x="22" y="{height/2}" transform="rotate(-90 22 {height/2})" text-anchor="middle" font-family="Arial" font-size="12">{y_label}</text>',
        "</svg>",
    ]
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def choose_case_configs(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_config: Dict[str, Dict[str, Any]] = {}
    for row in rows:
        if int(row["within_config_rank"]) == 0:
            by_config[str(row["config_id"])] = row
    configs = list(by_config.values())
    clear = sorted(
        [row for row in configs if int(row["within_config_clear_flag"]) == 1],
        key=lambda row: float(row["within_config_gap_dex"]),
    )
    near_tie = sorted(
        [row for row in configs if str(row["within_config_status"]) == "near_tie_excluded"],
        key=lambda row: float(row["within_config_gap_dex"]),
    )

    chosen: List[Dict[str, Any]] = []
    used = set()

    for row in clear[::-1]:
        if str(row["config_id"]) not in used:
            out = dict(row)
            out["case_category"] = "large_gap"
            chosen.append(out)
            used.add(str(row["config_id"]))
        if sum(item["case_category"] == "large_gap" for item in chosen) >= 2:
            break

    if clear:
        median_positions = []
        if len(clear) == 1:
            median_positions = [0]
        else:
            median_positions = [max(0, len(clear) // 2 - 1), min(len(clear) - 1, len(clear) // 2)]
        for pos in median_positions:
            row = clear[pos]
            if str(row["config_id"]) in used:
                continue
            out = dict(row)
            out["case_category"] = "median_gap"
            chosen.append(out)
            used.add(str(row["config_id"]))

    for row in near_tie:
        if str(row["config_id"]) not in used:
            out = dict(row)
            out["case_category"] = "near_tie"
            chosen.append(out)
            used.add(str(row["config_id"]))
        if sum(item["case_category"] == "near_tie" for item in chosen) >= 2:
            break

    return chosen


def persist_case_outputs(output_dir: Path, table_rows: Sequence[Dict[str, Any]], markdown_lines: Sequence[str]) -> None:
    fieldnames = [
        "case_category",
        "config_id",
        "within_config_status",
        "dimension",
        "frequency_scale",
        "num_colloc",
        "within_config_gap_dex",
        "seed_a",
        "seed_b",
        "pair_cka",
        "endpoint_loss_a",
        "endpoint_loss_b",
        "path_max_loss",
        "loss_barrier",
        "endpoint_error_a",
        "endpoint_error_b",
        "path_max_test_error",
        "test_error_barrier",
        "loss_curve_svg",
        "error_curve_svg",
    ]
    write_csv(output_dir / "poisson_model_only_mc_case_study_table_v2.csv", table_rows, fieldnames)
    (output_dir / "poisson_model_only_mc_case_studies_v2.md").write_text(
        "\n".join(markdown_lines) + "\n",
        encoding="utf-8",
    )


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    curve_dir = args.output_dir / "poisson_model_only_mc_curves_v2"
    curve_dir.mkdir(parents=True, exist_ok=True)

    rows = load_label_rows(args.label_table_csv)
    by_config: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_config[str(row["config_id"])].append(row)

    case_configs = choose_case_configs(rows)
    if args.max_case_configs is not None:
        case_configs = case_configs[: args.max_case_configs]

    device = device_from_arg(args.device)
    table_rows: List[Dict[str, Any]] = []
    markdown_lines = ["# Poisson Model-Only MC Case Studies V2", ""]

    for config_row in case_configs:
        config_id = str(config_row["config_id"])
        group_rows = sorted(by_config[config_id], key=lambda row: int(row["seed"]))
        if len(group_rows) < 2:
            continue
        print(
            f"[mc-v2] config {config_id} ({config_row['case_category']}, gap={float(config_row['within_config_gap_dex']):.3f})",
            flush=True,
        )

        dim = int(config_row["dimension"])
        probe = deterministic_interior_probe_points(dim=dim, num_points=args.probe_points)
        probe_tensor = torch.tensor(probe, dtype=torch.float32, device=device)
        embeddings = {}
        models = {}
        for row in group_rows:
            model = load_pinn_model(Path(str(row["model_path"])), device)
            models[int(row["seed"])] = model
            with torch.no_grad():
                embeddings[int(row["seed"])] = penultimate_hidden_activations(model, probe_tensor).cpu().numpy()

        markdown_lines.extend(
            [
                f"## {config_row['case_category']} | dim={config_row['dimension']} freq={config_row['frequency_scale']} N={config_row['num_colloc']}",
                "",
                f"- `config_id={config_id}` | `status={config_row['within_config_status']}` | `gap_dex={float(config_row['within_config_gap_dex']):.3f}`",
            ]
        )

        run_config = json.loads(Path(str(group_rows[0]["run_config_path"])).read_text(encoding="utf-8"))
        pde_params = run_config["pde_params"]
        dataset_dir = Path(str(run_config["dataset_path"]))
        dataset_path = (Path.cwd() / dataset_dir / f"train_{int(group_rows[0]['set_idx'])}.pt").resolve()
        train_blob = torch.load(dataset_path, map_location=device)
        x_train = (train_blob["x_res"], train_blob["x_left"], train_blob["x_upper"], train_blob["x_lower"])
        t_train = (train_blob["t_res"], train_blob["t_left"], train_blob["t_upper"], train_blob["t_lower"])
        _, _, loss_func, pde_coefs, _ = get_pde("poisson", json.dumps(pde_params), "mse")
        x_test, t_test, data_params = get_poisson_data(
            pde_coefs,
            random=False,
            num_res_samples=int(pde_params.get("num_test", 4096)),
            num_boundary_samples=int(pde_params.get("num_boundary", 1024)),
            device=device,
        )
        targets = get_ref_solutions("poisson", pde_coefs, x_test, t_test, data_params)

        for row_a, row_b in itertools.combinations(group_rows, 2):
            seed_a = int(row_a["seed"])
            seed_b = int(row_b["seed"])
            print(f"[mc-v2] pair seed {seed_a} vs {seed_b}", flush=True)
            model_a = models[seed_a]
            model_b = models[seed_b]
            pair_cka = linear_cka(embeddings[seed_a], embeddings[seed_b])

            curve_model = build_curve_model(model_a, model_b, num_bends=args.num_bends, device=device)
            train_curve(
                curve_model,
                x_train,
                t_train,
                loss_func,
                lbfgs_max_iter=args.curve_lbfgs_max_iter,
                num_train_points=args.curve_train_points,
            )

            path_t = np.linspace(0.0, 1.0, args.num_path_points)
            path_losses = [evaluate_curve_loss(curve_model, x_train, t_train, loss_func, float(alpha)) for alpha in path_t]
            path_errors = [evaluate_curve_test_error(curve_model, x_test, t_test, targets, float(alpha)) for alpha in path_t]
            endpoint_losses = [path_losses[0], path_losses[-1]]
            endpoint_errors = [path_errors[0], path_errors[-1]]
            loss_barrier = float(max(path_losses) - max(endpoint_losses))
            error_barrier = float(max(path_errors) - max(endpoint_errors))

            pair_key = f"{config_id}_seed{seed_a}_seed{seed_b}"
            loss_svg = curve_dir / f"{pair_key}_loss.svg"
            error_svg = curve_dir / f"{pair_key}_test_error.svg"
            write_curve_svg(path_losses, loss_svg, title=f"{pair_key} training loss", y_label="training loss")
            write_curve_svg(path_errors, error_svg, title=f"{pair_key} test error", y_label="test L2RE")

            table_rows.append(
                {
                    "case_category": config_row["case_category"],
                    "config_id": config_id,
                    "within_config_status": config_row["within_config_status"],
                    "dimension": config_row["dimension"],
                    "frequency_scale": config_row["frequency_scale"],
                    "num_colloc": config_row["num_colloc"],
                    "within_config_gap_dex": config_row["within_config_gap_dex"],
                    "seed_a": seed_a,
                    "seed_b": seed_b,
                    "pair_cka": float(pair_cka),
                    "endpoint_loss_a": float(endpoint_losses[0]),
                    "endpoint_loss_b": float(endpoint_losses[-1]),
                    "path_max_loss": float(max(path_losses)),
                    "loss_barrier": loss_barrier,
                    "endpoint_error_a": float(endpoint_errors[0]),
                    "endpoint_error_b": float(endpoint_errors[-1]),
                    "path_max_test_error": float(max(path_errors)),
                    "test_error_barrier": error_barrier,
                    "loss_curve_svg": loss_svg.as_posix(),
                    "error_curve_svg": error_svg.as_posix(),
                }
            )
            markdown_lines.append(
                f"- pair `seed {seed_a} vs {seed_b}`: "
                f"`CKA={pair_cka:.4f}`, `loss_barrier={loss_barrier:.4f}`, "
                f"`test_error_barrier={error_barrier:.4f}` "
                f"([loss]({loss_svg.as_posix()}), [test-error]({error_svg.as_posix()}))"
            )
            persist_case_outputs(args.output_dir, table_rows, markdown_lines)
        markdown_lines.append("")
        persist_case_outputs(args.output_dir, table_rows, markdown_lines)

    print(f"Wrote {args.output_dir / 'poisson_model_only_mc_case_study_table_v2.csv'}")
    print(f"Wrote {args.output_dir / 'poisson_model_only_mc_case_studies_v2.md'}")


if __name__ == "__main__":
    main()
