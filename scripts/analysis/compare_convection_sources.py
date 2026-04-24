#!/usr/bin/env python3
"""
Normalize raw convection results from two sources into a shared fig2-style grid
and emit a direct comparison on their overlapping cells.
"""

import argparse
import contextlib
import io
import importlib.util
import json
import math
import re
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Optional, Tuple

import numpy as np


DEFAULT_NNCG_DIR = Path("data/raw_data/results_NNCG_256_width")
DEFAULT_XIAOPENG_DIR = Path("data/raw_data/results_xiaopeng/width-256/convection/soap")
DEFAULT_ADAM_DIR = Path("data/raw_data/results_xiaopeng/width-256/convection/adam")
DEFAULT_ROPINN_DIR = Path("data/raw_data/ropinn_256_width")
def load_parse_results_module():
    module_path = Path(__file__).with_name("parse_results.py")
    spec = importlib.util.spec_from_file_location("parse_results_module", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def normalize_scalar(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple)):
        if not value:
            return None
        value = value[-1]
    if isinstance(value, np.ndarray):
        if value.size == 0:
            return None
        value = value.reshape(-1)[-1]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, (int, float)):
        if math.isnan(value) or math.isinf(value):
            return None
        return float(value)
    return None


def mean_or_none(values: Iterable[float]) -> Optional[float]:
    values = list(values)
    if not values:
        return None
    return float(sum(values) / len(values))


def parse_float_token(value) -> Optional[float]:
    if isinstance(value, str):
        try:
            return float(value)
        except ValueError:
            return None
    return normalize_scalar(value)


def to_jsonable_matrix(matrix: List[List[Optional[float]]]) -> List[List[Optional[float]]]:
    return [[None if value is None else float(value) for value in row] for row in matrix]


def read_reference_axes(reference_grid: Optional[Path]) -> Tuple[Optional[List[float]], Optional[List[int]]]:
    if not reference_grid or not reference_grid.exists():
        return None, None
    data = json.loads(reference_grid.read_text())
    x_axis = [float(x) for x in data.get("x_axis", [])]
    y_axis = [int(y) for y in data.get("y_axis", [])]
    return x_axis or None, y_axis or None


def build_matrix(
    cell_values: Dict[Tuple[float, int], List[float]],
    x_axis: List[float],
    y_axis: List[int],
) -> List[List[Optional[float]]]:
    matrix = []
    for y in y_axis:
        row = []
        for x in x_axis:
            row.append(mean_or_none(cell_values.get((float(x), int(y)), [])))
        matrix.append(row)
    return matrix


def infer_axes(
    cell_values: Dict[Tuple[float, int], List[float]],
    fallback_x: Optional[List[float]],
    fallback_y: Optional[List[int]],
) -> Tuple[List[float], List[int]]:
    if fallback_x:
        x_axis = [float(x) for x in fallback_x]
    else:
        x_axis = sorted({float(x) for x, _ in cell_values})

    if fallback_y:
        y_axis = [int(y) for y in fallback_y]
    else:
        y_axis = sorted({int(y) for _, y in cell_values})

    return x_axis, y_axis


def build_fig2_payload(
    title: str,
    metric_label: str,
    x_axis: List[float],
    y_axis: List[int],
    data_matrix: List[List[Optional[float]]],
    notes: str,
) -> Dict:
    return {
        "title": title,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "data_matrix": to_jsonable_matrix(data_matrix),
        "units": {
            "x": "Beta (PDE Parameter)",
            "y": "Number of Collocation Points",
            "data": metric_label,
        },
        "notes": notes,
    }


def extract_nncg_metric(
    parsed: Dict,
    metric: str,
    phase: str,
) -> Optional[float]:
    metrics = parsed.get("metrics", {})
    phase_metrics = metrics.get(phase)
    if not phase_metrics:
        return None

    if metric == "training_loss":
        return normalize_scalar(phase_metrics.get("total_loss", phase_metrics.get("loss")))
    if metric == "test_error":
        return normalize_scalar(phase_metrics.get("test_l2re", phase_metrics.get("test_l2")))
    if metric == "train_error":
        return normalize_scalar(phase_metrics.get("train_l2re", phase_metrics.get("train_l2")))
    if metric == "hessian_trace":
        return normalize_scalar(phase_metrics.get("hessian_trace"))
    if metric == "hessian_top_eigenvalue":
        return normalize_scalar(phase_metrics.get("hessian_top_eigenvalue"))

    raise ValueError(f"Unsupported NNCG metric: {metric}")


def parse_nncg_grid(
    nncg_dir: Path,
    metric: str,
    phase: str,
    x_axis_hint: Optional[List[float]],
    y_axis_hint: Optional[List[int]],
) -> Tuple[Dict, List[float], List[int], List[List[Optional[float]]]]:
    parser_module = load_parse_results_module()
    cell_values: Dict[Tuple[float, int], List[float]] = {}

    for path in sorted(nncg_dir.glob("*.out")):
        with contextlib.redirect_stdout(io.StringIO()):
            parsed = parser_module.parse_log_file(path)
        if parsed.get("pde") != "convection":
            continue
        beta = normalize_scalar(parsed.get("beta"))
        num_res = parsed.get("num_res")
        value = extract_nncg_metric(parsed, metric=metric, phase=phase)
        if beta is None or num_res is None or value is None:
            continue
        cell_values.setdefault((float(beta), int(num_res)), []).append(value)

    x_axis, y_axis = infer_axes(cell_values, x_axis_hint, y_axis_hint)
    data_matrix = build_matrix(cell_values, x_axis, y_axis)
    payload = build_fig2_payload(
        title=f"CONVECTION NNCG Raw {metric.replace('_', ' ').title()} ({phase})",
        metric_label=metric.replace("_", " ").title(),
        x_axis=x_axis,
        y_axis=y_axis,
        data_matrix=data_matrix,
        notes=f"Parsed from {nncg_dir} using parse_results.py phase='{phase}'.",
    )
    return payload, x_axis, y_axis, data_matrix


def load_xiaopeng_metric(record_path: Path, metric: str) -> Optional[float]:
    seed_dir = record_path.parent
    base_metrics_path = seed_dir.parent.parent / "base_metrics.npy"

    record = np.load(record_path, allow_pickle=True).item()
    base_metrics = np.load(base_metrics_path, allow_pickle=True).item()

    if metric == "training_loss":
        return normalize_scalar(base_metrics.get("loss"))
    if metric == "test_error":
        return normalize_scalar(base_metrics.get("test/l2re"))
    if metric == "train_error":
        return normalize_scalar(base_metrics.get("train/l2re"))
    if metric == "hessian_trace":
        return normalize_scalar(base_metrics.get("hessian_trace"))
    if metric == "hessian_top_eigenvalue":
        return normalize_scalar(base_metrics.get("hessian_top_eigenvalue"))
    if metric == "trajectory_final_loss":
        return normalize_scalar(record.get("loss"))

    raise ValueError(f"Unsupported Xiaopeng metric: {metric}")


def parse_xiaopeng_grid(
    xiaopeng_dir: Path,
    metric: str,
    x_axis_hint: Optional[List[float]],
    y_axis_hint: Optional[List[int]],
) -> Tuple[Dict, List[float], List[int], List[List[Optional[float]]]]:
    cell_values: Dict[Tuple[float, int], List[float]] = {}

    for record_path in sorted(xiaopeng_dir.glob("N_f_*/beta_*/set_*/seed_*/record.npy")):
        beta_dir = record_path.parents[2]
        n_dir = record_path.parents[3]
        beta = parse_float_token(beta_dir.name.replace("beta_", ""))
        num_res = int(n_dir.name.replace("N_f_", ""))
        value = load_xiaopeng_metric(record_path, metric=metric)
        if beta is None or value is None:
            continue
        cell_values.setdefault((float(beta), int(num_res)), []).append(value)

    x_axis, y_axis = infer_axes(cell_values, x_axis_hint, y_axis_hint)
    data_matrix = build_matrix(cell_values, x_axis, y_axis)
    payload = build_fig2_payload(
        title=f"CONVECTION Xiaopeng SOAP {metric.replace('_', ' ').title()}",
        metric_label=metric.replace("_", " ").title(),
        x_axis=x_axis,
        y_axis=y_axis,
        data_matrix=data_matrix,
        notes=f"Parsed from {xiaopeng_dir} using record.npy/base_metrics.npy.",
    )
    return payload, x_axis, y_axis, data_matrix


def extract_ropinn_metric(path: Path, metric: str) -> Optional[float]:
    content = path.read_text(encoding="utf-8", errors="ignore")

    if metric == "training_loss":
        matches = list(re.finditer(r"Train Loss:\s*([0-9.eE+-]+)", content))
    elif metric == "test_error":
        matches = list(re.finditer(r"relative L2 error:\s*([0-9.eE+-]+)", content))
    else:
        return None

    if not matches:
        return None
    return normalize_scalar(float(matches[-1].group(1)))


def parse_ropinn_grid(
    ropinn_dir: Path,
    metric: str,
    x_axis_hint: Optional[List[float]],
    y_axis_hint: Optional[List[int]],
) -> Tuple[Dict, List[float], List[int], List[List[Optional[float]]]]:
    filename_re = re.compile(r"PINN_b(?P<beta>\d+(?:\.\d+)?)_n(?P<num_res>\d+)_s(?P<seed>\d+)_.*\.out$")
    cell_values: Dict[Tuple[float, int], List[float]] = {}

    for path in sorted(ropinn_dir.glob("*.out")):
        match = filename_re.match(path.name)
        if not match:
            continue
        beta = parse_float_token(match.group("beta"))
        num_res = int(match.group("num_res"))
        value = extract_ropinn_metric(path, metric=metric)
        if beta is None or value is None:
            continue
        cell_values.setdefault((float(beta), int(num_res)), []).append(value)

    x_axis, y_axis = infer_axes(cell_values, x_axis_hint, y_axis_hint)
    data_matrix = build_matrix(cell_values, x_axis, y_axis)
    payload = build_fig2_payload(
        title=f"CONVECTION RoPINN {metric.replace('_', ' ').title()}",
        metric_label=metric.replace("_", " ").title(),
        x_axis=x_axis,
        y_axis=y_axis,
        data_matrix=data_matrix,
        notes=f"Parsed from {ropinn_dir} using final log summaries.",
    )
    return payload, x_axis, y_axis, data_matrix


def align_intersection_axes(
    left_x: List[float],
    left_y: List[int],
    right_x: List[float],
    right_y: List[int],
) -> Tuple[List[float], List[int]]:
    x_axis = sorted(set(left_x) & set(right_x))
    y_axis = sorted(set(left_y) & set(right_y))
    return x_axis, y_axis


def remap_matrix(
    data_matrix: List[List[Optional[float]]],
    src_x: List[float],
    src_y: List[int],
    dst_x: List[float],
    dst_y: List[int],
) -> List[List[Optional[float]]]:
    index = {}
    for yi, y in enumerate(src_y):
        for xi, x in enumerate(src_x):
            index[(float(x), int(y))] = data_matrix[yi][xi]

    return [[index.get((float(x), int(y))) for x in dst_x] for y in dst_y]


def build_comparison_payload(
    metric: str,
    left_name: str,
    left_x: List[float],
    left_y: List[int],
    left_matrix: List[List[Optional[float]]],
    right_name: str,
    right_x: List[float],
    right_y: List[int],
    right_matrix: List[List[Optional[float]]],
) -> Dict:
    overlap_x, overlap_y = align_intersection_axes(left_x, left_y, right_x, right_y)
    left_overlap = remap_matrix(left_matrix, left_x, left_y, overlap_x, overlap_y)
    right_overlap = remap_matrix(right_matrix, right_x, right_y, overlap_x, overlap_y)

    diff_matrix: List[List[Optional[float]]] = []
    ratio_matrix: List[List[Optional[float]]] = []
    summary_rows = []

    for yi, y in enumerate(overlap_y):
        diff_row = []
        ratio_row = []
        for xi, x in enumerate(overlap_x):
            left_value = left_overlap[yi][xi]
            right_value = right_overlap[yi][xi]
            if left_value is None or right_value is None:
                diff_row.append(None)
                ratio_row.append(None)
                continue

            diff_value = float(right_value - left_value)
            ratio_value = None if left_value == 0 else float(right_value / left_value)
            diff_row.append(diff_value)
            ratio_row.append(ratio_value)
            summary_rows.append(
                {
                    "beta": float(x),
                    "num_res": int(y),
                    left_name: float(left_value),
                    right_name: float(right_value),
                    "difference": diff_value,
                    "ratio": ratio_value,
                }
            )
        diff_matrix.append(diff_row)
        ratio_matrix.append(ratio_row)

    return {
        "title": f"CONVECTION {left_name.upper()} vs {right_name.upper()} {metric.replace('_', ' ').title()}",
        "metric": metric,
        "x_axis": overlap_x,
        "y_axis": overlap_y,
        f"{left_name}_matrix": to_jsonable_matrix(left_overlap),
        f"{right_name}_matrix": to_jsonable_matrix(right_overlap),
        "difference_matrix": to_jsonable_matrix(diff_matrix),
        "ratio_matrix": to_jsonable_matrix(ratio_matrix),
        "overlap_count": len(summary_rows),
        "comparisons": summary_rows,
        "notes": f"difference = {right_name} - {left_name}; ratio = {right_name} / {left_name}.",
    }


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare convection raw results from NNCG logs and Xiaopeng SOAP outputs.")
    parser.add_argument("--nncg-dir", type=Path, default=DEFAULT_NNCG_DIR)
    parser.add_argument("--xiaopeng-dir", type=Path, default=DEFAULT_XIAOPENG_DIR)
    parser.add_argument("--adam-dir", type=Path, default=DEFAULT_ADAM_DIR)
    parser.add_argument("--ropinn-dir", type=Path, default=DEFAULT_ROPINN_DIR)
    parser.add_argument("--reference-grid", type=Path, default=None)
    parser.add_argument("--metric", default="training_loss", choices=[
        "training_loss",
        "test_error",
        "train_error",
        "hessian_trace",
        "hessian_top_eigenvalue",
    ])
    parser.add_argument("--nncg-phase", default="final", choices=["adam_end", "lbfgs_end", "final"])
    parser.add_argument("--output-dir", type=Path, default=Path("fig2/parsed_comparisons"))
    parser.add_argument("--prefix", default="convection")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ref_x, ref_y = read_reference_axes(args.reference_grid)

    nncg_payload, nncg_x, nncg_y, nncg_matrix = parse_nncg_grid(
        nncg_dir=args.nncg_dir,
        metric=args.metric,
        phase=args.nncg_phase,
        x_axis_hint=ref_x,
        y_axis_hint=ref_y,
    )
    xiaopeng_payload, xiaopeng_x, xiaopeng_y, xiaopeng_matrix = parse_xiaopeng_grid(
        xiaopeng_dir=args.xiaopeng_dir,
        metric=args.metric,
        x_axis_hint=ref_x,
        y_axis_hint=ref_y,
    )
    comparison_payload = build_comparison_payload(
        metric=args.metric,
        left_name="soap",
        left_x=xiaopeng_x,
        left_y=xiaopeng_y,
        left_matrix=xiaopeng_matrix,
        right_name="nncg",
        right_x=nncg_x,
        right_y=nncg_y,
        right_matrix=nncg_matrix,
    )

    ropinn_payload = None
    ropinn_comparison_payload = None
    ropinn_path = None
    ropinn_comparison_path = None
    adam_payload = None
    adam_comparison_payload = None
    adam_nncg_comparison_payload = None
    adam_path = None
    adam_comparison_path = None
    adam_nncg_comparison_path = None
    if args.adam_dir.exists():
        adam_payload, adam_x, adam_y, adam_matrix = parse_xiaopeng_grid(
            xiaopeng_dir=args.adam_dir,
            metric=args.metric,
            x_axis_hint=ref_x,
            y_axis_hint=ref_y,
        )
    if args.ropinn_dir.exists():
        ropinn_payload, ropinn_x, ropinn_y, ropinn_matrix = parse_ropinn_grid(
            ropinn_dir=args.ropinn_dir,
            metric=args.metric,
            x_axis_hint=ref_x,
            y_axis_hint=ref_y,
        )
        if any(value is not None for row in ropinn_matrix for value in row):
            ropinn_comparison_payload = build_comparison_payload(
                metric=args.metric,
                left_name="soap",
                left_x=xiaopeng_x,
                left_y=xiaopeng_y,
                left_matrix=xiaopeng_matrix,
                right_name="ropinn",
                right_x=ropinn_x,
                right_y=ropinn_y,
                right_matrix=ropinn_matrix,
            )
            if adam_payload is not None and any(value is not None for row in adam_matrix for value in row):
                adam_comparison_payload = build_comparison_payload(
                    metric=args.metric,
                    left_name="adam",
                    left_x=adam_x,
                    left_y=adam_y,
                    left_matrix=adam_matrix,
                    right_name="ropinn",
                    right_x=ropinn_x,
                    right_y=ropinn_y,
                    right_matrix=ropinn_matrix,
                )
    if adam_payload is not None and any(value is not None for row in adam_matrix for value in row):
        adam_nncg_comparison_payload = build_comparison_payload(
            metric=args.metric,
            left_name="adam",
            left_x=adam_x,
            left_y=adam_y,
            left_matrix=adam_matrix,
            right_name="nncg",
            right_x=nncg_x,
            right_y=nncg_y,
            right_matrix=nncg_matrix,
        )

    metric_slug = args.metric.replace("/", "_")
    nncg_path = args.output_dir / f"{args.prefix}_nncg_{args.nncg_phase}_{metric_slug}.json"
    xiaopeng_path = args.output_dir / f"{args.prefix}_xiaopeng_{metric_slug}.json"
    comparison_path = args.output_dir / f"{args.prefix}_soap_vs_nncg_{metric_slug}.json"
    if adam_payload is not None:
        adam_path = args.output_dir / f"{args.prefix}_adam_{metric_slug}.json"
    if ropinn_payload is not None:
        ropinn_path = args.output_dir / f"{args.prefix}_ropinn_{metric_slug}.json"
    if ropinn_comparison_payload is not None:
        ropinn_comparison_path = args.output_dir / f"{args.prefix}_soap_vs_ropinn_{metric_slug}.json"
    if adam_comparison_payload is not None:
        adam_comparison_path = args.output_dir / f"{args.prefix}_adam_vs_ropinn_{metric_slug}.json"
    if adam_nncg_comparison_payload is not None:
        adam_nncg_comparison_path = args.output_dir / f"{args.prefix}_adam_vs_nncg_{metric_slug}.json"

    write_json(nncg_path, nncg_payload)
    write_json(xiaopeng_path, xiaopeng_payload)
    write_json(comparison_path, comparison_payload)
    if adam_payload is not None and adam_path is not None:
        write_json(adam_path, adam_payload)
    if ropinn_payload is not None and ropinn_path is not None:
        write_json(ropinn_path, ropinn_payload)
    if ropinn_comparison_payload is not None and ropinn_comparison_path is not None:
        write_json(ropinn_comparison_path, ropinn_comparison_payload)
    if adam_comparison_payload is not None and adam_comparison_path is not None:
        write_json(adam_comparison_path, adam_comparison_payload)
    if adam_nncg_comparison_payload is not None and adam_nncg_comparison_path is not None:
        write_json(adam_nncg_comparison_path, adam_nncg_comparison_payload)

    print(f"Wrote {nncg_path}")
    print(f"Wrote {xiaopeng_path}")
    print(f"Wrote {comparison_path}")
    print(f"Overlap cells: {comparison_payload['overlap_count']}")
    if adam_path is not None:
        print(f"Wrote {adam_path}")
    if ropinn_path is not None:
        print(f"Wrote {ropinn_path}")
    if ropinn_comparison_path is not None and ropinn_comparison_payload is not None:
        print(f"Wrote {ropinn_comparison_path}")
        print(f"SOAP vs RoPINN overlap cells: {ropinn_comparison_payload['overlap_count']}")
    if adam_comparison_path is not None and adam_comparison_payload is not None:
        print(f"Wrote {adam_comparison_path}")
        print(f"Adam vs RoPINN overlap cells: {adam_comparison_payload['overlap_count']}")
    if adam_nncg_comparison_path is not None and adam_nncg_comparison_payload is not None:
        print(f"Wrote {adam_nncg_comparison_path}")
        print(f"Adam vs NNCG overlap cells: {adam_nncg_comparison_payload['overlap_count']}")


if __name__ == "__main__":
    main()
