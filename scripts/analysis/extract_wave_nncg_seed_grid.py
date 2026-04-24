#!/usr/bin/env python3
"""
Extract wave NNCG phase metrics from mixed ENIAC/NERSC logs into fig2-style JSONs.
Merges overlapping configs across sources, preferring successful newer runs.
Outputs LBFGS-end, NNCG-final, and percent-improvement-over-LBFGS grids.
"""

import argparse
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import re
from typing import Dict, List, Optional, Tuple


DEFAULT_BASE_DIR = Path("data/raw_data/NNCG_wave")
DEFAULT_OUTPUT_DIR = Path("fig2/wave")
DEFAULT_C_VALUES = [0.1, 0.5, 1, 2, 3, 4, 5, 6]
DEFAULT_N_COLLOCS = [5, 10, 50, 100, 250, 500, 1000, 2000, 5000, 10000]


def load_parse_results_module():
    module_path = Path(__file__).with_name("parse_results.py")
    spec = importlib.util.spec_from_file_location("parse_results_module", module_path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def parse_float_list(raw: str) -> List[float]:
    values = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        values.append(float(token))
    return values


def parse_int_list(raw: str) -> List[int]:
    values = []
    for token in raw.split(","):
        token = token.strip()
        if not token:
            continue
        values.append(int(token))
    return values


def filename_info(path: Path) -> Optional[Dict]:
    match = re.match(
        r"wave_nncg(?:_run(?P<run>\d+))?_seed(?P<seed>\d+)_c(?P<c>\d+(?:\.\d+)?)_numres(?P<numres>\d+)\.log$",
        path.name,
    )
    if not match:
        return None
    return {
        "seed": int(match.group("seed")),
        "c": float(match.group("c")),
        "num_res": int(match.group("numres")),
        "run": int(match.group("run")) if match.group("run") else 1,
    }


def status_rank(status: Optional[str]) -> int:
    order = {
        "success": 5,
        "nncg_failed": 4,
        "partial": 3,
        "incomplete": 2,
        "error": 1,
    }
    return order.get(status or "", 0)


def source_rank(source_name: str) -> int:
    return {"logs_nersc": 2, "logs_eniac": 1}.get(source_name, 0)


def choose_better(existing: Optional[Dict], candidate: Dict) -> Dict:
    if existing is None:
        return candidate

    existing_key = (
        status_rank(existing.get("status")),
        existing.get("run", 0),
        source_rank(existing.get("source_name", "")),
    )
    candidate_key = (
        status_rank(candidate.get("status")),
        candidate.get("run", 0),
        source_rank(candidate.get("source_name", "")),
    )
    if candidate_key > existing_key:
        return candidate
    return existing


def build_payload(title: str, x_axis: List[float], y_axis: List[int], matrix: List[List[Optional[float]]], data_label: str, notes: str) -> Dict:
    return {
        "title": title,
        "x_axis": x_axis,
        "y_axis": y_axis,
        "data_matrix": matrix,
        "units": {
            "x": "Wave Speed c",
            "y": "Number of Collocation Points",
            "data": data_label,
        },
        "notes": notes,
    }


def metric_from_phase(item: Dict, phase: str, metric: str) -> Optional[float]:
    phase_metrics = item.get("metrics", {}).get(phase, {})
    if not phase_metrics:
        return None
    if metric == "training_loss":
        return phase_metrics.get("total_loss", phase_metrics.get("loss"))
    if metric == "test_error":
        return phase_metrics.get("test_l2re", phase_metrics.get("test_l2"))
    raise ValueError(f"Unsupported metric {metric}")


def percent_improvement(lbfgs_value: Optional[float], nncg_value: Optional[float]) -> Optional[float]:
    if lbfgs_value is None or nncg_value is None:
        return None
    if lbfgs_value == 0:
        return None
    return 100.0 * (lbfgs_value - nncg_value) / lbfgs_value


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract wave NNCG seed grid from ENIAC/NERSC logs.")
    parser.add_argument("--base-dir", type=Path, default=DEFAULT_BASE_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--seed", type=int, default=234)
    parser.add_argument("--c-values", default="0.1,0.5,1,2,3,4,5,6")
    parser.add_argument("--n-collocs", default="5,10,50,100,250,500,1000,2000,5000,10000")
    args = parser.parse_args()

    parse_results = load_parse_results_module()
    c_values = parse_float_list(args.c_values)
    n_collocs = parse_int_list(args.n_collocs)
    chosen: Dict[Tuple[float, int], Dict] = {}

    for source_name in ("logs_eniac", "logs_nersc"):
        source_dir = args.base_dir / source_name
        if not source_dir.exists():
            continue
        for path in sorted(source_dir.glob("*.log")):
            info = filename_info(path)
            if not info or info["seed"] != args.seed:
                continue
            with contextlib.redirect_stdout(io.StringIO()):
                parsed = parse_results.parse_log_file(path)
            candidate = {
                "path": str(path),
                "source_name": source_name,
                "run": info["run"],
                "seed": info["seed"],
                "c": info["c"],
                "num_res": info["num_res"],
                "status": parsed.get("status"),
                "metrics": parsed.get("metrics", {}),
            }
            key = (info["c"], info["num_res"])
            chosen[key] = choose_better(chosen.get(key), candidate)

    lbfgs_train_matrix: List[List[Optional[float]]] = []
    nncg_train_matrix: List[List[Optional[float]]] = []
    train_improvement_matrix: List[List[Optional[float]]] = []
    lbfgs_test_matrix: List[List[Optional[float]]] = []
    nncg_test_matrix: List[List[Optional[float]]] = []
    test_improvement_matrix: List[List[Optional[float]]] = []
    manifest = []

    for n in n_collocs:
        lbfgs_train_row = []
        nncg_train_row = []
        train_improvement_row = []
        lbfgs_test_row = []
        nncg_test_row = []
        test_improvement_row = []
        for c in c_values:
            item = chosen.get((float(c), int(n)))
            manifest.append(
                {
                    "c": float(c),
                    "num_res": int(n),
                    "source": item.get("source_name") if item else None,
                    "run": item.get("run") if item else None,
                    "status": item.get("status") if item else None,
                    "path": item.get("path") if item else None,
                }
            )
            if not item:
                lbfgs_train_row.append(None)
                nncg_train_row.append(None)
                train_improvement_row.append(None)
                lbfgs_test_row.append(None)
                nncg_test_row.append(None)
                test_improvement_row.append(None)
                continue
            lbfgs_train = metric_from_phase(item, "lbfgs_end", "training_loss")
            nncg_train = metric_from_phase(item, "final", "training_loss")
            lbfgs_test = metric_from_phase(item, "lbfgs_end", "test_error")
            nncg_test = metric_from_phase(item, "final", "test_error")

            lbfgs_train_row.append(lbfgs_train)
            nncg_train_row.append(nncg_train)
            train_improvement_row.append(percent_improvement(lbfgs_train, nncg_train))
            lbfgs_test_row.append(lbfgs_test)
            nncg_test_row.append(nncg_test)
            test_improvement_row.append(percent_improvement(lbfgs_test, nncg_test))

        lbfgs_train_matrix.append(lbfgs_train_row)
        nncg_train_matrix.append(nncg_train_row)
        train_improvement_matrix.append(train_improvement_row)
        lbfgs_test_matrix.append(lbfgs_test_row)
        nncg_test_matrix.append(nncg_test_row)
        test_improvement_matrix.append(test_improvement_row)

    args.output_dir.mkdir(parents=True, exist_ok=True)
    lbfgs_train_path = args.output_dir / f"wave_lbfgs_seed{args.seed}_training_loss.json"
    nncg_train_path = args.output_dir / f"wave_nncg_seed{args.seed}_training_loss.json"
    improve_train_path = args.output_dir / f"wave_nncg_improvement_over_lbfgs_seed{args.seed}_training_loss.json"
    lbfgs_test_path = args.output_dir / f"wave_lbfgs_seed{args.seed}_test_error.json"
    nncg_test_path = args.output_dir / f"wave_nncg_seed{args.seed}_test_error.json"
    improve_test_path = args.output_dir / f"wave_nncg_improvement_over_lbfgs_seed{args.seed}_test_error.json"
    manifest_path = args.output_dir / f"wave_nncg_seed{args.seed}_manifest.json"

    lbfgs_train_payload = build_payload(
        title=f"WAVE LBFGS-End Seed {args.seed} Training Loss",
        x_axis=c_values,
        y_axis=n_collocs,
        matrix=lbfgs_train_matrix,
        data_label="Training Loss",
        notes="LBFGS-end phase extracted from merged logs_eniac/logs_nersc runs.",
    )
    nncg_train_payload = build_payload(
        title=f"WAVE NNCG-Final Seed {args.seed} Training Loss",
        x_axis=c_values,
        y_axis=n_collocs,
        matrix=nncg_train_matrix,
        data_label="Training Loss",
        notes="NNCG-final phase extracted from merged logs_eniac/logs_nersc runs. NNCG crashes fall back to LBFGS-end in parse_results.py.",
    )
    improve_train_payload = build_payload(
        title=f"WAVE NNCG Improvement Over LBFGS Seed {args.seed} Training Loss",
        x_axis=c_values,
        y_axis=n_collocs,
        matrix=train_improvement_matrix,
        data_label="Percent Improvement",
        notes="Percent reduction relative to LBFGS-end: 100 * (LBFGS - NNCG) / LBFGS. Positive means NNCG is lower/better.",
    )
    lbfgs_test_payload = build_payload(
        title=f"WAVE LBFGS-End Seed {args.seed} Test Error",
        x_axis=c_values,
        y_axis=n_collocs,
        matrix=lbfgs_test_matrix,
        data_label="Test Error (Relative L2)",
        notes="LBFGS-end phase extracted from merged logs_eniac/logs_nersc runs.",
    )
    nncg_test_payload = build_payload(
        title=f"WAVE NNCG Seed {args.seed} Test Error",
        x_axis=c_values,
        y_axis=n_collocs,
        matrix=nncg_test_matrix,
        data_label="Test Error (Relative L2)",
        notes="NNCG-final phase extracted from merged logs_eniac/logs_nersc runs. NNCG crashes fall back to LBFGS-end in parse_results.py.",
    )
    improve_test_payload = build_payload(
        title=f"WAVE NNCG Improvement Over LBFGS Seed {args.seed} Test Error",
        x_axis=c_values,
        y_axis=n_collocs,
        matrix=test_improvement_matrix,
        data_label="Percent Improvement",
        notes="Percent reduction relative to LBFGS-end: 100 * (LBFGS - NNCG) / LBFGS. Positive means NNCG is lower/better.",
    )

    lbfgs_train_path.write_text(json.dumps(lbfgs_train_payload, indent=2))
    nncg_train_path.write_text(json.dumps(nncg_train_payload, indent=2))
    improve_train_path.write_text(json.dumps(improve_train_payload, indent=2))
    lbfgs_test_path.write_text(json.dumps(lbfgs_test_payload, indent=2))
    nncg_test_path.write_text(json.dumps(nncg_test_payload, indent=2))
    improve_test_path.write_text(json.dumps(improve_test_payload, indent=2))
    manifest_path.write_text(json.dumps({"seed": args.seed, "entries": manifest}, indent=2))

    print(f"Wrote {lbfgs_train_path}")
    print(f"Wrote {nncg_train_path}")
    print(f"Wrote {improve_train_path}")
    print(f"Wrote {lbfgs_test_path}")
    print(f"Wrote {nncg_test_path}")
    print(f"Wrote {improve_test_path}")
    print(f"Wrote {manifest_path}")


if __name__ == "__main__":
    main()
