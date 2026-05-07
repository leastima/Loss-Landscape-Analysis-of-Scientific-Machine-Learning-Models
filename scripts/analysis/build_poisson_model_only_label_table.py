#!/usr/bin/env python3
"""Build same-config best/worst labels for Poisson model-only diagnostics."""

from __future__ import annotations

import argparse
import math
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any, Dict, List, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.poisson_model_diagnostics_lib import load_inventory_csv, safe_log10, write_csv, write_json


DEFAULT_OUTPUT_DIR = Path("fig2/model_diagnostics_poisson_v2")
DEFAULT_INVENTORY_CSV = DEFAULT_OUTPUT_DIR / "poisson_model_inventory_v1.csv"
DEFAULT_GAP_THRESHOLD_DEX = 0.20


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inventory-csv", type=Path, default=DEFAULT_INVENTORY_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--gap-threshold-dex", type=float, default=DEFAULT_GAP_THRESHOLD_DEX)
    return parser.parse_args()


def round_float(value: float, digits: int = 6) -> float:
    return float(round(float(value), digits))


def classify_config_rows(
    group_rows: Sequence[Dict[str, Any]],
    *,
    gap_threshold_dex: float,
) -> List[Dict[str, Any]]:
    ordered = sorted(group_rows, key=lambda row: (float(row["test_error"]), int(row["seed"])))
    best = ordered[0]
    worst = ordered[-1]
    best_log = safe_log10(best["test_error"])
    worst_log = safe_log10(worst["test_error"])
    gap_dex = worst_log - best_log

    if gap_dex < gap_threshold_dex:
        config_status = "near_tie_excluded"
        labels = {int(row["seed"]): "near_tie_excluded" for row in ordered}
        exclusion_reason = "within_config_gap_below_threshold"
        clear_flag = 0
    else:
        config_status = "clear_best_worst"
        labels = {int(row["seed"]): "middle_excluded" for row in ordered}
        labels[int(best["seed"])] = "within_config_best"
        labels[int(worst["seed"])] = "within_config_worst"
        exclusion_reason = ""
        clear_flag = 1

    enriched: List[Dict[str, Any]] = []
    for rank, row in enumerate(ordered):
        out = dict(row)
        within_label = labels[int(row["seed"])]
        if within_label == "within_config_best":
            binary_label = "within_config_best"
        elif within_label == "within_config_worst":
            binary_label = "within_config_worst"
        else:
            binary_label = ""
        if within_label in {"middle_excluded", "near_tie_excluded"}:
            row_exclusion = exclusion_reason or within_label
        else:
            row_exclusion = ""
        out.update(
            {
                "within_config_rank": int(rank),
                "within_config_rank_from_best": int(rank),
                "within_config_rank_from_worst": int(len(ordered) - 1 - rank),
                "within_config_label": within_label,
                "within_config_binary_label": binary_label,
                "within_config_status": config_status,
                "within_config_clear_flag": int(clear_flag),
                "within_config_gap_threshold_dex": float(gap_threshold_dex),
                "within_config_gap_dex": float(gap_dex),
                "within_config_best_seed": int(best["seed"]),
                "within_config_worst_seed": int(worst["seed"]),
                "within_config_best_test_error": float(best["test_error"]),
                "within_config_worst_test_error": float(worst["test_error"]),
                "within_config_best_log10_test_error": float(best_log),
                "within_config_worst_log10_test_error": float(worst_log),
                "within_config_relative_error_ratio": float(
                    float(worst["test_error"]) / max(float(best["test_error"]), 1e-30)
                ),
                "within_config_mean_log10_test_error": float(
                    sum(safe_log10(item["test_error"]) for item in ordered) / len(ordered)
                ),
                "within_config_exclusion_reason": row_exclusion,
            }
        )
        enriched.append(out)
    return enriched


def build_label_rows(rows: Sequence[Dict[str, Any]], *, gap_threshold_dex: float) -> List[Dict[str, Any]]:
    by_config: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_config[str(row["config_id"])].append(row)

    labeled_rows: List[Dict[str, Any]] = []
    for config_id, group_rows in sorted(by_config.items()):
        labeled_rows.extend(classify_config_rows(group_rows, gap_threshold_dex=gap_threshold_dex))
    labeled_rows.sort(key=lambda row: (str(row["config_id"]), int(row["seed"])))
    return labeled_rows


def summary_payload(rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    by_config: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_config[str(row["config_id"])].append(row)

    config_rows = [group[0] for group in by_config.values()]
    clear_configs = [row for row in config_rows if int(row["within_config_clear_flag"]) == 1]
    near_tie_configs = [row for row in config_rows if str(row["within_config_status"]) == "near_tie_excluded"]
    binary_rows = [row for row in rows if str(row["within_config_binary_label"]) in {"within_config_best", "within_config_worst"}]

    gaps = sorted(float(row["within_config_gap_dex"]) for row in config_rows)
    quantiles: Dict[str, float] = {}
    if gaps:
        for q in [0.0, 0.25, 0.5, 0.75, 0.9, 0.95, 1.0]:
            idx = min(len(gaps) - 1, int(q * (len(gaps) - 1)))
            quantiles[str(q)] = round_float(gaps[idx], 6)

    return {
        "row_count": len(rows),
        "config_count": len(config_rows),
        "clear_config_count": len(clear_configs),
        "near_tie_config_count": len(near_tie_configs),
        "binary_row_count": len(binary_rows),
        "expected_binary_row_count": 2 * len(clear_configs),
        "label_counts_rows": dict(sorted(Counter(str(row["within_config_label"]) for row in rows).items())),
        "label_counts_configs": dict(sorted(Counter(str(row["within_config_status"]) for row in config_rows).items())),
        "binary_label_counts": dict(sorted(Counter(str(row["within_config_binary_label"]) for row in binary_rows).items())),
        "clear_config_counts_by_dimension": dict(
            sorted(Counter(int(row["dimension"]) for row in clear_configs).items())
        ),
        "near_tie_config_counts_by_dimension": dict(
            sorted(Counter(int(row["dimension"]) for row in near_tie_configs).items())
        ),
        "within_config_gap_dex_quantiles": quantiles,
    }


def config_summary_rows(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_config: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_config[str(row["config_id"])].append(row)
    summaries: List[Dict[str, Any]] = []
    for config_id, group_rows in sorted(by_config.items()):
        rep = group_rows[0]
        summaries.append(
            {
                "config_id": config_id,
                "dimension": int(rep["dimension"]),
                "frequency_scale": float(rep["frequency_scale"]),
                "num_colloc": int(rep["num_colloc"]),
                "within_config_status": str(rep["within_config_status"]),
                "within_config_clear_flag": int(rep["within_config_clear_flag"]),
                "within_config_gap_dex": float(rep["within_config_gap_dex"]),
                "within_config_best_seed": int(rep["within_config_best_seed"]),
                "within_config_worst_seed": int(rep["within_config_worst_seed"]),
                "within_config_best_test_error": float(rep["within_config_best_test_error"]),
                "within_config_worst_test_error": float(rep["within_config_worst_test_error"]),
                "within_config_relative_error_ratio": float(rep["within_config_relative_error_ratio"]),
                "log_frequency_scale": float(rep["log_frequency_scale"]),
                "log_num_colloc": float(rep["log_num_colloc"]),
                "effective_resolution_gap": float(rep["effective_resolution_gap"]),
            }
        )
    return summaries


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    inventory_rows = load_inventory_csv(args.inventory_csv)
    label_rows = build_label_rows(inventory_rows, gap_threshold_dex=args.gap_threshold_dex)
    summary = summary_payload(label_rows)
    config_rows = config_summary_rows(label_rows)

    label_csv = args.output_dir / "poisson_model_only_label_table_v2.csv"
    label_json = args.output_dir / "poisson_model_only_label_table_v2.json"
    summary_json = args.output_dir / "poisson_model_only_label_summary_v2.json"
    config_csv = args.output_dir / "poisson_model_only_config_summary_v2.csv"

    fieldnames = list(label_rows[0].keys()) if label_rows else []
    config_fieldnames = list(config_rows[0].keys()) if config_rows else []
    write_csv(label_csv, label_rows, fieldnames)
    write_json(label_json, label_rows)
    write_json(summary_json, summary)
    write_csv(config_csv, config_rows, config_fieldnames)

    print(f"Wrote {label_csv}")
    print(f"Wrote {label_json}")
    print(f"Wrote {summary_json}")
    print(f"Wrote {config_csv}")
    print(
        "Configs:",
        summary["config_count"],
        "clear:",
        summary["clear_config_count"],
        "near_tie:",
        summary["near_tie_config_count"],
    )


if __name__ == "__main__":
    main()
