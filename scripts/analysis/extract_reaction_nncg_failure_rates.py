#!/usr/bin/env python3
"""
Compute reaction NNCG failure rates from parsed multi-seed JSON results.

By default, a run is counted as failed when status == "nncg_failed". The script
also reports a warning-based rate using nncg_failed_steps > 0 for sensitivity.

Outputs:
- full 12x12 failure-rate grid JSON
- compressed 6x6 (2x2 block) failure-rate grid JSON
- compressed 6x6 SVG heatmap
- compressed 6x6 matplotlib heatmap when matplotlib is available
"""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Sequence, Tuple


DEFAULT_INPUT = Path("data/nncg_reaction_3seeds.json")
DEFAULT_OUTPUT_DIR = Path("data/2d_plots/reaction")

try:
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
except ImportError:
    plt = None
    LinearSegmentedColormap = None


def load_rows(path: Path) -> List[Dict]:
    with path.open("r", encoding="utf-8") as handle:
        rows = json.load(handle)
    if not isinstance(rows, list):
        raise ValueError(f"Expected a list of parsed runs in {path}")
    return rows


def format_tick_label(values: Sequence[int]) -> str:
    if len(values) == 1:
        return str(values[0])
    return f"{values[0]}-{values[-1]}"


def unique_sorted(rows: Iterable[Dict], key: str) -> List[int]:
    return sorted({int(row[key]) for row in rows})


def build_group_labels(values: Sequence[int], block_size: int) -> List[List[int]]:
    if len(values) % block_size != 0:
        raise ValueError(
            f"Axis length {len(values)} is not divisible by block size {block_size}"
        )
    return [list(values[i : i + block_size]) for i in range(0, len(values), block_size)]


def build_rate_grid(
    rows: Sequence[Dict],
    x_values: Sequence[int],
    y_values: Sequence[int],
    fail_predicate: Callable[[Dict], bool],
) -> Tuple[List[List[float]], List[List[int]]]:
    grouped = defaultdict(list)
    for row in rows:
        grouped[(int(row["rho"]), int(row["num_res"]))].append(row)

    rates: List[List[float]] = []
    counts: List[List[int]] = []
    for y in y_values:
        rate_row = []
        count_row = []
        for x in x_values:
            cell = grouped[(int(x), int(y))]
            failures = sum(1 for item in cell if fail_predicate(item))
            rate_row.append(failures / len(cell))
            count_row.append(failures)
        rates.append(rate_row)
        counts.append(count_row)
    return rates, counts


def build_compressed_grid(
    rows: Sequence[Dict],
    x_groups: Sequence[Sequence[int]],
    y_groups: Sequence[Sequence[int]],
    fail_predicate: Callable[[Dict], bool],
) -> Tuple[List[List[float]], List[List[int]], List[List[int]]]:
    rates: List[List[float]] = []
    fail_counts: List[List[int]] = []
    totals: List[List[int]] = []
    for y_group in y_groups:
        rate_row = []
        fail_row = []
        total_row = []
        y_set = {int(v) for v in y_group}
        for x_group in x_groups:
            x_set = {int(v) for v in x_group}
            cell = [
                row
                for row in rows
                if int(row["rho"]) in x_set and int(row["num_res"]) in y_set
            ]
            failures = sum(1 for item in cell if fail_predicate(item))
            rate_row.append(failures / len(cell))
            fail_row.append(failures)
            total_row.append(len(cell))
        rates.append(rate_row)
        fail_counts.append(fail_row)
        totals.append(total_row)
    return rates, fail_counts, totals


def mix_color(rate: float) -> str:
    start = (243, 244, 246)
    end = (165, 28, 48)
    rgb = [
        round(start[idx] + rate * (end[idx] - start[idx]))
        for idx in range(3)
    ]
    return "#{:02x}{:02x}{:02x}".format(*rgb)


def render_svg_heatmap(
    matrix: Sequence[Sequence[float]],
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    output_path: Path,
    title: str,
    subtitle: str,
    cell_annotations: Sequence[Sequence[str]],
) -> None:
    cell = 72
    left = 150
    top = 90
    right = 130
    bottom = 100
    width = left + right + cell * len(x_labels)
    height = top + bottom + cell * len(y_labels)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{left}" y="34" font-size="22" font-family="Arial, sans-serif" font-weight="700">{title}</text>',
        f'<text x="{left}" y="58" font-size="12" font-family="Arial, sans-serif" fill="#555">{subtitle}</text>',
    ]

    for row_idx, y_label in enumerate(y_labels):
        y = top + row_idx * cell
        parts.append(
            f'<text x="{left - 12}" y="{y + cell / 2 + 5}" text-anchor="end" '
            f'font-size="12" font-family="Arial, sans-serif">{y_label}</text>'
        )
        for col_idx, x_label in enumerate(x_labels):
            if row_idx == 0:
                x = left + col_idx * cell
                parts.append(
                    f'<text x="{x + cell / 2}" y="{top - 14}" text-anchor="middle" '
                    f'font-size="12" font-family="Arial, sans-serif">{x_label}</text>'
                )

    for row_idx, row in enumerate(matrix):
        for col_idx, rate in enumerate(row):
            x = left + col_idx * cell
            y = top + row_idx * cell
            text_fill = "white" if rate >= 0.55 else "#111"
            parts.append(
                f'<rect x="{x}" y="{y}" width="{cell}" height="{cell}" fill="{mix_color(rate)}" '
                f'stroke="#ffffff" stroke-width="2"/>'
            )
            parts.append(
                f'<text x="{x + cell / 2}" y="{y + 31}" text-anchor="middle" '
                f'font-size="16" font-family="Arial, sans-serif" font-weight="700" fill="{text_fill}">'
                f"{rate:.2f}</text>"
            )
            parts.append(
                f'<text x="{x + cell / 2}" y="{y + 51}" text-anchor="middle" '
                f'font-size="11" font-family="Arial, sans-serif" fill="{text_fill}">'
                f"{cell_annotations[row_idx][col_idx]}</text>"
            )

    parts.append(
        f'<text x="{left + cell * len(x_labels) / 2}" y="{height - 26}" text-anchor="middle" '
        'font-size="13" font-family="Arial, sans-serif">Reaction rate ρ (2-point blocks)</text>'
    )
    parts.append(
        f'<text transform="translate(30 {top + cell * len(y_labels) / 2}) rotate(-90)" '
        'text-anchor="middle" font-size="13" font-family="Arial, sans-serif">Collocation points (2-point blocks)</text>'
    )

    legend_x = left + cell * len(x_labels) + 28
    legend_y = top
    legend_h = cell * len(y_labels)
    steps = 100
    for idx in range(steps):
        frac = idx / (steps - 1)
        y = legend_y + legend_h - (idx + 1) * legend_h / steps
        parts.append(
            f'<rect x="{legend_x}" y="{y}" width="20" height="{legend_h / steps + 0.5}" fill="{mix_color(frac)}" stroke="none"/>'
        )
    for frac, label in ((0.0, "0"), (0.5, "0.5"), (1.0, "1.0")):
        y = legend_y + legend_h - frac * legend_h
        parts.append(
            f'<text x="{legend_x + 28}" y="{y + 4}" font-size="11" font-family="Arial, sans-serif">{label}</text>'
        )
    parts.append(
        f'<text x="{legend_x + 10}" y="{legend_y - 12}" text-anchor="middle" font-size="12" '
        'font-family="Arial, sans-serif">Fail rate</text>'
    )

    parts.append("</svg>")
    output_path.write_text("\n".join(parts), encoding="utf-8")


def round_matrix(matrix: Sequence[Sequence[float]], ndigits: int = 6) -> List[List[float]]:
    return [[round(float(value), ndigits) for value in row] for row in matrix]


def build_payload(
    rows: Sequence[Dict],
    matrix: Sequence[Sequence[float]],
    fail_counts: Sequence[Sequence[int]],
    totals: Sequence[Sequence[int]],
    x_axis: Sequence[str],
    y_axis: Sequence[str],
    failure_definition: str,
    block_size: int,
) -> Dict:
    status_counts = Counter(row.get("status", "unknown") for row in rows)
    return {
        "title": "Reaction NNCG Failure Rate",
        "failure_definition": failure_definition,
        "block_size": block_size,
        "x_axis": list(x_axis),
        "y_axis": list(y_axis),
        "data_matrix": round_matrix(matrix),
        "failure_counts": [list(map(int, row)) for row in fail_counts],
        "total_counts": [list(map(int, row)) for row in totals],
        "status_counts": dict(status_counts),
        "num_runs": len(rows),
    }


def reverse_y_axis(
    matrix: Sequence[Sequence[float]],
    fail_counts: Sequence[Sequence[int]],
    totals: Sequence[Sequence[int]],
    y_axis: Sequence[str],
) -> Tuple[List[List[float]], List[List[int]], List[List[int]], List[str]]:
    return (
        list(reversed([list(row) for row in matrix])),
        list(reversed([list(row) for row in fail_counts])),
        list(reversed([list(row) for row in totals])),
        list(reversed(list(y_axis))),
    )


def render_matplotlib_heatmap(
    matrix: Sequence[Sequence[float]],
    x_labels: Sequence[str],
    y_labels: Sequence[str],
    output_prefix: Path,
    title: str,
    cell_annotations: Sequence[Sequence[str]],
) -> List[Path]:
    if plt is None or LinearSegmentedColormap is None:
        return []

    cmap = LinearSegmentedColormap.from_list(
        "nncg_failure",
        ["#f3f4f6", "#d8aab2", "#bf6472", "#a51c30"],
    )
    fig, ax = plt.subplots(figsize=(7.2, 6.2))
    image = ax.imshow(matrix, cmap=cmap, vmin=0.0, vmax=1.0, aspect="equal")

    ax.set_xticks(range(len(x_labels)))
    ax.set_xticklabels(x_labels, fontsize=11)
    ax.set_yticks(range(len(y_labels)))
    ax.set_yticklabels(y_labels, fontsize=11)
    ax.set_xlabel(r"Reaction rate $\rho$ (2-point blocks)", fontsize=13)
    ax.set_ylabel("Collocation points (2-point blocks)", fontsize=13)
    ax.set_title(title, fontsize=16, pad=12)

    for row_idx, row in enumerate(matrix):
        for col_idx, rate in enumerate(row):
            text_color = "white" if rate >= 0.55 else "#111111"
            ax.text(
                col_idx,
                row_idx - 0.10,
                f"{rate:.2f}",
                ha="center",
                va="center",
                color=text_color,
                fontsize=13,
                fontweight="bold",
            )
            ax.text(
                col_idx,
                row_idx + 0.22,
                cell_annotations[row_idx][col_idx],
                ha="center",
                va="center",
                color=text_color,
                fontsize=9,
            )

    cbar = fig.colorbar(image, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("Failure rate", fontsize=12)
    cbar.ax.tick_params(labelsize=10)

    plt.tight_layout()
    pdf_path = output_prefix.with_suffix(".pdf")
    png_path = output_prefix.with_suffix(".png")
    fig.savefig(pdf_path, bbox_inches="tight")
    fig.savefig(png_path, bbox_inches="tight", dpi=300)
    plt.close(fig)
    return [pdf_path, png_path]


def main() -> None:
    parser = argparse.ArgumentParser(description="Compute reaction NNCG failure-rate grids.")
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--block-size", type=int, default=2)
    args = parser.parse_args()

    rows = load_rows(args.input)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    rhos = unique_sorted(rows, "rho")
    n_collocs = unique_sorted(rows, "num_res")

    status_failure = lambda row: row.get("status") == "nncg_failed"
    warning_failure = lambda row: (row.get("nncg_failed_steps") or 0) > 0

    full_status_rates, full_status_fail_counts = build_rate_grid(
        rows, rhos, n_collocs, status_failure
    )
    full_warning_rates, full_warning_fail_counts = build_rate_grid(
        rows, rhos, n_collocs, warning_failure
    )

    x_groups = build_group_labels(rhos, args.block_size)
    y_groups = build_group_labels(n_collocs, args.block_size)
    compressed_status_rates, compressed_status_fail_counts, compressed_status_totals = (
        build_compressed_grid(rows, x_groups, y_groups, status_failure)
    )
    compressed_warning_rates, compressed_warning_fail_counts, compressed_warning_totals = (
        build_compressed_grid(rows, x_groups, y_groups, warning_failure)
    )

    full_totals = [[3 for _ in rhos] for _ in n_collocs]
    x_labels = [format_tick_label(group) for group in x_groups]
    y_labels = [format_tick_label(group) for group in y_groups]

    full_status_rates, full_status_fail_counts, full_totals, full_y_axis = reverse_y_axis(
        full_status_rates,
        full_status_fail_counts,
        full_totals,
        [str(v) for v in n_collocs],
    )
    full_warning_rates, full_warning_fail_counts, _, _ = reverse_y_axis(
        full_warning_rates,
        full_warning_fail_counts,
        full_totals,
        [str(v) for v in n_collocs],
    )
    (
        compressed_status_rates,
        compressed_status_fail_counts,
        compressed_status_totals,
        y_labels,
    ) = reverse_y_axis(
        compressed_status_rates,
        compressed_status_fail_counts,
        compressed_status_totals,
        y_labels,
    )
    (
        compressed_warning_rates,
        compressed_warning_fail_counts,
        compressed_warning_totals,
        _,
    ) = reverse_y_axis(
        compressed_warning_rates,
        compressed_warning_fail_counts,
        compressed_warning_totals,
        y_labels,
    )

    full_status_path = args.output_dir / "reaction_nncg_failure_rate_full.json"
    full_warning_path = args.output_dir / "reaction_nncg_warning_rate_full.json"
    compressed_status_path = args.output_dir / "reaction_nncg_failure_rate_compressed.json"
    compressed_warning_path = args.output_dir / "reaction_nncg_warning_rate_compressed.json"
    svg_path = args.output_dir / "reaction_nncg_failure_rate_compressed.svg"
    mpl_prefix = args.output_dir / "reaction_nncg_failure_rate_compressed"

    full_status_payload = build_payload(
        rows=rows,
        matrix=full_status_rates,
        fail_counts=full_status_fail_counts,
        totals=full_totals,
        x_axis=[str(v) for v in rhos],
        y_axis=full_y_axis,
        failure_definition='status == "nncg_failed"',
        block_size=1,
    )
    full_warning_payload = build_payload(
        rows=rows,
        matrix=full_warning_rates,
        fail_counts=full_warning_fail_counts,
        totals=full_totals,
        x_axis=[str(v) for v in rhos],
        y_axis=full_y_axis,
        failure_definition="nncg_failed_steps > 0",
        block_size=1,
    )
    compressed_status_payload = build_payload(
        rows=rows,
        matrix=compressed_status_rates,
        fail_counts=compressed_status_fail_counts,
        totals=compressed_status_totals,
        x_axis=x_labels,
        y_axis=y_labels,
        failure_definition='status == "nncg_failed"',
        block_size=args.block_size,
    )
    compressed_warning_payload = build_payload(
        rows=rows,
        matrix=compressed_warning_rates,
        fail_counts=compressed_warning_fail_counts,
        totals=compressed_warning_totals,
        x_axis=x_labels,
        y_axis=y_labels,
        failure_definition="nncg_failed_steps > 0",
        block_size=args.block_size,
    )

    full_status_path.write_text(json.dumps(full_status_payload, indent=2), encoding="utf-8")
    full_warning_path.write_text(json.dumps(full_warning_payload, indent=2), encoding="utf-8")
    compressed_status_path.write_text(
        json.dumps(compressed_status_payload, indent=2), encoding="utf-8"
    )
    compressed_warning_path.write_text(
        json.dumps(compressed_warning_payload, indent=2), encoding="utf-8"
    )

    cell_annotations = [
        [
            f"{fail}/{total}"
            for fail, total in zip(fail_row, total_row)
        ]
        for fail_row, total_row in zip(
            compressed_status_fail_counts, compressed_status_totals
        )
    ]
    render_svg_heatmap(
        matrix=compressed_status_rates,
        x_labels=x_labels,
        y_labels=y_labels,
        output_path=svg_path,
        title="Reaction NNCG Failure Rate",
        subtitle='Failure event: status == "nncg_failed"; labels show failed runs / total runs',
        cell_annotations=cell_annotations,
    )
    mpl_paths = render_matplotlib_heatmap(
        matrix=compressed_status_rates,
        x_labels=x_labels,
        y_labels=y_labels,
        output_prefix=mpl_prefix,
        title="Reaction NNCG Failure Rate",
        cell_annotations=cell_annotations,
    )

    status_failures = sum(1 for row in rows if status_failure(row))
    warning_failures = sum(1 for row in rows if warning_failure(row))

    print(f"Loaded {len(rows)} runs from {args.input}")
    print(f"Status counts: {dict(Counter(row.get('status', 'unknown') for row in rows))}")
    print(
        f'Overall status-based failure rate: {status_failures}/{len(rows)} = '
        f"{status_failures / len(rows):.4f}"
    )
    print(
        f"Overall warning-based rate: {warning_failures}/{len(rows)} = "
        f"{warning_failures / len(rows):.4f}"
    )
    print(f"Saved: {full_status_path}")
    print(f"Saved: {full_warning_path}")
    print(f"Saved: {compressed_status_path}")
    print(f"Saved: {compressed_warning_path}")
    print(f"Saved: {svg_path}")
    for mpl_path in mpl_paths:
        print(f"Saved: {mpl_path}")
    if not mpl_paths:
        print("Matplotlib not available; skipped PDF/PNG heatmap export.")


if __name__ == "__main__":
    main()
