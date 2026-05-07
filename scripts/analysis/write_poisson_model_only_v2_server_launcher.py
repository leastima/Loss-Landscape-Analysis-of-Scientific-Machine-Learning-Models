#!/usr/bin/env python3
"""Write a server-side launcher for Poisson model-only diagnostics V2."""

from __future__ import annotations

import argparse
import json
import shlex
import sys
from pathlib import Path
from typing import List

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))


DEFAULT_OUTPUT_DIR = Path("fig2/model_diagnostics_poisson_v2")
DEFAULT_INPUT_ROOTS = [Path("poisson_runs_full_shard0"), Path("poisson_runs_full_shard1")]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--input-root",
        type=Path,
        action="append",
        default=None,
        help="Poisson run root. Can be passed multiple times. Defaults to both full shards.",
    )
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument(
        "--python-command",
        type=str,
        default="conda run -n eniac python",
        help="Python command prefix to use on server.",
    )
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--probe-points", type=int, default=4096)
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument("--run-mc", action="store_true", help="Include the MC case-study step.")
    parser.add_argument("--launcher-name", type=str, default="run_poisson_model_only_v2_server.sh")
    return parser.parse_args()


def quote(path: Path) -> str:
    return shlex.quote(path.as_posix())


def build_commands(args: argparse.Namespace, input_roots: List[Path]) -> List[dict]:
    output_dir = args.output_dir
    inventory_csv = output_dir / "poisson_model_inventory_v1.csv"
    label_csv = output_dir / "poisson_model_only_label_table_v2.csv"
    py = args.python_command
    commands = [
        {
            "name": "01_build_inventory",
            "command": " ".join(
                [py, "scripts/analysis/build_poisson_model_inventory.py"]
                + [f"--input-root {quote(root)}" for root in input_roots]
                + [f"--output-dir {quote(output_dir)}"]
            ),
        },
        {
            "name": "02_build_model_only_labels",
            "command": " ".join(
                [
                    py,
                    "scripts/analysis/build_poisson_model_only_label_table.py",
                    f"--inventory-csv {quote(inventory_csv)}",
                    f"--output-dir {quote(output_dir)}",
                ]
            ),
        },
        {
            "name": "03_run_model_only_diagnostics",
            "command": " ".join(
                [
                    py,
                    "scripts/analysis/run_poisson_model_only_diagnostics.py",
                    f"--label-table-csv {quote(label_csv)}",
                    f"--output-dir {quote(output_dir)}",
                    f"--device {shlex.quote(args.device)}",
                    f"--probe-points {args.probe_points}",
                    f"--permutation-repeats {args.permutation_repeats}",
                ]
            ),
        },
    ]
    if args.run_mc:
        commands.append(
            {
                "name": "04_run_model_only_mc_case_studies",
                "command": " ".join(
                    [
                        py,
                        "scripts/analysis/run_poisson_model_only_mc_case_studies.py",
                        f"--label-table-csv {quote(label_csv)}",
                        f"--output-dir {quote(output_dir)}",
                        f"--device {shlex.quote(args.device)}",
                    ]
                ),
            }
        )
    return commands


def write_launcher(path: Path, commands: List[dict], output_dir: Path) -> None:
    logs_dir = output_dir / "logs"
    lines = [
        "#!/usr/bin/env bash",
        "set -euo pipefail",
        "",
        f"mkdir -p {shlex.quote(logs_dir.as_posix())}",
        "",
    ]
    for item in commands:
        stdout = logs_dir / f"{item['name']}.stdout.log"
        stderr = logs_dir / f"{item['name']}.stderr.log"
        lines.extend(
            [
                f"echo '[run] {item['name']}'",
                f"{item['command']} > {shlex.quote(stdout.as_posix())} 2> {shlex.quote(stderr.as_posix())}",
                "",
            ]
        )
    path.write_text("\n".join(lines), encoding="utf-8")


def write_readme(path: Path, commands: List[dict], output_dir: Path) -> None:
    lines = [
        "# Poisson Model-Only Diagnostics V2 Server Run",
        "",
        f"- Output dir: `{output_dir.as_posix()}`",
        "- Run the generated shell script from repo root on the server.",
        "- Stdout/stderr for each heavy step land in `output_dir/logs/`.",
        "- The diagnostics step is the main heavy job; MC is optional and slower.",
        "",
        "## Steps",
    ]
    for item in commands:
        lines.append(f"- `{item['name']}`: `{item['command']}`")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    input_roots = args.input_root if args.input_root is not None else DEFAULT_INPUT_ROOTS
    args.output_dir.mkdir(parents=True, exist_ok=True)

    commands = build_commands(args, input_roots)
    launcher_path = args.output_dir / args.launcher_name
    manifest_path = args.output_dir / "poisson_model_only_server_manifest_v2.json"
    readme_path = args.output_dir / "poisson_model_only_server_readme_v2.md"

    write_launcher(launcher_path, commands, args.output_dir)
    write_readme(readme_path, commands, args.output_dir)
    manifest = {
        "output_dir": args.output_dir.as_posix(),
        "python_command": args.python_command,
        "device": args.device,
        "probe_points": args.probe_points,
        "permutation_repeats": args.permutation_repeats,
        "run_mc": bool(args.run_mc),
        "input_roots": [root.as_posix() for root in input_roots],
        "commands": commands,
        "launcher_script": launcher_path.as_posix(),
        "readme": readme_path.as_posix(),
    }
    manifest_path.write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    print(f"Wrote {launcher_path}")
    print(f"Wrote {manifest_path}")
    print(f"Wrote {readme_path}")


if __name__ == "__main__":
    main()
