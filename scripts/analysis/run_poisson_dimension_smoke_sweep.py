#!/usr/bin/env python3
"""
Prepare or execute Poisson dimension sweeps on the main training path.

This launcher targets run_experiment.py directly and uses the newly added
Poisson support in src/train_utils.py. By default it writes a manifest and a
shell script of commands without executing them. Pass --execute to actually
launch the runs.
"""

import argparse
import csv
import json
import os
import shlex
import subprocess
from pathlib import Path
from typing import Iterable, List, Optional, Tuple


DEFAULT_OUTPUT_DIR = Path("fig2/dimension_transfer_v1")
DEFAULT_SAVE_ROOT = None
DEFAULT_ITERATIONS = 3000
DEFAULT_OPT = "adam_lbfgs"
DEFAULT_DEVICE = "cpu"
DEFAULT_JOBS_PER_GPU = 1
DEFAULT_PYTHON_EXECUTABLE = "python"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Prepare or execute a Poisson dimension smoke sweep.")
    parser.add_argument("--grid-preset", type=str, default="smoke", choices=["smoke", "full"], help="Sweep grid preset.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Directory for manifests and helper files.")
    parser.add_argument("--save-root", type=Path, default=DEFAULT_SAVE_ROOT, help="Root directory passed to run_experiment.py --save_path.")
    parser.add_argument("--optimizer", type=str, default=DEFAULT_OPT, choices=["adam", "lbfgs", "adam_lbfgs", "adam_lbfgs_nncg"], help="Optimizer to use.")
    parser.add_argument("--iterations", type=int, default=DEFAULT_ITERATIONS, help="Training epochs per run.")
    parser.add_argument("--device", type=str, default=DEFAULT_DEVICE, help="Device id passed to run_experiment.py.")
    parser.add_argument("--python-executable", type=str, default=DEFAULT_PYTHON_EXECUTABLE, help="Python interpreter used to launch run_experiment.py.")
    parser.add_argument("--gpu-ids", type=str, nargs="+", default=None, help="GPU ids or scheduler-provided device tokens to assign through CUDA_VISIBLE_DEVICES, for example: 0 1 2 3.")
    parser.add_argument("--jobs-per-gpu", type=int, default=DEFAULT_JOBS_PER_GPU, help="Maximum concurrent runs per listed GPU when --execute is used with --gpu-ids.")
    parser.add_argument("--wandb-project", type=str, default=None, help="W&B project name.")
    parser.add_argument("--set-idx", type=int, default=0, help="Dataset index for reproducibility.")
    parser.add_argument("--seeds", type=int, nargs="+", default=None, help="Initial seeds to sweep.")
    parser.add_argument("--frequency-scales", type=float, nargs="+", default=None, help="Override frequency_scale values.")
    parser.add_argument("--colloc-dim1", type=int, nargs="+", default=None, help="Override dim=1 collocation values.")
    parser.add_argument("--colloc-dim2", type=int, nargs="+", default=None, help="Override dim=2 collocation values.")
    parser.add_argument("--colloc-dim3", type=int, nargs="+", default=None, help="Override dim=3 collocation values.")
    parser.add_argument("--num-shards", type=int, default=1, help="Split the full sweep into this many deterministic shards.")
    parser.add_argument("--shard-index", type=int, default=0, help="Zero-based shard index to run from the full sweep.")
    parser.add_argument("--rerun-completed", action="store_true", help="Re-run tasks whose logs already indicate successful completion.")
    parser.add_argument("--execute", action="store_true", help="Actually launch the runs instead of just writing commands.")
    return parser.parse_args()


def apply_preset_defaults(args: argparse.Namespace) -> None:
    if args.save_root is None:
        args.save_root = Path("poisson_runs") if args.grid_preset == "smoke" else Path("poisson_runs_full")
    if args.wandb_project is None:
        args.wandb_project = "poisson_dimension_smoke" if args.grid_preset == "smoke" else "poisson_dimension_full"
    if args.seeds is None:
        args.seeds = [123, 234] if args.grid_preset == "smoke" else [123, 234, 345]


def write_csv(path: Path, rows: List[dict], fieldnames: List[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def build_smoke_grid():
    return {
        1: [128, 1024],
        2: [512, 4096],
        3: [2048, 16384],
    }


def build_full_grid():
    # Dense enough to expose under-resolved and well-resolved regimes across dimensions.
    # The dim-dependent budgets roughly bracket n_colloc / frequency_scale**dim.
    return {
        1: [16, 32, 64, 128, 256, 512, 1024, 2048, 4096, 8192],
        2: [64, 128, 256, 512, 1024, 2048, 4096, 8192, 16384],
        3: [256, 512, 1024, 2048, 4096, 8192, 16384, 32768],
    }


def get_frequency_scales(args: argparse.Namespace) -> List[float]:
    if args.frequency_scales is not None:
        return sorted(float(value) for value in args.frequency_scales)
    if args.grid_preset == "smoke":
        return [1.0, 4.0]
    return [1.0, 2.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0]


def get_colloc_by_dim(args: argparse.Namespace) -> dict:
    if args.grid_preset == "smoke":
        colloc_by_dim = build_smoke_grid()
    else:
        colloc_by_dim = build_full_grid()
    overrides = {
        1: args.colloc_dim1,
        2: args.colloc_dim2,
        3: args.colloc_dim3,
    }
    for dim, values in overrides.items():
        if values is not None:
            colloc_by_dim[dim] = sorted(int(value) for value in values)
    return colloc_by_dim


def optimizer_params(opt_name: str):
    if opt_name == "adam":
        return {"lr": 1e-3}
    if opt_name == "lbfgs":
        return {"history_size": 100}
    if opt_name == "adam_lbfgs":
        return {"switch_epochs": 1000, "adam_lr": 1e-3, "lbfgs_history_size": 100}
    if opt_name == "adam_lbfgs_nncg":
        return {
            "switch_epochs": 1000,
            "switch_epoch_lbfgs": 2000,
            "switch_epoch_nncg": 2600,
            "adam_lr": 1e-3,
            "lbfgs_history_size": 100,
            "precond_update_freq": 20,
            "nncg_rank": 20,
            "nncg_mu": 1e-3,
        }
    raise ValueError(f"Unsupported optimizer {opt_name}")


def normalize_gpu_ids(gpu_ids: Optional[Iterable[str]]) -> List[str]:
    if gpu_ids is None:
        return []
    return [str(gpu_id).strip() for gpu_id in gpu_ids if str(gpu_id).strip()]


def discover_gpu_ids(args: argparse.Namespace) -> List[str]:
    explicit_gpu_ids = normalize_gpu_ids(args.gpu_ids)
    if explicit_gpu_ids:
        return explicit_gpu_ids

    visible_devices = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if not visible_devices:
        return []

    return [token.strip() for token in visible_devices.split(",") if token.strip()]


def with_gpu_assignment(argv: List[str], assigned_gpu: Optional[str]) -> Tuple[List[str], str]:
    cmd = list(argv)
    prefix = ""

    if assigned_gpu is not None:
        device_arg_index = cmd.index("--device") + 1
        cmd[device_arg_index] = "0"
        prefix = f"CUDA_VISIBLE_DEVICES={shlex.quote(assigned_gpu)} "

    return cmd, prefix


def render_command(argv: List[str], assigned_gpu: Optional[str] = None) -> str:
    cmd, prefix = with_gpu_assignment(argv, assigned_gpu)
    return prefix + " ".join(shlex.quote(part) for part in cmd)


def build_commands(args: argparse.Namespace) -> List[dict]:
    frequency_scales = get_frequency_scales(args)
    colloc_by_dim = get_colloc_by_dim(args)
    commands: List[dict] = []
    run_experiment = Path("run_experiment.py")

    for dim, colloc_levels in colloc_by_dim.items():
        for frequency_scale in frequency_scales:
            for num_colloc in colloc_levels:
                for seed in args.seeds:
                    pde_params = {
                        "dim": dim,
                        "frequency_scale": frequency_scale,
                        "domain_length": 1.0,
                        "num_boundary": max(256, num_colloc // 4),
                        "num_test": min(max(4096, 4 * num_colloc), 32768),
                    }
                    run_name = (
                        f"poisson_d{dim}_freq{str(frequency_scale).replace('.', 'p')}"
                        f"_n{num_colloc}_{args.optimizer}_seed{seed}"
                    )
                    result_dir = (
                        args.save_root
                        / "system_poisson"
                        / f"N_f_{num_colloc}"
                        / f"dim_{dim}_freq_{frequency_scale}_len_1.0"
                        / f"set_{args.set_idx}"
                        / "none"
                        / f"seed_{seed}"
                    )
                    stdout_log = result_dir / "stdout.log"
                    stderr_log = result_dir / "stderr.log"
                    cmd = [
                        args.python_executable,
                        str(run_experiment),
                        "--initial_seed",
                        str(seed),
                        "--pde",
                        "poisson",
                        "--pde_params",
                        json.dumps(pde_params),
                        "--opt",
                        args.optimizer,
                        "--opt_params",
                        json.dumps(optimizer_params(args.optimizer)),
                        "--num_layers",
                        "4",
                        "--num_neurons",
                        "100",
                        "--loss",
                        "mse",
                        "--num_x",
                        "257",
                        "--num_t",
                        "101",
                        "--num_res",
                        str(num_colloc),
                        "--epochs",
                        str(args.iterations),
                        "--wandb_project",
                        args.wandb_project,
                        "--new_data",
                        "--set_idx",
                        str(args.set_idx),
                        "--device",
                        args.device,
                        "--save_path",
                        str(args.save_root),
                    ]
                    commands.append(
                        {
                            "global_task_index": len(commands),
                            "priority_stage": "stage_3d_last" if dim == 3 else "stage_1d2d_first",
                            "dimension": dim,
                            "frequency_scale": frequency_scale,
                            "num_colloc": num_colloc,
                            "optimizer": args.optimizer,
                            "iterations": args.iterations,
                            "seed": seed,
                            "run_name": run_name,
                            "result_dir": str(result_dir),
                            "stdout_log": str(stdout_log),
                            "stderr_log": str(stderr_log),
                            "pde_params": json.dumps(pde_params, sort_keys=True),
                            "opt_params": json.dumps(optimizer_params(args.optimizer), sort_keys=True),
                            "command": " ".join(shlex.quote(part) for part in cmd),
                            "argv": cmd,
                        }
                    )
    commands.sort(
        key=lambda item: (
            1 if int(item["dimension"]) == 3 else 0,
            int(item["dimension"]),
            float(item["frequency_scale"]),
            int(item["num_colloc"]),
            int(item["seed"]),
        )
    )
    for reordered_index, item in enumerate(commands):
        item["global_task_index"] = reordered_index
    return commands


def validate_python_environment(python_executable: str) -> None:
    check_cmd = [
        python_executable,
        "-c",
        "import sys; import torch; print(sys.executable); print(torch.__version__)",
    ]
    result = subprocess.run(check_cmd, capture_output=True, text=True)
    if result.returncode != 0:
        stderr = result.stderr.strip() or result.stdout.strip() or "Unknown error"
        raise RuntimeError(
            "Python environment preflight failed for "
            f"{python_executable!r}. Expected a PyTorch-capable interpreter, but got:\n{stderr}"
        )

    stdout_lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    if stdout_lines:
        print(f"Using training interpreter: {stdout_lines[0]}")
    if len(stdout_lines) > 1:
        print(f"Detected torch version: {stdout_lines[1]}")


def validate_shard_args(args: argparse.Namespace) -> None:
    if args.num_shards < 1:
        raise ValueError("--num-shards must be at least 1.")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError("--shard-index must be between 0 and --num-shards - 1.")


def select_shard(commands: List[dict], args: argparse.Namespace) -> Tuple[List[dict], int]:
    total_commands = len(commands)
    if args.num_shards == 1:
        selected = list(commands)
    else:
        selected = [
            item for index, item in enumerate(commands)
            if index % args.num_shards == args.shard_index
        ]

    for shard_task_index, item in enumerate(selected):
        item["task_index"] = shard_task_index

    return selected, total_commands


def log_contains_success_marker(path: Path) -> bool:
    if not path.exists():
        return False

    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if "Training loss:" in line:
                    return True
    except OSError:
        return False

    return False


def log_contains_failure_marker(path: Path) -> bool:
    if not path.exists():
        return False

    failure_markers = ("Traceback", "RuntimeError", "CUDA out of memory", "ModuleNotFoundError")
    try:
        with path.open("r", encoding="utf-8") as handle:
            for line in handle:
                if any(marker in line for marker in failure_markers):
                    return True
    except OSError:
        return False

    return False


def classify_command_status(item: dict) -> str:
    stdout_log = Path(item["stdout_log"])
    stderr_log = Path(item["stderr_log"])

    if log_contains_success_marker(stdout_log):
        return "completed"
    if log_contains_failure_marker(stderr_log):
        return "failed"
    if stdout_log.exists() or stderr_log.exists():
        return "partial"
    return "planned"


def split_commands_by_status(commands: List[dict], rerun_completed: bool) -> Tuple[List[dict], List[dict], List[dict]]:
    runnable: List[dict] = []
    completed: List[dict] = []
    incomplete: List[dict] = []

    for item in commands:
        status = classify_command_status(item)
        item["status"] = status
        if status == "completed":
            completed.append(item)
            if rerun_completed:
                runnable.append(item)
        else:
            incomplete.append(item)
            runnable.append(item)

    return runnable, completed, incomplete


def write_command_script(path: Path, commands: List[dict], gpu_ids: List[str], jobs_per_gpu: int) -> None:
    lines = ["#!/usr/bin/env bash", "set -euo pipefail", ""]

    if gpu_ids:
        total_slots = max(1, len(gpu_ids) * max(1, jobs_per_gpu))
        gpu_literal = " ".join(shlex.quote(gpu_id) for gpu_id in gpu_ids)
        lines.extend(
            [
                f"gpu_ids=({gpu_literal})",
                f"max_running={total_slots}",
                "pids=()",
                "gpu_index=0",
                "",
                "wait_for_slot() {",
                "  while [[ ${#pids[@]} -ge $max_running ]]; do",
                "    wait -n",
                "    live_pids=()",
                "    for pid in \"${pids[@]}\"; do",
                "      if kill -0 \"$pid\" 2>/dev/null; then",
                "        live_pids+=(\"$pid\")",
                "      fi",
                "    done",
                "    pids=(\"${live_pids[@]}\")",
                "  done",
                "}",
                "",
            ]
        )
        for item in commands:
            result_dir = shlex.quote(item["result_dir"])
            stdout_log = shlex.quote(item["stdout_log"])
            stderr_log = shlex.quote(item["stderr_log"])
            lines.extend(
                [
                    f"if grep -q 'Training loss:' {stdout_log} 2>/dev/null; then",
                    f"  echo \"Skipping completed {item['run_name']}\"",
                    "  continue",
                    "fi",
                    "gpu=${gpu_ids[$gpu_index]}",
                    "wait_for_slot",
                    f"mkdir -p {result_dir}",
                    f"{render_command(item['argv'], '__GPU__').replace('__GPU__', '${gpu}')} > {stdout_log} 2> {stderr_log} &",
                    "pids+=(\"$!\")",
                    "gpu_index=$(((gpu_index + 1) % ${#gpu_ids[@]}))",
                    "",
                ]
            )
        lines.append("wait")
    else:
        for item in commands:
            result_dir = shlex.quote(item["result_dir"])
            stdout_log = shlex.quote(item["stdout_log"])
            stderr_log = shlex.quote(item["stderr_log"])
            lines.append(f"mkdir -p {result_dir}")
            lines.append(f"{item['command']} > {stdout_log} 2> {stderr_log}")

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def wait_for_slot(processes: List[subprocess.Popen], max_running: int) -> List[subprocess.Popen]:
    active = [proc for proc in processes if proc.poll() is None]
    while len(active) >= max_running:
        finished = active[0]
        return_code = finished.wait()
        if return_code != 0:
            raise subprocess.CalledProcessError(return_code, finished.args)
        active = [proc for proc in active if proc.poll() is None]
    return active


def main() -> None:
    args = parse_args()
    apply_preset_defaults(args)
    validate_shard_args(args)
    if args.execute:
        validate_python_environment(args.python_executable)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    args.save_root.mkdir(parents=True, exist_ok=True)
    gpu_ids = discover_gpu_ids(args)

    all_commands = build_commands(args)
    commands, total_commands = select_shard(all_commands, args)
    manifest_path = args.output_dir / f"poisson_dimension_{args.grid_preset}_manifest_v1.csv"
    command_script_path = args.output_dir / f"run_poisson_dimension_{args.grid_preset}_v1.sh"
    runnable_commands, completed_commands, incomplete_commands = split_commands_by_status(commands, args.rerun_completed)
    manifest_rows = [
        {
            "pde_family": "poisson",
            "grid_preset": args.grid_preset,
            "runner": "run_experiment.py",
            "param_name": "frequency_scale",
            "global_task_index": item["global_task_index"],
            "shard_task_index": item["task_index"],
            "num_shards": args.num_shards,
            "shard_index": args.shard_index,
            "total_tasks_full_sweep": total_commands,
            "tasks_in_this_shard": len(commands),
            "dimension": item["dimension"],
            "priority_stage": item["priority_stage"],
            "param_value": item["frequency_scale"],
            "num_colloc": item["num_colloc"],
            "optimizer": item["optimizer"],
            "iterations": item["iterations"],
            "seed": item["seed"],
            "pde_params": item["pde_params"],
            "opt_params": item["opt_params"],
            "run_name": item["run_name"],
            "result_dir": item["result_dir"],
            "stdout_log": item["stdout_log"],
            "stderr_log": item["stderr_log"],
            "command": render_command(item["argv"]),
            "launch_mode": "cuda_visible_devices" if gpu_ids else "direct_device",
            "status": item.get("status", "planned"),
        }
        for item in commands
    ]
    write_csv(
        manifest_path,
        manifest_rows,
        fieldnames=[
            "pde_family",
            "grid_preset",
            "runner",
            "param_name",
            "global_task_index",
            "shard_task_index",
            "num_shards",
            "shard_index",
            "total_tasks_full_sweep",
            "tasks_in_this_shard",
            "dimension",
            "priority_stage",
            "param_value",
            "num_colloc",
            "optimizer",
            "iterations",
            "seed",
            "pde_params",
            "opt_params",
            "run_name",
            "result_dir",
            "stdout_log",
            "stderr_log",
            "command",
            "launch_mode",
            "status",
        ],
    )
    write_command_script(command_script_path, runnable_commands, gpu_ids, args.jobs_per_gpu)

    print(f"Wrote {manifest_path}")
    print(f"Wrote {command_script_path}")
    print(
        f"Selected shard {args.shard_index + 1}/{args.num_shards}: "
        f"{len(commands)} of {total_commands} total runs."
    )
    print(
        f"Grid preset={args.grid_preset}, save_root={args.save_root}, "
        f"seeds={args.seeds}, frequency_scales={get_frequency_scales(args)}."
    )
    print(
        f"Run status: {len(completed_commands)} completed, "
        f"{len(incomplete_commands)} pending/partial/failed, "
        f"{len(runnable_commands)} scheduled this invocation."
    )

    if not args.execute:
        print("Dry run only. Pass --execute to launch the smoke sweep.")
        return

    if not runnable_commands:
        print("No runnable tasks remain for this shard.")
        return

    if gpu_ids:
        max_running = max(1, len(gpu_ids) * max(1, args.jobs_per_gpu))
        processes: List[subprocess.Popen] = []
        for index, item in enumerate(runnable_commands):
            assigned_gpu = gpu_ids[index % len(gpu_ids)]
            processes = wait_for_slot(processes, max_running)

            cmd, _ = with_gpu_assignment(item["argv"], assigned_gpu)
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = assigned_gpu
            Path(item["result_dir"]).mkdir(parents=True, exist_ok=True)
            print(f"Running {item['run_name']} on CUDA_VISIBLE_DEVICES={assigned_gpu} as local device 0")
            stdout_handle = open(item["stdout_log"], "w", encoding="utf-8")
            stderr_handle = open(item["stderr_log"], "w", encoding="utf-8")
            proc = subprocess.Popen(cmd, env=env, stdout=stdout_handle, stderr=stderr_handle)
            stdout_handle.close()
            stderr_handle.close()
            processes.append(proc)

        for proc in processes:
            return_code = proc.wait()
            if return_code != 0:
                raise subprocess.CalledProcessError(return_code, proc.args)
    else:
        for item in runnable_commands:
            Path(item["result_dir"]).mkdir(parents=True, exist_ok=True)
            print(f"Running {item['run_name']}")
            with open(item["stdout_log"], "w", encoding="utf-8") as stdout_handle, open(item["stderr_log"], "w", encoding="utf-8") as stderr_handle:
                subprocess.run(item["argv"], check=True, stdout=stdout_handle, stderr=stderr_handle)


if __name__ == "__main__":
    main()
