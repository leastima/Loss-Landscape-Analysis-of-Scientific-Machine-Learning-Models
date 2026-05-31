#!/usr/bin/env python3
"""RD phase heatmaps from base_metrics.npy (LBFGS or other --hc subdir)."""

from __future__ import annotations

import argparse
import os
import sys

import matplotlib.pyplot as plt
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)


def cell_dir(root: str, nf: int, rho: float, set_idx: int, hc: str) -> str:
    return os.path.join(
        root,
        "system_reaction_diffusion",
        f"N_f_{nf}",
        f"nu_2.0_rho_{float(rho)}",
        f"set_{set_idx}",
        hc,
    )


def load_metrics(path: str) -> dict | None:
    if not os.path.isfile(path):
        return None
    return np.load(path, allow_pickle=True).item()


def scalar_from_metrics(m: dict, *keys: str) -> float | None:
    d: object = m
    for k in keys:
        if not isinstance(d, dict) or k not in d:
            return None
        d = d[k]
    if isinstance(d, (list, tuple, np.ndarray)):
        if len(d) == 0:
            return None
        d = d[-1]
    return float(d)


def mean_metric(metrics_list: list[dict], *keys: str) -> float:
    vals = [scalar_from_metrics(m, *keys) for m in metrics_list]
    vals = [v for v in vals if v is not None and np.isfinite(v)]
    return float(np.nanmean(vals)) if vals else float("nan")


def build_matrix(
    root: str,
    rho_list: list[float],
    nf_list: list[int],
    set_indices: list[int],
    hc: str,
    train_key: tuple[str, ...],
    hess_key: tuple[str, ...],
) -> tuple[np.ndarray, np.ndarray]:
    M_train = np.full((len(nf_list), len(rho_list)), np.nan)
    M_hess = np.full((len(nf_list), len(rho_list)), np.nan)
    for i, nf in enumerate(nf_list):
        for j, rho in enumerate(rho_list):
            ms = []
            for sid in set_indices:
                p = os.path.join(cell_dir(root, nf, rho, sid, hc), "base_metrics.npy")
                m = load_metrics(p)
                if m is not None:
                    ms.append(m)
            if not ms:
                continue
            M_train[i, j] = mean_metric(ms, *train_key)
            h = mean_metric(ms, *hess_key)
            M_hess[i, j] = np.log(max(h, 1e-20)) if np.isfinite(h) else np.nan
    return M_train, M_hess


def plot_matrix(
    M: np.ndarray,
    rho_list: list[float],
    nf_list: list[int],
    title: str,
    cbar_label: str,
    out_path: str,
    log_scale: bool = False,
) -> None:
    fig, ax = plt.subplots(figsize=(10, 6))
    data = M.copy()
    if log_scale:
        data = np.log10(np.maximum(data, 1e-20))
    im = ax.imshow(data, origin="lower", aspect="auto", cmap="viridis")
    ax.set_xticks(np.arange(len(rho_list)))
    ax.set_xticklabels([str(int(x)) if float(x).is_integer() else str(x) for x in rho_list])
    ax.set_yticks(np.arange(len(nf_list)))
    ax.set_yticklabels([str(x) for x in nf_list])
    ax.set_xlabel(r"$\rho$")
    ax.set_ylabel("Collocation points")
    ax.set_title(title)
    fig.colorbar(im, ax=ax, label=cbar_label)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results_root", type=str, required=True)
    ap.add_argument("--hc", type=str, default="lbfgs")
    ap.add_argument("--rho", type=float, nargs="+", required=True)
    ap.add_argument("--nf", type=int, nargs="+", required=True)
    ap.add_argument("--set_idx", type=int, nargs="+", default=[0, 1, 2])
    ap.add_argument("--out_dir", type=str, default=None)
    ap.add_argument("--run_label", type=str, default="")
    args = ap.parse_args()

    out_dir = args.out_dir or os.path.join(args.results_root, "phase_plot")
    os.makedirs(out_dir, exist_ok=True)
    suffix = f"\n{args.run_label}" if args.run_label else ""

    M_train, M_hess = build_matrix(
        args.results_root,
        list(args.rho),
        list(args.nf),
        list(args.set_idx),
        args.hc,
        ("loss",),
        ("after", "hessian_max_eigenvalue"),
    )
    plot_matrix(
        M_train,
        list(args.rho),
        list(args.nf),
        f"Training Loss (PINN total){suffix}",
        "mean train loss",
        os.path.join(out_dir, "training_loss.png"),
    )
    plot_matrix(
        M_hess,
        list(args.rho),
        list(args.nf),
        f"Log Hessian Eigenvalue (max, after train){suffix}",
        "log10(max Hessian eigenvalue)",
        os.path.join(out_dir, "log_hessian_max_eigenvalue.png"),
    )
    np.savez(
        os.path.join(out_dir, "phase_matrices.npz"),
        training_loss=M_train,
        log_hessian_max_eig=M_hess,
        rho=np.array(args.rho),
        nf=np.array(args.nf),
    )
    print(f"wrote {out_dir}/training_loss.png")
    print(f"wrote {out_dir}/log_hessian_max_eigenvalue.png")


if __name__ == "__main__":
    main()
