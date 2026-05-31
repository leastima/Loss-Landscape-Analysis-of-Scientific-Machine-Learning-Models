#!/usr/bin/env python3
"""Phase heatmaps for RoPINN convection JSON exports (beta × num_res)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from plot_boundary_utils import truncated_cmap  # noqa: E402


def _load_matrix(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    with path.open() as f:
        payload = json.load(f)
    x = np.asarray(payload["x_axis"], dtype=float)
    y = np.asarray(payload["y_axis"], dtype=float)
    mat = np.asarray(payload["data_matrix"], dtype=float)
    title = payload.get("title", path.stem)
    if mat.shape != (len(y), len(x)):
        raise ValueError(f"{path}: matrix shape {mat.shape} != ({len(y)}, {len(x)})")
    return x, y, mat, title


def _plot_panel(
    ax,
    x: np.ndarray,
    y: np.ndarray,
    mat: np.ndarray,
    *,
    title: str,
    cbar_label: str,
    log_scale: bool,
):
    x_plot = np.arange(len(x), dtype=float)
    y_plot = np.arange(len(y), dtype=float)

    finite = mat[np.isfinite(mat) & (mat > 0)]
    if log_scale and finite.size:
        vmin = float(np.nanmin(finite))
        vmax = float(np.nanmax(finite))
        norm = LogNorm(vmin=max(vmin, 1e-12), vmax=max(vmax, vmin * 10))
        cmap = truncated_cmap("viridis_r", minval=0.05, maxval=0.95)
        pcm = ax.imshow(
            mat,
            origin="lower",
            aspect="equal",
            cmap=cmap,
            norm=norm,
            extent=(-0.5, len(x) - 0.5, -0.5, len(y) - 0.5),
        )
    else:
        vmin = float(np.nanmin(mat)) if np.isfinite(mat).any() else None
        vmax = float(np.nanmax(mat)) if np.isfinite(mat).any() else None
        cmap = truncated_cmap("viridis_r", minval=0.05, maxval=0.95)
        pcm = ax.imshow(
            mat,
            origin="lower",
            aspect="equal",
            cmap=cmap,
            vmin=vmin,
            vmax=vmax,
            extent=(-0.5, len(x) - 0.5, -0.5, len(y) - 0.5),
        )

    ax.set_title(title, fontsize=12)
    ax.set_xlabel(r"$\beta$")
    ax.set_ylabel(r"$N_{\mathrm{res}}$")
    ax.set_xticks(x_plot)
    ax.set_xticklabels([f"{v:g}" for v in x])
    ax.set_yticks(y_plot)
    ax.set_yticklabels([f"{int(v)}" if float(v).is_integer() else f"{v:g}" for v in y])
    ax.set_xlim(-0.5, len(x) - 0.5)
    ax.set_ylim(-0.5, len(y) - 0.5)
    cbar = plt.colorbar(pcm, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label(cbar_label)
    return pcm


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--data-dir",
        type=str,
        default="output/data 2",
        help="Directory containing ropinn_*.json",
    )
    ap.add_argument(
        "--train-json",
        type=str,
        default="ropinn_training_loss.json",
    )
    ap.add_argument(
        "--test-json",
        type=str,
        default="ropinn_test_error.json",
    )
    ap.add_argument(
        "--out",
        type=str,
        default="",
        help="Combined PNG path (default: <data-dir>/ropinn_phase_beta_numres.png)",
    )
    ap.add_argument(
        "--linear-test",
        action="store_true",
        help="Use linear color scale for test error (default: log if all values > 0)",
    )
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    if not data_dir.is_absolute():
        data_dir = ROOT / data_dir

    train_path = data_dir / args.train_json
    test_path = data_dir / args.test_json
    x_tr, y_tr, mat_tr, title_tr = _load_matrix(train_path)
    x_te, y_te, mat_te, title_te = _load_matrix(test_path)
    if not (np.allclose(x_tr, x_te) and np.allclose(y_tr, y_te)):
        raise ValueError("train/test JSON grids do not match")

    out_path = Path(args.out) if args.out else data_dir / "ropinn_phase_beta_numres.png"
    if not out_path.is_absolute():
        out_path = ROOT / out_path
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), constrained_layout=True)
    _plot_panel(
        axes[0],
        x_tr,
        y_tr,
        mat_tr,
        title="Training Loss",
        cbar_label="train loss",
        log_scale=True,
    )
    test_log = not args.linear_test and np.nanmin(mat_te[mat_te > 0]) > 0
    _plot_panel(
        axes[1],
        x_te,
        y_te,
        mat_te,
        title="Test Error",
        cbar_label="test error",
        log_scale=test_log,
    )
    fig.suptitle("CONVECTION — RoPINN (final, seed-averaged)", fontsize=13, y=1.02)
    fig.savefig(out_path, dpi=160, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main()
