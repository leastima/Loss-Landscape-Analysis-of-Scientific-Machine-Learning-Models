#!/usr/bin/env python3
"""3×2 heatmaps: train (last K) | test rel-L2 for NeuralODE λ=1 on 8×8 grid.

invb ∈ {1,2,4,8,16,32,64,128} (columns), n_traj ∈ {1..8} (rows).  Each cell = nanmean over ms∈{0,1,2}.

Rows: Adam / NNCG / ALM (canonical: data-constraint ALM, merit×1000, ρ₀=1024).

Env:
  ADAM_BASE, NNCG_OUT, ALM_OUT — same defaults as phase pipeline dirs
  COMPARE_PLOT — output PNG path
  TRAIN_LOSS_LAST_K — default 50
  NNCG_TAG_FULL — must match run_neuralode_phase_inv128_ntr8_lam1_wave.sh (default below)
"""
from __future__ import annotations

import json
import os
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm

ROOT = "/pscratch/sd/w/wyx345/odepinn_v11/phase_invb_ntraj_phys/neuralode_phase_inv128_ntr8_lam1_euler"
ADAM = Path(os.environ.get("ADAM_BASE", f"{ROOT}_adam_n10k_bt10_phys64"))
NNCG = Path(os.environ.get("NNCG_OUT", f"{ROOT}_nncg50"))
ALM = Path(os.environ.get("ALM_OUT", f"{ROOT}_alm_cdata_mw1000_rho1024"))
OUT = Path(
    os.environ.get(
        "COMPARE_PLOT",
        "/global/homes/w/wyx345/pscratch/phase_plots/phase_neuralode_grid_inv128_ntr8_lam1_adam_nncg_alm.png",
    )
)

LAST_K = int(os.environ.get("TRAIN_LOSS_LAST_K", "50"))
NNCG_TAG_FULL = os.environ.get(
    "NNCG_TAG_FULL",
    "nncg_med_r10_fb64_bto4_n50",
)
ALM_JSON_TAIL = os.environ.get(
    "ALM_JSON_TAIL",
    "_alm_cdata_rho1024_mw1000_n10000.json",
)

INV_LIST = [1, 2, 4, 8, 16, 32, 64, 128]
NTR_LIST = [1, 2, 3, 4, 5, 6, 7, 8]
SEEDS = [0, 1, 2]
LAM = "1"
NIT = "10000"
BT = "10"
HOR = "5"
TS = 0


def stem(inv: int, nt: int, ms: int) -> str:
    return f"invb{inv}_ntraj{nt}_hor{HOR}_ts{TS}_ms{ms}_lam{LAM}_n{NIT}_bt{BT}"


def nncg_json(inv: int, nt: int, ms: int) -> str:
    # Must match run_neuralode_phase_inv128_ntr8_lam1_wave.sh: tag="${stem}_nncg_${TAG_FULL}"
    return f"{stem(inv, nt, ms)}_nncg_{NNCG_TAG_FULL}.json"


def alm_json(inv: int, nt: int, ms: int) -> str:
    return f"{stem(inv, nt, ms)}{ALM_JSON_TAIL}"


def _mean_last_k_train_loss(data: dict, k: int) -> float:
    h = data.get("train_loss_history")
    if not h or not isinstance(h, list):
        return float("nan")
    tail = h[-k:] if len(h) >= k else h
    if not tail:
        return float("nan")
    return float(np.nanmean(np.asarray(tail, dtype=np.float64)))


def load_te_cell(root: Path, fname: str) -> float:
    p = root / fname
    if not p.is_file():
        return float("nan")
    with open(p) as f:
        return float(json.load(f)["test_rel_l2_avg"])


def load_te_agg(root: Path, inv: int, nt: int, fname_fn) -> float:
    vals = [load_te_cell(root, fname_fn(inv, nt, ms)) for ms in SEEDS]
    arr = np.asarray(vals, dtype=np.float64)
    if not np.any(np.isfinite(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def load_train_agg(root: Path, inv: int, nt: int, fname_fn, k: int) -> float:
    vals = []
    for ms in SEEDS:
        p = root / fname_fn(inv, nt, ms)
        if not p.is_file():
            vals.append(np.nan)
            continue
        with open(p) as f:
            vals.append(_mean_last_k_train_loss(json.load(f), k))
    arr = np.asarray(vals, dtype=np.float64)
    if not np.any(np.isfinite(arr)):
        return float("nan")
    return float(np.nanmean(arr))


def grid_te(root: Path, fn):
    M = np.full((len(NTR_LIST), len(INV_LIST)), np.nan)
    for j, inv in enumerate(INV_LIST):
        for i, nt in enumerate(NTR_LIST):
            M[i, j] = load_te_agg(root, inv, nt, fn)
    return M


def grid_tr(root: Path, fn, k: int):
    M = np.full((len(NTR_LIST), len(INV_LIST)), np.nan)
    for j, inv in enumerate(INV_LIST):
        for i, nt in enumerate(NTR_LIST):
            M[i, j] = load_train_agg(root, inv, nt, fn, k)
    return M


def draw(ax, M, vmin, vmax, title, xlabels, ylabels):
    plot_m = np.where(M > 0, M, np.nan)
    im = ax.imshow(
        plot_m,
        origin="lower",
        aspect="equal",
        cmap="magma_r",
        norm=LogNorm(vmin=vmin, vmax=vmax),
    )
    ax.set_xticks(range(len(xlabels)), [str(x) for x in xlabels])
    ax.set_yticks(range(len(ylabels)), [str(x) for x in ylabels])
    ax.set_xlabel("1/b (invb)")
    ax.set_ylabel("n_traj")
    for ii in range(M.shape[0]):
        for jj in range(M.shape[1]):
            v = M[ii, jj]
            txt = "—" if not np.isfinite(v) else (f"{v:.2e}" if v < 0.01 else f"{v:.3f}")
            t = (np.log10(max(abs(v), 1e-30)) - np.log10(vmin)) / (
                np.log10(vmax) - np.log10(vmin) + 1e-12
            )
            ax.text(
                jj,
                ii,
                txt,
                ha="center",
                va="center",
                fontsize=7,
                color="white" if t < 0.5 else "black",
            )
    ax.set_title(title, fontsize=10)
    return im


def main():
    fn_adam = lambda inv, nt, ms: f"{stem(inv, nt, ms)}.json"
    fn_nncg = lambda inv, nt, ms: nncg_json(inv, nt, ms)
    fn_alm = lambda inv, nt, ms: alm_json(inv, nt, ms)

    Ma = grid_te(ADAM, fn_adam)
    Mn = grid_te(NNCG, fn_nncg)
    Ml = grid_te(ALM, fn_alm)
    Ta = grid_tr(ADAM, fn_adam, LAST_K)
    Tn = grid_tr(NNCG, fn_nncg, LAST_K)
    Tl = grid_tr(ALM, fn_alm, LAST_K)

    finite = lambda M: M[(M > 0) & np.isfinite(M)]
    all_te = np.concatenate([finite(Ma), finite(Mn), finite(Ml)])
    if all_te.size == 0:
        all_te = np.array([0.05, 1.0])
    lo_te, hi_te = float(all_te.min()), float(all_te.max())
    lo_te = max(lo_te, 1e-12)
    if lo_te >= hi_te:
        hi_te = lo_te * 10

    all_tr = np.concatenate([finite(Ta), finite(Tn), finite(Tl)])
    if all_tr.size == 0:
        all_tr = np.array([1e-6, 1.0])
    lo_tr, hi_tr = float(all_tr.min()), float(all_tr.max())
    lo_tr = max(lo_tr, 1e-12)
    if lo_tr >= hi_tr:
        hi_tr = lo_tr * 10

    klab = f"last {LAST_K}"
    fig, axes = plt.subplots(3, 2, figsize=(11.5, 12.5), constrained_layout=True)

    draw(
        axes[0, 0],
        Ta,
        lo_tr,
        hi_tr,
        f"Adam — avg train loss ({klab}), 3-seed mean",
        INV_LIST,
        NTR_LIST,
    )
    draw(
        axes[1, 0],
        Tn,
        lo_tr,
        hi_tr,
        f"NNCG (50 step) — avg train loss ({klab}), 3-seed mean",
        INV_LIST,
        NTR_LIST,
    )
    im_t2 = draw(
        axes[2, 0],
        Tl,
        lo_tr,
        hi_tr,
        f"ALM (data, merit×1000, ρ₀=1024) — avg train loss ({klab}), 3-seed mean",
        INV_LIST,
        NTR_LIST,
    )
    draw(
        axes[0, 1],
        Ma,
        lo_te,
        hi_te,
        "Adam (euler, λ=1, 10k) — test rel-L2, 3-seed mean",
        INV_LIST,
        NTR_LIST,
    )
    draw(
        axes[1, 1],
        Mn,
        lo_te,
        hi_te,
        "NNCG — test rel-L2, 3-seed mean",
        INV_LIST,
        NTR_LIST,
    )
    im2 = draw(
        axes[2, 1],
        Ml,
        lo_te,
        hi_te,
        "ALM — test rel-L2, 3-seed mean",
        INV_LIST,
        NTR_LIST,
    )
    fig.colorbar(
        im_t2,
        ax=axes[:, 0].ravel().tolist(),
        shrink=0.55,
        pad=0.02,
    ).set_label(f"avg train loss ({klab})")
    fig.colorbar(im2, ax=axes[:, 1].ravel().tolist(), shrink=0.55, pad=0.02).set_label(
        "test rel-L2"
    )
    fig.suptitle(
        "NeuralODE λ=1 — invb × n_traj (8×8), Adam + NNCG + ALM",
        fontsize=12,
        y=1.01,
    )
    OUT.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT, dpi=170, bbox_inches="tight")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
