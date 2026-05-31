"""Shared seed aggregation for RD ALM phase plots."""

from __future__ import annotations

import numpy as np


def aggregate_seed_values(vals: list[float], how: str) -> float:
    """Per-metric trim: drop min/max of vals, then mean (needs >=3 finite values)."""
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if arr.size == 0:
        return float("nan")
    if how != "trim":
        return float(np.nanmean(arr))
    if arr.size < 3:
        return float(np.nanmean(arr))
    j_min = int(np.argmin(arr))
    j_max = int(np.argmax(arr))
    if j_min == j_max:
        return float(np.nanmean(arr))
    keep = np.ones(arr.size, dtype=bool)
    keep[j_min] = False
    keep[j_max] = False
    return float(np.mean(arr[keep]))


def mean_trim_by_reference(ref_vals: list[float], metric_vals: list[float]) -> float:
    """Drop seeds with min/max ref_vals (e.g. loss), mean metric_vals on the rest."""
    pairs = [
        (float(r), float(m))
        for r, m in zip(ref_vals, metric_vals)
        if np.isfinite(r) and np.isfinite(m)
    ]
    if not pairs:
        return float("nan")
    if len(pairs) < 3:
        return float(np.mean([m for _, m in pairs]))
    refs = np.array([p[0] for p in pairs], dtype=float)
    metrics = np.array([p[1] for p in pairs], dtype=float)
    j_min = int(np.argmin(refs))
    j_max = int(np.argmax(refs))
    if j_min == j_max:
        return float(np.mean(metrics))
    keep = np.ones(len(pairs), dtype=bool)
    keep[j_min] = False
    keep[j_max] = False
    return float(np.mean(metrics[keep]))


def mean_excluding_loss_above(
    ref_vals: list[float],
    metric_vals: list[float],
    max_loss: float,
) -> float:
    """Drop seeds whose ref loss (e.g. PINN total) exceeds max_loss, then mean the rest."""
    metrics = [
        float(m)
        for r, m in zip(ref_vals, metric_vals)
        if np.isfinite(r) and np.isfinite(m) and float(r) <= float(max_loss)
    ]
    if not metrics:
        return float("nan")
    return float(np.mean(metrics))
