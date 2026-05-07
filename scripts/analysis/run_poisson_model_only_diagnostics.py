#!/usr/bin/env python3
"""Run same-config Poisson model-only diagnostics."""

from __future__ import annotations

import argparse
import csv
import math
import random
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analysis.poisson_model_diagnostics_lib import (
    density_summary_features,
    deterministic_interior_probe_points,
    device_from_arg,
    linear_cka,
    load_pinn_model,
    penultimate_hidden_activations,
    safe_log10,
    write_csv,
    write_json,
)


DEFAULT_OUTPUT_DIR = Path("fig2/model_diagnostics_poisson_v2")
DEFAULT_LABEL_TABLE_CSV = DEFAULT_OUTPUT_DIR / "poisson_model_only_label_table_v2.csv"

LABEL_TO_INT = {"within_config_worst": 0, "within_config_best": 1}
INT_TO_LABEL = {0: "within_config_worst", 1: "within_config_best"}

RAW_FEATURES = [
    "dimension",
    "log_frequency_scale",
    "log_num_colloc",
    "effective_resolution_gap",
]
HESSIAN_FEATURES = [
    "log_hessian_trace",
    "log_hessian_top_eigenvalue",
    "log_trace_minus_log_top",
]
DENSITY_FEATURES = [
    "density_log_eigen_mean",
    "density_log_eigen_std",
    "density_upper_tail_mass_fraction",
]
CKA_FEATURES = [
    "cka_mean_to_best",
    "cka_min_to_best",
    "cka_max_to_best",
    "cka_mean_to_worst",
    "cka_min_to_worst",
    "cka_max_to_worst",
    "cka_class_margin",
]
FEATURE_SETS = {
    "config_raw_only": RAW_FEATURES,
    "model_hessian_only": HESSIAN_FEATURES,
    "model_density_only": DENSITY_FEATURES,
    "model_hessian_plus_density": HESSIAN_FEATURES + DENSITY_FEATURES,
    "foldwise_cka_only": CKA_FEATURES,
    "model_full": HESSIAN_FEATURES + DENSITY_FEATURES + CKA_FEATURES,
    "config_plus_model": RAW_FEATURES + HESSIAN_FEATURES + DENSITY_FEATURES + CKA_FEATURES,
}

STATIC_FEATURE_SETS = {
    "config_raw_only",
    "model_hessian_only",
    "model_density_only",
    "model_hessian_plus_density",
}
SVG_COLORS = {
    "config_raw_only": "#4c78a8",
    "model_hessian_only": "#59a14f",
    "model_density_only": "#f28e2b",
    "model_hessian_plus_density": "#e15759",
    "foldwise_cka_only": "#7f3c8d",
    "model_full": "#9c755f",
    "config_plus_model": "#ff9da7",
    "logistic": "#4c78a8",
    "tree_depth2": "#59a14f",
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label-table-csv", type=Path, default=DEFAULT_LABEL_TABLE_CSV)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR)
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--probe-points", type=int, default=4096)
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--blocked-bands", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--permutation-repeats", type=int, default=5)
    parser.add_argument(
        "--smoke-max-clear-configs",
        type=int,
        default=None,
        help="Optional local smoke mode: cap the number of clear configs via balanced round-robin selection.",
    )
    return parser.parse_args()


def load_label_rows(path: Path) -> List[Dict[str, Any]]:
    int_fields = {
        "dimension",
        "num_colloc",
        "set_idx",
        "seed",
        "sample_seed",
        "num_epochs",
        "reachable_colloc_count",
        "reachable_frequency_count",
        "within_config_rank",
        "within_config_rank_from_best",
        "within_config_rank_from_worst",
        "within_config_clear_flag",
        "within_config_best_seed",
        "within_config_worst_seed",
    }
    float_fields = {
        "frequency_scale",
        "domain_length",
        "training_loss",
        "train_l1re",
        "train_l2re",
        "test_l1re",
        "test_l2re",
        "test_error",
        "hessian_trace",
        "hessian_top_eigenvalue",
        "log_frequency_scale",
        "log_num_colloc",
        "effective_resolution_gap",
        "resolution_ratio_dimensional",
        "target_mean",
        "target_std",
        "log_target_mean",
        "log_target_std",
        "current_log_error",
        "best_colloc_log_error",
        "best_frequency_log_error",
        "best_colloc_error",
        "best_frequency_error",
        "RFI_colloc",
        "RFI_frequency",
        "within_config_gap_threshold_dex",
        "within_config_gap_dex",
        "within_config_best_test_error",
        "within_config_worst_test_error",
        "within_config_best_log10_test_error",
        "within_config_worst_log10_test_error",
        "within_config_relative_error_ratio",
        "within_config_mean_log10_test_error",
    }
    rows: List[Dict[str, Any]] = []
    with path.open("r", newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        for raw in reader:
            row = dict(raw)
            for key in int_fields:
                if raw.get(key, "") != "":
                    row[key] = int(float(raw[key]))
            for key in float_fields:
                if raw.get(key, "") != "":
                    row[key] = float(raw[key])
            rows.append(row)
    if not rows:
        raise SystemExit(f"No rows found in {path}")
    return rows


def compute_static_model_features(rows: Sequence[Dict[str, Any]]) -> None:
    for row in rows:
        row["log_hessian_trace"] = safe_log10(row.get("hessian_trace"))
        row["log_hessian_top_eigenvalue"] = safe_log10(row.get("hessian_top_eigenvalue"))
        row["log_trace_minus_log_top"] = row["log_hessian_trace"] - row["log_hessian_top_eigenvalue"]
        row.update(density_summary_features(Path(str(row["density_path"]))))


def select_balanced_smoke_rows(rows: Sequence[Dict[str, Any]], max_clear_configs: int) -> List[Dict[str, Any]]:
    by_config: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        if str(row["within_config_binary_label"]) in LABEL_TO_INT:
            by_config[str(row["config_id"])].append(row)

    by_dim_configs: Dict[int, List[str]] = defaultdict(list)
    for config_id, group_rows in by_config.items():
        by_dim_configs[int(group_rows[0]["dimension"])].append(config_id)
    for dim in by_dim_configs:
        by_dim_configs[dim].sort(
            key=lambda config_id: (
                float(by_config[config_id][0]["within_config_gap_dex"]),
                float(by_config[config_id][0]["frequency_scale"]),
                int(by_config[config_id][0]["num_colloc"]),
            )
        )
    chosen: List[str] = []
    dim_order = sorted(by_dim_configs)
    while len(chosen) < min(max_clear_configs, len(by_config)):
        progressed = False
        for dim in dim_order:
            if by_dim_configs[dim]:
                chosen.append(by_dim_configs[dim].pop(0))
                progressed = True
                if len(chosen) >= max_clear_configs:
                    break
        if not progressed:
            break
    chosen_set = set(chosen)
    return [row for row in rows if str(row["config_id"]) in chosen_set]


def clear_rows_and_labels(rows: Sequence[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], np.ndarray]:
    clear_rows = [row for row in rows if str(row["within_config_binary_label"]) in LABEL_TO_INT]
    labels = np.array([LABEL_TO_INT[str(row["within_config_binary_label"])] for row in clear_rows], dtype=int)
    return clear_rows, labels


def class_counts(labels: np.ndarray) -> Dict[str, int]:
    counts = Counter(int(x) for x in labels.tolist())
    return {INT_TO_LABEL[key]: int(counts.get(key, 0)) for key in [0, 1]}


def grouped_config_metadata(rows: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    by_config: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
    for row in rows:
        by_config[str(row["config_id"])].append(row)
    configs = []
    for config_id, group_rows in sorted(by_config.items()):
        rep = group_rows[0]
        configs.append(
            {
                "config_id": config_id,
                "dimension": int(rep["dimension"]),
                "frequency_scale": float(rep["frequency_scale"]),
                "log_num_colloc": float(rep["log_num_colloc"]),
                "effective_resolution_gap": float(rep["effective_resolution_gap"]),
                "within_config_gap_dex": float(rep["within_config_gap_dex"]),
                "row_indices": [idx for idx, row in enumerate(rows) if str(row["config_id"]) == config_id],
            }
        )
    return configs


def config_to_row_indices(rows: Sequence[Dict[str, Any]]) -> Dict[str, List[int]]:
    mapping: Dict[str, List[int]] = defaultdict(list)
    for idx, row in enumerate(rows):
        mapping[str(row["config_id"])].append(idx)
    return mapping


def expand_config_split(
    train_configs: Sequence[str],
    test_configs: Sequence[str],
    config_to_rows: Dict[str, List[int]],
) -> Tuple[np.ndarray, np.ndarray]:
    train_idx = np.array(sorted(idx for config in train_configs for idx in config_to_rows[config]), dtype=int)
    test_idx = np.array(sorted(idx for config in test_configs for idx in config_to_rows[config]), dtype=int)
    return train_idx, test_idx


def grouped_random_folds(
    config_rows: Sequence[Dict[str, Any]],
    config_to_rows: Dict[str, List[int]],
    *,
    n_splits: int,
    seed: int,
) -> List[Tuple[np.ndarray, np.ndarray]]:
    rng = random.Random(seed)
    config_ids = [str(row["config_id"]) for row in config_rows]
    rng.shuffle(config_ids)
    buckets = [bucket.tolist() for bucket in np.array_split(np.array(config_ids, dtype=object), min(n_splits, len(config_ids)))]
    folds = []
    for test_configs in buckets:
        train_configs = [config for config in config_ids if config not in set(test_configs)]
        folds.append(expand_config_split(train_configs, test_configs, config_to_rows))
    return folds


def grouped_unique_value_folds(
    config_rows: Sequence[Dict[str, Any]],
    config_to_rows: Dict[str, List[int]],
    column: str,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
    values = sorted({row[column] for row in config_rows})
    folds = []
    skipped = []
    for value in values:
        test_configs = [str(row["config_id"]) for row in config_rows if row[column] == value]
        train_configs = [str(row["config_id"]) for row in config_rows if row[column] != value]
        if not train_configs or not test_configs:
            skipped.append(
                {
                    "held_out": value,
                    "train_config_count": len(train_configs),
                    "test_config_count": len(test_configs),
                    "reason": "empty_train_or_test",
                }
            )
            continue
        folds.append(expand_config_split(train_configs, test_configs, config_to_rows))
    return folds, skipped


def grouped_quantile_band_folds(
    config_rows: Sequence[Dict[str, Any]],
    config_to_rows: Dict[str, List[int]],
    *,
    column: str,
    n_bands: int,
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
    unique = np.array(sorted({float(row[column]) for row in config_rows}), dtype=float)
    bands = [band for band in np.array_split(unique, min(n_bands, len(unique))) if len(band) > 0]
    folds = []
    skipped = []
    for band_idx, band in enumerate(bands):
        band_set = {float(x) for x in band.tolist()}
        test_configs = [str(row["config_id"]) for row in config_rows if float(row[column]) in band_set]
        train_configs = [str(row["config_id"]) for row in config_rows if float(row[column]) not in band_set]
        if not train_configs or not test_configs:
            skipped.append(
                {
                    "band_index": band_idx,
                    "min_value": float(np.min(band)),
                    "max_value": float(np.max(band)),
                    "train_config_count": len(train_configs),
                    "test_config_count": len(test_configs),
                    "reason": "empty_train_or_test",
                }
            )
            continue
        folds.append(expand_config_split(train_configs, test_configs, config_to_rows))
    return folds, skipped


def grouped_dimension_holdout_fold(
    config_rows: Sequence[Dict[str, Any]],
    config_to_rows: Dict[str, List[int]],
    *,
    train_dimensions: Sequence[int],
    test_dimensions: Sequence[int],
) -> Tuple[List[Tuple[np.ndarray, np.ndarray]], List[Dict[str, Any]]]:
    train_set = set(int(x) for x in train_dimensions)
    test_set = set(int(x) for x in test_dimensions)
    train_configs = [str(row["config_id"]) for row in config_rows if int(row["dimension"]) in train_set]
    test_configs = [str(row["config_id"]) for row in config_rows if int(row["dimension"]) in test_set]
    if not train_configs or not test_configs:
        return [], [
            {
                "train_dimensions": sorted(train_set),
                "test_dimensions": sorted(test_set),
                "train_config_count": len(train_configs),
                "test_config_count": len(test_configs),
                "reason": "empty_train_or_test",
            }
        ]
    return [expand_config_split(train_configs, test_configs, config_to_rows)], []


def build_design_matrix(
    rows: Sequence[Dict[str, Any]],
    features: Sequence[str],
    mean: Optional[np.ndarray] = None,
    scale: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = np.array([[float(row[feature]) for feature in features] for row in rows], dtype=float)
    if mean is None:
        mean = x.mean(axis=0)
    if scale is None:
        scale = x.std(axis=0)
        scale[scale < 1e-12] = 1.0
    return (x - mean) / scale, mean, scale


def sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(z, -40.0, 40.0)))


@dataclass
class LogisticModel:
    weights: np.ndarray
    bias: float

    def predict(self, x: np.ndarray) -> np.ndarray:
        return (sigmoid(x @ self.weights + self.bias) >= 0.5).astype(int)


def fit_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    epochs: int = 3500,
    learning_rate: float = 0.05,
    l2: float = 1e-3,
) -> LogisticModel:
    weights = np.zeros(x.shape[1], dtype=float)
    bias = 0.0
    counts = np.bincount(y, minlength=2).astype(float)
    class_weights = np.zeros(2, dtype=float)
    present = counts > 0
    class_weights[present] = len(y) / (2.0 * counts[present])
    sample_weights = class_weights[y]
    y_float = y.astype(float)
    for _ in range(epochs):
        probs = sigmoid(x @ weights + bias)
        err = (probs - y_float) * sample_weights
        weights -= learning_rate * ((x.T @ err) / len(y) + l2 * weights)
        bias -= learning_rate * err.mean()
    return LogisticModel(weights=weights, bias=bias)


def gini(labels: np.ndarray) -> float:
    if len(labels) == 0:
        return 0.0
    p = float(labels.mean())
    return 2.0 * p * (1.0 - p)


@dataclass
class TreeNode:
    prediction: int
    feature_index: Optional[int] = None
    threshold: Optional[float] = None
    left: Optional["TreeNode"] = None
    right: Optional["TreeNode"] = None

    def predict_one(self, row: np.ndarray) -> int:
        if self.feature_index is None or self.threshold is None or self.left is None or self.right is None:
            return self.prediction
        if row[self.feature_index] <= self.threshold:
            return self.left.predict_one(row)
        return self.right.predict_one(row)


def majority(y: np.ndarray) -> int:
    return int(np.argmax(np.bincount(y, minlength=2)))


def best_split(
    x: np.ndarray,
    y: np.ndarray,
    *,
    min_samples_leaf: int,
) -> Tuple[Optional[int], Optional[float], float]:
    parent = gini(y)
    best_feature = None
    best_threshold = None
    best_gain = 0.0
    for feature_idx in range(x.shape[1]):
        values = x[:, feature_idx]
        unique = np.unique(values)
        if len(unique) <= 1:
            continue
        thresholds = (unique[:-1] + unique[1:]) / 2.0
        for threshold in thresholds:
            left = values <= threshold
            right = ~left
            if left.sum() < min_samples_leaf or right.sum() < min_samples_leaf:
                continue
            impurity = left.mean() * gini(y[left]) + right.mean() * gini(y[right])
            gain = parent - impurity
            if gain > best_gain:
                best_feature = int(feature_idx)
                best_threshold = float(threshold)
                best_gain = float(gain)
    return best_feature, best_threshold, best_gain


def fit_tree(
    x: np.ndarray,
    y: np.ndarray,
    *,
    max_depth: int,
    min_samples_leaf: int = 4,
) -> TreeNode:
    prediction = majority(y)
    if max_depth <= 0 or len(np.unique(y)) == 1 or len(y) < 2 * min_samples_leaf:
        return TreeNode(prediction=prediction)
    feature_idx, threshold, gain = best_split(x, y, min_samples_leaf=min_samples_leaf)
    if feature_idx is None or threshold is None or gain <= 1e-12:
        return TreeNode(prediction=prediction)
    left = x[:, feature_idx] <= threshold
    right = ~left
    return TreeNode(
        prediction=prediction,
        feature_index=feature_idx,
        threshold=threshold,
        left=fit_tree(x[left], y[left], max_depth=max_depth - 1, min_samples_leaf=min_samples_leaf),
        right=fit_tree(x[right], y[right], max_depth=max_depth - 1, min_samples_leaf=min_samples_leaf),
    )


def predict_tree(node: TreeNode, x: np.ndarray) -> np.ndarray:
    return np.array([node.predict_one(row) for row in x], dtype=int)


def confusion_matrix(y_true: np.ndarray, y_pred: np.ndarray) -> np.ndarray:
    cm = np.zeros((2, 2), dtype=int)
    for true, pred in zip(y_true, y_pred):
        cm[int(true), int(pred)] += 1
    return cm


def balanced_accuracy(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    cm = confusion_matrix(y_true, y_pred)
    recalls = []
    for cls in [0, 1]:
        denom = cm[cls].sum()
        recalls.append(0.0 if denom == 0 else cm[cls, cls] / denom)
    return float(np.mean(recalls))


def per_class_metrics(cm: np.ndarray) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for cls in [0, 1]:
        label = INT_TO_LABEL[cls]
        tp = cm[cls, cls]
        precision_denom = cm[:, cls].sum()
        recall_denom = cm[cls, :].sum()
        precision = 0.0 if precision_denom == 0 else tp / precision_denom
        recall = 0.0 if recall_denom == 0 else tp / recall_denom
        f1 = 0.0 if precision + recall == 0 else 2.0 * precision * recall / (precision + recall)
        out[label] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
            "support": int(recall_denom),
        }
    return out


def compute_embeddings(
    rows: Sequence[Dict[str, Any]],
    *,
    device: torch.device,
    probe_points: int,
) -> Dict[int, np.ndarray]:
    by_dim: Dict[int, List[Tuple[int, Dict[str, Any]]]] = defaultdict(list)
    for idx, row in enumerate(rows):
        by_dim[int(row["dimension"])].append((idx, row))
    embeddings: Dict[int, np.ndarray] = {}
    for dimension, dim_rows in sorted(by_dim.items()):
        probe = deterministic_interior_probe_points(dim=dimension, num_points=probe_points, domain_length=1.0)
        probe_tensor = torch.tensor(probe, dtype=torch.float32, device=device)
        for count, (idx, row) in enumerate(dim_rows, start=1):
            model = load_pinn_model(Path(str(row["model_path"])), device)
            with torch.no_grad():
                hidden = penultimate_hidden_activations(model, probe_tensor).detach().cpu().numpy().astype(np.float32)
            embeddings[idx] = hidden
            if count % 16 == 0 or count == len(dim_rows):
                print(f"[embeddings-v2] dim={dimension} processed {count}/{len(dim_rows)}")
    return embeddings


def choose_low_mid_high_indices(indices: Sequence[int], rows: Sequence[Dict[str, Any]]) -> List[int]:
    ordered = sorted(indices, key=lambda idx: float(rows[idx]["effective_resolution_gap"]))
    if len(ordered) <= 3:
        return ordered
    candidates = [ordered[0], ordered[len(ordered) // 2], ordered[-1]]
    chosen: List[int] = []
    seen = set()
    for idx in candidates:
        if idx not in seen:
            seen.add(idx)
            chosen.append(idx)
    return chosen


def select_foldwise_anchors(rows: Sequence[Dict[str, Any]], train_idx: np.ndarray) -> Dict[int, Dict[int, List[int]]]:
    anchors: Dict[int, Dict[int, List[int]]] = defaultdict(lambda: defaultdict(list))
    by_dim_label: Dict[Tuple[int, int], List[int]] = defaultdict(list)
    for idx in train_idx.tolist():
        row = rows[int(idx)]
        by_dim_label[(int(row["dimension"]), LABEL_TO_INT[str(row["within_config_binary_label"])])].append(int(idx))
    for (dimension, label), indices in sorted(by_dim_label.items()):
        anchors[dimension][label] = choose_low_mid_high_indices(indices, rows)
    return anchors


def build_foldwise_cka_matrix(
    rows: Sequence[Dict[str, Any]],
    row_indices: np.ndarray,
    anchors: Dict[int, Dict[int, List[int]]],
    embeddings: Dict[int, np.ndarray],
) -> Optional[np.ndarray]:
    values: List[List[float]] = []
    for idx in row_indices.tolist():
        row = rows[int(idx)]
        dim = int(row["dimension"])
        best_anchors = anchors.get(dim, {}).get(LABEL_TO_INT["within_config_best"], [])
        worst_anchors = anchors.get(dim, {}).get(LABEL_TO_INT["within_config_worst"], [])
        if not best_anchors or not worst_anchors:
            return None
        source = embeddings[int(idx)]
        best_scores = [linear_cka(source, embeddings[anchor_idx]) for anchor_idx in best_anchors]
        worst_scores = [linear_cka(source, embeddings[anchor_idx]) for anchor_idx in worst_anchors]
        values.append(
            [
                float(np.mean(best_scores)),
                float(np.min(best_scores)),
                float(np.max(best_scores)),
                float(np.mean(worst_scores)),
                float(np.min(worst_scores)),
                float(np.max(worst_scores)),
                float(np.mean(best_scores) - np.mean(worst_scores)),
            ]
        )
    return np.array(values, dtype=float)


def static_feature_matrix(
    rows: Sequence[Dict[str, Any]],
    row_indices: np.ndarray,
    features: Sequence[str],
) -> np.ndarray:
    return np.array(
        [[float(rows[int(idx)][feature]) for feature in features] for idx in row_indices.tolist()],
        dtype=float,
    )


def feature_set_requires_cka(feature_set: str) -> bool:
    return feature_set in {"foldwise_cka_only", "model_full", "config_plus_model"}


def prepare_fold_matrices(
    rows: Sequence[Dict[str, Any]],
    train_idx: np.ndarray,
    test_idx: np.ndarray,
    *,
    feature_set: str,
    embeddings: Dict[int, np.ndarray],
) -> Tuple[Optional[np.ndarray], Optional[np.ndarray], List[str], Optional[str]]:
    features = FEATURE_SETS[feature_set]
    static_features = [feature for feature in features if feature not in CKA_FEATURES]
    x_train_parts: List[np.ndarray] = []
    x_test_parts: List[np.ndarray] = []
    feature_names: List[str] = []

    if static_features:
        x_train_parts.append(static_feature_matrix(rows, train_idx, static_features))
        x_test_parts.append(static_feature_matrix(rows, test_idx, static_features))
        feature_names.extend(static_features)

    if feature_set_requires_cka(feature_set):
        anchors = select_foldwise_anchors(rows, train_idx)
        train_cka = build_foldwise_cka_matrix(rows, train_idx, anchors, embeddings)
        test_cka = build_foldwise_cka_matrix(rows, test_idx, anchors, embeddings)
        if train_cka is None or test_cka is None:
            return None, None, feature_names, "missing_same_dimension_train_anchors"
        x_train_parts.append(train_cka)
        x_test_parts.append(test_cka)
        feature_names.extend(CKA_FEATURES)

    x_train = np.concatenate(x_train_parts, axis=1) if len(x_train_parts) > 1 else x_train_parts[0]
    x_test = np.concatenate(x_test_parts, axis=1) if len(x_test_parts) > 1 else x_test_parts[0]
    mean = x_train.mean(axis=0)
    scale = x_train.std(axis=0)
    scale[scale < 1e-12] = 1.0
    return (x_train - mean) / scale, (x_test - mean) / scale, feature_names, None


def fit_predict_from_matrices(
    x_train: np.ndarray,
    y_train: np.ndarray,
    x_test: np.ndarray,
    *,
    model_type: str,
) -> np.ndarray:
    if model_type == "logistic":
        return fit_logistic(x_train, y_train).predict(x_test)
    if model_type == "tree_depth2":
        return predict_tree(fit_tree(x_train, y_train, max_depth=2), x_test)
    raise ValueError(f"Unknown model_type={model_type}")


def evaluate_folds(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    split: str,
    split_detail: str,
    model_type: str,
    feature_set: str,
    embeddings: Dict[int, np.ndarray],
) -> Tuple[Optional[Dict[str, Any]], List[Dict[str, Any]]]:
    if not folds:
        return None, []
    scores: List[float] = []
    cm_total = np.zeros((2, 2), dtype=int)
    fold_summaries = []
    skip_details = []
    feature_names = FEATURE_SETS[feature_set]
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        if len(train_idx) == 0 or len(test_idx) == 0:
            skip_details.append(
                {
                    "split": split,
                    "split_detail": split_detail,
                    "model_type": model_type,
                    "feature_set": feature_set,
                    "fold": fold_idx,
                    "reason": "empty_train_or_test",
                }
            )
            continue
        x_train, x_test, feature_names, reason = prepare_fold_matrices(
            rows,
            train_idx,
            test_idx,
            feature_set=feature_set,
            embeddings=embeddings,
        )
        if reason is not None or x_train is None or x_test is None:
            skip_details.append(
                {
                    "split": split,
                    "split_detail": split_detail,
                    "model_type": model_type,
                    "feature_set": feature_set,
                    "fold": fold_idx,
                    "reason": reason or "matrix_build_failed",
                }
            )
            continue
        y_train = labels[train_idx]
        y_test = labels[test_idx]
        pred = fit_predict_from_matrices(x_train, y_train, x_test, model_type=model_type)
        cm = confusion_matrix(y_test, pred)
        cm_total += cm
        score = balanced_accuracy(y_test, pred)
        scores.append(score)
        fold_summaries.append(
            {
                "fold": fold_idx,
                "balanced_accuracy": float(score),
                "train_size": int(len(train_idx)),
                "test_size": int(len(test_idx)),
                "train_class_counts": class_counts(y_train),
                "test_class_counts": class_counts(y_test),
            }
        )
    if not scores:
        return None, skip_details
    return (
        {
            "split": split,
            "split_detail": split_detail,
            "model_type": model_type,
            "feature_set": feature_set,
            "feature_columns": feature_names,
            "fold_count": len(scores),
            "balanced_accuracy_mean": float(np.mean(scores)),
            "balanced_accuracy_std": float(np.std(scores)),
            "balanced_accuracy_per_fold": [float(x) for x in scores],
            "confusion_matrix": cm_total.tolist(),
            "per_class_metrics": per_class_metrics(cm_total),
            "folds": fold_summaries,
        },
        skip_details,
    )


def evaluate_all(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
    *,
    folds: int,
    blocked_bands: int,
    seed: int,
    embeddings: Dict[int, np.ndarray],
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], Dict[str, List[Tuple[np.ndarray, np.ndarray]]]]:
    config_rows = grouped_config_metadata(rows)
    config_to_rows = config_to_row_indices(rows)
    results: List[Dict[str, Any]] = []
    skipped: List[Dict[str, Any]] = []

    split_folds: Dict[str, List[Tuple[np.ndarray, np.ndarray]]] = {}
    split_folds["grouped_random_5fold"] = grouped_random_folds(config_rows, config_to_rows, n_splits=folds, seed=seed)

    freq_folds, freq_skipped = grouped_unique_value_folds(config_rows, config_to_rows, "frequency_scale")
    split_folds["grouped_blocked_by_frequency"] = freq_folds
    skipped.extend({"split": "grouped_blocked_by_frequency", **item} for item in freq_skipped)

    colloc_folds, colloc_skipped = grouped_quantile_band_folds(
        config_rows, config_to_rows, column="log_num_colloc", n_bands=blocked_bands
    )
    split_folds["grouped_blocked_by_num_colloc_4bands"] = colloc_folds
    skipped.extend({"split": "grouped_blocked_by_num_colloc_4bands", **item} for item in colloc_skipped)

    gap_folds, gap_skipped = grouped_quantile_band_folds(
        config_rows, config_to_rows, column="effective_resolution_gap", n_bands=blocked_bands
    )
    split_folds["grouped_blocked_by_resolution_gap_4bands"] = gap_folds
    skipped.extend({"split": "grouped_blocked_by_resolution_gap_4bands", **item} for item in gap_skipped)

    holdout_folds, holdout_skipped = grouped_dimension_holdout_fold(
        config_rows,
        config_to_rows,
        train_dimensions=[1, 2],
        test_dimensions=[3],
    )
    split_folds["grouped_train_1d2d_test_3d"] = holdout_folds
    skipped.extend({"split": "grouped_train_1d2d_test_3d", **item} for item in holdout_skipped)

    split_details = {
        "grouped_random_5fold": "5_fold",
        "grouped_blocked_by_frequency": "leave_one_frequency",
        "grouped_blocked_by_num_colloc_4bands": "4_bands",
        "grouped_blocked_by_resolution_gap_4bands": "4_bands",
        "grouped_train_1d2d_test_3d": "supporting_holdout",
    }

    for split, folds_for_split in split_folds.items():
        detail = split_details[split]
        for model_type in ["logistic", "tree_depth2"]:
            for feature_set in FEATURE_SETS:
                result, skip_entries = evaluate_folds(
                    rows,
                    labels,
                    folds_for_split,
                    split=split,
                    split_detail=detail,
                    model_type=model_type,
                    feature_set=feature_set,
                    embeddings=embeddings,
                )
                skipped.extend(skip_entries)
                if result is not None:
                    results.append(result)
    return results, skipped, split_folds


def permutation_importance(
    rows: Sequence[Dict[str, Any]],
    labels: np.ndarray,
    folds: Sequence[Tuple[np.ndarray, np.ndarray]],
    *,
    embeddings: Dict[int, np.ndarray],
    seed: int,
    repeats: int,
) -> List[Dict[str, Any]]:
    feature_groups = {
        "hessian_group": HESSIAN_FEATURES,
        "density_group": DENSITY_FEATURES,
        "cka_group": CKA_FEATURES,
    }
    rng = np.random.default_rng(seed)
    output: List[Dict[str, Any]] = []
    for fold_idx, (train_idx, test_idx) in enumerate(folds):
        x_train, x_test, feature_names, reason = prepare_fold_matrices(
            rows,
            train_idx,
            test_idx,
            feature_set="model_full",
            embeddings=embeddings,
        )
        if reason is not None or x_train is None or x_test is None:
            output.append({"fold": fold_idx, "reason": reason or "matrix_build_failed"})
            continue
        y_train = labels[train_idx]
        y_test = labels[test_idx]
        model = fit_logistic(x_train, y_train)
        baseline = balanced_accuracy(y_test, model.predict(x_test))
        entry: Dict[str, Any] = {"fold": fold_idx, "baseline_balanced_accuracy": float(baseline)}
        for group_name, group_features in feature_groups.items():
            indices = [feature_names.index(feature) for feature in group_features]
            drops = []
            for _ in range(max(1, repeats)):
                permuted = x_test.copy()
                perm = rng.permutation(len(x_test))
                permuted[:, indices] = permuted[perm][:, indices]
                score = balanced_accuracy(y_test, model.predict(permuted))
                drops.append(float(baseline - score))
            entry[group_name] = {
                "mean_drop": float(np.mean(drops)),
                "std_drop": float(np.std(drops)),
                "drops": drops,
            }
        output.append(entry)
    return output


def best_by(results: Sequence[Dict[str, Any]], *, split: str) -> Optional[Dict[str, Any]]:
    subset = [row for row in results if row["split"] == split]
    if not subset:
        return None
    return max(subset, key=lambda row: row["balanced_accuracy_mean"])


def result_by(
    results: Sequence[Dict[str, Any]],
    *,
    split: str,
    model_type: str,
    feature_set: str,
) -> Optional[Dict[str, Any]]:
    for row in results:
        if row["split"] == split and row["model_type"] == model_type and row["feature_set"] == feature_set:
            return row
    return None


def label_summary(rows: Sequence[Dict[str, Any]], clear_rows: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    config_counts = Counter()
    for row in rows:
        if int(row["within_config_rank"]) == 0:
            config_counts[str(row["within_config_status"])] += 1
    clear_configs = {str(row["config_id"]) for row in clear_rows}
    near_tie_configs = {
        str(row["config_id"])
        for row in rows
        if str(row["within_config_status"]) == "near_tie_excluded" and int(row["within_config_rank"]) == 0
    }
    return {
        "row_count": len(rows),
        "clear_row_count": len(clear_rows),
        "clear_config_count": len(clear_configs),
        "near_tie_config_count": len(near_tie_configs),
        "binary_label_counts": dict(sorted(Counter(str(row["within_config_binary_label"]) for row in clear_rows).items())),
        "config_status_counts": dict(sorted(config_counts.items())),
        "gap_quantiles": {
            "median": float(np.median([float(row["within_config_gap_dex"]) for row in rows if int(row["within_config_rank"]) == 0])),
            "p75": float(np.percentile([float(row["within_config_gap_dex"]) for row in rows if int(row["within_config_rank"]) == 0], 75)),
            "p90": float(np.percentile([float(row["within_config_gap_dex"]) for row in rows if int(row["within_config_rank"]) == 0], 90)),
        },
    }


def generate_report(
    summary: Dict[str, Any],
    results: Sequence[Dict[str, Any]],
    skipped: Sequence[Dict[str, Any]],
    permutation_rows: Sequence[Dict[str, Any]],
) -> str:
    lines = [
        "# Poisson Model-Only Diagnostics V2",
        "",
        "## Data",
        f"- Total seed-level rows: `{summary['row_count']}`",
        f"- Clear configs: `{summary['clear_config_count']}`",
        f"- Near-tie excluded configs: `{summary['near_tie_config_count']}`",
        f"- Main binary rows: `{summary['clear_row_count']}`",
        f"- Binary label counts: `{summary['binary_label_counts']}`",
        "",
        "## Task",
        "- Each sample is one trained final model row inside a 3-seed config.",
        "- Labels are defined within config: `within_config_best` vs `within_config_worst`.",
        "- The middle seed is excluded, and configs with `within_config_gap_dex < 0.20` are excluded from the main task.",
        "",
        "## Main Results",
    ]
    for split in [
        "grouped_random_5fold",
        "grouped_blocked_by_frequency",
        "grouped_blocked_by_num_colloc_4bands",
        "grouped_blocked_by_resolution_gap_4bands",
        "grouped_train_1d2d_test_3d",
    ]:
        best = best_by(results, split=split)
        if best is None:
            lines.append(f"- `{split}`: skipped or unavailable.")
            continue
        lines.append(
            f"- `{split}`: best `{best['model_type']} + {best['feature_set']}` "
            f"balanced accuracy `{best['balanced_accuracy_mean']:.3f}` "
            f"(std `{best['balanced_accuracy_std']:.3f}`, folds `{best['fold_count']}`)."
        )

    lines.extend(["", "## Sanity Check"])
    raw_random = result_by(results, split="grouped_random_5fold", model_type="logistic", feature_set="config_raw_only")
    if raw_random is not None:
        lines.append(
            f"- Random grouped `config_raw_only` logistic: `{raw_random['balanced_accuracy_mean']:.3f}`."
        )
    for split in [
        "grouped_random_5fold",
        "grouped_blocked_by_frequency",
        "grouped_blocked_by_num_colloc_4bands",
        "grouped_blocked_by_resolution_gap_4bands",
    ]:
        raw = result_by(results, split=split, model_type="logistic", feature_set="config_raw_only")
        hessian = result_by(results, split=split, model_type="logistic", feature_set="model_hessian_only")
        density = result_by(results, split=split, model_type="logistic", feature_set="model_density_only")
        full = result_by(results, split=split, model_type="logistic", feature_set="model_full")
        if raw is None:
            continue
        parts = [f"raw `{raw['balanced_accuracy_mean']:.3f}`"]
        if hessian is not None:
            parts.append(f"hessian `{hessian['balanced_accuracy_mean']:.3f}`")
        if density is not None:
            parts.append(f"density `{density['balanced_accuracy_mean']:.3f}`")
        if full is not None:
            parts.append(f"full `{full['balanced_accuracy_mean']:.3f}`")
        lines.append(f"- `{split}` logistic: " + ", ".join(parts) + ".")

    if permutation_rows:
        valid = [row for row in permutation_rows if "baseline_balanced_accuracy" in row]
        if valid:
            mean_drop = {}
            for group_name in ["hessian_group", "density_group", "cka_group"]:
                values = [row[group_name]["mean_drop"] for row in valid if group_name in row]
                if values:
                    mean_drop[group_name] = float(np.mean(values))
            lines.extend(
                [
                    "",
                    "## Group Permutation Importance",
                    f"- Mean drop under grouped-random logistic/model_full: `{mean_drop}`",
                ]
            )

    lines.extend(
        [
            "",
            "## Caveats",
            "- Fold-wise CKA uses training-only same-dimension anchors; this is deliberate to avoid test-anchor leakage.",
            "- `grouped_train_1d2d_test_3d` cannot evaluate CKA-based feature sets because same-dimension training anchors for 3D do not exist.",
            "- The main sanity check is whether `config_raw_only` collapses toward chance; if it does not, inspect grouping or leakage before trusting the model-feature results.",
        ]
    )
    if skipped:
        lines.extend(
            [
                "",
                "## Skipped Entries",
                f"- Skipped entries recorded in JSON: `{len(skipped)}`.",
            ]
        )
    return "\n".join(lines) + "\n"


def svg_text(text: Any) -> str:
    return str(text).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def write_accuracy_svg(results: Sequence[Dict[str, Any]], path: Path) -> None:
    selected = []
    split_order = [
        "grouped_random_5fold",
        "grouped_blocked_by_frequency",
        "grouped_blocked_by_num_colloc_4bands",
        "grouped_blocked_by_resolution_gap_4bands",
        "grouped_train_1d2d_test_3d",
    ]
    for split in split_order:
        for feature_set in [
            "config_raw_only",
            "model_hessian_only",
            "model_density_only",
            "model_hessian_plus_density",
            "foldwise_cka_only",
            "model_full",
        ]:
            row = result_by(results, split=split, model_type="logistic", feature_set=feature_set)
            if row is not None:
                selected.append(row)
    if not selected:
        path.write_text('<svg xmlns="http://www.w3.org/2000/svg"></svg>\n', encoding="utf-8")
        return
    width, height = 1320, 640
    ml, mr, mt, mb = 90, 20, 48, 185
    step = (width - ml - mr) / len(selected)
    bar_w = max(8, step * 0.72)

    def sy(value: float) -> float:
        return height - mb - value * (height - mt - mb)

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<rect width="100%" height="100%" fill="white"/>',
        f'<text x="{width/2}" y="28" text-anchor="middle" font-family="Arial" font-size="18">Poisson model-only diagnostics balanced accuracy</text>',
        f'<line x1="{ml}" y1="{height-mb}" x2="{width-mr}" y2="{height-mb}" stroke="#222"/>',
        f'<line x1="{ml}" y1="{mt}" x2="{ml}" y2="{height-mb}" stroke="#222"/>',
        f'<text x="28" y="{height/2}" transform="rotate(-90 28 {height/2})" text-anchor="middle" font-family="Arial" font-size="13">balanced accuracy</text>',
    ]
    for tick in np.linspace(0, 1, 6):
        y = sy(float(tick))
        parts.append(f'<line x1="{ml-6}" y1="{y:.1f}" x2="{ml}" y2="{y:.1f}" stroke="#222"/>')
        parts.append(f'<text x="{ml-10}" y="{y+4:.1f}" text-anchor="end" font-family="Arial" font-size="11">{tick:.1f}</text>')
    for idx, row in enumerate(selected):
        x = ml + idx * step + (step - bar_w) / 2.0
        value = float(row["balanced_accuracy_mean"])
        y = sy(value)
        h = height - mb - y
        color = SVG_COLORS.get(row["feature_set"], "#777")
        label = f'{row["split"]}/{row["feature_set"]}'
        parts.append(
            f'<rect x="{x:.1f}" y="{y:.1f}" width="{bar_w:.1f}" height="{h:.1f}" fill="{color}"><title>{svg_text(label)} {value:.3f}</title></rect>'
        )
        parts.append(
            f'<text x="{x + bar_w/2:.1f}" y="{height-mb+12}" text-anchor="end" transform="rotate(-60 {x + bar_w/2:.1f} {height-mb+12})" font-family="Arial" font-size="9">{svg_text(label)}</text>'
        )
    parts.append("</svg>")
    path.write_text("\n".join(parts) + "\n", encoding="utf-8")


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)

    all_rows = load_label_rows(args.label_table_csv)
    clear_rows, labels = clear_rows_and_labels(all_rows)
    if args.smoke_max_clear_configs is not None:
        clear_rows = select_balanced_smoke_rows(clear_rows, args.smoke_max_clear_configs)
        labels = np.array([LABEL_TO_INT[str(row["within_config_binary_label"])] for row in clear_rows], dtype=int)
    if not clear_rows:
        raise SystemExit("No clear best/worst rows available.")

    compute_static_model_features(clear_rows)
    static_feature_fields = list(clear_rows[0].keys())
    static_table_csv = args.output_dir / "poisson_model_only_feature_table_v2.csv"
    write_csv(static_table_csv, clear_rows, static_feature_fields)

    device = device_from_arg(args.device)
    print(f"[device-v2] using {device}")
    embeddings = compute_embeddings(clear_rows, device=device, probe_points=args.probe_points)
    results, skipped, split_folds = evaluate_all(
        clear_rows,
        labels,
        folds=args.folds,
        blocked_bands=args.blocked_bands,
        seed=args.seed,
        embeddings=embeddings,
    )
    permutation_rows = permutation_importance(
        clear_rows,
        labels,
        split_folds["grouped_random_5fold"],
        embeddings=embeddings,
        seed=args.seed,
        repeats=args.permutation_repeats,
    )
    summary = label_summary(all_rows, clear_rows)
    summary["smoke_max_clear_configs"] = args.smoke_max_clear_configs

    results_json = args.output_dir / "poisson_model_only_diagnostic_results_v2.json"
    report_md = args.output_dir / "poisson_model_only_diagnostic_report_v2.md"
    accuracy_svg = args.output_dir / "poisson_model_only_diagnostic_accuracy_v2.svg"

    write_json(
        results_json,
        {
            "label_table_csv": args.label_table_csv.as_posix(),
            "summary": summary,
            "feature_sets": FEATURE_SETS,
            "results": results,
            "permutation_importance_grouped_random": permutation_rows,
            "skipped_entries": skipped,
        },
    )
    report_md.write_text(generate_report(summary, results, skipped, permutation_rows), encoding="utf-8")
    write_accuracy_svg(results, accuracy_svg)

    print(f"Wrote {static_table_csv}")
    print(f"Wrote {results_json}")
    print(f"Wrote {report_md}")
    print(f"Wrote {accuracy_svg}")
    print(
        "Clear configs:",
        summary["clear_config_count"],
        "binary rows:",
        summary["clear_row_count"],
    )


if __name__ == "__main__":
    main()
