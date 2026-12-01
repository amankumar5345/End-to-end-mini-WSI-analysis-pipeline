"""Patch-level and slide-bootstrap evaluation metrics (no sklearn dependency)."""

from __future__ import annotations

import numpy as np
import pandas as pd


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """Rank-based ROC AUC with tie correction; NaN if only one class."""
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    n_pos = int((y_true == 1).sum())
    n_neg = int((y_true == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    ranks = np.empty(len(y_score), dtype=float)
    i = 0
    while i < len(sorted_scores):
        j = i
        while j + 1 < len(sorted_scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i : j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    rank_sum_pos = ranks[y_true == 1].sum()
    return float((rank_sum_pos - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def confusion(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, int]:
    y_true = np.asarray(y_true).astype(int)
    y_pred = np.asarray(y_pred).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    return {"tn": tn, "fp": fp, "fn": fn, "tp": tp}


def binary_metrics(
    y_true: np.ndarray,
    y_score: np.ndarray,
    *,
    threshold: float = 0.5,
) -> dict:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    y_pred = (y_score >= threshold).astype(int)
    cm = confusion(y_true, y_pred)
    tp, fp, fn = cm["tp"], cm["fp"], cm["fn"]
    precision = tp / (tp + fp) if (tp + fp) else 0.0
    recall = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    accuracy = (cm["tn"] + tp) / max(len(y_true), 1)
    return {
        "n": len(y_true),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "auc": roc_auc(y_true, y_score),
        "threshold": float(threshold),
        "confusion": cm,
    }


def roc_curve_points(y_true: np.ndarray, y_score: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).astype(int)
    y_score = np.asarray(y_score, dtype=float)
    thresholds = np.unique(np.concatenate([[0.0, 1.0], y_score]))
    tpr, fpr = [], []
    for t in thresholds:
        cm = confusion(y_true, (y_score >= t).astype(int))
        tpr.append(cm["tp"] / max(cm["tp"] + cm["fn"], 1))
        fpr.append(cm["fp"] / max(cm["fp"] + cm["tn"], 1))
    return np.asarray(fpr), np.asarray(tpr)


def bootstrap_ci_by_slide(
    predictions: pd.DataFrame,
    *,
    threshold: float = 0.5,
    n_boot: int = 1000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    """Bootstrap patch metrics by resampling slides with replacement.

    ``predictions`` needs columns ``slide_id, label, prob``. Resampling slides
    (not tiles) respects the grouped structure of WSI data.
    """
    rng = np.random.default_rng(seed)
    slides = predictions["slide_id"].unique()
    if len(slides) < 2:
        return {}
    values: dict[str, list[float]] = {
        k: [] for k in ["auc", "f1", "precision", "recall", "accuracy"]
    }
    for _ in range(n_boot):
        sample = rng.choice(slides, size=len(slides), replace=True)
        boot = pd.concat(
            [predictions[predictions["slide_id"] == s] for s in sample], ignore_index=True
        )
        m = binary_metrics(boot["label"], boot["prob"], threshold=threshold)
        for key in values:
            values[key].append(float(m[key]))

    point = binary_metrics(predictions["label"], predictions["prob"], threshold=threshold)
    out = {}
    for key, vals in values.items():
        arr = np.asarray([v for v in vals if np.isfinite(v)])
        out[key] = {
            "point": float(point[key]),
            "mean": float(arr.mean()) if len(arr) else float("nan"),
            "ci_low": float(np.percentile(arr, 2.5)) if len(arr) else float("nan"),
            "ci_high": float(np.percentile(arr, 97.5)) if len(arr) else float("nan"),
        }
    out["n_slides"] = {
        "point": float(len(slides)),
        "mean": float(len(slides)),
        "ci_low": 0.0,
        "ci_high": 0.0,
    }
    return out
