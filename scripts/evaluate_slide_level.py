"""Slide-level evaluation from per-tile predictions.

Patch metrics can look excellent while a slide still fails. This aggregates
tile probabilities per slide (mean and max), merges the true slide label from
the split file when available, and bootstraps over held-out slides.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wsipipe.eval.metrics import binary_metrics, roc_auc


def aggregate_slides(predictions: pd.DataFrame) -> pd.DataFrame:
    required = {"slide_id", "label", "prob"}
    if not required.issubset(predictions.columns):
        raise ValueError(f"predictions need columns {required}")
    grouped = (
        predictions.groupby("slide_id", as_index=False)
        .agg(
            slide_label=("label", "max"),
            tile_count=("prob", "size"),
            mean_prob=("prob", "mean"),
            max_prob=("prob", "max"),
        )
        .reset_index(drop=True)
    )
    return grouped


def attach_true_labels(slides: pd.DataFrame, splits_path: Path | None) -> pd.DataFrame:
    out = slides.drop(columns=["true_slide_label", "label_source"], errors="ignore").copy()
    if splits_path is None or not splits_path.exists():
        out["true_slide_label"] = out["slide_label"]
        out["label_source"] = "max(tile label) — split file missing"
        return out
    splits = pd.read_csv(splits_path)
    if not {"slide_id", "slide_label"}.issubset(splits.columns):
        raise ValueError("splits file needs slide_id and slide_label")
    out = out.merge(
        splits[["slide_id", "slide_label"]].rename(columns={"slide_label": "true_slide_label"}),
        on="slide_id",
        how="left",
        validate="one_to_one",
    )
    if out["true_slide_label"].isna().any():
        missing = out.loc[out["true_slide_label"].isna(), "slide_id"].tolist()
        raise ValueError(f"slides missing from split file: {missing[:5]}")
    out["true_slide_label"] = out["true_slide_label"].astype(int)
    out["label_source"] = "split file"
    return out


def slide_metrics(slides: pd.DataFrame, column: str = "mean_prob", threshold: float = 0.5) -> dict:
    labels = slides["true_slide_label"].to_numpy()
    scores = slides[column].to_numpy()
    metrics = binary_metrics(labels, scores, threshold=threshold)
    metrics["score"] = column
    metrics["slides"] = len(slides)
    return metrics


def bootstrap_slide_metrics(
    slides: pd.DataFrame,
    *,
    column: str = "mean_prob",
    threshold: float = 0.5,
    n_boot: int = 2000,
    seed: int = 42,
) -> dict[str, dict[str, float]]:
    rng = np.random.default_rng(seed)
    labels = slides["true_slide_label"].to_numpy()
    scores = slides[column].to_numpy()
    out: dict[str, list[float]] = {"auc": [], "f1": [], "precision": [], "recall": []}
    n = len(slides)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        boot_labels = labels[idx]
        boot_scores = scores[idx]
        if len(np.unique(boot_labels)) < 2:
            continue
        m = binary_metrics(boot_labels, boot_scores, threshold=threshold)
        for key in out:
            out[key].append(float(m[key]))
    point = binary_metrics(labels, scores, threshold=threshold)
    return {
        key: {
            "point": float(point[key]),
            "mean": float(np.mean(vals)) if vals else float("nan"),
            "ci_low": float(np.percentile(vals, 2.5)) if vals else float("nan"),
            "ci_high": float(np.percentile(vals, 97.5)) if vals else float("nan"),
            "valid_replicates": len(vals),
        }
        for key, vals in out.items()
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--predictions", required=True)
    ap.add_argument("--splits", default=None)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--bootstrap", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    predictions = pd.read_csv(args.predictions)
    slides = aggregate_slides(predictions)
    slides = attach_true_labels(slides, Path(args.splits) if args.splits else None)
    n_classes = int(slides["true_slide_label"].nunique())
    if n_classes < 2:
        print("warning: slide labels contain a single class; AUC is undefined")

    result = {
        "tile_auc": roc_auc(predictions["label"], predictions["prob"]),
        "tiles": len(predictions),
        "slides": len(slides),
        "threshold": args.threshold,
        "mean_score": slide_metrics(slides, "mean_prob", args.threshold),
        "max_score": slide_metrics(slides, "max_prob", args.threshold),
        "bootstrap_mean_score": bootstrap_slide_metrics(
            slides,
            column="mean_prob",
            threshold=args.threshold,
            n_boot=args.bootstrap,
            seed=args.seed,
        ),
        "bootstrap_max_score": bootstrap_slide_metrics(
            slides,
            column="max_prob",
            threshold=args.threshold,
            n_boot=args.bootstrap,
            seed=args.seed,
        ),
    }
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2), encoding="utf-8")
    slides.to_csv(out.with_name("test_slide_predictions.csv"), index=False)
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
