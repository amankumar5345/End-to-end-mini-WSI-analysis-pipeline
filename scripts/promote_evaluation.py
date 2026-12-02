"""Promote a TTA evaluation artefact into the read-only results/ snapshot."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from wsipipe.eval.metrics import roc_curve_points
from wsipipe.utils import save_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", default="weights/camelyon16/metrics_tta.json")
    ap.add_argument("--predictions", default="weights/camelyon16/test_predictions_tta.csv")
    ap.add_argument("--out", default="results")
    args = ap.parse_args()

    metrics = json.loads(Path(args.metrics).read_text(encoding="utf-8"))
    required = {"test", "test_bootstrap_by_slide", "test_slide_mean", "test_slide_max"}
    missing = required - set(metrics)
    if missing:
        raise SystemExit(f"metrics file missing {sorted(missing)}")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    save_json(out / "camelyon16_metrics.json", metrics)
    slide_metrics = {
        "mean_score": metrics["test_slide_mean"],
        "max_score": metrics["test_slide_max"],
        "bootstrap_mean_score": metrics.get("test_slide_mean_bootstrap", {}),
        "slides": metrics.get("test_slides"),
        "threshold": metrics.get("evaluation", {}).get("threshold"),
        "provenance": metrics.get("provenance"),
    }
    save_json(out / "camelyon16_slide_metrics.json", slide_metrics)

    predictions_path = Path(args.predictions)
    if predictions_path.exists():
        predictions = pd.read_csv(predictions_path)
        fpr, tpr = roc_curve_points(predictions["label"].to_numpy(), predictions["prob"].to_numpy())
        pd.DataFrame({"fpr": fpr, "tpr": tpr}).to_csv(out / "camelyon16_roc.csv", index=False)
    else:
        print(f"warning: {predictions_path} missing; ROC curve not refreshed")
    test = metrics["test"]
    print(
        f"promoted {args.metrics}: AUC={test['auc']:.4f} F1={test['f1']:.4f} "
        f"P={test['precision']:.4f} R={test['recall']:.4f} "
        f"threshold={metrics.get('evaluation', {}).get('threshold')}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
