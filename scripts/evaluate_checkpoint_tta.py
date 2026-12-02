"""Evaluate a checkpoint with flip TTA and a validation-selected threshold.

The test set is never used to choose the threshold. It is selected on the
validation split, then applied unchanged to the held-out slides.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

try:
    from scripts.evaluate_slide_level import (
        aggregate_slides,
        attach_true_labels,
        bootstrap_slide_metrics,
        slide_metrics,
    )
except ImportError:  # when executed as a script from the scripts/ directory
    from evaluate_slide_level import (  # type: ignore[no-redef]
        aggregate_slides,
        attach_true_labels,
        bootstrap_slide_metrics,
        slide_metrics,
    )
from wsipipe.config import TrainPipelineConfig
from wsipipe.eval.metrics import binary_metrics, bootstrap_ci_by_slide
from wsipipe.models.classifier import load_checkpoint
from wsipipe.train.engine import _load_split_frames, _make_dataset
from wsipipe.utils import resolve_device, save_json


def predict_loader(
    model,
    loader: DataLoader,
    device: str,
    *,
    tta: bool = True,
    use_amp: bool = True,
) -> pd.DataFrame:
    model.eval()
    rows: list[dict] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            views = [images]
            if tta:
                views.extend(
                    [
                        torch.flip(images, dims=[3]),
                        torch.flip(images, dims=[2]),
                        torch.flip(images, dims=[2, 3]),
                    ]
                )
            probs = torch.zeros(len(images), device=device)
            for view in views:
                with torch.amp.autocast("cuda", enabled=use_amp and device.startswith("cuda")):
                    logits = model(view)
                    probs += torch.softmax(logits, dim=1)[:, 1].float()
            probs /= len(views)
            for tile, slide, label, prob in zip(
                batch["tile_id"],
                batch["slide_id"],
                batch["label"].tolist(),
                probs.detach().cpu().tolist(),
                strict=True,
            ):
                rows.append(
                    {
                        "tile_id": tile,
                        "slide_id": slide,
                        "label": int(label),
                        "prob": float(prob),
                    }
                )
    return pd.DataFrame(rows)


def sweep_threshold(labels: np.ndarray, scores: np.ndarray) -> tuple[float, float]:
    best_t, best_f1 = 0.5, -1.0
    for threshold in np.arange(0.05, 0.951, 0.005):
        f1 = binary_metrics(labels, scores, threshold=float(threshold))["f1"]
        if f1 > best_f1:
            best_t, best_f1 = float(threshold), float(f1)
    return best_t, best_f1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/train_camelyon_local.yaml")
    ap.add_argument("--weights", default="weights/camelyon16/best.pt")
    ap.add_argument("--out", default="weights/camelyon16")
    ap.add_argument("--no-tta", action="store_true")
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()

    cfg = TrainPipelineConfig.load(args.config)
    device = resolve_device(cfg.device)
    frames = _load_split_frames(cfg)
    val_df, test_df = frames["val"], frames["test"]
    if val_df.empty or test_df.empty:
        raise SystemExit("validation and test splits are required")

    val_ds = _make_dataset(val_df, cfg, train=False)
    test_ds = _make_dataset(test_df, cfg, train=False)
    val_loader = DataLoader(
        val_ds,
        batch_size=cfg.model.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=device.startswith("cuda"),
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=cfg.model.batch_size,
        shuffle=False,
        num_workers=cfg.data.num_workers,
        pin_memory=device.startswith("cuda"),
    )

    model, ckpt = load_checkpoint(args.weights, device=device)
    tta = not args.no_tta
    val_pred = predict_loader(model, val_loader, device, tta=tta)
    test_pred = predict_loader(model, test_loader, device, tta=tta)

    threshold, val_f1 = sweep_threshold(val_pred["label"].to_numpy(), val_pred["prob"].to_numpy())
    val_metrics = binary_metrics(val_pred["label"], val_pred["prob"], threshold=threshold)
    test_metrics = binary_metrics(test_pred["label"], test_pred["prob"], threshold=threshold)
    baseline = binary_metrics(test_pred["label"], test_pred["prob"], threshold=0.5)
    tile_bootstrap = bootstrap_ci_by_slide(
        test_pred,
        threshold=threshold,
        n_boot=args.bootstrap,
        seed=42,
    )

    splits_path = Path(cfg.data.split)
    test_slides = attach_true_labels(aggregate_slides(test_pred), splits_path)
    mean_metrics = slide_metrics(test_slides, "mean_prob", threshold)
    max_metrics = slide_metrics(test_slides, "max_prob", threshold)
    slide_bootstrap = bootstrap_slide_metrics(
        test_slides,
        column="mean_prob",
        threshold=threshold,
        n_boot=args.bootstrap,
        seed=42,
    )

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    val_pred.to_csv(out / "val_predictions_tta.csv", index=False)
    test_pred.to_csv(out / "test_predictions_tta.csv", index=False)
    test_slides.to_csv(out / "test_slide_predictions_tta.csv", index=False)
    metrics = {
        "provenance": ckpt.get("provenance", "unknown"),
        "synthetic_data": "synthetic" in str(ckpt.get("provenance", "")).lower(),
        "evaluation": {
            "tta": tta,
            "tta_views": 4 if tta else 1,
            "threshold_selected_on": "validation F1",
            "threshold": threshold,
            "validation_f1_at_threshold": val_f1,
        },
        "val": val_metrics,
        "test": test_metrics,
        "test_baseline_at_0.5": baseline,
        "test_bootstrap_by_slide": tile_bootstrap,
        "test_slide_mean": mean_metrics,
        "test_slide_max": max_metrics,
        "test_slide_mean_bootstrap": slide_bootstrap,
        "test_slides": len(test_slides),
        "test_tiles": len(test_pred),
        "config": cfg.to_dict(),
    }
    save_json(out / "metrics_tta.json", metrics)
    print(json.dumps(metrics, indent=2)[:6000])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
