"""Batch patch inference on QC-passed tiles."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch

from wsipipe.io.reader import SlideReader
from wsipipe.models.classifier import load_checkpoint
from wsipipe.tiling.geometry import read_tile, tile_read_size
from wsipipe.train.augment import build_eval_transform


def load_inference_model(
    weights: str | Path, device: str
) -> tuple[torch.nn.Module, dict[str, Any]]:
    path = Path(weights)
    if not path.exists():
        raise FileNotFoundError(
            f"checkpoint not found: {path}. Train one first (make smoke-train) or pass --weights."
        )
    model, ckpt = load_checkpoint(path, device=device)
    model.eval()
    return model, ckpt


@torch.no_grad()
def predict_tiles(
    reader: SlideReader,
    tiles: pd.DataFrame,
    *,
    model: torch.nn.Module,
    checkpoint: dict[str, Any],
    device: str,
    normalizer: Any | None = None,
    batch_size: int = 32,
) -> pd.DataFrame:
    """Run the classifier on the given tiles and return ``prob`` (P(tumour))."""
    input_size = int(checkpoint.get("input_size", 224))
    transform = build_eval_transform(input_size, checkpoint.get("mean"), checkpoint.get("std"))
    probs: list[float] = []
    buffer: list[torch.Tensor] = []
    meta: list[dict] = []

    def flush() -> None:
        if not buffer:
            return
        batch = torch.stack(buffer).to(device)
        logits = model(batch)
        p = torch.softmax(logits, dim=1)[:, 1].detach().cpu().numpy()
        probs.extend(p.tolist())
        buffer.clear()

    for row in tiles.itertuples(index=False):
        rgb = read_tile(reader, row)
        if normalizer is not None:
            rgb = normalizer.transform(rgb)
        buffer.append(transform(rgb))
        meta.append(
            {
                "tile_id": row.tile_id,
                "slide_id": row.slide_id,
                "x": int(row.x),
                "y": int(row.y),
                "level": int(row.level),
                "size": int(row.size),
                "read_size": tile_read_size(row),
            }
        )
        if len(buffer) >= batch_size:
            flush()
    flush()

    out = pd.DataFrame(meta)
    out["prob"] = probs
    if len(out) != len(tiles):
        raise RuntimeError(f"inference produced {len(out)} predictions for {len(tiles)} tiles")
    return out


def summarize_probabilities(predictions: pd.DataFrame, threshold: float = 0.5) -> dict:
    if predictions.empty:
        return {
            "tiles_scored": 0,
            "mean_probability": None,
            "max_probability": None,
            "p95_probability": None,
            "fraction_above_threshold": None,
            "slide_score": None,
            "slide_prediction": None,
        }
    probs = predictions["prob"].astype(float)
    mean_p = float(probs.mean())
    return {
        "tiles_scored": len(probs),
        "mean_probability": mean_p,
        "max_probability": float(probs.max()),
        "p95_probability": float(np.percentile(probs, 95)),
        "fraction_above_threshold": float((probs >= threshold).mean()),
        "slide_score": mean_p,
        "slide_prediction": "tumour" if mean_p >= threshold else "normal",
    }
