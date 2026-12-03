"""Probability grid and heatmap overlay."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from wsipipe.tiling.geometry import tile_read_size

CMAPS = {
    "jet": cv2.COLORMAP_JET,
    "turbo": cv2.COLORMAP_TURBO,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "magma": cv2.COLORMAP_MAGMA,
    "inferno": cv2.COLORMAP_INFERNO,
}


def build_probability_map(
    predictions: pd.DataFrame,
    thumbnail_shape: tuple[int, int],
    slide_dimensions: tuple[int, int],
    level_downsamples: dict[int, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Rasterise tile probabilities onto the thumbnail.

    Returns ``(probability_map, coverage_mask)`` with NaN outside scored tiles.
    """
    th, tw = thumbnail_shape
    sx = tw / slide_dimensions[0]
    sy = th / slide_dimensions[1]
    prob = np.full((th, tw), np.nan, dtype=np.float32)
    covered = np.zeros((th, tw), dtype=bool)
    for row in predictions.itertuples(index=False):
        ds = float(level_downsamples.get(int(row.level), 1.0))
        extent = tile_read_size(row) * ds
        x0 = round(int(row.x) * sx)
        y0 = round(int(row.y) * sy)
        x1 = round((int(row.x) + extent) * sx)
        y1 = round((int(row.y) + extent) * sy)
        x1 = max(x1, x0 + 1)
        y1 = max(y1, y0 + 1)
        prob[y0:y1, x0:x1] = float(row.prob)
        covered[y0:y1, x0:x1] = True
    return prob, covered


def _draw_colourbar(img: np.ndarray, cmap_id: int, label: str = "P(tumour)") -> None:
    h, w = img.shape[:2]
    bar_w = 16
    bar_h = max(20, min(int(h * 0.25), max(20, h - 40)))
    x1 = max(bar_w + 4, w - 10)
    x0 = x1 - bar_w
    y1 = h - 10
    y0 = max(0, y1 - bar_h)
    gradient = np.linspace(255, 0, bar_h, dtype=np.uint8).reshape(bar_h, 1)
    gradient = np.repeat(gradient, bar_w, axis=1)
    colour = cv2.applyColorMap(gradient, cmap_id)
    img[y0:y1, x0:x1] = colour
    cv2.rectangle(img, (x0, y0), (x1, y1), (255, 255, 255), 1)
    cv2.putText(img, "1", (x1 + 4, y0 + 6), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    cv2.putText(img, "0", (x1 + 4, y1), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (255, 255, 255), 1)
    cv2.putText(
        img, label, (max(4, x0 - 78), y0 - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 255, 255), 1
    )


def render_heatmap(
    thumbnail: np.ndarray,
    predictions: pd.DataFrame,
    slide_dimensions: tuple[int, int],
    level_downsamples: dict[int, float],
    out_path: str | Path,
    *,
    cmap: str = "jet",
    alpha: float = 0.45,
    title: str = "",
) -> tuple[Path, Path]:
    """Overlay tile probabilities on the thumbnail; also save the raw map."""
    cmap_id = CMAPS.get(cmap.lower(), cv2.COLORMAP_JET)
    prob, covered = build_probability_map(
        predictions, thumbnail.shape[:2], slide_dimensions, level_downsamples
    )
    safe = np.nan_to_num(prob, nan=0.0)
    gray = np.clip(safe * 255, 0, 255).astype(np.uint8)
    colour_bgr = cv2.applyColorMap(gray, cmap_id)
    colour_rgb = cv2.cvtColor(colour_bgr, cv2.COLOR_BGR2RGB)

    base = thumbnail.astype(np.float32)
    out = base.copy()
    out[covered] = (1 - alpha) * base[covered] + alpha * colour_rgb[covered].astype(np.float32)
    out = np.clip(out, 0, 255).astype(np.uint8)

    # Raw probability map (black where not scored) for downstream analysis.
    raw_bgr = colour_bgr.copy()
    raw_bgr[~covered] = 0

    out_bgr = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    _draw_colourbar(out_bgr, cmap_id)
    if title:
        cv2.putText(
            out_bgr, title, (8, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA
        )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out_bgr)
    raw_path = out_path.with_name(out_path.stem + "_probability_map.png")
    cv2.imwrite(str(raw_path), raw_bgr)
    return out_path, raw_path
