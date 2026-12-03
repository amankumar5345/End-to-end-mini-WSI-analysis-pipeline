"""Coordinate-based tiling over a tissue mask.

Only coordinates (never pixels) are persisted by default; pixels are read
lazily through :class:`wsipipe.tiling.dataset.TileDataset`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from wsipipe.config import TilingConfig
from wsipipe.io.reader import SlideReader
from wsipipe.tiling.geometry import (  # noqa: F401  (re-exported)
    RESAMPLE_TOLERANCE,
    read_size_for,
    read_tile,
    tile_extent0,
    tile_read_size,
)
from wsipipe.tissue.detect import TissueMask, overlay_mask

TILE_COLUMNS = [
    "tile_id",
    "slide_id",
    "x",
    "y",
    "level",
    "size",
    "read_size",
    "mpp",
    "tissue_fraction",
]


@dataclass(frozen=True)
class TileGrid:
    """Result of tiling one slide."""

    slide_id: str
    tiles: pd.DataFrame
    level: int
    downsample: float
    mpp: float


def mpp_at_level(reader: SlideReader, level: int) -> float:
    base = reader.base_mpp
    if base is None:
        raise ValueError("slide metadata provides no mpp/objective-power")
    return base * reader.level_downsamples[level]


def build_tiles(
    reader: SlideReader,
    tissue: TissueMask,
    cfg: TilingConfig,
    *,
    slide_id: str | None = None,
    target_mpp: float = 0.5,
    seed: int = 42,
) -> TileGrid:
    """Tile a slide at ``target_mpp`` keeping tiles with enough tissue."""
    if cfg.tile_size_px <= 0:
        raise ValueError("tile_size_px must be positive")
    level = reader.level_for_mpp(target_mpp)
    ds = reader.level_downsamples[level]
    tile_px = int(cfg.tile_size_px)
    level_mpp = mpp_at_level(reader, level)
    read_px = read_size_for(tile_px, level_mpp, target_mpp)
    scale = read_px / tile_px
    step_px = int(cfg.stride_px) if cfg.stride_px > 0 else tile_px
    tile0 = read_px * ds  # tile edge in level-0 pixels
    step0 = step_px * scale * ds
    width0, height0 = reader.dimensions
    slide_id = slide_id or reader.path.stem
    # Effective resolution of the stored (output) tile.
    mpp = level_mpp * scale
    tissue_thr = float(cfg.tissue_threshold)

    xs = np.arange(0, max(1, width0 - tile0 + 1), step0, dtype=np.float64)
    ys = np.arange(0, max(1, height0 - tile0 + 1), step0, dtype=np.float64)
    rows: list[dict] = []
    for y0 in ys:
        for x0 in xs:
            x1, y1 = x0 + tile0, y0 + tile0
            frac = tissue.fraction_in_region(int(x0), int(y0), int(x1), int(y1))
            if frac + 1e-9 < tissue_thr:
                continue
            rows.append(
                {
                    "tile_id": f"{slide_id}_{int(x0)}_{int(y0)}",
                    "slide_id": slide_id,
                    "x": int(x0),
                    "y": int(y0),
                    "level": int(level),
                    "size": tile_px,
                    "read_size": int(read_px),
                    "mpp": float(mpp),
                    "tissue_fraction": float(frac),
                }
            )

    if cfg.max_tiles and len(rows) > cfg.max_tiles:
        rng = np.random.default_rng(seed)
        keep = np.sort(rng.choice(len(rows), size=cfg.max_tiles, replace=False))
        rows = [rows[i] for i in keep]

    df = pd.DataFrame(rows, columns=TILE_COLUMNS)
    return TileGrid(slide_id=slide_id, tiles=df, level=level, downsample=ds, mpp=mpp)


def write_tiles(df: pd.DataFrame, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.suffix.lower() == ".parquet":
        df.to_parquet(path, index=False)
    else:
        df.to_csv(path, index=False)
    return path


def read_tiles(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if path.suffix.lower() == ".parquet":
        return pd.read_parquet(path)
    return pd.read_csv(path)


def thumbnail_grid_overlay(
    reader: SlideReader,
    tiles: pd.DataFrame,
    max_px: int = 1400,
    color: tuple[int, int, int] = (0, 160, 255),
    line: int = 1,
) -> np.ndarray:
    """Draw tile outlines on the slide thumbnail (visual acceptance check)."""
    import cv2

    thumb = reader.thumbnail(max_px=max_px)
    th, tw = thumb.shape[:2]
    sx = tw / reader.dimensions[0]
    sy = th / reader.dimensions[1]
    out = thumb.copy()
    for row in tiles.itertuples(index=False):
        extent = tile_extent0(row, reader.level_downsamples)
        x0 = int(row.x * sx)
        y0 = int(row.y * sy)
        x1 = int((row.x + extent) * sx)
        y1 = int((row.y + extent) * sy)
        cv2.rectangle(out, (x0, y0), (x1, y1), color, line)
    return out


def mask_overlay_thumbnail(
    reader: SlideReader,
    tissue: TissueMask,
    max_px: int = 1400,
) -> np.ndarray:
    import cv2

    thumb = reader.thumbnail(max_px=max_px)
    mask = cv2.resize(
        tissue.mask.astype(np.uint8),
        (thumb.shape[1], thumb.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    return overlay_mask(thumb, mask)
