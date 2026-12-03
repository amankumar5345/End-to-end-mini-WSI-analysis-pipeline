"""Tile geometry helpers shared by tiling, QC, inference, labelling and the apps.

Kept free of OpenSlide/torch imports so that lightweight consumers (reports,
heatmaps, the web API) can use them.

A manifest row describes one tile by its level-0 top-left corner ``(x, y)``,
the pyramid ``level`` it is read from, ``read_size`` (pixels read at that
level) and ``size`` (pixels of the stored/model-facing tile). When
``read_size != size`` the region is resized to ``size``; this happens when the
slide has no pyramid level close to the target magnification.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# If the chosen pyramid level is finer than the target resolution by more than
# this relative tolerance, tiles are read larger and resized down so that every
# tile covers the intended physical field of view (see docs/decisions.md D14).
# Within the tolerance the native level is used unchanged; this keeps the
# behaviour used to build the CAMELYON16 training manifests (level mpp 0.486 vs
# target 0.5) bit-for-bit identical.
RESAMPLE_TOLERANCE = 0.10


def read_size_for(tile_px: int, level_mpp: float, target_mpp: float) -> int:
    """Level pixels to read so a ``tile_px`` output tile spans ``target_mpp``."""
    if level_mpp <= 0 or target_mpp <= 0:
        raise ValueError("mpp values must be positive")
    exact = tile_px * target_mpp / level_mpp
    if abs(exact - tile_px) / tile_px <= RESAMPLE_TOLERANCE:
        return int(tile_px)
    return max(1, round(exact))


def tile_read_size(row) -> int:
    """``read_size`` of a manifest row; older manifests without it use ``size``."""
    getter = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
    value = getter("read_size", None)
    try:
        if value is not None and not pd.isna(value) and int(value) > 0:
            return int(value)
    except (TypeError, ValueError):
        pass
    return int(getter("size"))


def tile_extent0(row, level_downsamples) -> float:
    """Edge length of a tile in level-0 pixels."""
    getter = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
    level = int(getter("level"))
    ds = float(level_downsamples[level]) if level_downsamples is not None else 1.0
    return tile_read_size(row) * ds


def read_tile(reader, row) -> np.ndarray:
    """Read one manifest tile as an RGB ``size x size`` array.

    This is the single place that turns a coordinate row into pixels, so the
    tiler, QC, inference, training datasets and the apps all agree.
    """
    getter = row.get if hasattr(row, "get") else (lambda k, d=None: getattr(row, k, d))
    size = int(getter("size"))
    read_px = tile_read_size(row)
    rgb = reader.read_region(
        int(getter("x")), int(getter("y")), read_px, read_px, int(getter("level"))
    )
    if read_px != size:
        import cv2

        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    return rgb
