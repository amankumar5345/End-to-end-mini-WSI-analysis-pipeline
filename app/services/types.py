"""Typed values exchanged between app services and pages."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
import pandas as pd


@dataclass(frozen=True)
class SlideHandle:
    """A validated slide or single-image source selected in this session."""

    path: str
    display_name: str
    signature: str
    kind: Literal["slide", "image"]
    size_bytes: int
    source: str = "local"  # bundled | local | upload | tile

    @property
    def is_slide(self) -> bool:
        return self.kind == "slide"


@dataclass
class SlideBundle:
    """Everything the preprocessing stages produce for one slide."""

    slide: SlideHandle
    info: dict[str, Any]
    thumbnail: np.ndarray
    tissue_mask: np.ndarray
    scale_x: float
    scale_y: float
    tissue_fraction: float
    tiles: pd.DataFrame
    qc_raw: pd.DataFrame
    level_downsamples: dict[int, float]
    stage_seconds: dict[str, float]
    tile_level: int
    tile_mpp: float
    tile_size: int
    capped: bool = False
    cap: int = 0
    notices: list[str] = field(default_factory=list)

    @property
    def tile_count(self) -> int:
        return len(self.tiles)

    @property
    def tissue_area_px(self) -> float:
        return float(self.tissue_mask.sum()) * self.scale_x * self.scale_y

    def tile_area_um2(self) -> float:
        if self.tiles.empty:
            return 0.0
        row = self.tiles.iloc[0]
        # "mpp" is the effective resolution of the stored size x size tile.
        return float((int(row["size"]) * float(row["mpp"])) ** 2)


@dataclass
class PredictionResult:
    """Predictions for QC-passed tiles plus the timing actually measured."""

    frame: pd.DataFrame
    elapsed_seconds: float
    cancelled: bool
    model_key: str
    stain_method: str
    threshold: float

    @property
    def tiles_scored(self) -> int:
        return len(self.frame)

    @property
    def throughput(self) -> float | None:
        if self.elapsed_seconds <= 0 or self.frame.empty:
            return None
        return self.tiles_scored / self.elapsed_seconds
