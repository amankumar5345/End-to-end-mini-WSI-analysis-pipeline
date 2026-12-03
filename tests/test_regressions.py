"""Regression tests for bugs confirmed during the 2026-12 audit.

Each test names the bug it guards. None of them need OpenSlide, torch or a
downloaded slide: they use small in-memory readers.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from wsipipe.config import QCThresholds, TilingConfig
from wsipipe.infer.heatmap import build_probability_map
from wsipipe.stain.macenko import MacenkoNormalizer, has_sufficient_stain
from wsipipe.stain.reinhard import ReinhardNormalizer
from wsipipe.tiling.geometry import read_size_for, read_tile, tile_extent0, tile_read_size
from wsipipe.tissue.detect import TissueMask

from .conftest import pink_tissue


class ArrayReader:
    """In-memory single-level reader with configurable microns-per-pixel."""

    def __init__(self, rgb: np.ndarray, mpp: float):
        self._rgb = rgb
        self.base_mpp = mpp
        self.path = Path("memory.svs")
        self.level_downsamples = (1.0,)
        self.level_dimensions = ((rgb.shape[1], rgb.shape[0]),)
        self.level_count = 1
        self.reads: list[tuple[int, int, int, int, int]] = []

    @property
    def dimensions(self) -> tuple[int, int]:
        return self._rgb.shape[1], self._rgb.shape[0]

    def level_for_mpp(self, target_mpp: float) -> int:
        return 0

    def read_region(self, x, y, w, h, level=0, pad_value=255):
        self.reads.append((x, y, w, h, level))
        canvas = np.full((h, w, 3), pad_value, dtype=np.uint8)
        H, W = self._rgb.shape[:2]
        x1, y1 = min(x + w, W), min(y + h, H)
        if x1 > x and y1 > y:
            canvas[: y1 - y, : x1 - x] = self._rgb[y:y1, x:x1]
        return canvas


def _full_mask(reader: ArrayReader, scale: float = 8.0) -> TissueMask:
    w, h = reader.dimensions
    mask = np.ones((int(h / scale), int(w / scale)), dtype=np.uint8)
    return TissueMask(mask=mask, scale_x=scale, scale_y=scale, source_shape=mask.shape)


# --- magnification mismatch (40x slide without a 2x pyramid level) -------------


def test_read_size_keeps_native_level_within_tolerance():
    # CMU (0.499 um/px) and CAMELYON16 level 1 (~0.486 um/px) must stay unchanged so
    # the deployed model sees exactly what it was trained on.
    assert read_size_for(256, 0.499, 0.5) == 256
    assert read_size_for(256, 0.486, 0.5) == 256


def test_read_size_resamples_40x_level():
    # JP2K-33003-1 (0.2498 um/px) and Huron-1-40x (0.2 um/px) only have a 40x base level.
    assert read_size_for(256, 0.25, 0.5) == 512
    assert read_size_for(256, 0.2, 0.5) == 640


def test_build_tiles_on_40x_slide_covers_20x_field_of_view():
    from wsipipe.tiling.tiler import build_tiles

    reader = ArrayReader(np.full((2048, 2048, 3), 180, dtype=np.uint8), mpp=0.25)
    grid = build_tiles(reader, _full_mask(reader), TilingConfig(tile_size_px=256), target_mpp=0.5)
    assert len(grid.tiles) == 16  # 2048 / 512 per side
    row = grid.tiles.iloc[0]
    assert int(row["size"]) == 256
    assert int(row["read_size"]) == 512
    assert row["mpp"] == pytest.approx(0.5)
    assert np.diff(sorted(grid.tiles["x"].unique())).tolist() == [512, 512, 512]
    assert tile_extent0(row, reader.level_downsamples) == pytest.approx(512)
    rgb = read_tile(reader, row)
    assert rgb.shape == (256, 256, 3)
    assert reader.reads[-1][2:4] == (512, 512)


def test_legacy_manifest_without_read_size_still_reads_size():
    row = pd.Series({"x": 0, "y": 0, "level": 0, "size": 128})
    assert tile_read_size(row) == 128
    row_nan = pd.Series({"x": 0, "y": 0, "level": 0, "size": 128, "read_size": np.nan})
    assert tile_read_size(row_nan) == 128


def test_heatmap_uses_tile_footprint_not_output_size():
    preds = pd.DataFrame([{"x": 0, "y": 0, "level": 0, "size": 256, "read_size": 512, "prob": 0.9}])
    prob, covered = build_probability_map(preds, (100, 100), (1000, 1000), {0: 1.0})
    # 512 level-0 px of a 1000 px slide on a 100 px map -> ~51 px, not ~26 px.
    assert covered[:, 0].sum() in (51, 52)
    assert np.nanmax(prob) == pytest.approx(0.9)


# --- QC cap took the first N tiles in raster order (top of the slide only) ------


def test_qc_sample_is_spatially_representative():
    from wsipipe.pipeline import sample_tiles

    tiles = pd.DataFrame({"y": np.repeat(np.arange(100), 10), "x": np.tile(np.arange(10), 100)})
    subset = sample_tiles(tiles, 100, seed=42)
    assert len(subset) == 100
    assert subset["y"].max() > 80  # the old iloc[:100] slice stopped at y == 9
    assert subset.index.is_monotonic_increasing
    again = sample_tiles(tiles, 100, seed=42)
    assert subset.index.tolist() == again.index.tolist()
    assert sample_tiles(tiles, 0).equals(tiles)


# --- stain normalization painted blank tiles -----------------------------------


@pytest.fixture(scope="module")
def reference() -> np.ndarray:
    return pink_tissue(256)


def test_macenko_returns_blank_tile_unchanged(reference):
    blank = np.full((64, 64, 3), 255, dtype=np.uint8)
    out, fallback = MacenkoNormalizer(reference).transform_with_status(blank)
    assert fallback is True
    assert np.array_equal(out, blank)  # previously came back almost black


def test_reinhard_returns_background_tile_unchanged(reference):
    rng = np.random.default_rng(0)
    glass = np.clip(245 + rng.normal(0, 2, (64, 64, 3)), 0, 255).astype(np.uint8)
    out, fallback = ReinhardNormalizer(reference).transform_with_status(glass)
    assert fallback is True
    assert np.array_equal(out, glass)


def test_stained_tile_is_still_normalized(reference):
    tile = pink_tissue(128)
    assert has_sufficient_stain(tile)
    out, fallback = MacenkoNormalizer(reference).transform_with_status(tile)
    assert fallback is False
    assert out.shape == tile.shape and out.dtype == np.uint8


# --- QC thresholds must not change silently -------------------------------------


def test_default_qc_thresholds_unchanged():
    t = QCThresholds()
    assert (t.lap_var_min, t.tenengrad_min, t.fft_hf_ratio_min, t.gray_std_min) == (
        100.0,
        100.0,
        0.005,
        10.0,
    )
    assert (t.max_ink_fraction, t.max_fold_fraction, t.min_tissue_fraction) == (0.05, 0.30, 0.5)


# --- thumbnails decoded a whole pyramid level in one read -----------------------


def test_blockwise_thumbnail_matches_single_read(small_slide):
    from wsipipe.io.reader import SlideReader

    with SlideReader(small_slide) as reader:
        single = reader.thumbnail(max_px=700)
        reader.THUMBNAIL_SINGLE_READ_MAX_PIXELS = 1  # force the block path
        blocks = reader.thumbnail(max_px=700)
    assert single.shape == blocks.shape
    assert np.abs(single.astype(np.int16) - blocks).mean() < 4.0
