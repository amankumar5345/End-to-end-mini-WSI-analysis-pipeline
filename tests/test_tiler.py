"""Tiling and lazy-dataset tests (Phase 2)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wsipipe.config import Config, TilingConfig
from wsipipe.io.reader import SlideReader
from wsipipe.pipeline import prepare_tissue
from wsipipe.tiling.dataset import TileDataset, build_transform
from wsipipe.tiling.tiler import TILE_COLUMNS, build_tiles, read_tiles, write_tiles
from wsipipe.tissue.detect import TissueMask


def _tissues(small_slide, cfg: Config):
    with SlideReader(small_slide) as reader:
        tissue, _ = prepare_tissue(reader, cfg)
    return tissue


def test_tiles_are_tissue_rich(small_slide):
    cfg = Config()
    cfg.tiling = TilingConfig(tile_size_px=256, tissue_threshold=0.5, max_tiles=40)
    tissue = _tissues(small_slide, cfg)
    with SlideReader(small_slide) as reader:
        grid = build_tiles(reader, tissue, cfg.tiling, target_mpp=cfg.io.target_mpp)
        assert list(grid.tiles.columns) == TILE_COLUMNS
        assert len(grid.tiles) > 0
        assert (grid.tiles["tissue_fraction"] >= 0.5 - 1e-6).all()
        assert grid.tiles["tile_id"].is_unique
        assert grid.tiles["x"].max() < reader.dimensions[0]
        assert grid.tiles["y"].max() < reader.dimensions[1]


def test_coordinate_roundtrip(small_slide):
    """A stored coordinate must read back the exact pixels it refers to."""
    cfg = Config()
    cfg.tiling = TilingConfig(tile_size_px=256, tissue_threshold=0.6, max_tiles=10)
    tissue = _tissues(small_slide, cfg)
    with SlideReader(small_slide) as reader:
        grid = build_tiles(reader, tissue, cfg.tiling, target_mpp=cfg.io.target_mpp)
        row = grid.tiles.iloc[0]
        assert row["level"] == 0
        x, y = int(row["x"]), int(row["y"])
        if x >= 128 and y >= 128:
            big = reader.read_region(x - 128, y - 128, 512, 512, int(row["level"]))
            crop = big[128:384, 128:384]
        else:
            big = reader.read_region(x, y, 512, 512, int(row["level"]))
            crop = big[0:256, 0:256]
        tile = reader.read_region(x, y, int(row["size"]), int(row["size"]), int(row["level"]))
        assert np.array_equal(tile, crop)


def test_empty_mask_yields_no_tiles(small_slide):
    cfg = Config()
    empty = TissueMask(
        mask=np.zeros((64, 64), dtype=np.uint8), scale_x=20.0, scale_y=20.0, source_shape=(64, 64)
    )
    with SlideReader(small_slide) as reader:
        grid = build_tiles(reader, empty, cfg.tiling, target_mpp=cfg.io.target_mpp)
        assert grid.tiles.empty
        assert list(grid.tiles.columns) == TILE_COLUMNS


def test_parquet_roundtrip(small_slide, tmp_path):
    cfg = Config()
    cfg.tiling = TilingConfig(max_tiles=5)
    tissue = _tissues(small_slide, cfg)
    with SlideReader(small_slide) as reader:
        grid = build_tiles(reader, tissue, cfg.tiling, target_mpp=cfg.io.target_mpp)
    path = write_tiles(grid.tiles, tmp_path / "tiles.parquet")
    loaded = read_tiles(path)
    pd.testing.assert_frame_equal(grid.tiles, loaded, check_dtype=False)
    assert loaded.iloc[0]["tile_id"] == grid.tiles.iloc[0]["tile_id"]


def test_dataset_returns_normalised_tensor(small_slide):
    cfg = Config()
    cfg.tiling = TilingConfig(max_tiles=4)
    tissue = _tissues(small_slide, cfg)
    with SlideReader(small_slide) as reader:
        grid = build_tiles(reader, tissue, cfg.tiling, target_mpp=cfg.io.target_mpp)
    ds = TileDataset(
        grid.tiles,
        {grid.slide_id: str(small_slide)},
        transform=build_transform(224, [0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
        return_meta=True,
    )
    item = ds[0]
    assert tuple(item["image"].shape) == (3, 224, 224)
    assert item["image"].dtype.is_floating_point
    assert item["slide_id"] == grid.slide_id
    assert item["x"] == int(grid.tiles.iloc[0]["x"])


def test_duplicate_slide_coordinates_not_generated(small_slide):
    cfg = Config()
    cfg.tiling = TilingConfig(max_tiles=20)
    tissue = _tissues(small_slide, cfg)
    with SlideReader(small_slide) as reader:
        grid = build_tiles(reader, tissue, cfg.tiling, target_mpp=cfg.io.target_mpp)
    assert not grid.tiles.duplicated(subset=["slide_id", "x", "y"]).any()


def test_pyramid_tiling_uses_level(full_slide):
    with SlideReader(full_slide) as reader:
        if reader.level_count < 2:
            pytest.skip("slide has no pyramid")
        cfg = Config()
        cfg.io.target_mpp = (reader.base_mpp or 0.5) * 4
        cfg.tiling = TilingConfig(tissue_threshold=0.3, max_tiles=5)
        tissue, _ = prepare_tissue(reader, cfg)
        grid = build_tiles(reader, tissue, cfg.tiling, target_mpp=cfg.io.target_mpp)
        assert grid.level == 1
        assert len(grid.tiles) > 0
        row = grid.tiles.iloc[0]
        tile = reader.read_region(row.x, row.y, int(row["size"]), int(row["size"]), grid.level)
        assert tile.shape == (256, 256, 3)


def test_max_tiles_is_reproducible(small_slide):
    cfg = Config()
    cfg.tiling = TilingConfig(max_tiles=7)
    tissue = _tissues(small_slide, cfg)
    with SlideReader(small_slide) as reader:
        a = build_tiles(reader, tissue, cfg.tiling, target_mpp=cfg.io.target_mpp, seed=42)
        b = build_tiles(reader, tissue, cfg.tiling, target_mpp=cfg.io.target_mpp, seed=42)
    assert a.tiles["tile_id"].tolist() == b.tiles["tile_id"].tolist()
