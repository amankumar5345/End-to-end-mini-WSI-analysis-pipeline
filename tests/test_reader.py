"""Tests for the OpenSlide wrapper (Phase 1)."""

from __future__ import annotations

import numpy as np
import pytest

from wsipipe.io.reader import SlideError, SlideReader


def test_metadata(small_slide):
    with SlideReader(small_slide) as reader:
        info = reader.info()
        assert info.width == 2220
        assert info.height == 2967
        assert info.level_count >= 1
        assert info.mpp_x == pytest.approx(0.499, abs=1e-3)
        assert info.objective_power == pytest.approx(20.0)
        assert reader.base_mpp == pytest.approx(0.499, abs=1e-3)


def test_read_region_shape_and_dtype(small_slide):
    with SlideReader(small_slide) as reader:
        tile = reader.read_region(100, 200, 256, 256)
        assert tile.shape == (256, 256, 3)
        assert tile.dtype == np.uint8
        assert tile.mean() > 0


def test_out_of_bounds_is_padded_white(small_slide):
    with SlideReader(small_slide) as reader:
        width, height = reader.dimensions
        tile = reader.read_region(width - 16, height - 16, 64, 64)
        assert tile.shape == (64, 64, 3)
        # Bottom-right (outside the slide) must be white padding, not black.
        assert int(tile[-1, -1].min()) >= 250


def test_thumbnail_respects_max_size(small_slide):
    with SlideReader(small_slide) as reader:
        thumb = reader.thumbnail(max_px=512)
        assert max(thumb.shape[:2]) <= 512
        assert thumb.dtype == np.uint8


def test_level_selection(small_slide):
    with SlideReader(small_slide) as reader:
        base = reader.base_mpp
        assert reader.level_for_mpp(base) == 0
        level = reader.level_for_mpp(base * 4)
        assert 0 <= level < reader.level_count
        assert reader.level_downsamples[level] <= 4 * 1.05


def test_invalid_level_raises(small_slide):
    with SlideReader(small_slide) as reader:
        with pytest.raises(SlideError):
            reader.read_region(0, 0, 16, 16, level=99)


def test_missing_file_raises(tmp_path):
    with pytest.raises(SlideError):
        SlideReader(tmp_path / "nope.svs")


def test_region_roundtrip_within_level(small_slide):
    """A tile must equal the corresponding crop of a larger read."""
    with SlideReader(small_slide) as reader:
        big = reader.read_region(512, 512, 768, 768, level=0)
        tile = reader.read_region(768, 768, 256, 256, level=0)
        assert np.array_equal(tile, big[256:512, 256:512])


def test_pyramid_level_mapping(full_slide):
    """A level>0 tile must match the same physical area read at level 0."""
    import cv2

    with SlideReader(full_slide) as reader:
        if reader.level_count < 2:
            pytest.skip("slide has no pyramid")
        level = 1
        ds = reader.level_downsamples[level]
        x, y = 4096, 4096
        tile = reader.read_region(x, y, 256, 256, level=level)
        big = reader.read_region(x, y, int(256 * ds), int(256 * ds), level=0)
        resized = cv2.resize(big, (256, 256), interpolation=cv2.INTER_AREA)
        # JPEG/JPEG2000 decoding differences exist, so compare coarse colour.
        diff = np.abs(tile.astype(np.float32) - resized.astype(np.float32)).mean()
        assert diff < 25
