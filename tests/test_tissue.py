"""Tissue-detection tests (Phase 1), including blank-slide handling."""

from __future__ import annotations

import numpy as np
import pytest

from tests.conftest import pink_tissue
from wsipipe.config import TissueConfig
from wsipipe.io.reader import SlideReader
from wsipipe.tissue.detect import (
    TissueMask,
    detect_tissue,
    detect_tissue_slide,
    overlay_mask,
)


def test_blank_slide_produces_empty_mask():
    white = np.full((256, 256, 3), 255, dtype=np.uint8)
    mask = detect_tissue(white)
    assert mask.shape == (256, 256)
    assert mask.dtype == np.uint8
    assert mask.sum() == 0


def test_near_white_compression_noise_is_empty():
    rng = np.random.default_rng(0)
    noisy = np.clip(255 - rng.integers(0, 4, size=(256, 256, 3)), 0, 255).astype(np.uint8)
    mask = detect_tissue(noisy)
    assert mask.mean() < 0.01


def test_synthetic_tissue_is_detected():
    img = pink_tissue(256)
    mask = detect_tissue(img)
    expected = np.pi * (256 * 0.3) ** 2 / 256**2
    assert 0.15 < mask.mean() < 0.45
    # Centre of the blob is tissue.
    assert mask[128, 128] == 1
    # Corner is glass.
    assert mask[0, 0] == 0
    assert expected > 0


def test_invalid_shape_raises():
    with pytest.raises(ValueError):
        detect_tissue(np.zeros((10, 10), dtype=np.uint8))


def test_overlay_shape():
    img = pink_tissue(128)
    mask = detect_tissue(img)
    out = overlay_mask(img, mask)
    assert out.shape == img.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, img)


def test_slide_detection(small_slide):
    with SlideReader(small_slide) as reader:
        tissue = detect_tissue_slide(reader, max_px=512)
        assert tissue.mask.dtype == np.uint8
        assert 0.05 < tissue.tissue_fraction < 0.95
        assert tissue.scale_x > 1
        # Mapping back to level 0 must work and stay within [0, 1].
        frac = tissue.fraction_in_region(0, 0, reader.dimensions[0], reader.dimensions[1])
        assert frac == pytest.approx(tissue.tissue_fraction, abs=0.05)


def test_blank_slide_object_is_empty():
    """Unit-level equivalent of a slide with no tissue."""
    tm = TissueMask(
        mask=np.zeros((64, 64), dtype=np.uint8),
        scale_x=20.0,
        scale_y=20.0,
        source_shape=(64, 64),
    )
    assert tm.is_empty
    assert tm.tissue_fraction == 0.0
    assert tm.fraction_in_region(0, 0, 100, 100) == 0.0


def test_min_tissue_fraction_suppresses_speckle():
    img = np.full((256, 256, 3), 255, dtype=np.uint8)
    img[10:14, 10:14] = (200, 150, 180)
    cfg = TissueConfig(min_tissue_fraction=0.01, min_object_px=1)
    assert detect_tissue(img, cfg).sum() == 0


def test_manual_threshold_and_value_channel():
    img = pink_tissue(256)
    manual = detect_tissue(
        img,
        TissueConfig(threshold_mode="manual", manual_threshold=20, min_object_px=1),
    )
    assert manual.mean() > 0.1
    empty = detect_tissue(
        img,
        TissueConfig(threshold_mode="manual", manual_threshold=250, min_object_px=1),
    )
    assert empty.sum() == 0
    value = detect_tissue(
        img, TissueConfig(channel="value", threshold_mode="otsu", min_object_px=1)
    )
    assert value[128, 128] == 1
    combined = detect_tissue(
        img, TissueConfig(channel="max_sv", threshold_mode="otsu", min_object_px=1)
    )
    assert combined.mean() > 0.1


def test_invalid_tissue_channels_raise():
    img = pink_tissue(64)
    with pytest.raises(ValueError):
        detect_tissue(img, TissueConfig(channel="blue"))
    with pytest.raises(ValueError):
        detect_tissue(img, TissueConfig(threshold_mode="magic"))
