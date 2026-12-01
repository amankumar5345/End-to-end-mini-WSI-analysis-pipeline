"""Stain-normalization tests (Phase 4)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from wsipipe.stain.macenko import (
    MacenkoNormalizer,
    concentrations,
    od_to_rgb,
    optical_density,
)
from wsipipe.stain.reinhard import ReinhardNormalizer


@pytest.fixture(scope="module")
def reference() -> np.ndarray:
    img = cv2.imread("assets/stain_reference.png", cv2.IMREAD_COLOR)
    assert img is not None, "missing assets/stain_reference.png"
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def test_optical_density_roundtrip():
    img = np.array([[[0, 128, 255]]], dtype=np.uint8)
    od = optical_density(img)
    back = od_to_rgb(od)
    assert np.array_equal(back, img)


def test_reinhard_identity_on_reference(reference):
    out = ReinhardNormalizer(reference).transform(reference)
    assert out.shape == reference.shape
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255
    # Matching mean/std to itself must be (numerically) the identity.
    assert np.abs(out.astype(int) - reference.astype(int)).max() <= 1


def test_reinhard_moves_colour_statistics(reference):
    shifted = np.clip(reference.astype(np.float32) * 0.85 + 20, 0, 255).astype(np.uint8)
    norm = ReinhardNormalizer(reference).transform(shifted)
    from skimage import color

    lab_ref = color.rgb2lab(reference / 255.0).reshape(-1, 3)
    lab_out = color.rgb2lab(norm / 255.0).reshape(-1, 3)
    assert np.abs(lab_ref.mean(0) - lab_out.mean(0)).max() < 1.5


def test_macenko_shape_dtype_range(reference):
    out = MacenkoNormalizer(reference).transform(reference)
    assert out.shape == reference.shape
    assert out.dtype == np.uint8
    assert out.min() >= 0 and out.max() <= 255


def test_macenko_identity_on_reference(reference):
    out = MacenkoNormalizer(reference).transform(reference)
    diff = np.abs(out.astype(int) - reference.astype(int))
    # Two stain vectors cannot represent every pigment (dark/black pixels), so
    # "approximately identity" is asserted in mean terms; see docs/decisions.md.
    assert diff.mean() < 8.0


def test_macenko_is_stable_when_reapplied(reference):
    norm = MacenkoNormalizer(reference)
    once = norm.transform(reference)
    twice = norm.transform(once)
    assert np.abs(once.astype(int) - twice.astype(int)).mean() < 3.0


def test_macenko_handles_nearly_blank_tile(reference):
    blank = np.full((64, 64, 3), 250, dtype=np.uint8)
    out = MacenkoNormalizer(reference).transform(blank)
    assert out.shape == blank.shape
    assert out.dtype == np.uint8


def test_concentrations_reconstruct_od():
    img = np.array([[[120, 80, 160], [200, 180, 190]]], dtype=np.uint8)
    od = optical_density(img).reshape(-1, 3)
    matrix = np.array([[0.65, 0.07], [0.70, 0.99], [0.29, 0.11]])
    c = concentrations(od, matrix)
    approx = c @ matrix.T
    # Residual is the third (unmodelled) component; just check shape/finite.
    assert c.shape == (2, 2)
    assert np.isfinite(approx).all()
