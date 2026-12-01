"""QC metric tests on synthetic images (Phase 3)."""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from tests.conftest import checkerboard, pink_tissue
from wsipipe.config import QCThresholds
from wsipipe.qc.metrics import (
    apply_thresholds,
    assess_tile,
    fft_high_frequency_ratio,
    fold_fraction,
    gray_std,
    ink_fraction,
    tenengrad,
    variance_of_laplacian,
)


def test_focus_metrics_decrease_with_blur():
    sharp = checkerboard()
    blurred = cv2.GaussianBlur(sharp, (0, 0), sigmaX=4)
    assert variance_of_laplacian(sharp) > variance_of_laplacian(blurred)
    assert tenengrad(sharp) > tenengrad(blurred)
    assert fft_high_frequency_ratio(sharp) > fft_high_frequency_ratio(blurred)


def test_focus_metrics_are_monotonic_over_blur_sweep():
    sharp = checkerboard(square=4)
    last = None
    for sigma in [0.0, 1.0, 2.0, 4.0, 8.0]:
        img = cv2.GaussianBlur(sharp, (0, 0), sigmaX=sigma) if sigma > 0 else sharp
        value = variance_of_laplacian(img)
        if last is not None:
            # At extreme blur both values are ~0; allow tiny numerical noise.
            assert value <= last * 1.05 + 1.0
        last = value


def test_uniform_image_has_no_contrast():
    flat = np.full((128, 128, 3), 200, dtype=np.uint8)
    assert gray_std(flat) == pytest.approx(0.0, abs=1e-6)
    metrics = assess_tile(flat, QCThresholds())
    assert not metrics.passed
    assert "low_contrast" in metrics.reasons


def test_ink_detection_on_blue_marker():
    tile = pink_tissue(256)
    tile[40:200, 40:80] = (20, 40, 200)  # synthetic blue marker
    frac = ink_fraction(tile)
    assert frac > 0.02
    metrics = assess_tile(tile, QCThresholds())
    assert "ink" in metrics.reasons


def test_no_ink_on_clean_tissue():
    tile = pink_tissue(256)
    assert ink_fraction(tile) < 0.02


def test_fold_heuristic_on_dark_saturated_patch():
    tile = pink_tissue(256)
    tile[40:220, 40:180] = (55, 10, 70)
    assert fold_fraction(tile) > 0.02
    metrics = assess_tile(tile, QCThresholds())
    assert "fold" in metrics.reasons


def test_blurred_tile_fails_qc():
    tile = cv2.GaussianBlur(pink_tissue(256), (0, 0), sigmaX=6)
    metrics = assess_tile(tile, QCThresholds(lap_var_min=40, tenengrad_min=30, gray_std_min=5))
    assert not metrics.passed
    assert any(r.startswith("blur") for r in metrics.reasons)


def test_metrics_dict_is_json_friendly():
    import json

    m = assess_tile(checkerboard(), QCThresholds())
    json.dumps(m.to_dict())
    assert {
        "lap_var",
        "tenengrad",
        "fft_hf_ratio",
        "gray_std",
        "ink_fraction",
        "fold_fraction",
    }.issubset(m.to_dict())


def test_thresholds_can_be_reapplied_without_recomputing_metrics():
    m = assess_tile(pink_tissue(256), QCThresholds())
    relaxed = apply_thresholds(
        m,
        QCThresholds(
            lap_var_min=0,
            tenengrad_min=0,
            fft_hf_ratio_min=0,
            gray_std_min=0,
            max_ink_fraction=1,
            max_fold_fraction=1,
            min_tissue_fraction=0,
        ),
    )
    assert relaxed.passed
    assert relaxed.reasons == []
    strict = apply_thresholds(m, QCThresholds(lap_var_min=1e9))
    assert not strict.passed
    assert "blur_laplacian" in strict.reasons
    # Raw measurements are unchanged by thresholding.
    assert strict.lap_var == m.lap_var
    assert strict.tenengrad == m.tenengrad
