"""Tile quality-control metrics.

All metrics operate on an RGB uint8 tile and are deliberately cheap: they are
computed for every tile in a slide before inference.

Heuristics implemented (guide Phase 3):
* focus: variance of Laplacian, Tenengrad, FFT high-frequency energy ratio
* pen/marker ink: HSV blue/green + low-value/low-saturation black
* tissue folds: dark, highly saturated regions (heuristic; not clinically
  validated and not checked against hand labels in this repository)
* low contrast / empty: grayscale standard deviation
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import cv2
import numpy as np

from wsipipe.config import QCThresholds


@dataclass
class TileQCMetrics:
    lap_var: float
    tenengrad: float
    fft_hf_ratio: float
    gray_std: float
    ink_fraction: float
    fold_fraction: float
    tissue_fraction: float = 1.0
    passed: bool = True
    reasons: list[str] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)


def variance_of_laplacian(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(cv2.Laplacian(gray, cv2.CV_64F).var())


def tenengrad(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3)
    return float(np.mean(gx * gx + gy * gy))


def fft_high_frequency_ratio(rgb: np.ndarray, cutoff: float = 0.15) -> float:
    """Fraction of spectral energy above ``cutoff`` (cycles/pixel, 0..0.5)."""
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255.0
    h, w = gray.shape
    spectrum = np.fft.fftshift(np.fft.fft2(gray))
    power = np.abs(spectrum) ** 2
    cy, cx = h // 2, w // 2
    yy, xx = np.ogrid[:h, :w]
    radius = np.sqrt((yy - cy) ** 2 + (xx - cx) ** 2) / (min(h, w) / 2.0)
    total = float(power.sum())
    if total <= 0:
        return 0.0
    return float(power[radius > cutoff].sum() / total)


def ink_fraction(rgb: np.ndarray) -> float:
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    h, s, v = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    blue = (h >= 90) & (h <= 125) & (s >= 120) & (v >= 20)
    green = (h >= 35) & (h <= 85) & (s >= 70) & (v >= 30)
    black = (v < 60) & (s < 80)
    return float((blue | green | black).mean())


def fold_fraction(rgb: np.ndarray) -> float:
    """Heuristic: dark, highly saturated (dense purple) pixels."""
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    s, v = hsv[:, :, 1], hsv[:, :, 2]
    return float(((v < 90) & (s > 90)).mean())


def gray_std(rgb: np.ndarray) -> float:
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    return float(gray.std())


def assess_tile(
    rgb: np.ndarray,
    thresholds: QCThresholds | None = None,
    *,
    tissue_fraction: float | None = None,
) -> TileQCMetrics:
    m = TileQCMetrics(
        lap_var=variance_of_laplacian(rgb),
        tenengrad=tenengrad(rgb),
        fft_hf_ratio=fft_high_frequency_ratio(rgb),
        gray_std=gray_std(rgb),
        ink_fraction=ink_fraction(rgb),
        fold_fraction=fold_fraction(rgb),
        tissue_fraction=1.0 if tissue_fraction is None else float(tissue_fraction),
    )
    return apply_thresholds(m, thresholds or QCThresholds())


def apply_thresholds(
    metrics: TileQCMetrics,
    thresholds: QCThresholds,
    *,
    tissue_fraction: float | None = None,
) -> TileQCMetrics:
    """Re-apply QC thresholds to already measured metrics.

    The UI keeps raw tile scores cached and calls this on every threshold
    change, so sliders do not re-read the slide or recompute image metrics.
    """
    tf = metrics.tissue_fraction if tissue_fraction is None else float(tissue_fraction)
    reasons: list[str] = []
    if metrics.lap_var < thresholds.lap_var_min:
        reasons.append("blur_laplacian")
    if metrics.tenengrad < thresholds.tenengrad_min:
        reasons.append("blur_tenengrad")
    if metrics.fft_hf_ratio < thresholds.fft_hf_ratio_min:
        reasons.append("blur_fft")
    if metrics.gray_std < thresholds.gray_std_min:
        reasons.append("low_contrast")
    if metrics.ink_fraction > thresholds.max_ink_fraction:
        reasons.append("ink")
    if metrics.fold_fraction > thresholds.max_fold_fraction:
        reasons.append("fold")
    if tf < thresholds.min_tissue_fraction:
        reasons.append("low_tissue")
    return TileQCMetrics(
        lap_var=metrics.lap_var,
        tenengrad=metrics.tenengrad,
        fft_hf_ratio=metrics.fft_hf_ratio,
        gray_std=metrics.gray_std,
        ink_fraction=metrics.ink_fraction,
        fold_fraction=metrics.fold_fraction,
        tissue_fraction=tf,
        passed=not reasons,
        reasons=reasons,
    )
