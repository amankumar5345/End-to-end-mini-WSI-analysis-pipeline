"""Macenko stain normalisation, implemented from scratch.

Reference: Macenko et al., "A method for normalizing histology slides for
quantitative analysis", ISBI 2009.
"""

from __future__ import annotations

import numpy as np


def optical_density(rgb: np.ndarray) -> np.ndarray:
    """OD = -log10((I + 1) / 255) for uint8 RGB (I=255 -> 0, I=0 -> 2.408)."""
    img = rgb.astype(np.float64)
    return -np.log10((img + 1.0) / 255.0)


# A pixel counts as stained when its largest channel optical density exceeds
# ``STAIN_OD_THRESHOLD`` (the same 0.15 used as Macenko's beta). Tiles with
# fewer stained pixels than the limits below are returned unchanged: fitting
# stain vectors to glass/background produces arbitrary colours (a blank white
# tile previously came back almost black).
STAIN_OD_THRESHOLD = 0.15
MIN_STAINED_FRACTION = 0.01
MIN_STAINED_PIXELS = 64


def stained_fraction(rgb: np.ndarray, od_threshold: float = STAIN_OD_THRESHOLD) -> float:
    """Fraction of pixels whose maximum channel optical density exceeds the threshold."""
    od = optical_density(rgb[..., :3]).reshape(-1, 3)
    if od.size == 0:
        return 0.0
    return float((od.max(axis=1) > od_threshold).mean())


def has_sufficient_stain(
    rgb: np.ndarray,
    *,
    od_threshold: float = STAIN_OD_THRESHOLD,
    min_fraction: float = MIN_STAINED_FRACTION,
    min_pixels: int = MIN_STAINED_PIXELS,
) -> bool:
    """True when a tile has enough stained pixels for stain normalization."""
    n = rgb.shape[0] * rgb.shape[1]
    if n == 0:
        return False
    frac = stained_fraction(rgb, od_threshold)
    return frac * n >= max(min_pixels, min_fraction * n)


def od_to_rgb(od: np.ndarray) -> np.ndarray:
    # OD is bounded by the 8-bit dynamic range (0..2.408). Clipping also avoids
    # overflow when a tile contains no usable stain (negative concentrations).
    od = np.clip(od, -0.01, 2.5)
    rgb = 10.0 ** (-od) * 255.0 - 1.0
    return np.clip(np.rint(rgb), 0, 255).astype(np.uint8)


def _stain_matrix(od_flat: np.ndarray, beta: float = 0.15, alpha: float = 1.0) -> np.ndarray:
    """Estimate a 3x2 matrix of unit haematoxylin/eosin stain vectors."""
    # Remove near-transparent (glass) pixels: low optical density in all channels.
    keep = np.all(od_flat > beta, axis=1)
    od = od_flat[keep]
    if od.shape[0] < 10:
        # Degenerate, nearly unstained tile: use canonical H&E vectors.
        return np.array([[0.650, 0.072], [0.704, 0.990], [0.286, 0.105]])
    cov = np.cov(od.T)
    eigvals, eigvecs = np.linalg.eigh(cov)
    order = np.argsort(eigvals)[::-1]
    eigvecs = eigvecs[:, order[:2]]
    # Eigenvector signs are arbitrary. Orient both towards positive optical
    # density so the polar angles do not straddle the atan2 branch cut at pi
    # (which would collapse the two recovered stain vectors onto each other).
    for j in range(eigvecs.shape[1]):
        if eigvecs[:, j].sum() < 0:
            eigvecs[:, j] *= -1.0
    proj = od @ eigvecs
    phi = np.arctan2(proj[:, 1], proj[:, 0])
    min_phi = np.percentile(phi, alpha)
    max_phi = np.percentile(phi, 100.0 - alpha)
    v1 = eigvecs @ np.array([np.cos(min_phi), np.sin(min_phi)])
    v2 = eigvecs @ np.array([np.cos(max_phi), np.sin(max_phi)])
    # Haematoxylin is the vector with the larger red optical density.
    if v1[0] < v2[0]:
        v1, v2 = v2, v1
    matrix = np.stack([v1, v2], axis=1)
    # Orient both vectors so they point away from white (positive OD).
    for j in range(2):
        if matrix[:, j].sum() < 0:
            matrix[:, j] *= -1.0
    norms = np.linalg.norm(matrix, axis=0, keepdims=True)
    return matrix / np.maximum(norms, 1e-8)


def concentrations(od_flat: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Least-squares stain concentrations, shape (N, 2)."""
    return np.linalg.lstsq(matrix, od_flat.T, rcond=None)[0].T


class MacenkoNormalizer:
    """Fit stain vectors + reference concentrations once, then transform tiles."""

    def __init__(
        self,
        reference_rgb: np.ndarray,
        *,
        beta: float = 0.15,
        alpha: float = 1.0,
        max_candidates: int = 100_000,
        seed: int = 42,
    ):
        if reference_rgb.ndim != 3 or reference_rgb.shape[2] != 3:
            raise ValueError("reference must be HxWx3 RGB")
        self.beta = float(beta)
        self.alpha = float(alpha)
        od = optical_density(reference_rgb).reshape(-1, 3)
        if od.shape[0] > max_candidates:
            rng = np.random.default_rng(seed)
            idx = rng.choice(od.shape[0], size=max_candidates, replace=False)
            od = od[idx]
        self.reference_matrix = _stain_matrix(od, self.beta, self.alpha)
        c = concentrations(od, self.reference_matrix)
        self.reference_max = np.percentile(c, 99, axis=0) + 1e-8

    def transform(self, rgb: np.ndarray) -> np.ndarray:
        return self.transform_with_status(rgb)[0]

    def transform_with_status(self, rgb: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return ``(normalized, fallback)``; ``fallback`` means returned unchanged."""
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("image must be HxWx3 RGB")
        if not has_sufficient_stain(rgb):
            return rgb.copy(), True
        shape = rgb.shape
        od = optical_density(rgb).reshape(-1, 3)
        matrix = _stain_matrix(od, self.beta, self.alpha)
        c = concentrations(od, matrix)
        source_max = np.percentile(c, 99, axis=0) + 1e-8
        c = c * (self.reference_max / source_max)
        od_norm = c @ self.reference_matrix.T
        return od_to_rgb(od_norm.reshape(shape)), False


def normalize_macenko(
    reference_rgb: np.ndarray, rgb: np.ndarray, *, beta: float = 0.15, alpha: float = 1.0
) -> np.ndarray:
    return MacenkoNormalizer(reference_rgb, beta=beta, alpha=alpha).transform(rgb)
