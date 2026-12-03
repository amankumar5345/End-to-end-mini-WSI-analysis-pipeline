"""Reinhard stain normalization (LAB mean/std matching), implemented from scratch."""

from __future__ import annotations

import warnings

import numpy as np
from skimage import color

from wsipipe.stain.macenko import has_sufficient_stain


def _to_lab(rgb: np.ndarray) -> np.ndarray:
    return color.rgb2lab(rgb.astype(np.float64) / 255.0)


def _from_lab(lab: np.ndarray) -> np.ndarray:
    lab = np.clip(lab, [0.0, -128.0, -128.0], [100.0, 127.0, 127.0])
    with warnings.catch_warnings():
        # Out-of-gamut LAB values are expected after mean/std matching; skimage
        # clips them to sRGB and warns. That is the intended behaviour.
        warnings.simplefilter("ignore", UserWarning)
        rgb = color.lab2rgb(lab)
    return np.clip(np.rint(rgb * 255.0), 0, 255).astype(np.uint8)


class ReinhardNormalizer:
    """Match the LAB mean and standard deviation of a source to a reference."""

    def __init__(self, reference_rgb: np.ndarray):
        if reference_rgb.ndim != 3 or reference_rgb.shape[2] != 3:
            raise ValueError("reference must be HxWx3 RGB")
        ref = _to_lab(reference_rgb).reshape(-1, 3)
        self.reference_mean = ref.mean(axis=0)
        self.reference_std = ref.std(axis=0) + 1e-8

    def transform(self, rgb: np.ndarray) -> np.ndarray:
        return self.transform_with_status(rgb)[0]

    def transform_with_status(self, rgb: np.ndarray) -> tuple[np.ndarray, bool]:
        """Return ``(normalized, fallback)``; ``fallback`` means returned unchanged.

        Background-only tiles are not normalized: matching their near-zero
        colour spread to the reference would paint glass with tissue colours.
        """
        if rgb.ndim != 3 or rgb.shape[2] != 3:
            raise ValueError("image must be HxWx3 RGB")
        if not has_sufficient_stain(rgb):
            return rgb.copy(), True
        lab = _to_lab(rgb)
        flat = lab.reshape(-1, 3)
        mean = flat.mean(axis=0)
        std = flat.std(axis=0) + 1e-8
        normalized = (flat - mean) / std * self.reference_std + self.reference_mean
        return _from_lab(normalized.reshape(lab.shape)), False


def normalize_reinhard(reference_rgb: np.ndarray, rgb: np.ndarray) -> np.ndarray:
    """Convenience wrapper; prefer constructing a normalizer once per run."""
    return ReinhardNormalizer(reference_rgb).transform(rgb)
