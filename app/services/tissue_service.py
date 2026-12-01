"""Thin wrappers over ``wsipipe.tissue`` for the demo UI."""

from __future__ import annotations

import cv2
import numpy as np

from app.services.types import SlideBundle
from wsipipe.config import TissueConfig
from wsipipe.tissue.detect import detect_tissue, overlay_mask


def mask_for_image(rgb: np.ndarray, cfg: TissueConfig) -> tuple[np.ndarray, dict]:
    result = detect_tissue(rgb, cfg, return_debug=True)
    mask, debug = result
    assert isinstance(mask, np.ndarray)
    return mask, debug


def overlay(rgb: np.ndarray, mask: np.ndarray, *, alpha: float = 0.4) -> np.ndarray:
    return overlay_mask(rgb, mask, color=(0, 158, 115), alpha=float(alpha))


def mask_rgb(mask: np.ndarray) -> np.ndarray:
    binary = (mask > 0).astype(np.uint8) * 255
    return np.stack([binary, binary, binary], axis=-1)


def png_bytes(image: np.ndarray) -> bytes:
    if image.ndim == 2:
        image = mask_rgb(image)
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("could not encode PNG")
    return buffer.tobytes()


def bundle_mask_overlay(bundle: SlideBundle, alpha: float = 0.4) -> np.ndarray:
    thumb = bundle.thumbnail
    mask = cv2.resize(
        bundle.tissue_mask.astype(np.uint8),
        (thumb.shape[1], thumb.shape[0]),
        interpolation=cv2.INTER_NEAREST,
    )
    return overlay(thumb, mask, alpha=alpha)


def channel_image(signal: np.ndarray) -> np.ndarray:
    """Colourise a single-channel debug signal for display."""
    normalised = cv2.normalize(signal, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    return np.stack([normalised, normalised, normalised], axis=-1)
