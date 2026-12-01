"""Tissue detection: HSV saturation thresholding + Otsu + morphology."""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from wsipipe.config import TissueConfig


@dataclass(frozen=True)
class TissueMask:
    """Binary tissue mask plus the mapping back to level-0 coordinates.

    ``scale_x``/``scale_y`` are level-0 pixels per mask pixel.
    """

    mask: np.ndarray  # uint8, values {0, 1}
    scale_x: float
    scale_y: float
    source_shape: tuple[int, int]  # (height, width) of the image the mask came from

    @property
    def tissue_fraction(self) -> float:
        return float(self.mask.mean()) if self.mask.size else 0.0

    @property
    def is_empty(self) -> bool:
        return int(self.mask.sum()) == 0

    def fraction_in_region(self, x0: int, y0: int, x1: int, y1: int) -> float:
        """Tissue fraction for a level-0 pixel rectangle ``[x0, x1) x [y0, y1)``."""
        h, w = self.mask.shape
        mx0 = max(0, min(w, int(np.floor(x0 / self.scale_x))))
        my0 = max(0, min(h, int(np.floor(y0 / self.scale_y))))
        mx1 = max(0, min(w, int(np.ceil(x1 / self.scale_x))))
        my1 = max(0, min(h, int(np.ceil(y1 / self.scale_y))))
        if mx1 <= mx0 or my1 <= my0:
            return 0.0
        return float(self.mask[my0:my1, mx0:mx1].mean())


def _remove_small_objects(mask: np.ndarray, min_px: int) -> np.ndarray:
    if min_px <= 0:
        return mask
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    out = np.zeros_like(mask)
    for idx in range(1, n):
        if stats[idx, cv2.CC_STAT_AREA] >= min_px:
            out[labels == idx] = 1
    return out


def detect_tissue(
    rgb: np.ndarray,
    cfg: TissueConfig | None = None,
    *,
    return_debug: bool = False,
) -> np.ndarray | tuple[np.ndarray, dict[str, np.ndarray]]:
    """Return a uint8 {0,1} tissue mask for an RGB image.

    The pipeline follows the guide: saturation channel -> Otsu -> close/open.
    A blank (all-white) slide yields an all-zero mask; faint speckle below
    ``min_tissue_fraction`` is also treated as "no tissue".
    """
    if rgb.ndim != 3 or rgb.shape[2] < 3:
        raise ValueError(f"expected HxWx3 RGB image, got shape {rgb.shape}")
    cfg = cfg or TissueConfig()
    rgb = np.ascontiguousarray(rgb[:, :, :3]).astype(np.uint8, copy=False)
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    sat = hsv[:, :, 1]
    value = hsv[:, :, 2]

    if cfg.channel == "saturation":
        signal = sat
    elif cfg.channel == "value":
        # Tissue is darker than glass, so invert the value channel.
        signal = 255 - value
    elif cfg.channel == "max_sv":
        signal = np.maximum(sat, 255 - value)
    else:
        raise ValueError(f"unknown tissue channel {cfg.channel!r}; use saturation, value or max_sv")

    # Fully white / zero-saturation image: Otsu would otherwise still return a
    # threshold of 0 and produce noise-like speckle on compressed slides.
    if int(sat.max()) < cfg.sat_min:
        mask = np.zeros(sat.shape, dtype=np.uint8)
        if return_debug:
            return mask, {
                "sat": sat,
                "signal": signal,
                "thresh": np.array(0, dtype=np.float32),
            }
        return mask

    if cfg.threshold_mode == "otsu":
        thresh_value, raw = cv2.threshold(signal, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    elif cfg.threshold_mode == "manual":
        thresh_value = int(cfg.manual_threshold)
        if not 0 <= thresh_value <= 255:
            raise ValueError("manual_threshold must be in [0, 255]")
        _, raw = cv2.threshold(signal, thresh_value, 255, cv2.THRESH_BINARY)
    else:
        raise ValueError(f"unknown threshold_mode {cfg.threshold_mode!r}; use otsu or manual")
    mask = (raw > 0).astype(np.uint8)

    k = max(1, int(cfg.morph_kernel))
    if k > 1:
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    if cfg.fill_holes:
        from scipy import ndimage

        mask = ndimage.binary_fill_holes(mask).astype(np.uint8)
    mask = _remove_small_objects(mask, cfg.min_object_px)

    if mask.mean() < cfg.min_tissue_fraction:
        mask = np.zeros_like(mask)

    if return_debug:
        return mask, {
            "sat": sat,
            "signal": signal,
            "thresh": np.array(thresh_value, dtype=np.float32),
        }
    return mask


def detect_tissue_slide(
    reader,
    cfg: TissueConfig | None = None,
    *,
    max_px: int = 1024,
    return_debug: bool = False,
):
    """Detect tissue on a slide thumbnail and return a :class:`TissueMask`."""
    thumb = reader.thumbnail(max_px=max_px)
    result = detect_tissue(thumb, cfg, return_debug=return_debug)
    if return_debug:
        mask, debug = result  # type: ignore[misc]
    else:
        mask, debug = result, None  # type: ignore[assignment]
    width0, _ = reader.dimensions
    scale_x = width0 / mask.shape[1]
    height0 = reader.dimensions[1]
    scale_y = height0 / mask.shape[0]
    tm = TissueMask(mask=mask, scale_x=scale_x, scale_y=scale_y, source_shape=mask.shape)
    if return_debug:
        return tm, thumb, debug
    return tm


def overlay_mask(
    rgb: np.ndarray,
    mask: np.ndarray,
    color: tuple[int, int, int] = (0, 200, 0),
    alpha: float = 0.4,
) -> np.ndarray:
    """Blend a coloured translucent overlay where ``mask`` is non-zero."""
    if rgb.shape[:2] != mask.shape[:2]:
        mask = cv2.resize(mask, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_NEAREST)
    out = rgb.astype(np.float32).copy()
    color_arr = np.asarray(color, dtype=np.float32)
    sel = mask.astype(bool)
    out[sel] = (1 - alpha) * out[sel] + alpha * color_arr
    return np.clip(out, 0, 255).astype(np.uint8)
