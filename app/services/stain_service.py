"""Stain-normalization and HED helpers for the demo UI."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import cv2
import numpy as np
from skimage import color

from wsipipe.config import Config
from wsipipe.stain.compare import color_stats
from wsipipe.stain.macenko import MacenkoNormalizer
from wsipipe.stain.reinhard import ReinhardNormalizer


def build_normalizer(method: str, reference_rgb: np.ndarray, cfg: Config):
    method = method.lower()
    if method in {"none", "off", ""}:
        return None
    if method == "reinhard":
        return ReinhardNormalizer(reference_rgb)
    if method == "macenko":
        return MacenkoNormalizer(
            reference_rgb,
            beta=cfg.stain.beta,
            alpha=cfg.stain.alpha,
            max_candidates=cfg.stain.max_candidates,
            seed=cfg.seed,
        )
    raise ValueError(f"unknown stain method: {method}")


def apply_normalizer(normalizer: Any | None, rgb: np.ndarray) -> np.ndarray:
    return normalizer.transform(rgb) if normalizer is not None else rgb


def hed_channels(rgb: np.ndarray) -> dict[str, np.ndarray]:
    """Return H, E and D channels as displayable uint8 RGB images."""
    hed = color.rgb2hed(rgb.astype(np.float64) / 255.0)
    out: dict[str, np.ndarray] = {}
    for index, name in enumerate(("haematoxylin", "eosin", "residual")):
        channel = hed[:, :, index]
        lo, hi = np.percentile(channel, [1, 99])
        scaled = np.clip((channel - lo) / max(hi - lo, 1e-6), 0, 1)
        gray = (scaled * 255).astype(np.uint8)
        out[name] = np.stack([gray, gray, gray], axis=-1)
    return out


def stats_table(before: np.ndarray, after: np.ndarray) -> list[dict]:
    before_stats = color_stats(before)
    after_stats = color_stats(after)
    rows = []
    for key, label in [
        ("lab_L_mean", "LAB L mean"),
        ("lab_a_mean", "LAB a mean"),
        ("lab_b_mean", "LAB b mean"),
        ("lab_a_std", "LAB a std"),
        ("lab_b_std", "LAB b std"),
        ("rgb_mean", "RGB mean"),
        ("rgb_std", "RGB std"),
    ]:
        rows.append(
            {
                "Statistic": label,
                "Before": round(float(before_stats[key]), 3),
                "After": round(float(after_stats[key]), 3),
                "Delta": round(float(after_stats[key] - before_stats[key]), 3),
            }
        )
    return rows


def rgb_histogram(rgb: np.ndarray, bins: int = 64) -> dict[str, np.ndarray]:
    channels = {}
    for index, name in enumerate(("red", "green", "blue")):
        counts, edges = np.histogram(rgb[:, :, index].ravel(), bins=bins, range=(0, 255))
        channels[name] = {"counts": counts, "edges": edges}
    return channels


def to_display(rgb: np.ndarray, max_px: int = 700) -> np.ndarray:
    h, w = rgb.shape[:2]
    scale = min(1.0, max_px / max(h, w))
    if scale >= 1.0:
        return rgb
    return cv2.resize(
        rgb, (max(1, int(w * scale)), max(1, int(h * scale))), interpolation=cv2.INTER_AREA
    )


def load_reference_image(path: str | Path) -> np.ndarray:
    bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if bgr is None:
        raise FileNotFoundError(f"stain reference image not readable: {path}")
    return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
