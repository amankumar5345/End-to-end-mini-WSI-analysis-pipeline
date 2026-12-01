"""Shared pytest fixtures and synthetic-image helpers."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SAMPLE_DIR = REPO_ROOT / "data" / "raw" / "openslide-sample"
SMALL_SLIDE = SAMPLE_DIR / "CMU-1-Small-Region.svs"
FULL_SLIDE = SAMPLE_DIR / "CMU-1.svs"


def slide_or_skip(path: Path) -> Path:
    if not path.exists() or path.stat().st_size < 100_000:
        pytest.skip(f"sample slide unavailable: {path}")
    try:
        from openslide import OpenSlide

        slide = OpenSlide(str(path))
        slide.close()
    except Exception as exc:  # noqa: BLE001 - incomplete download or bad file
        pytest.skip(f"sample slide unreadable ({exc}): {path}")
    return path


@pytest.fixture(scope="session")
def small_slide() -> Path:
    return slide_or_skip(SMALL_SLIDE)


@pytest.fixture(scope="session")
def full_slide() -> Path:
    return slide_or_skip(FULL_SLIDE)


def checkerboard(size: int = 256, square: int = 8, dark: int = 40, light: int = 220) -> np.ndarray:
    """Synthetic high-frequency grayscale-as-RGB checkerboard."""
    yy, xx = np.mgrid[0:size, 0:size]
    pattern = ((yy // square) + (xx // square)) % 2
    gray = np.where(pattern == 1, light, dark).astype(np.uint8)
    return np.stack([gray, gray, gray], axis=-1)


def pink_tissue(size: int = 256) -> np.ndarray:
    """Synthetic pink/purple blob on a white background (unit tests only)."""
    img = np.full((size, size, 3), 245, dtype=np.uint8)
    yy, xx = np.mgrid[0:size, 0:size]
    cy, cx = size // 2, size // 2
    radius = size * 0.3
    inside = (yy - cy) ** 2 + (xx - cx) ** 2 < radius**2
    img[inside] = (185, 120, 165)
    # add nuclei-like dark dots to avoid a perfectly flat region
    rng = np.random.default_rng(0)
    for _ in range(120):
        y = int(rng.integers(cy - radius // 2, cy + radius // 2))
        x = int(rng.integers(cx - radius // 2, cx + radius // 2))
        img[y : y + 3, x : x + 3] = (70, 30, 95)
    return img
