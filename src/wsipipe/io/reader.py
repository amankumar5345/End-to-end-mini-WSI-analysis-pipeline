"""OpenSlide wrapper.

Design rules (guide Phase 1):
* never read level 0 in full,
* derive magnification from slide metadata, not from the filename,
* always read explicit regions and convert RGBA -> RGB.
"""

from __future__ import annotations

import contextlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

with contextlib.suppress(ImportError):
    # openslide-bin ships the DLLs on Windows; importing it registers them.
    import openslide_bin  # noqa: F401

import openslide


class SlideError(RuntimeError):
    """Raised when a slide cannot be opened or read."""


@dataclass(frozen=True)
class SlideInfo:
    path: str
    width: int
    height: int
    level_count: int
    level_dimensions: tuple[tuple[int, int], ...]
    level_downsamples: tuple[float, ...]
    mpp_x: float | None
    mpp_y: float | None
    objective_power: float | None
    vendor: str | None


def _parse_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(str(value).strip())
    except (TypeError, ValueError):
        return None


class SlideReader:
    """Thin, testable wrapper around :class:`openslide.OpenSlide`."""

    def __init__(self, path: str | Path):
        self.path = Path(path)
        if not self.path.exists():
            raise SlideError(f"slide not found: {self.path}")
        try:
            self._slide = openslide.OpenSlide(str(self.path))
        except openslide.OpenSlideError as exc:  # pragma: no cover - depends on file
            raise SlideError(f"OpenSlide could not open {self.path}: {exc}") from exc
        self._closed = False

    # -- lifecycle -----------------------------------------------------
    def close(self) -> None:
        if not self._closed:
            self._slide.close()
            self._closed = True

    def __enter__(self) -> SlideReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def __del__(self) -> None:  # pragma: no cover - best effort
        with contextlib.suppress(Exception):
            self.close()

    # -- metadata ------------------------------------------------------
    @property
    def slide(self) -> openslide.OpenSlide:
        return self._slide

    @property
    def dimensions(self) -> tuple[int, int]:
        return tuple(self._slide.dimensions)  # type: ignore[return-value]

    @property
    def level_count(self) -> int:
        return self._slide.level_count

    @property
    def level_dimensions(self) -> tuple[tuple[int, int], ...]:
        return tuple(tuple(d) for d in self._slide.level_dimensions)  # type: ignore[return-value]

    @property
    def level_downsamples(self) -> tuple[float, ...]:
        return tuple(float(d) for d in self._slide.level_downsamples)

    @property
    def properties(self) -> dict[str, str]:
        return dict(self._slide.properties)

    @property
    def mpp(self) -> tuple[float | None, float | None]:
        px = _parse_float(self._slide.properties.get(openslide.PROPERTY_NAME_MPP_X))
        py = _parse_float(self._slide.properties.get(openslide.PROPERTY_NAME_MPP_Y))
        return px, py

    @property
    def objective_power(self) -> float | None:
        return _parse_float(self._slide.properties.get(openslide.PROPERTY_NAME_OBJECTIVE_POWER))

    @property
    def base_mpp(self) -> float | None:
        """Level-0 microns per pixel, with a metadata fallback."""
        mpp_x, _ = self.mpp
        if mpp_x and mpp_x > 0:
            return mpp_x
        power = self.objective_power
        if power and power > 0:
            return 10.0 / power
        return None

    def info(self) -> SlideInfo:
        mpp_x, mpp_y = self.mpp
        return SlideInfo(
            path=str(self.path),
            width=self.dimensions[0],
            height=self.dimensions[1],
            level_count=self.level_count,
            level_dimensions=self.level_dimensions,
            level_downsamples=self.level_downsamples,
            mpp_x=mpp_x,
            mpp_y=mpp_y,
            objective_power=self.objective_power,
            vendor=self._slide.properties.get(openslide.PROPERTY_NAME_VENDOR),
        )

    # -- level selection ----------------------------------------------
    def level_for_mpp(self, target_mpp: float) -> int:
        """Best level whose resolution is at least as fine as ``target_mpp``.

        Reads 256 px at this level to obtain the requested physical tile size.
        If the slide is coarser than the target, level 0 is returned.
        """
        base = self.base_mpp
        if base is None:
            raise SlideError(
                "slide has neither openslide.mpp-x nor openslide.objective-power metadata; "
                "cannot map magnification safely"
            )
        desired = max(target_mpp / base, 1.0)
        best = 0
        for idx, ds in enumerate(self.level_downsamples):
            if ds <= desired * 1.05:
                best = idx
            else:
                break
        return best

    def downsampling_at(self, level: int) -> float:
        self._check_level(level)
        return self.level_downsamples[level]

    def _check_level(self, level: int) -> None:
        if level < 0 or level >= self.level_count:
            raise SlideError(f"level {level} out of range (slide has {self.level_count} levels)")

    # -- pixel access --------------------------------------------------
    def read_region(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        level: int = 0,
        pad_value: int = 255,
    ) -> np.ndarray:
        """Read an RGB uint8 region at level-0 coordinates ``(x, y)``.

        Regions that extend beyond the slide are padded with white instead of
        returning OpenSlide's black/transparent out-of-bounds pixels.
        """
        self._check_level(level)
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        lw, lh = self.level_dimensions[level]
        ds = self.level_downsamples[level]
        # Work in this level's pixel grid; OpenSlide wants level-0 coordinates
        # plus a size expressed in level pixels.
        lx = round(x / ds)
        ly = round(y / ds)

        canvas = np.full((height, width, 3), pad_value, dtype=np.uint8)
        src_x0 = max(lx, 0)
        src_y0 = max(ly, 0)
        src_x1 = min(lx + width, lw)
        src_y1 = min(ly + height, lh)
        if src_x1 <= src_x0 or src_y1 <= src_y0:
            return canvas

        region = self._slide.read_region(
            (round(src_x0 * ds), round(src_y0 * ds)),
            level,
            (src_x1 - src_x0, src_y1 - src_y0),
        )
        arr = np.asarray(region.convert("RGB"), dtype=np.uint8)
        dst_x0 = src_x0 - lx
        dst_y0 = src_y0 - ly
        canvas[dst_y0 : dst_y0 + arr.shape[0], dst_x0 : dst_x0 + arr.shape[1]] = arr
        return canvas

    # Levels larger than this many pixels are downsampled block by block so a
    # single-level (non-pyramidal) slide never has to be decoded in one piece.
    THUMBNAIL_SINGLE_READ_MAX_PIXELS = 4096 * 4096
    THUMBNAIL_BLOCK_OUT_PX = 512

    def thumbnail(self, max_px: int = 2048) -> np.ndarray:
        """Downsampled RGB overview no larger than ``max_px`` on the long side."""
        if max_px <= 0:
            raise ValueError("max_px must be positive")
        import cv2

        width, height = self.dimensions
        scale = min(1.0, max_px / max(width, height))
        target_w = max(1, round(width * scale))
        target_h = max(1, round(height * scale))
        # Pick the smallest pyramid level that is still at least as large as the target.
        best = 0
        for idx, (lw, lh) in enumerate(self.level_dimensions):
            if lw >= target_w and lh >= target_h:
                best = idx
            else:
                break
        lw, lh = self.level_dimensions[best]
        if lw * lh <= self.THUMBNAIL_SINGLE_READ_MAX_PIXELS:
            region = self._slide.read_region((0, 0), best, (lw, lh)).convert("RGB")
            arr = np.asarray(region, dtype=np.uint8)
            if (lw, lh) != (target_w, target_h):
                arr = cv2.resize(arr, (target_w, target_h), interpolation=cv2.INTER_AREA)
            return arr
        return self._thumbnail_blockwise(best, target_w, target_h)

    def _thumbnail_blockwise(self, level: int, target_w: int, target_h: int) -> np.ndarray:
        """Area-downsample ``level`` into ``target`` size, one output block at a time."""
        import cv2

        lw, lh = self.level_dimensions[level]
        ds = self.level_downsamples[level]
        out = np.full((target_h, target_w, 3), 255, dtype=np.uint8)
        block = self.THUMBNAIL_BLOCK_OUT_PX
        fx = lw / target_w
        fy = lh / target_h
        for oy0 in range(0, target_h, block):
            oy1 = min(target_h, oy0 + block)
            ly0 = int(np.floor(oy0 * fy))
            ly1 = min(lh, int(np.ceil(oy1 * fy)))
            for ox0 in range(0, target_w, block):
                ox1 = min(target_w, ox0 + block)
                lx0 = int(np.floor(ox0 * fx))
                lx1 = min(lw, int(np.ceil(ox1 * fx)))
                if lx1 <= lx0 or ly1 <= ly0:
                    continue
                region = self._slide.read_region(
                    (round(lx0 * ds), round(ly0 * ds)), level, (lx1 - lx0, ly1 - ly0)
                ).convert("RGB")
                arr = np.asarray(region, dtype=np.uint8)
                out[oy0:oy1, ox0:ox1] = cv2.resize(
                    arr, (ox1 - ox0, oy1 - oy0), interpolation=cv2.INTER_AREA
                )
        return out

    def read_region_at_mpp(
        self, x: int, y: int, width: int, height: int, mpp: float
    ) -> tuple[np.ndarray, int, float]:
        """Read a region with the pixel size corresponding to ``mpp``.

        ``width``/``height`` are the desired output size in pixels at ``mpp``.
        Returns ``(rgb, level, level_downsample)``.
        """
        level = self.level_for_mpp(mpp)
        ds = self.level_downsamples[level]
        # A level may be finer than requested; the caller can resize. Here we
        # return the closest available native sampling and report it.
        return self.read_region(x, y, width, height, level=level), level, ds

    def associated_image(self, name: str) -> np.ndarray | None:
        try:
            img = self._slide.associated_images[name]
        except KeyError:
            return None
        return np.asarray(img.convert("RGB"), dtype=np.uint8)
