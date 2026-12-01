"""Slide/image discovery, upload validation and a single-image reader.

Pages never open files directly; they go through this module so that every
source is validated and represented by a :class:`SlideHandle`.
"""

from __future__ import annotations

import contextlib
import hashlib
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, UnidentifiedImageError

from app.services.types import SlideHandle
from wsipipe.io.reader import SlideInfo, SlideReader

APP_DIR = Path(__file__).resolve().parents[1]
ROOT = APP_DIR.parent
BUNDLED_DIR = APP_DIR / "sample_data"
LOCAL_DIRS = [ROOT / "data" / "raw" / "openslide-sample", ROOT / "data" / "raw" / "openslide-extra"]

MAX_UPLOAD_MB = 200
MAX_IMAGE_PIXELS = 60_000_000
SLIDE_SUFFIXES = {".svs", ".ndpi", ".mrxs", ".scn", ".bif"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".tif", ".tiff"}
ALLOWED_SUFFIXES = SLIDE_SUFFIXES | IMAGE_SUFFIXES


class ImageReader:
    """Minimal OpenSlide-compatible reader for a single ordinary image.

    Plain images have no pyramid and no scanner metadata. The demo assumes
    0.5 um/px (20x) so tiling and physical-area reporting remain meaningful;
    this assumption is shown in the UI.
    """

    def __init__(self, path: str | Path, assumed_mpp: float = 0.5):
        self.path = Path(path)
        Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
        try:
            with Image.open(self.path) as pil:
                pil.load()
                rgb = np.asarray(pil.convert("RGB"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError(f"could not decode image: {exc}") from exc
        if rgb.shape[0] * rgb.shape[1] > MAX_IMAGE_PIXELS:
            raise ValueError(
                f"image has {rgb.shape[0] * rgb.shape[1]:,} pixels; limit is {MAX_IMAGE_PIXELS:,}"
            )
        self._rgb = rgb
        self._mpp = float(assumed_mpp)
        self._closed = False

    @property
    def dimensions(self) -> tuple[int, int]:
        return int(self._rgb.shape[1]), int(self._rgb.shape[0])

    @property
    def level_count(self) -> int:
        return 1

    @property
    def level_dimensions(self) -> tuple[tuple[int, int], ...]:
        return (self.dimensions,)

    @property
    def level_downsamples(self) -> tuple[float, ...]:
        return (1.0,)

    @property
    def mpp(self) -> tuple[float, float]:
        return self._mpp, self._mpp

    @property
    def base_mpp(self) -> float:
        return self._mpp

    @property
    def objective_power(self) -> float:
        return 10.0 / self._mpp

    @property
    def properties(self) -> dict[str, str]:
        return {
            "openslide.vendor": "image",
            "image.assumed_mpp": f"{self._mpp}",
            "image.original": self.path.name,
        }

    def info(self) -> SlideInfo:
        return SlideInfo(
            path=str(self.path),
            width=self.dimensions[0],
            height=self.dimensions[1],
            level_count=1,
            level_dimensions=self.level_dimensions,
            level_downsamples=(1.0,),
            mpp_x=self._mpp,
            mpp_y=self._mpp,
            objective_power=self.objective_power,
            vendor="image",
        )

    def level_for_mpp(self, target_mpp: float) -> int:
        return 0

    def downsampling_at(self, level: int) -> float:
        return 1.0

    def read_region(
        self,
        x: int,
        y: int,
        width: int,
        height: int,
        level: int = 0,
        pad_value: int = 255,
    ) -> np.ndarray:
        if width <= 0 or height <= 0:
            raise ValueError("width and height must be positive")
        h, w = self._rgb.shape[:2]
        canvas = np.full((height, width, 3), pad_value, dtype=np.uint8)
        x0, y0 = max(int(x), 0), max(int(y), 0)
        x1, y1 = min(int(x) + width, w), min(int(y) + height, h)
        if x1 <= x0 or y1 <= y0:
            return canvas
        canvas[y0 - y : y1 - y, x0 - x : x1 - x] = self._rgb[y0:y1, x0:x1]
        return canvas

    def thumbnail(self, max_px: int = 1024) -> np.ndarray:
        h, w = self._rgb.shape[:2]
        scale = min(1.0, max_px / max(h, w))
        if scale >= 1.0:
            return self._rgb.copy()
        return cv2.resize(
            self._rgb,
            (max(1, round(w * scale)), max(1, round(h * scale))),
            interpolation=cv2.INTER_AREA,
        )

    def associated_image(self, name: str) -> np.ndarray | None:
        return None

    def close(self) -> None:
        self._closed = True

    def __enter__(self) -> ImageReader:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fast_signature(path: Path) -> str:
    stat = path.stat()
    return f"{path.resolve()}|{stat.st_size}|{stat.st_mtime_ns}"


def handle_from_path(
    path: str | Path,
    *,
    display_name: str | None = None,
    source: str = "local",
    full_hash: bool = False,
) -> SlideHandle:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(f"slide not found: {path}")
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError(f"unsupported file type {suffix!r}")
    signature = _sha256_file(path) if full_hash else _fast_signature(path)
    kind = _detect_kind(path, suffix)
    return SlideHandle(
        path=str(path.resolve()),
        display_name=display_name or path.name,
        signature=signature,
        kind=kind,
        size_bytes=path.stat().st_size,
        source=source,
    )


def _detect_kind(path: Path, suffix: str) -> str:
    if suffix in SLIDE_SUFFIXES:
        try:
            with SlideReader(path):
                return "slide"
        except Exception as exc:
            raise ValueError(f"OpenSlide could not read this slide: {exc}") from exc
    if suffix in IMAGE_SUFFIXES:
        # A .tif may be a pyramidal WSI or a plain image; OpenSlide decides.
        try:
            with SlideReader(path):
                return "slide"
        except Exception:
            try:
                with ImageReader(path):
                    return "image"
            except Exception as exc:
                raise ValueError(f"file is neither a readable slide nor image: {exc}") from exc
    raise ValueError(f"unsupported file type {suffix!r}")


def open_reader(handle: SlideHandle) -> SlideReader | ImageReader:
    if handle.kind == "image":
        return ImageReader(handle.path)
    return SlideReader(handle.path)


def bundled_slides() -> list[SlideHandle]:
    if not BUNDLED_DIR.exists():
        return []
    handles: list[SlideHandle] = []
    for path in sorted(BUNDLED_DIR.iterdir()):
        if path.suffix.lower() in ALLOWED_SUFFIXES and path.is_file():
            try:
                handles.append(handle_from_path(path, source="bundled", full_hash=True))
            except ValueError:
                continue
    return handles


def local_slides() -> list[SlideHandle]:
    handles: list[SlideHandle] = []
    seen: set[str] = set()
    for directory in LOCAL_DIRS:
        if not directory.exists():
            continue
        for path in sorted(directory.iterdir()):
            if path.suffix.lower() not in ALLOWED_SUFFIXES or not path.is_file():
                continue
            if path.name in seen:
                continue
            try:
                handles.append(handle_from_path(path, source="local"))
                seen.add(path.name)
            except ValueError:
                continue
    return handles


def all_sample_slides() -> list[SlideHandle]:
    """Bundled sample first, then any local OpenSlide test slides."""
    return bundled_slides() + local_slides()


def default_slide() -> SlideHandle | None:
    bundled = bundled_slides()
    if bundled:
        return bundled[0]
    local = local_slides()
    return local[0] if local else None


def save_uploaded_file(
    data: bytes,
    filename: str,
    tmp_dir: Path,
    *,
    max_mb: int = MAX_UPLOAD_MB,
) -> SlideHandle:
    """Validate and persist an uploaded slide/image; never executes content."""
    if len(data) > max_mb * 1024 * 1024:
        raise ValueError(f"file is larger than the {max_mb} MB demo limit")
    suffix = Path(filename).suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise ValueError(
            f"unsupported extension {suffix or '(none)'}; "
            f"allowed: {', '.join(sorted(ALLOWED_SUFFIXES))}"
        )
    safe_name = "".join(ch if ch.isalnum() or ch in "._-" else "_" for ch in Path(filename).name)
    digest = hashlib.sha256(data).hexdigest()
    tmp_dir.mkdir(parents=True, exist_ok=True)
    path = tmp_dir / f"{digest[:12]}_{safe_name}"
    if not path.exists():
        with path.open("wb") as fh:
            fh.write(data)
    try:
        kind = _detect_kind(path, suffix)
    except Exception:
        path.unlink(missing_ok=True)
        raise
    handle = SlideHandle(
        path=str(path),
        display_name=Path(filename).name,
        signature=digest,
        kind=kind,
        size_bytes=len(data),
        source="upload",
    )
    # Ensure it can actually be opened before it enters the session.
    reader = open_reader(handle)
    reader.close()
    return handle


def cleanup_uploaded(handle: SlideHandle | None) -> None:
    if handle is None or handle.source != "upload":
        return
    with contextlib.suppress(OSError):
        Path(handle.path).unlink(missing_ok=True)
