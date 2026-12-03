"""Slide registry, upload validation and the tiled image pyramid for the viewer.

Pixels are always read on demand from the OpenSlide pyramid; a slide is never
decoded in full. Viewer tiles are served for power-of-two "display levels" and
cached in a bounded LRU.
"""

from __future__ import annotations

import hashlib
import logging
import math
import re
import threading
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from patholens.errors import AppError, not_found, openslide_missing, unreadable_slide
from patholens.settings import Settings

log = logging.getLogger("patholens.slides")

SLIDE_SUFFIXES = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".bif", ".vms", ".vmu"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
ALLOWED_SUFFIXES = SLIDE_SUFFIXES | IMAGE_SUFFIXES
TILE_PX = 512
MAX_DIRECT_READ_PX = 4096
MAX_IMAGE_PIXELS = 60_000_000
THUMB_PX = 2048

# Published OpenSlide test slides used in this project. Sizes come from
# docs/datasets.md; dimensions/mpp/vendor from results/survey_summary.csv.
SAMPLE_CATALOG: list[dict[str, Any]] = [
    {
        "name": "CMU-1-Small-Region.svs",
        "title": "CMU-1 Small Region",
        "size_mb": 1.8,
        "url": "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1-Small-Region.svs",
        "note": "Bundled with the repository. Best first slide: analysis takes seconds.",
    },
    {
        "name": "CMU-1.svs",
        "title": "CMU-1",
        "size_mb": 169.3,
        "url": "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-1.svs",
        "note": "Full Aperio slide, 3-level pyramid.",
    },
    {
        "name": "CMU-2.svs",
        "title": "CMU-2",
        "size_mb": 372.6,
        "url": "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-2.svs",
        "note": "Large Aperio slide, 4-level pyramid.",
    },
    {
        "name": "CMU-3.svs",
        "title": "CMU-3",
        "size_mb": 242.1,
        "url": "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/CMU-3.svs",
        "note": "Aperio slide with some out-of-focus regions.",
    },
    {
        "name": "JP2K-33003-1.svs",
        "title": "JP2K-33003-1",
        "size_mb": 60.9,
        "url": "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio/JP2K-33003-1.svs",
        "note": "40x JPEG 2000 slide with faint staining; known low QC pass rate.",
    },
    {
        "name": "Huron-1-40x.tif",
        "title": "Huron-1-40x",
        "size_mb": 110.4,
        "url": "https://openslide.cs.cmu.edu/download/openslide-testdata/",
        "note": "Huron TIFF at 40x. Download manually from the OpenSlide test-data index.",
    },
]


class ImageReader:
    """OpenSlide-like reader for an ordinary PNG/JPEG image (no pyramid, no mpp).

    The pipeline needs a physical scale, so 0.5 um/px (20x) is assumed and this
    assumption is reported in the slide metadata.
    """

    ASSUMED_MPP = 0.5

    def __init__(self, path: Path):
        from PIL import Image, UnidentifiedImageError

        self.path = Path(path)
        Image.MAX_IMAGE_PIXELS = MAX_IMAGE_PIXELS
        try:
            with Image.open(self.path) as pil:
                rgb = np.asarray(pil.convert("RGB"), dtype=np.uint8)
        except (UnidentifiedImageError, OSError, Image.DecompressionBombError) as exc:
            raise ValueError(f"could not decode image: {exc}") from exc
        self._rgb = rgb
        self.level_count = 1
        self.level_downsamples = (1.0,)
        self.level_dimensions = ((rgb.shape[1], rgb.shape[0]),)
        self.base_mpp = self.ASSUMED_MPP
        self.objective_power = 20.0
        self.mpp = (self.ASSUMED_MPP, self.ASSUMED_MPP)

    @property
    def dimensions(self) -> tuple[int, int]:
        return self.level_dimensions[0]

    @property
    def properties(self) -> dict[str, str]:
        return {"openslide.vendor": "image", "patholens.assumed-mpp": str(self.ASSUMED_MPP)}

    def level_for_mpp(self, target_mpp: float) -> int:
        return 0

    def read_region(self, x, y, width, height, level=0, pad_value=255) -> np.ndarray:
        h, w = self._rgb.shape[:2]
        canvas = np.full((height, width, 3), pad_value, dtype=np.uint8)
        x0, y0 = max(int(x), 0), max(int(y), 0)
        x1, y1 = min(int(x) + width, w), min(int(y) + height, h)
        if x1 > x0 and y1 > y0:
            canvas[y0 - y : y1 - y, x0 - x : x1 - x] = self._rgb[y0:y1, x0:x1]
        return canvas

    def thumbnail(self, max_px: int = 1024) -> np.ndarray:
        h, w = self._rgb.shape[:2]
        scale = min(1.0, max_px / max(h, w))
        if scale >= 1.0:
            return self._rgb.copy()
        size = (max(1, round(w * scale)), max(1, round(h * scale)))
        return cv2.resize(self._rgb, size, interpolation=cv2.INTER_AREA)

    def close(self) -> None:
        self._rgb = np.zeros((1, 1, 3), dtype=np.uint8)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()


def open_reader(path: Path, kind: str):
    if kind == "image":
        return ImageReader(path)
    try:
        from wsipipe.io.reader import SlideReader
    except (ImportError, OSError) as exc:  # missing openslide-python or native library
        raise openslide_missing(exc) from exc
    return SlideReader(path)


def safe_filename(name: str) -> str:
    """Strip directories and unsafe characters; keep a readable name."""
    base = Path(name.replace("\\", "/")).name
    base = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("._")
    return base[:120] or "upload"


def _detect_kind(path: Path, display: str | None = None) -> str:
    display = display or path.name
    suffix = path.suffix.lower()
    if suffix not in ALLOWED_SUFFIXES:
        raise AppError(
            code="unsupported_format",
            title="Unsupported file type",
            detail=f"'{suffix or '(no extension)'}' files are not supported.",
            hint=f"Supported: {', '.join(sorted(ALLOWED_SUFFIXES))}.",
            status=415,
        )
    if suffix in IMAGE_SUFFIXES:
        try:
            with ImageReader(path):
                return "image"
        except ValueError as exc:
            raise unreadable_slide(display, exc) from exc
    try:
        reader = open_reader(path, "slide")
        reader.close()
        return "slide"
    except AppError:
        raise
    except Exception as exc:
        raise unreadable_slide(display, exc) from exc


@dataclass
class Slide:
    id: str
    name: str
    path: Path
    source: str  # bundled | local | upload
    kind: str  # slide | image
    size_bytes: int
    _reader: Any = None
    _lock: threading.Lock = field(default_factory=threading.Lock)
    _thumb: np.ndarray | None = None
    _tiles: OrderedDict = field(default_factory=OrderedDict)

    # -- reader ----------------------------------------------------------------
    def reader(self):
        if self._reader is None:
            self._reader = open_reader(self.path, self.kind)
        return self._reader

    def close(self) -> None:
        with self._lock:
            if self._reader is not None:
                try:
                    self._reader.close()
                except Exception:  # pragma: no cover - best effort
                    log.warning("could not close reader for %s", self.name)
                self._reader = None
            self._tiles.clear()
            self._thumb = None

    # -- metadata ----------------------------------------------------------------
    def metadata(self) -> dict[str, Any]:
        with self._lock:
            r = self.reader()
            width, height = r.dimensions
            props = dict(r.properties)
            mpp = getattr(r, "base_mpp", None)
            objective = getattr(r, "objective_power", None)
            vendor = props.get("openslide.vendor")
            levels = [
                {"width": int(w), "height": int(h), "downsample": float(ds)}
                for (w, h), ds in zip(r.level_dimensions, r.level_downsamples, strict=True)
            ]
        assumed = self.kind == "image"
        return {
            "id": self.id,
            "name": self.name,
            "source": self.source,
            "kind": self.kind,
            "format": self.path.suffix.lower().lstrip("."),
            "size_bytes": self.size_bytes,
            "width": int(width),
            "height": int(height),
            "megapixels": round(width * height / 1e6, 2),
            "vendor": vendor,
            "mpp": float(mpp) if mpp else None,
            "mpp_assumed": assumed,
            "objective_power": float(objective) if objective else None,
            "levels": levels,
            "properties": {
                k: v
                for k, v in sorted(props.items())
                if k.startswith("openslide.") and not k.startswith("openslide.level[")
            },
            "viewer": self.viewer_levels(width, height),
        }

    @staticmethod
    def viewer_levels(width: int, height: int) -> dict[str, Any]:
        n = max(1, math.ceil(math.log2(max(width, height) / TILE_PX)) + 1)
        return {
            "tile_size": TILE_PX,
            "levels": [
                {
                    "downsample": 2**k,
                    "width": math.ceil(width / 2**k),
                    "height": math.ceil(height / 2**k),
                }
                for k in range(n)
            ],
        }

    # -- pixels -------------------------------------------------------------------
    def thumbnail(self, max_px: int = THUMB_PX) -> np.ndarray:
        with self._lock:
            if self._thumb is None:
                self._thumb = self.reader().thumbnail(max_px=THUMB_PX)
            thumb = self._thumb
        if max(thumb.shape[:2]) <= max_px:
            return thumb
        scale = max_px / max(thumb.shape[:2])
        size = (max(1, round(thumb.shape[1] * scale)), max(1, round(thumb.shape[0] * scale)))
        return cv2.resize(thumb, size, interpolation=cv2.INTER_AREA)

    def region(self, x: int, y: int, w: int, h: int, level: int = 0) -> np.ndarray:
        with self._lock:
            return self.reader().read_region(int(x), int(y), int(w), int(h), int(level))

    def viewer_tile(self, k: int, tx: int, ty: int) -> bytes:
        key = (k, tx, ty)
        with self._lock:
            cached = self._tiles.get(key)
            if cached is not None:
                self._tiles.move_to_end(key)
                return cached
        data = self._render_tile(k, tx, ty)
        with self._lock:
            self._tiles[key] = data
            while len(self._tiles) > 384:
                self._tiles.popitem(last=False)
        return data

    def _render_tile(self, k: int, tx: int, ty: int) -> bytes:
        thumb = self.thumbnail()
        with self._lock:
            r = self.reader()
            width, height = r.dimensions
            downsamples = list(r.level_downsamples)
        d = 2**k
        lvl_w, lvl_h = math.ceil(width / d), math.ceil(height / d)
        if k < 0 or tx < 0 or ty < 0 or tx * TILE_PX >= lvl_w or ty * TILE_PX >= lvl_h:
            raise AppError("tile_out_of_range", "Tile out of range", f"{k}/{tx}/{ty}", status=404)
        out_w = min(TILE_PX, lvl_w - tx * TILE_PX)
        out_h = min(TILE_PX, lvl_h - ty * TILE_PX)
        x0, y0 = tx * TILE_PX * d, ty * TILE_PX * d
        native = 0
        for idx, ds in enumerate(downsamples):
            if ds <= d * 1.01:
                native = idx
        ds = downsamples[native]
        read_w = max(1, round(out_w * d / ds))
        read_h = max(1, round(out_h * d / ds))
        if max(read_w, read_h) <= MAX_DIRECT_READ_PX:
            rgb = self.region(x0, y0, read_w, read_h, native)
        else:
            # Very coarse view of a slide without a matching pyramid level: crop the
            # cached overview instead of decoding a huge region.
            sx = thumb.shape[1] / width
            sy = thumb.shape[0] / height
            cx0, cy0 = int(x0 * sx), int(y0 * sy)
            cx1 = max(cx0 + 1, math.ceil((x0 + out_w * d) * sx))
            cy1 = max(cy0 + 1, math.ceil((y0 + out_h * d) * sy))
            rgb = thumb[cy0:cy1, cx0:cx1]
        if rgb.shape[1] != out_w or rgb.shape[0] != out_h:
            rgb = cv2.resize(rgb, (out_w, out_h), interpolation=cv2.INTER_AREA)
        return encode_jpeg(rgb)


def encode_jpeg(rgb: np.ndarray, quality: int = 85) -> bytes:
    ok, buf = cv2.imencode(
        ".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality]
    )
    if not ok:  # pragma: no cover
        raise RuntimeError("JPEG encoding failed")
    return buf.tobytes()


def encode_png(arr: np.ndarray) -> bytes:
    if arr.ndim == 3 and arr.shape[2] == 3:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)
    elif arr.ndim == 3 and arr.shape[2] == 4:
        arr = cv2.cvtColor(arr, cv2.COLOR_RGBA2BGRA)
    ok, buf = cv2.imencode(".png", arr)
    if not ok:  # pragma: no cover
        raise RuntimeError("PNG encoding failed")
    return buf.tobytes()


def _slide_id(path: Path) -> str:
    return hashlib.sha1(str(path.resolve()).encode()).hexdigest()[:12]


class SlideRegistry:
    """Slides known to this server: bundled/local samples plus uploads."""

    def __init__(self, settings: Settings):
        self.settings = settings
        self._slides: dict[str, Slide] = {}
        self._lock = threading.Lock()

    # -- samples ------------------------------------------------------------------
    def _find_local(self, name: str) -> tuple[Path, str] | None:
        for i, directory in enumerate(self.settings.sample_dirs):
            p = directory / name
            if p.is_file() and p.stat().st_size > 0:
                return p, ("bundled" if i == 0 else "local")
        return None

    def samples(self, survey: dict[str, dict] | None = None) -> list[dict[str, Any]]:
        survey = survey or {}
        out = []
        for entry in SAMPLE_CATALOG:
            found = self._find_local(entry["name"])
            row = {
                **entry,
                "status": found[1] if found else "remote",
                "available": bool(found),
                "local_size_bytes": found[0].stat().st_size if found else None,
                "download_command": (
                    f"python scripts/download_samples.py --only {entry['name']}"
                    if entry["url"].endswith(entry["name"])
                    else None
                ),
                "survey": survey.get(entry["name"]),
            }
            out.append(row)
        return out

    def open_sample(self, name: str) -> Slide:
        names = {e["name"] for e in SAMPLE_CATALOG}
        # Also allow any safely named file sitting in a sample directory (extra test slides).
        if name not in names and safe_filename(name) != name:
            raise not_found("sample", name)
        found = self._find_local(name)
        if not found:
            raise AppError(
                code="sample_not_downloaded",
                title="Sample not downloaded",
                detail=f"'{name}' is not on this machine.",
                hint=(
                    f"Download it explicitly with: python scripts/download_samples.py --only {name} "
                    "(large files are never downloaded automatically)."
                ),
                status=404,
            )
        path, source = found
        return self._register(path, name, source)

    def _register(self, path: Path, name: str, source: str) -> Slide:
        sid = _slide_id(path)
        with self._lock:
            if sid in self._slides:
                return self._slides[sid]
        kind = _detect_kind(path, name)
        slide = Slide(
            id=sid, name=name, path=path, source=source, kind=kind, size_bytes=path.stat().st_size
        )
        with self._lock:
            self._slides.setdefault(sid, slide)
            return self._slides[sid]

    # -- uploads ------------------------------------------------------------------
    async def save_upload(self, filename: str, chunks) -> Slide:
        name = safe_filename(filename)
        suffix = Path(name).suffix.lower()
        if suffix not in ALLOWED_SUFFIXES:
            _detect_kind(Path(name))  # raises the unsupported-format error
        limit = self.settings.max_upload_mb * 1024 * 1024
        updir = self.settings.upload_dir
        updir.mkdir(parents=True, exist_ok=True)
        tmp = (
            updir
            / f".partial-{hashlib.sha1(name.encode()).hexdigest()[:8]}-{threading.get_ident()}"
        )
        digest = hashlib.sha256()
        total = 0
        try:
            with tmp.open("wb") as fh:
                async for chunk in chunks:
                    total += len(chunk)
                    if total > limit:
                        raise AppError(
                            code="upload_too_large",
                            title="File too large",
                            detail=f"Uploads are limited to {self.settings.max_upload_mb} MB.",
                            hint="Set PATHOLENS_MAX_UPLOAD_MB to raise the limit on your own machine.",
                            status=413,
                        )
                    digest.update(chunk)
                    fh.write(chunk)
            if total == 0:
                raise AppError("empty_upload", "Empty file", "The uploaded file has no content.")
            final = updir / f"{digest.hexdigest()[:12]}_{name}"
            # Resolve and confirm the destination stays inside the upload directory.
            if updir.resolve() not in final.resolve().parents:
                raise AppError("bad_filename", "Invalid file name", "Rejected file name.")
            tmp.replace(final)
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
        try:
            return self._register(final, name, "upload")
        except AppError:
            final.unlink(missing_ok=True)
            raise

    # -- lookup -------------------------------------------------------------------
    def get(self, sid: str) -> Slide:
        with self._lock:
            slide = self._slides.get(sid)
        if slide is None:
            raise not_found("slide", sid)
        return slide

    def list(self) -> list[Slide]:
        with self._lock:
            return list(self._slides.values())

    def remove(self, sid: str) -> None:
        slide = self.get(sid)
        slide.close()
        with self._lock:
            self._slides.pop(sid, None)
        if slide.source == "upload":
            slide.path.unlink(missing_ok=True)

    def close_all(self) -> None:
        for slide in self.list():
            slide.close()
