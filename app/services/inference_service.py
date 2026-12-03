"""Real ONNX Runtime inference and heatmap composition for the demo.

No mock probabilities: every value comes from the ONNX sessions loaded from
``weights/``. If those files are absent the UI disables inference.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd
import streamlit as st

from app.services import results_service
from wsipipe.infer.heatmap import build_probability_map
from wsipipe.tiling.geometry import read_tile, tile_read_size

ROOT = Path(__file__).resolve().parents[2]
WEIGHTS_DIR = ROOT / "weights"
MODEL_SPECS: list[tuple[str, str, Path]] = [
    ("fp32", "FP32", WEIGHTS_DIR / "model_fp32.onnx"),
    ("int8", "INT8", WEIGHTS_DIR / "model_int8.onnx"),
]
TILE_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg"}
MAX_TILE_MB = 10

CMAP_IDS = {
    "cividis": getattr(cv2, "COLORMAP_CIVIDIS", cv2.COLORMAP_VIRIDIS),
    "viridis": cv2.COLORMAP_VIRIDIS,
    "magma": cv2.COLORMAP_MAGMA,
    "inferno": cv2.COLORMAP_INFERNO,
}
CMAP_CHOICES = tuple(CMAP_IDS)


@dataclass(frozen=True)
class ModelSpec:
    key: str
    label: str
    path: str
    meta: dict[str, Any]
    size_mb: float
    latency_ms: float | None
    provenance: str

    @property
    def is_synthetic(self) -> bool:
        return "synthetic" in self.provenance.lower()

    @property
    def description(self) -> str:
        latency = (
            f"{self.latency_ms:.2f} ms/tile measured on CPU"
            if self.latency_ms is not None
            else "latency not measured"
        )
        return (
            f"ResNet18 · {self.meta.get('input_size', '?')} px · {self.label} ONNX · "
            f"{self.size_mb:.1f} MB · {latency}"
        )


@dataclass
class OnnxPredictor:
    path: str
    meta: dict[str, Any]
    provenance: str
    session: ort.InferenceSession

    @property
    def input_name(self) -> str:
        return self.session.get_inputs()[0].name

    @property
    def output_name(self) -> str:
        return self.session.get_outputs()[0].name

    def preprocess(self, rgb: np.ndarray) -> np.ndarray:
        return preprocess_rgb(
            rgb,
            int(self.meta["input_size"]),
            np.asarray(self.meta["mean"], dtype=np.float32),
            np.asarray(self.meta["std"], dtype=np.float32),
        )

    def predict_batch(self, images: list[np.ndarray], *, tta: bool = True) -> np.ndarray:
        if not images:
            return np.empty(0, dtype=np.float32)
        batch = np.stack([self.preprocess(image) for image in images]).astype(np.float32)
        views = [batch]
        if tta:
            # Same 4-view flip TTA used for the reported slide-held-out metrics.
            views.extend(
                [
                    np.ascontiguousarray(batch[:, :, :, ::-1]),
                    np.ascontiguousarray(batch[:, :, ::-1, :]),
                    np.ascontiguousarray(batch[:, :, ::-1, ::-1]),
                ]
            )
        probs = np.zeros(len(batch), dtype=np.float64)
        for view in views:
            logits = self.session.run(None, {self.input_name: view})[0]
            logits = np.asarray(logits, dtype=np.float64)
            logits -= logits.max(axis=1, keepdims=True)
            exp = np.exp(logits)
            probs += (exp / exp.sum(axis=1, keepdims=True))[:, 1]
        probs /= len(views)
        return probs.astype(np.float32)


def preprocess_rgb(rgb: np.ndarray, size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """Identical to the Phase 8 Python/C++ preprocessing contract."""
    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def _model_meta(path: Path) -> dict[str, Any] | None:
    sidecar = path.with_suffix(".json")
    if not path.exists() or not sidecar.exists():
        return None
    try:
        return results_service.read_json_path(sidecar)
    except (OSError, ValueError):
        return None


def model_specs() -> tuple[list[ModelSpec], list[dict[str, str]]]:
    """Return usable models and friendly descriptions of missing ones."""
    edge = results_service.edge_benchmark() or {}
    available: list[ModelSpec] = []
    missing: list[dict[str, str]] = []
    for key, label, path in MODEL_SPECS:
        meta = _model_meta(path)
        if meta is None:
            try:
                display_path = str(path.relative_to(ROOT))
            except ValueError:
                display_path = str(path)
            missing.append(
                {
                    "key": key,
                    "label": label,
                    "path": display_path,
                    "reason": "model or metadata JSON is missing",
                }
            )
            continue
        block = edge.get(f"python_{key}", {})
        latency = None
        # Never borrow a latency measured on a different model/provenance.
        if edge.get("provenance") == meta.get("provenance") and isinstance(block, dict):
            latency = block.get("latency_ms_mean")
        available.append(
            ModelSpec(
                key=key,
                label=label,
                path=str(path),
                meta=meta,
                size_mb=path.stat().st_size / (1024 * 1024),
                latency_ms=float(latency) if latency is not None else None,
                provenance=str(meta.get("provenance", "unknown")),
            )
        )
    return available, missing


@st.cache_resource(show_spinner=False, max_entries=4)
def load_predictor(path: str, mtime: float) -> OnnxPredictor:
    meta = _model_meta(Path(path))
    if meta is None:
        raise FileNotFoundError("missing model metadata")
    session = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    return OnnxPredictor(
        path=path,
        meta=meta,
        provenance=str(meta.get("provenance", "unknown")),
        session=session,
    )


def get_predictor(spec: ModelSpec) -> OnnxPredictor:
    return load_predictor(spec.path, Path(spec.path).stat().st_mtime)


def predict_tiles(
    reader,
    tiles: pd.DataFrame,
    predictor: OnnxPredictor,
    *,
    normalizer: Any | None = None,
    chunk_size: int = 16,
    progress_cb: Callable[[int, int], None] | None = None,
    cancel_cb: Callable[[], bool] | None = None,
) -> tuple[pd.DataFrame, float, bool]:
    """Batch inference over tile coordinates; checks cancellation per chunk."""
    start = time.perf_counter()
    records: list[dict[str, Any]] = []
    total = len(tiles)
    rows = list(tiles.itertuples(index=False))
    for offset in range(0, total, max(1, chunk_size)):
        if cancel_cb is not None and cancel_cb():
            return pd.DataFrame(), time.perf_counter() - start, True
        chunk = rows[offset : offset + chunk_size]
        images = []
        meta = []
        for row in chunk:
            rgb = read_tile(reader, row)
            if normalizer is not None:
                rgb = normalizer.transform(rgb)
            images.append(rgb)
            meta.append(
                {
                    "tile_id": row.tile_id,
                    "slide_id": row.slide_id,
                    "x": int(row.x),
                    "y": int(row.y),
                    "level": int(row.level),
                    "size": int(row.size),
                    "read_size": tile_read_size(row),
                }
            )
        probs = predictor.predict_batch(images)
        for record, prob in zip(meta, probs, strict=True):
            record["prob"] = float(prob)
            records.append(record)
        if progress_cb is not None:
            progress_cb(min(offset + len(chunk), total), total)
    elapsed = time.perf_counter() - start
    return pd.DataFrame(records), elapsed, False


def probability_maps(
    bundle,
    predictions: pd.DataFrame,
) -> tuple[np.ndarray, np.ndarray]:
    if predictions.empty:
        shape = bundle.thumbnail.shape[:2]
        return np.full(shape, np.nan, dtype=np.float32), np.zeros(shape, dtype=bool)
    return build_probability_map(
        predictions,
        bundle.thumbnail.shape[:2],
        (bundle.info["width"], bundle.info["height"]),
        bundle.level_downsamples,
    )


def overlay_probabilities(
    thumbnail: np.ndarray,
    prob: np.ndarray,
    covered: np.ndarray,
    *,
    cmap: str = "cividis",
    alpha: float = 0.45,
) -> np.ndarray:
    safe = np.nan_to_num(prob, nan=0.0)
    gray = np.clip(safe * 255, 0, 255).astype(np.uint8)
    colour = cv2.applyColorMap(gray, CMAP_IDS.get(cmap, CMAP_IDS["cividis"]))
    colour = cv2.cvtColor(colour, cv2.COLOR_BGR2RGB)
    out = thumbnail.astype(np.float32).copy()
    out[covered] = (1 - alpha) * out[covered] + alpha * colour[covered].astype(np.float32)
    return np.clip(out, 0, 255).astype(np.uint8)


def overlay_binary(
    thumbnail: np.ndarray,
    prob: np.ndarray,
    covered: np.ndarray,
    threshold: float,
) -> np.ndarray:
    out = thumbnail.astype(np.float32).copy()
    positive = covered & np.isfinite(prob) & (prob >= threshold)
    color = np.array([213, 94, 0], dtype=np.float32)  # Okabe-Ito vermillion
    out[positive] = 0.55 * out[positive] + 0.45 * color
    return np.clip(out, 0, 255).astype(np.uint8)


def summary(predictions: pd.DataFrame, threshold: float, elapsed: float) -> dict[str, Any]:
    if predictions.empty:
        return {
            "tiles": 0,
            "mean": None,
            "max": None,
            "p95": None,
            "tumour_fraction": None,
            "throughput": None,
            "elapsed": elapsed,
        }
    probs = predictions["prob"].astype(float)
    return {
        "tiles": len(probs),
        "mean": float(probs.mean()),
        "max": float(probs.max()),
        "p95": float(np.percentile(probs, 95)),
        "tumour_fraction": float((probs >= threshold).mean()),
        "throughput": float(len(probs) / elapsed) if elapsed > 0 else None,
        "elapsed": float(elapsed),
    }


def png_bytes(image: np.ndarray) -> bytes:
    ok, buffer = cv2.imencode(".png", cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    if not ok:
        raise ValueError("could not encode heatmap PNG")
    return buffer.tobytes()


def predict_uploaded_tile(
    data: bytes,
    filename: str,
    predictor: OnnxPredictor,
    *,
    normalizer: Any | None = None,
) -> tuple[np.ndarray, float]:
    if len(data) > MAX_TILE_MB * 1024 * 1024:
        raise ValueError(f"tile image is larger than {MAX_TILE_MB} MB")
    if Path(filename).suffix.lower() not in TILE_IMAGE_SUFFIXES:
        raise ValueError("upload a PNG or JPEG tile")
    buffer = np.frombuffer(data, dtype=np.uint8)
    bgr = cv2.imdecode(buffer, cv2.IMREAD_COLOR)
    if bgr is None:
        raise ValueError("could not decode the uploaded image")
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    if normalizer is not None:
        rgb = normalizer.transform(rgb)
    prob = float(predictor.predict_batch([rgb])[0])
    return rgb, prob
