"""ONNX model registry and predictor.

Models are read from ``weights/`` (``model_fp32.onnx`` / ``model_int8.onnx``,
each with a JSON sidecar). The registry reports what is present, its checksum
and provenance. A model whose provenance is synthetic is listed with a warning
and is never chosen automatically; nothing is ever downloaded or substituted.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from patholens.errors import AppError
from patholens.settings import Settings

log = logging.getLogger("patholens.models")

MODEL_FILES = [("fp32", "FP32", "model_fp32.onnx"), ("int8", "INT8", "model_int8.onnx")]
REAL_PROVENANCE = "camelyon16"
TTA_VIEWS = 4


def preprocess_rgb(rgb: np.ndarray, size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """RGB uint8 HxWx3 -> float32 3xSxS, identical to the Python/C++ export contract.

    INTER_AREA resize, scale to [0, 1], ImageNet mean/std, channels-first, RGB order.
    """
    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))


def softmax_tumour(logits: np.ndarray) -> np.ndarray:
    logits = np.asarray(logits, dtype=np.float64)
    logits = logits - logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return (exp / exp.sum(axis=1, keepdims=True))[:, 1]


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


@dataclass
class Predictor:
    key: str
    session: Any
    input_size: int
    mean: np.ndarray
    std: np.ndarray
    lock: threading.Lock

    @property
    def input_name(self) -> str:
        return self.session.get_inputs()[0].name

    def predict(self, images: list[np.ndarray], *, tta: bool = True) -> np.ndarray:
        """P(tumour) per tile; averages softmax over 4 flip views when ``tta``.

        The 4-view flip TTA matches the protocol used for the reported held-out metrics.
        """
        if not images:
            return np.empty(0, dtype=np.float32)
        batch = np.stack(
            [preprocess_rgb(im, self.input_size, self.mean, self.std) for im in images]
        ).astype(np.float32)
        views = [batch]
        if tta:
            views += [
                np.ascontiguousarray(batch[:, :, :, ::-1]),
                np.ascontiguousarray(batch[:, :, ::-1, :]),
                np.ascontiguousarray(batch[:, :, ::-1, ::-1]),
            ]
        probs = np.zeros(len(batch), dtype=np.float64)
        with self.lock:
            for view in views:
                logits = self.session.run(None, {self.input_name: view})[0]
                if logits.ndim != 2 or logits.shape[1] != 2:
                    raise AppError(
                        "model_output_shape",
                        "Unexpected model output",
                        f"Expected logits of shape (N, 2), got {tuple(logits.shape)}.",
                        status=500,
                    )
                probs += softmax_tumour(logits)
        return (probs / len(views)).astype(np.float32)


class ModelRegistry:
    def __init__(self, settings: Settings):
        self.settings = settings
        self._sessions: dict[tuple[str, float], Predictor] = {}
        self._hashes: dict[tuple[str, float], str] = {}
        self._lock = threading.Lock()

    def _reference_threshold(self, provenance: str) -> tuple[float, str]:
        """Decision threshold and where it came from (never the test set)."""
        path = self.settings.results_dir / "camelyon16_metrics.json"
        if provenance == REAL_PROVENANCE and path.exists():
            try:
                data = json.loads(path.read_text(encoding="utf-8"))
                ev = data.get("evaluation", {})
                if ev.get("threshold") is not None:
                    return float(ev["threshold"]), (
                        "selected on validation slides (results/camelyon16_metrics.json)"
                    )
            except (OSError, ValueError):
                log.warning("could not read %s", path)
        return 0.5, "default 0.5 (no validation-selected threshold for this model)"

    def list(self) -> list[dict[str, Any]]:
        out = []
        for key, label, filename in MODEL_FILES:
            path = self.settings.weights_dir / filename
            sidecar = path.with_suffix(".json")
            entry: dict[str, Any] = {
                "key": key,
                "label": label,
                "path": _rel(path, self.settings.root),
                "available": False,
            }
            if not path.exists() or not sidecar.exists():
                missing = [p.name for p in (path, sidecar) if not p.exists()]
                entry["reason"] = f"missing: {', '.join(missing)}"
                out.append(entry)
                continue
            try:
                meta = json.loads(sidecar.read_text(encoding="utf-8"))
            except (OSError, ValueError) as exc:
                entry["reason"] = f"metadata JSON unreadable ({exc})"
                out.append(entry)
                continue
            provenance = str(meta.get("provenance", "unknown"))
            mtime = path.stat().st_mtime
            with self._lock:
                digest = self._hashes.get((str(path), mtime))
            if digest is None:
                digest = _sha256(path)
                with self._lock:
                    self._hashes[(str(path), mtime)] = digest
            expected = meta.get("sha256")
            threshold, threshold_source = self._reference_threshold(provenance)
            problems = []
            for k in ("input_size", "mean", "std"):
                if k not in meta:
                    problems.append(f"metadata lacks '{k}'")
            if expected and expected != digest:
                problems.append("SHA-256 does not match the value in the metadata JSON")
            entry.update(
                {
                    "available": not problems,
                    "reason": "; ".join(problems) or None,
                    "provenance": provenance,
                    "is_real": provenance == REAL_PROVENANCE,
                    "is_synthetic": "synthetic" in provenance.lower(),
                    "arch": meta.get("arch", "resnet18"),
                    "input_size": meta.get("input_size"),
                    "mean": meta.get("mean"),
                    "std": meta.get("std"),
                    "class_names": meta.get("class_names", ["normal", "tumour"]),
                    "size_mb": round(path.stat().st_size / 2**20, 2),
                    "sha256": digest,
                    "sha256_verified": bool(expected) and expected == digest,
                    "precision": label,
                    "runtime": "ONNX Runtime (CPUExecutionProvider)",
                    "threshold": threshold,
                    "threshold_source": threshold_source,
                    "tta_views": TTA_VIEWS,
                }
            )
            out.append(entry)
        return out

    def default_key(self) -> str | None:
        for m in self.list():
            if m.get("available") and m.get("is_real"):
                return m["key"]
        return None

    def get(self, key: str) -> tuple[Predictor, dict[str, Any]]:
        info = next((m for m in self.list() if m["key"] == key), None)
        if info is None or not info.get("available"):
            raise AppError(
                code="model_unavailable",
                title="Model not available",
                detail=(info or {}).get("reason") or f"No model '{key}'.",
                hint=(
                    "Place weights/model_fp32.onnx and weights/model_fp32.json (exported from the "
                    "CAMELYON16 checkpoint with scripts/export_onnx.py). See docs/model-training.md."
                ),
                status=409,
            )
        path = self.settings.weights_dir / {k: f for k, _, f in MODEL_FILES}[key]
        cache_key = (str(path), path.stat().st_mtime)
        with self._lock:
            pred = self._sessions.get(cache_key)
        if pred is None:
            try:
                import onnxruntime as ort
            except ImportError as exc:
                raise AppError(
                    "onnxruntime_missing",
                    "ONNX Runtime is not installed",
                    str(exc),
                    "pip install onnxruntime",
                    status=503,
                ) from exc
            started = time.perf_counter()
            try:
                session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            except Exception as exc:
                raise AppError(
                    "model_load_failed",
                    "The model file could not be loaded",
                    f"ONNX Runtime rejected {path.name} ({type(exc).__name__}).",
                    "Re-export the model with scripts/export_onnx.py.",
                    status=500,
                ) from exc
            log.info("loaded %s in %.2fs", path.name, time.perf_counter() - started)
            pred = Predictor(
                key=key,
                session=session,
                input_size=int(info["input_size"]),
                mean=np.asarray(info["mean"], dtype=np.float32),
                std=np.asarray(info["std"], dtype=np.float32),
                lock=threading.Lock(),
            )
            with self._lock:
                self._sessions[cache_key] = pred
        return pred, info


def _rel(path: Path, root: Path) -> str:
    try:
        return str(path.relative_to(root))
    except ValueError:
        return str(path)
