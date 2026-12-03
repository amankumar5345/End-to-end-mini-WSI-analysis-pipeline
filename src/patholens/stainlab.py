"""Side-by-side stain normalization of one real patch with colour statistics."""

from __future__ import annotations

import base64
import time
from functools import lru_cache
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from patholens.slides import encode_png


@lru_cache(maxsize=2)
def _normalizers(reference_path: str, mtime: float, seed: int):
    from wsipipe.stain.macenko import MacenkoNormalizer
    from wsipipe.stain.reinhard import ReinhardNormalizer

    ref = cv2.imread(reference_path, cv2.IMREAD_COLOR)
    if ref is None:
        raise FileNotFoundError(reference_path)
    ref = cv2.cvtColor(ref, cv2.COLOR_BGR2RGB)
    t = time.perf_counter()
    rein = ReinhardNormalizer(ref)
    t_rein = time.perf_counter() - t
    t = time.perf_counter()
    mac = MacenkoNormalizer(ref, seed=seed)
    t_mac = time.perf_counter() - t
    return ref, {"reinhard": (rein, t_rein), "macenko": (mac, t_mac)}


def lab_stats(rgb: np.ndarray, bins: int = 32) -> dict[str, Any]:
    from skimage import color

    lab = color.rgb2lab(rgb.reshape(-1, 3).astype(np.float64) / 255.0)
    out: dict[str, Any] = {}
    ranges = {"L": (0, 100), "a": (-60, 80), "b": (-60, 60)}
    for i, ch in enumerate("Lab"):
        vals = lab[:, i]
        hist, _edges = np.histogram(vals, bins=bins, range=ranges[ch])
        out[ch] = {
            "mean": float(vals.mean()),
            "std": float(vals.std()),
            "hist": (hist / max(hist.sum(), 1)).round(5).tolist(),
            "range": list(ranges[ch]),
        }
    return out


def compare(rgb: np.ndarray, reference_path: Path, seed: int = 42) -> dict[str, Any]:
    from wsipipe.stain.macenko import stained_fraction

    ref, norms = _normalizers(str(reference_path), reference_path.stat().st_mtime, seed)
    panels: dict[str, Any] = {
        "original": {"image": _b64(rgb), "stats": lab_stats(rgb), "seconds": 0.0, "fallback": False}
    }
    for name, (norm, fit_s) in norms.items():
        t = time.perf_counter()
        out, fallback = norm.transform_with_status(rgb)
        panels[name] = {
            "image": _b64(out),
            "stats": lab_stats(out),
            "seconds": time.perf_counter() - t,
            "fit_seconds": fit_s,
            "fallback": bool(fallback),
        }
    return {
        "panels": panels,
        "reference": {
            "image": _b64(ref),
            "stats": lab_stats(ref),
            "file": "assets/stain_reference.png",
        },
        "stained_fraction": stained_fraction(rgb),
        "note": (
            "More consistent colour does not by itself mean better model accuracy. "
            "The cross-centre effect on accuracy was not measured in this project."
        ),
    }


def _b64(rgb: np.ndarray) -> str:
    return "data:image/png;base64," + base64.b64encode(encode_png(rgb)).decode()
