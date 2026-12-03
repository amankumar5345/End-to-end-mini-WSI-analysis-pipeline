"""Read-only access to saved experiment artefacts under ``results/``.

Every value returned here comes from a file in the repository; nothing is
interpolated or estimated. Each group carries a provenance label so the UI can
keep real CAMELYON16 results, synthetic smoke tests and benchmarks apart.
"""

from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from typing import Any

from patholens.settings import Settings


def _json(path: Path) -> Any:
    if not path.exists():
        return None
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None


def _csv(path: Path) -> list[dict[str, Any]] | None:
    if not path.exists():
        return None
    try:
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
    except OSError:
        return None
    return [{k: _num(v) for k, v in row.items()} for row in rows]


def _num(v: Any) -> Any:
    if v is None:
        return None
    try:
        f = float(v)
    except (TypeError, ValueError):
        return v
    if not math.isfinite(f):
        return None
    return int(f) if f.is_integer() and "." not in str(v) and "e" not in str(v).lower() else f


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items() if k != "config"}
    if isinstance(obj, list):
        return [_clean(v) for v in obj]
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


def _file(settings: Settings, name: str) -> dict[str, Any]:
    p = settings.results_dir / name
    return {"file": f"results/{name}", "exists": p.exists()}


def load_results(settings: Settings) -> dict[str, Any]:
    d = settings.results_dir
    cam = _json(d / "camelyon16_metrics.json")
    cam_cfg = (cam or {}).get("config", {})
    splits = _csv(d / "camelyon16_splits.csv")
    smoke = _json(d / "synthetic_smoke_metrics.json")
    return {
        "camelyon16": {
            "provenance": "real",
            "label": "CAMELYON16 12-slide subset (real pathology data)",
            "status": "previously reported" if cam else "not available",
            "metrics": _clean(cam) if cam else None,
            "training": {
                "arch": cam_cfg.get("model", {}).get("arch"),
                "pretrained": cam_cfg.get("model", {}).get("pretrained"),
                "epochs": cam_cfg.get("train", {}).get("epochs"),
                "batch_size": cam_cfg.get("train", {}).get("batch_size"),
                "lr": cam_cfg.get("train", {}).get("lr"),
                "loss": cam_cfg.get("train", {}).get("loss"),
                "class_weights": cam_cfg.get("train", {}).get("use_class_weights"),
                "stain_method": cam_cfg.get("data", {}).get("stain_method"),
                "seed": cam_cfg.get("seed"),
                "early_stopping_patience": cam_cfg.get("train", {}).get("early_stopping_patience"),
            }
            if cam
            else None,
            "slide_metrics": _clean(_json(d / "camelyon16_slide_metrics.json")),
            "history": _csv(d / "camelyon16_history.csv"),
            "roc": _csv(d / "camelyon16_roc.csv"),
            "splits": splits,
            "files": [
                _file(settings, n)
                for n in (
                    "camelyon16_metrics.json",
                    "camelyon16_slide_metrics.json",
                    "camelyon16_history.csv",
                    "camelyon16_roc.csv",
                    "camelyon16_splits.csv",
                )
            ],
            "missing": ["precision-recall curve (test predictions are not stored in results/)"],
        },
        "synthetic_smoke": {
            "provenance": "synthetic",
            "label": "Synthetic smoke test (generated tiles; code-path check only)",
            "status": "previously reported" if smoke else "not available",
            "metrics": _clean(smoke) if smoke else None,
            "history": _csv(d / "synthetic_smoke_history.csv"),
            "roc": _csv(d / "synthetic_smoke_roc.csv"),
        },
        "edge": {
            "provenance": "synthetic",
            "label": "Edge benchmark on synthetic tiles (latency is the meaningful result)",
            "benchmark": _clean(_json(d / "edge_benchmark.json")),
            "cpp_parity": _clean(_json(d / "cpp_parity.json")),
            "onnx_parity": _clean(_json(d / "onnx_parity.json")),
        },
        "survey": {
            "provenance": "real",
            "label": "Preprocessing survey on six public OpenSlide sample slides",
            "rows": _csv(d / "survey_summary.csv"),
        },
        "qc_blur": {
            "provenance": "real tiles + synthetic blur",
            "summary": _clean(_json(d / "qc_blur_summary.json")),
        },
    }


def survey_by_slide(settings: Settings) -> dict[str, dict[str, Any]]:
    rows = _csv(settings.results_dir / "survey_summary.csv") or []
    keep = (
        "vendor",
        "width",
        "height",
        "levels",
        "mpp_x",
        "objective_power",
        "tissue_fraction",
        "tiles_qc",
        "qc_pass_rate",
        "pct_blurred",
        "pct_low_contrast",
    )
    return {str(r["slide"]): {k: r.get(k) for k in keep} for r in rows}
