"""Read-only access to real result files in ``results/``.

The Benchmarks page never computes or invents numbers; it renders exactly what
these files contain, with provenance labels.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
RESULTS = ROOT / "results"

TRAINING_METRICS = RESULTS / "synthetic_smoke_metrics.json"
TRAINING_HISTORY = RESULTS / "synthetic_smoke_history.csv"
TRAINING_ROC = RESULTS / "synthetic_smoke_roc.csv"
TRAINING_CURVES = RESULTS / "synthetic_smoke_training_curves.png"
EDGE_BENCHMARK = RESULTS / "edge_benchmark.json"
CPP_PARITY = RESULTS / "cpp_parity.json"
ONNX_PARITY = RESULTS / "onnx_parity.json"
QC_BLUR = RESULTS / "qc_blur_summary.json"
SURVEY = RESULTS / "survey_summary.csv"
CAMELYON_METRICS = RESULTS / "camelyon16_metrics.json"
CAMELYON_SLIDE_METRICS = RESULTS / "camelyon16_slide_metrics.json"
README = RESULTS / "README.md"


def read_json_path(path: Path) -> dict[str, Any]:
    with path.open(encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"expected a JSON object in {path}")
    return data


def read_json(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    try:
        return read_json_path(path)
    except (OSError, ValueError):
        return None


def training_metrics() -> dict[str, Any] | None:
    return read_json(TRAINING_METRICS)


def history() -> pd.DataFrame | None:
    if not TRAINING_HISTORY.exists():
        return None
    try:
        return pd.read_csv(TRAINING_HISTORY)
    except (OSError, pd.errors.ParserError):
        return None


def roc() -> pd.DataFrame | None:
    if not TRAINING_ROC.exists():
        return None
    try:
        return pd.read_csv(TRAINING_ROC)
    except (OSError, pd.errors.ParserError):
        return None


def edge_benchmark() -> dict[str, Any] | None:
    return read_json(EDGE_BENCHMARK)


def camelyon_metrics() -> dict[str, Any] | None:
    return read_json(CAMELYON_METRICS)


def camelyon_slide_metrics() -> dict[str, Any] | None:
    return read_json(CAMELYON_SLIDE_METRICS)


def cpp_parity() -> dict[str, Any] | None:
    return read_json(CPP_PARITY)


def onnx_parity() -> dict[str, Any] | None:
    return read_json(ONNX_PARITY)


def qc_blur() -> dict[str, Any] | None:
    return read_json(QC_BLUR)


def survey() -> pd.DataFrame | None:
    if not SURVEY.exists():
        return None
    try:
        return pd.read_csv(SURVEY)
    except (OSError, pd.errors.ParserError):
        return None


def available_files() -> list[tuple[str, Path, bool]]:
    return [
        ("Synthetic smoke metrics", TRAINING_METRICS, TRAINING_METRICS.exists()),
        ("Training history", TRAINING_HISTORY, TRAINING_HISTORY.exists()),
        ("ROC points", TRAINING_ROC, TRAINING_ROC.exists()),
        ("Training curves image", TRAINING_CURVES, TRAINING_CURVES.exists()),
        ("Edge benchmark", EDGE_BENCHMARK, EDGE_BENCHMARK.exists()),
        ("C++ parity", CPP_PARITY, CPP_PARITY.exists()),
        ("ONNX parity", ONNX_PARITY, ONNX_PARITY.exists()),
        ("QC blur summary", QC_BLUR, QC_BLUR.exists()),
        ("Slide survey", SURVEY, SURVEY.exists()),
        (
            "Real CAMELYON16 metrics",
            RESULTS / "camelyon16_metrics.json",
            (RESULTS / "camelyon16_metrics.json").exists(),
        ),
        (
            "Real CAMELYON16 slide metrics",
            RESULTS / "camelyon16_slide_metrics.json",
            (RESULTS / "camelyon16_slide_metrics.json").exists(),
        ),
    ]
