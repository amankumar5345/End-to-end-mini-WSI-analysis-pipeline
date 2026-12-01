"""Session state keys and helpers.

All mutable viewer state is kept in ``st.session_state`` behind typed helpers so
pages never use ad-hoc string keys. Heavy computations are cached separately in
``app.services.cache`` and keyed by the slide signature + config hash.
"""

from __future__ import annotations

import atexit
import shutil
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

from app.services import config_service, slides
from app.services.types import PredictionResult, SlideBundle, SlideHandle
from wsipipe.config import Config, QCThresholds

# --- typed keys ---------------------------------------------------------
SS_SLIDE = "wsipipe.slide"
SS_AUTOLOAD = "wsipipe.autoload"
SS_BUNDLE = "wsipipe.bundle"
SS_THRESHOLDS = "wsipipe.qc.thresholds"
SS_TISSUE_PARAMS = "wsipipe.tissue.params"
SS_PREDICTIONS = "wsipipe.predictions"
SS_MAX_TILES = "wsipipe.max_tiles"
SS_TEMP_DIR = "wsipipe.temp_dir"
SS_UPLOAD_HASH = "wsipipe.upload_hash"
SS_STAIN_METHOD = "wsipipe.stain_method"
SS_SELECTED_TILE = "wsipipe.selected_tile"
SS_CANCEL_INFER = "wsipipe.cancel_inference"
SS_LAST_SUMMARY = "wsipipe.last_summary"
SS_ACTIVE_MODEL = "wsipipe.active_model"
SS_UPLOADED_TILES = "wsipipe.uploaded_tiles"
SS_INFER_JOB = "wsipipe.infer_job"

DEFAULT_MAX_TILES = 400
PREVIEW_MAX_PX = 1400


def _temp_dir() -> Path:
    if SS_TEMP_DIR not in st.session_state:
        path = Path(tempfile.mkdtemp(prefix="wsipipe-demo-"))
        st.session_state[SS_TEMP_DIR] = str(path)
        atexit.register(shutil.rmtree, path, ignore_errors=True)
    return Path(st.session_state[SS_TEMP_DIR])


def init_state() -> None:
    """Initialise defaults once per session; safe to call on every page."""
    cfg = config_service.default_config()
    st.session_state.setdefault(SS_AUTOLOAD, True)
    st.session_state.setdefault(SS_THRESHOLDS, config_service.thresholds_dict(cfg.qc.thresholds))
    st.session_state.setdefault(SS_TISSUE_PARAMS, config_service.tissue_params(cfg))
    st.session_state.setdefault(SS_MAX_TILES, DEFAULT_MAX_TILES)
    st.session_state.setdefault(SS_STAIN_METHOD, cfg.stain.method)
    st.session_state.setdefault(SS_PREDICTIONS, {})
    st.session_state.setdefault(SS_CANCEL_INFER, False)
    st.session_state.setdefault(SS_LAST_SUMMARY, None)
    st.session_state.setdefault(SS_ACTIVE_MODEL, None)
    st.session_state.setdefault(SS_SELECTED_TILE, None)
    st.session_state.setdefault(SS_UPLOAD_HASH, None)
    _temp_dir()
    if SS_SLIDE not in st.session_state and st.session_state[SS_AUTOLOAD]:
        st.session_state[SS_SLIDE] = slides.default_slide()


def get_slide() -> SlideHandle | None:
    return st.session_state.get(SS_SLIDE)


def set_slide(handle: SlideHandle | None) -> None:
    old = st.session_state.get(SS_SLIDE)
    if old is not None and old != handle:
        slides.cleanup_uploaded(old)
    st.session_state[SS_SLIDE] = handle
    clear_pipeline()


def autoload_enabled() -> bool:
    return bool(st.session_state.get(SS_AUTOLOAD, True))


def set_autoload(value: bool) -> None:
    st.session_state[SS_AUTOLOAD] = value


def get_bundle() -> SlideBundle | None:
    return st.session_state.get(SS_BUNDLE)


def set_bundle(bundle: SlideBundle) -> None:
    st.session_state[SS_BUNDLE] = bundle


def clear_pipeline() -> None:
    st.session_state[SS_BUNDLE] = None
    st.session_state[SS_PREDICTIONS] = {}
    st.session_state[SS_LAST_SUMMARY] = None
    st.session_state[SS_SELECTED_TILE] = None


def get_config() -> Config:
    cfg = config_service.default_config()
    return config_service.with_tissue_params(cfg, st.session_state.get(SS_TISSUE_PARAMS, {}))


def set_tissue_params(**params: Any) -> None:
    current = dict(st.session_state.get(SS_TISSUE_PARAMS, {}))
    current.update(params)
    st.session_state[SS_TISSUE_PARAMS] = current
    clear_pipeline()


def tissue_params() -> dict[str, Any]:
    return dict(st.session_state.get(SS_TISSUE_PARAMS, {}))


def get_thresholds() -> QCThresholds:
    return config_service.thresholds_from_dict(st.session_state.get(SS_THRESHOLDS, {}))


def set_thresholds(thresholds: QCThresholds) -> None:
    st.session_state[SS_THRESHOLDS] = config_service.thresholds_dict(thresholds)
    st.session_state[SS_PREDICTIONS] = {}
    st.session_state[SS_LAST_SUMMARY] = None


def max_tiles() -> int:
    return int(st.session_state.get(SS_MAX_TILES, DEFAULT_MAX_TILES))


def set_max_tiles(value: int) -> None:
    st.session_state[SS_MAX_TILES] = int(value)
    st.session_state[SS_PREDICTIONS] = {}
    st.session_state[SS_LAST_SUMMARY] = None


def stain_method() -> str:
    return str(st.session_state.get(SS_STAIN_METHOD, "macenko"))


def set_stain_method(value: str) -> None:
    st.session_state[SS_STAIN_METHOD] = value
    st.session_state[SS_PREDICTIONS] = {}
    st.session_state[SS_LAST_SUMMARY] = None


def prediction_key(model_key: str, stain_method: str) -> str:
    return f"{model_key}|{stain_method}|{st.session_state.get(SS_MAX_TILES)}"


def get_prediction(key: str) -> PredictionResult | None:
    return st.session_state.get(SS_PREDICTIONS, {}).get(key)


def cache_prediction(key: str, result: PredictionResult) -> None:
    predictions = dict(st.session_state.get(SS_PREDICTIONS, {}))
    predictions[key] = result
    st.session_state[SS_PREDICTIONS] = predictions


def clear_predictions() -> None:
    st.session_state[SS_PREDICTIONS] = {}


def selected_tile() -> str | None:
    return st.session_state.get(SS_SELECTED_TILE)


def set_selected_tile(tile_id: str | None) -> None:
    st.session_state[SS_SELECTED_TILE] = tile_id


def uploaded_tiles() -> list[dict]:
    return list(st.session_state.get(SS_UPLOADED_TILES, []))


def set_uploaded_tiles(tiles: list[dict]) -> None:
    st.session_state[SS_UPLOADED_TILES] = tiles


def get_infer_job():
    return st.session_state.get(SS_INFER_JOB)


def set_infer_job(job) -> None:
    st.session_state[SS_INFER_JOB] = job


def temp_dir() -> Path:
    return _temp_dir()


def pipeline_stages() -> list[tuple[str, bool]]:
    bundle = get_bundle()
    has_bundle = bundle is not None
    has_predictions = bool(st.session_state.get(SS_PREDICTIONS))
    return [
        ("Slide loaded", get_slide() is not None),
        ("Tissue mask", has_bundle),
        ("Tiles", has_bundle and bundle.tile_count > 0),
        ("Quality control", has_bundle and not bundle.qc_raw.empty),
        ("Predictions", has_predictions),
    ]


def config_snapshot() -> dict[str, Any]:
    cfg = get_config()
    return {
        "target_mpp": cfg.io.target_mpp,
        "tile_size_px": cfg.tiling.tile_size_px,
        "tissue_threshold": cfg.tiling.tissue_threshold,
        "tissue": config_service.describe_tissue(cfg.tissue),
        "channel": cfg.tissue.channel,
        "threshold_mode": cfg.tissue.threshold_mode,
        "morph_kernel": cfg.tissue.morph_kernel,
        "stain": stain_method(),
        "max_tiles": max_tiles(),
    }


def summary_value(key: str, default: Any = None) -> Any:
    summary = st.session_state.get(SS_LAST_SUMMARY) or {}
    return summary.get(key, default)


def set_last_summary(summary: dict[str, Any]) -> None:
    st.session_state[SS_LAST_SUMMARY] = summary


def reset_session() -> None:
    old = st.session_state.get(SS_SLIDE)
    slides.cleanup_uploaded(old)
    for key in [
        SS_SLIDE,
        SS_BUNDLE,
        SS_PREDICTIONS,
        SS_LAST_SUMMARY,
        SS_SELECTED_TILE,
        SS_UPLOAD_HASH,
        SS_UPLOADED_TILES,
        SS_INFER_JOB,
    ]:
        st.session_state.pop(key, None)
    init_state()


__all__ = [
    "clear_pipeline",
    "get_bundle",
    "get_config",
    "get_slide",
    "init_state",
    "pipeline_stages",
    "set_bundle",
    "set_slide",
]
