"""Streamlit cache wrappers. All cached functions receive plain, hashable inputs."""

from __future__ import annotations

from typing import Any

import cv2
import numpy as np
import streamlit as st

from app.services import pipeline_service, slides, stain_service
from app.services.types import SlideBundle, SlideHandle
from wsipipe.config import Config
from wsipipe.io.reader import SlideInfo
from wsipipe.tiling.geometry import read_tile


@st.cache_data(show_spinner=False, max_entries=6)
def load_bundle(handle: SlideHandle, cfg_dict: dict[str, Any], max_tiles: int) -> SlideBundle:
    cfg = Config.from_dict(cfg_dict)
    return pipeline_service.build_bundle(handle, cfg, max_tiles)


@st.cache_data(show_spinner=False, max_entries=8)
def preview_thumbnail(handle: SlideHandle, max_px: int = 1200) -> np.ndarray:
    with slides.open_reader(handle) as reader:
        return reader.thumbnail(max_px=max_px)


@st.cache_data(show_spinner=False, max_entries=8)
def slide_info(handle: SlideHandle) -> dict[str, Any]:
    with slides.open_reader(handle) as reader:
        info: SlideInfo = reader.info()
        properties = dict(reader.properties)
        return {
            "info": info,
            "level_dimensions": list(reader.level_dimensions),
            "level_downsamples": list(reader.level_downsamples),
            "properties": properties,
        }


@st.cache_data(show_spinner=False, max_entries=64)
def tile_rgb(
    handle: SlideHandle, x: int, y: int, size: int, level: int, read_size: int | None = None
) -> np.ndarray:
    row = {"x": x, "y": y, "size": size, "level": level, "read_size": read_size or size}
    with slides.open_reader(handle) as reader:
        return read_tile(reader, row)


@st.cache_resource(show_spinner=False, max_entries=8)
def normalizer(method: str, reference_rgb: np.ndarray, cfg_dict: dict[str, Any]):
    cfg = Config.from_dict(cfg_dict)
    return stain_service.build_normalizer(method, reference_rgb, cfg)


@st.cache_data(show_spinner=False, max_entries=12)
def blurred_metrics(tile: np.ndarray, sigmas: tuple[float, ...]):
    from app.services import qc_service

    return qc_service.blur_sensitivity(tile, list(sigmas))


@st.cache_data(show_spinner=False, max_entries=12)
def stain_preview(
    tile: np.ndarray,
    reference: np.ndarray,
    method: str,
    cfg_dict: dict[str, Any],
) -> np.ndarray:
    normaliser = normalizer(method, reference, cfg_dict)
    if normaliser is None:
        return tile.copy()
    return normaliser.transform(tile)


@st.cache_data(show_spinner=False, max_entries=12)
def overlay_binary_cached(
    thumbnail: np.ndarray, prob: np.ndarray, covered: np.ndarray, threshold: float
) -> np.ndarray:
    from app.services import inference_service

    return inference_service.overlay_binary(thumbnail, prob, covered, threshold)


def clear_caches() -> None:
    load_bundle.clear()
    preview_thumbnail.clear()
    slide_info.clear()
    normalizer.clear()
    blurred_metrics.clear()
    stain_preview.clear()
    overlay_binary_cached.clear()


__all__ = [
    "blurred_metrics",
    "clear_caches",
    "cv2",
    "load_bundle",
    "normalizer",
    "overlay_binary_cached",
    "preview_thumbnail",
    "slide_info",
    "stain_preview",
]
