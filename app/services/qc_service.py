"""QC orchestration, threshold re-application and heatmap rendering."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import asdict

import cv2
import numpy as np
import pandas as pd

from app.services.types import SlideBundle
from wsipipe.config import QCThresholds
from wsipipe.qc.metrics import (
    TileQCMetrics,
    apply_thresholds,
    assess_tile,
    fft_high_frequency_ratio,
    tenengrad,
    variance_of_laplacian,
)
from wsipipe.qc.report import REASON_COLORS, summarize_qc

METRIC_COLUMNS = [
    "lap_var",
    "tenengrad",
    "fft_hf_ratio",
    "gray_std",
    "ink_fraction",
    "fold_fraction",
]


def tile_rgb(reader, row: pd.Series | object) -> np.ndarray:
    return reader.read_region(
        int(row.x),
        int(row.y),
        int(row.size),
        int(row.size),
        int(row.level),
    )


def raw_scores(
    reader,
    tiles: pd.DataFrame,
    *,
    thresholds: QCThresholds,
    progress_cb: Callable[[int, int], None] | None = None,
) -> pd.DataFrame:
    """Read every tile once and store raw metrics.

    Thresholds are only used for the initial pass flags; the UI re-applies new
    thresholds to this frame, so slider changes never re-read pixels.
    """
    records: list[dict] = []
    total = len(tiles)
    for index, row in enumerate(tiles.itertuples(index=False), start=1):
        rgb = reader.read_region(
            int(row.x), int(row.y), int(row.size), int(row.size), int(row.level)
        )
        metrics = assess_tile(rgb, thresholds, tissue_fraction=float(row.tissue_fraction))
        record = {
            "tile_id": row.tile_id,
            "slide_id": row.slide_id,
            "x": int(row.x),
            "y": int(row.y),
            "level": int(row.level),
            "size": int(row.size),
            "tissue_fraction": float(row.tissue_fraction),
            **{key: getattr(metrics, key) for key in METRIC_COLUMNS},
            "passed": bool(metrics.passed),
            "reasons": "|".join(metrics.reasons),
        }
        records.append(record)
        if progress_cb is not None and (index % 10 == 0 or index == total):
            progress_cb(index, total)
    return pd.DataFrame(records)


def reapply(qc_raw: pd.DataFrame, thresholds: QCThresholds) -> pd.DataFrame:
    """Recompute pass/fail from cached raw metrics (fast, no image reads)."""
    if qc_raw.empty:
        return qc_raw.assign(passed=pd.Series(dtype=bool), reasons=pd.Series(dtype=str))
    rows: list[dict] = []
    for row in qc_raw.itertuples(index=False):
        metrics = TileQCMetrics(
            lap_var=float(row.lap_var),
            tenengrad=float(row.tenengrad),
            fft_hf_ratio=float(row.fft_hf_ratio),
            gray_std=float(row.gray_std),
            ink_fraction=float(row.ink_fraction),
            fold_fraction=float(row.fold_fraction),
            tissue_fraction=float(row.tissue_fraction),
        )
        updated = apply_thresholds(metrics, thresholds)
        record = row._asdict()
        record["passed"] = bool(updated.passed)
        record["reasons"] = "|".join(updated.reasons)
        rows.append(record)
    return pd.DataFrame(rows)


def primary_reason(reasons: str) -> str:
    parts = [part for part in str(reasons).split("|") if part]
    for key in ("blur_laplacian", "blur_tenengrad", "blur_fft"):
        if key in parts:
            return key
    for key in ("ink", "fold", "low_tissue", "low_contrast"):
        if key in parts:
            return key
    return "low_contrast" if parts else "ok"


def reason_counts(qc_df: pd.DataFrame) -> pd.DataFrame:
    counts: dict[str, int] = {}
    for reasons in qc_df.get("reasons", pd.Series(dtype=str)).fillna(""):
        for reason in str(reasons).split("|"):
            if reason:
                counts[reason] = counts.get(reason, 0) + 1
    if not counts:
        return pd.DataFrame(columns=["reason", "tiles"])
    frame = pd.DataFrame(
        [{"reason": key, "tiles": value} for key, value in counts.items()]
    ).sort_values("tiles", ascending=False)
    return frame.reset_index(drop=True)


def summary(
    bundle: SlideBundle,
    qc_df: pd.DataFrame,
    thresholds: QCThresholds,
) -> dict:
    tile_area = (
        float(bundle.tile_size * bundle.level_downsamples[bundle.tile_level]) ** 2
        if bundle.tile_count
        else 0.0
    )
    result = summarize_qc(
        qc_df,
        slide_id=bundle.slide.display_name,
        thresholds=asdict(thresholds),
        tissue_area_px=bundle.tissue_area_px,
        tile_area_px=tile_area,
    )
    result["rejected_by_reason"] = reason_counts(qc_df).to_dict(orient="records")
    return result


def draw_heatmap(
    thumbnail: np.ndarray,
    qc_df: pd.DataFrame,
    slide_dimensions: tuple[int, int],
    level_downsamples: dict[int, float],
    *,
    alpha: float = 0.5,
) -> np.ndarray:
    """Return an RGB QC heatmap; page adds an accessible legend."""
    out = thumbnail.copy()
    th, tw = out.shape[:2]
    sx = tw / slide_dimensions[0]
    sy = th / slide_dimensions[1]
    overlay = out.copy()
    for row in qc_df.itertuples(index=False):
        reason = primary_reason(row.reasons)
        color = REASON_COLORS.get(reason, (120, 120, 120))
        ds = float(level_downsamples.get(int(row.level), 1.0))
        x0 = round(int(row.x) * sx)
        y0 = round(int(row.y) * sy)
        x1 = max(x0 + 1, round((int(row.x) + int(row.size) * ds) * sx))
        y1 = max(y0 + 1, round((int(row.y) + int(row.size) * ds) * sy))
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
    blended = cv2.addWeighted(overlay, alpha, out, 1 - alpha, 0)
    return blended


def blur_sensitivity(tile_rgb: np.ndarray, sigmas: list[float]) -> pd.DataFrame:
    rows = []
    for sigma in sigmas:
        image = cv2.GaussianBlur(tile_rgb, (0, 0), sigmaX=float(sigma)) if sigma > 0 else tile_rgb
        rows.append(
            {
                "sigma": float(sigma),
                "lap_var": variance_of_laplacian(image),
                "tenengrad": tenengrad(image),
                "fft_hf_ratio": fft_high_frequency_ratio(image),
            }
        )
    return pd.DataFrame(rows)


def histogram_values(qc_df: pd.DataFrame, metric: str) -> pd.Series:
    if metric not in qc_df:
        return pd.Series(dtype=float)
    return qc_df[metric].astype(float).dropna()
