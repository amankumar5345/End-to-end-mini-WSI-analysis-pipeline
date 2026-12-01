"""Preprocessing pipeline composition (tissue -> tiles -> QC)."""

from __future__ import annotations

import time
from dataclasses import asdict, replace

import pandas as pd

from app.services import qc_service, slides
from app.services.types import PredictionResult, SlideBundle, SlideHandle
from wsipipe.config import Config
from wsipipe.pipeline import prepare_tissue, tile_slide
from wsipipe.qc.report import summarize_qc


def build_bundle(handle: SlideHandle, cfg: Config, max_tiles: int) -> SlideBundle:
    """Run the real mask/tiling/QC stages for one slide.

    ``max_tiles`` caps the demo workload; the bundle records whether the cap
    actually applied so the UI can say so explicitly.
    """
    capped_cfg = replace(cfg, tiling=replace(cfg.tiling, max_tiles=int(max_tiles)))
    timings: dict[str, float] = {}
    notices: list[str] = []
    with slides.open_reader(handle) as reader:
        step = time.perf_counter()
        thumbnail = reader.thumbnail(max_px=cfg.io.thumbnail_max_px)
        timings["thumbnail"] = time.perf_counter() - step

        step = time.perf_counter()
        tissue, _ = prepare_tissue(reader, capped_cfg)
        timings["tissue"] = time.perf_counter() - step

        step = time.perf_counter()
        grid = tile_slide(reader, tissue, capped_cfg)
        timings["tiles"] = time.perf_counter() - step

        step = time.perf_counter()
        qc_raw = qc_service.raw_scores(reader, grid.tiles, thresholds=capped_cfg.qc.thresholds)
        timings["qc"] = time.perf_counter() - step

        info = asdict(reader.info())
        level_downsamples = dict(enumerate(reader.level_downsamples))

    if handle.kind == "image":
        notices.append(
            "Plain image source: no scanner pyramid or MPP metadata. The demo assumes "
            "0.5 um/px (20x), so physical sizes are approximate."
        )
    capped = bool(max_tiles and len(grid.tiles) >= max_tiles)
    if capped:
        notices.append(
            f"Demo cap applied: at most {max_tiles} tissue tiles are analysed. "
            "The cap keeps the browser session responsive; raise it on Home if needed."
        )
    return SlideBundle(
        slide=handle,
        info=info,
        thumbnail=thumbnail,
        tissue_mask=tissue.mask,
        scale_x=tissue.scale_x,
        scale_y=tissue.scale_y,
        tissue_fraction=float(tissue.tissue_fraction),
        tiles=grid.tiles,
        qc_raw=qc_raw,
        level_downsamples=level_downsamples,
        stage_seconds=timings,
        tile_level=int(grid.level),
        tile_mpp=float(grid.mpp),
        tile_size=int(capped_cfg.tiling.tile_size_px),
        capped=capped,
        cap=int(max_tiles),
        notices=notices,
    )


def qc_summary(bundle: SlideBundle, qc_df: pd.DataFrame) -> dict:
    tile_area = (
        float(bundle.tile_size * bundle.level_downsamples[bundle.tile_level]) ** 2
        if bundle.tile_count
        else 0.0
    )
    return summarize_qc(
        qc_df,
        slide_id=bundle.slide.display_name,
        thresholds={},
        tissue_area_px=bundle.tissue_area_px,
        tile_area_px=tile_area,
    )


def run_summary(
    bundle: SlideBundle,
    qc_df: pd.DataFrame,
    prediction: PredictionResult | None,
    threshold: float,
) -> dict:
    passed = int(qc_df["passed"].sum()) if "passed" in qc_df else 0
    total = len(qc_df)
    summary: dict = {
        "tissue_fraction": bundle.tissue_fraction,
        "tiles_total": total,
        "tiles_passed": passed,
        "tiles_rejected": total - passed,
        "qc_pass_rate": (passed / total) if total else 0.0,
        "tile_cap": bundle.cap if bundle.capped else None,
        "stage_seconds": dict(bundle.stage_seconds),
        "runtime_seconds": float(sum(bundle.stage_seconds.values())),
        "tumour_tile_fraction": None,
        "tiles_scored": 0,
        "model_key": None,
        "stain_method": None,
    }
    if prediction is not None and not prediction.frame.empty:
        probs = prediction.frame["prob"].astype(float)
        summary.update(
            {
                "tumour_tile_fraction": float((probs >= threshold).mean()),
                "tiles_scored": prediction.tiles_scored,
                "model_key": prediction.model_key,
                "stain_method": prediction.stain_method,
                "runtime_seconds": float(
                    sum(bundle.stage_seconds.values()) + prediction.elapsed_seconds
                ),
                "throughput": prediction.throughput,
            }
        )
    return summary
