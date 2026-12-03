"""End-to-end slide -> mask -> tiles -> QC -> inference -> heatmap -> metrics."""

from __future__ import annotations

import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from wsipipe.config import Config
from wsipipe.infer.heatmap import render_heatmap
from wsipipe.infer.predict import (
    load_inference_model,
    predict_tiles,
    summarize_probabilities,
)
from wsipipe.io.reader import SlideReader
from wsipipe.pipeline import (
    load_stain_reference,
    make_normalizer,
    prepare_tissue,
    qc_slide,
    save_mask_outputs,
    save_tile_outputs,
    tile_slide,
)
from wsipipe.utils import resolve_device, save_json

DISCLAIMER = (
    "Research prototype. Not a medical device. Not clinically validated. "
    "Do not use for diagnosis or treatment decisions."
)


def run_slide(
    slide_path: str | Path,
    cfg: Config,
    out_dir: str | Path,
    *,
    weights: str | Path | None = None,
    device: str | None = None,
) -> dict:
    start = time.perf_counter()
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = resolve_device(device or cfg.model.device)
    weight_path = Path(weights or cfg.model.weights or "")
    if not str(weight_path) or not weight_path.exists():
        raise FileNotFoundError(
            f"model checkpoint not found: {weight_path}. Run `make smoke-train` "
            "or provide --weights / model.weights in the config."
        )
    model, ckpt = load_inference_model(weight_path, device)
    provenance = ckpt.get("provenance", "unknown")
    synthetic_model = "synthetic" in provenance.lower()

    slide_path = Path(slide_path)
    out.mkdir(parents=True, exist_ok=True)
    with SlideReader(slide_path) as reader:
        tissue, _ = prepare_tissue(reader, cfg)
        mask_paths = save_mask_outputs(reader, tissue, out, cfg)

        grid = tile_slide(reader, tissue, cfg)
        tile_paths = save_tile_outputs(reader, grid, out, cfg)

        if grid.tiles.empty:
            metrics = {
                "slide": slide_path.name,
                "model": {"weights": str(weight_path), "provenance": provenance},
                "tiles_total": 0,
                "tiles_passed": 0,
                "tiles_scored": 0,
                "disclaimer": DISCLAIMER,
                "artifacts": [str(p) for p in mask_paths.values()],
            }
            save_json(out / "metrics.json", metrics)
            return {**metrics, "artifacts": {**mask_paths, **tile_paths}}

        qc_df, qc_summary, qc_paths = qc_slide(reader, grid, tissue, cfg, out)
        passed = qc_df[qc_df["passed"]].copy()

        normalizer = None
        reference = load_stain_reference(cfg)
        if cfg.stain.method.lower() not in {"none", "off", ""}:
            normalizer = make_normalizer(cfg, reference)

        predictions = pd.DataFrame()
        if not passed.empty:
            predictions = predict_tiles(
                reader,
                passed[["tile_id", "slide_id", "x", "y", "level", "size", "read_size"]],
                model=model,
                checkpoint=ckpt,
                device=device,
                normalizer=normalizer,
                batch_size=cfg.model.batch_size,
            )

        ds_by_level = dict(enumerate(reader.level_downsamples))
        if predictions.empty:
            merged = qc_df.copy()
            merged["prob"] = np.nan
            merged["scored"] = False
        else:
            merged = qc_df.merge(
                predictions,
                on=["tile_id", "slide_id", "x", "y", "level", "size", "read_size"],
                how="left",
            )
            merged["scored"] = merged["prob"].notna()
        merged.to_csv(out / "tile_predictions.csv", index=False)

        thumb = reader.thumbnail(max_px=cfg.io.thumbnail_max_px)
        heatmap_paths: dict[str, str] = {}
        if not predictions.empty:
            title = f"{slide_path.stem} | model: {provenance}"
            overlay_path, prob_path = render_heatmap(
                thumb,
                predictions,
                reader.dimensions,
                ds_by_level,
                out / "heatmap.png",
                cmap=cfg.inference.heatmap_cmap,
                alpha=cfg.inference.heatmap_alpha,
                title=title,
            )
            heatmap_paths = {"heatmap": str(overlay_path), "probability_map": str(prob_path)}
            cv2.imwrite(
                str(out / "heatmap_thumbnail.png"),
                cv2.cvtColor(thumb, cv2.COLOR_RGB2BGR),
            )

        prob_summary = summarize_probabilities(predictions, cfg.inference.threshold)
        tile_area_um2 = None
        if not grid.tiles.empty:
            row = grid.tiles.iloc[0]
            # "mpp" is the effective resolution of the stored size x size tile,
            # so the physical edge is size * mpp (no extra downsample factor).
            tile_area_um2 = float((int(row["size"]) * float(row["mpp"])) ** 2)

        elapsed = time.perf_counter() - start
        metrics = {
            "slide": slide_path.name,
            "slide_path": str(slide_path.resolve()),
            "slide_dimensions": list(reader.dimensions),
            "target_mpp": cfg.io.target_mpp,
            "tile_level": grid.level,
            "tile_mpp": grid.mpp,
            "tiles_total": len(grid.tiles),
            "tiles_passed": len(passed),
            "tiles_scored": int(prob_summary["tiles_scored"]),
            "qc_pass_rate": qc_summary["pass_rate"],
            "qc_report": str(qc_paths["json"]),
            "stain_method": cfg.stain.method,
            "probabilities": prob_summary,
            "scored_tissue_area_mm2": (
                float(prob_summary["tiles_scored"] * tile_area_um2 / 1e6)
                if tile_area_um2 and prob_summary["tiles_scored"]
                else 0.0
            ),
            "inference_seconds": elapsed,
            "tiles_per_second": (
                float(prob_summary["tiles_scored"] / elapsed) if elapsed > 0 else None
            ),
            "device": device,
            "model": {
                "weights": str(weight_path),
                "arch": ckpt.get("arch"),
                "epoch": ckpt.get("epoch"),
                "provenance": provenance,
                "synthetic_trained": synthetic_model,
            },
            "disclaimer": DISCLAIMER,
            "artifacts": {
                **{k: str(v) for k, v in mask_paths.items()},
                **{k: str(v) for k, v in tile_paths.items()},
                **{k: str(v) for k, v in qc_paths.items()},
                **heatmap_paths,
                "tile_predictions": str(out / "tile_predictions.csv"),
            },
        }
        if synthetic_model:
            metrics["warning"] = (
                "This checkpoint was trained on SYNTHETIC tiles for a smoke test. "
                "Heatmap probabilities are meaningless for real tissue; this run only "
                "demonstrates the pipeline."
            )
        save_json(out / "metrics.json", metrics)
        return metrics
