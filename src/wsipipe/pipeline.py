"""High-level orchestration: mask -> tiles -> QC -> inference -> report."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from wsipipe.config import Config
from wsipipe.io.reader import SlideReader
from wsipipe.qc.metrics import assess_tile
from wsipipe.qc.report import (
    draw_qc_heatmap,
    summarize_qc,
    tiles_to_qc_frame,
    write_qc_report,
)
from wsipipe.tiling.tiler import (
    TileGrid,
    build_tiles,
    mask_overlay_thumbnail,
    read_tile,
    thumbnail_grid_overlay,
    tile_read_size,
    write_tiles,
)
from wsipipe.tissue.detect import TissueMask, detect_tissue_slide
from wsipipe.utils import save_json


def prepare_tissue(reader: SlideReader, cfg: Config) -> tuple[TissueMask, np.ndarray]:
    tissue = detect_tissue_slide(reader, cfg.tissue, max_px=cfg.io.mask_max_px)
    thumb = reader.thumbnail(max_px=cfg.io.thumbnail_max_px)
    return tissue, thumb


def save_mask_outputs(
    reader: SlideReader,
    tissue: TissueMask,
    out_dir: str | Path,
    cfg: Config,
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    overlay = mask_overlay_thumbnail(reader, tissue, max_px=cfg.io.thumbnail_max_px)
    overlay_path = out_dir / "tissue_mask_overlay.png"
    cv2.imwrite(str(overlay_path), cv2.cvtColor(overlay, cv2.COLOR_RGB2BGR))
    mask_path = out_dir / "tissue_mask.png"
    cv2.imwrite(str(mask_path), tissue.mask * 255)
    info_path = out_dir / "slide_info.json"
    save_json(
        info_path,
        {
            **asdict(reader.info()),
            "tissue_fraction": tissue.tissue_fraction,
            "mask_shape": list(tissue.mask.shape),
            "mask_scale_x": tissue.scale_x,
            "mask_scale_y": tissue.scale_y,
        },
    )
    return {"overlay": overlay_path, "mask": mask_path, "info": info_path}


def sample_tiles(tiles: pd.DataFrame, max_tiles: int, *, seed: int = 42) -> pd.DataFrame:
    """Uniform random, reproducible subset of ``max_tiles`` rows (0 = all).

    Taking ``tiles.iloc[:n]`` would keep the first rows in raster order, i.e.
    only the top of the slide; a seeded uniform sample keeps the subset
    spatially representative. Row order is preserved.
    """
    if not max_tiles or len(tiles) <= max_tiles:
        return tiles
    rng = np.random.default_rng(seed)
    keep = np.sort(rng.choice(len(tiles), size=int(max_tiles), replace=False))
    return tiles.iloc[keep]


def tile_slide(
    reader: SlideReader, tissue: TissueMask, cfg: Config, slide_id: str | None = None
) -> TileGrid:
    return build_tiles(
        reader,
        tissue,
        cfg.tiling,
        slide_id=slide_id,
        target_mpp=cfg.io.target_mpp,
        seed=cfg.seed,
    )


def save_tile_outputs(
    reader: SlideReader, grid: TileGrid, out_dir: str | Path, cfg: Config
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    parquet_path = write_tiles(grid.tiles, out_dir / "tiles.parquet")
    write_tiles(grid.tiles, out_dir / "tiles.csv")
    grid_img = thumbnail_grid_overlay(reader, grid.tiles, max_px=cfg.io.thumbnail_max_px)
    grid_path = out_dir / "tiles_grid.png"
    cv2.imwrite(str(grid_path), cv2.cvtColor(grid_img, cv2.COLOR_RGB2BGR))
    return {"parquet": parquet_path, "grid": grid_path}


def qc_slide(
    reader: SlideReader,
    grid: TileGrid,
    tissue: TissueMask,
    cfg: Config,
    out_dir: str | Path,
) -> tuple[pd.DataFrame, dict, dict[str, Path]]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    records: list[dict] = []
    tiles = sample_tiles(grid.tiles, cfg.qc.max_tiles, seed=cfg.seed)
    for row in tiles.itertuples(index=False):
        rgb = read_tile(reader, row)
        metrics = assess_tile(rgb, cfg.qc.thresholds, tissue_fraction=float(row.tissue_fraction))
        record = {
            "tile_id": row.tile_id,
            "slide_id": row.slide_id,
            "x": int(row.x),
            "y": int(row.y),
            "level": int(row.level),
            "size": int(row.size),
            "read_size": tile_read_size(row),
            "mpp": float(row.mpp),
            "tissue_fraction": float(row.tissue_fraction),
            **metrics.to_dict(),
        }
        records.append(record)
    qc_df = tiles_to_qc_frame(records)

    ds = reader.level_downsamples[grid.level]
    tissue_area = float(tissue.mask.sum()) * tissue.scale_x * tissue.scale_y
    tile_area = float(tile_read_size(grid.tiles.iloc[0]) * ds) ** 2 if len(grid.tiles) else 0.0
    summary = summarize_qc(
        qc_df,
        slide_id=grid.slide_id,
        thresholds=asdict(cfg.qc.thresholds),
        tissue_area_px=tissue_area,
        tile_area_px=tile_area,
    )
    json_path = write_qc_report(summary, out_dir / "qc_report.json")
    csv_path = out_dir / "qc_tiles.csv"
    qc_df.to_csv(csv_path, index=False)
    thumb = reader.thumbnail(max_px=cfg.io.thumbnail_max_px)
    heatmap_path = draw_qc_heatmap(
        thumb,
        qc_df,
        reader.dimensions,
        out_dir / "qc_heatmap.png",
        title=f"QC: {grid.slide_id}",
        level_downsamples=dict(enumerate(reader.level_downsamples)),
    )
    return qc_df, summary, {"json": json_path, "csv": csv_path, "heatmap": heatmap_path}


def load_stain_reference(cfg: Config) -> np.ndarray | None:
    path = cfg.stain.reference
    if not path:
        return None
    p = Path(path)
    if not p.exists():
        return None
    img = cv2.imread(str(p), cv2.IMREAD_COLOR)
    if img is None:
        return None
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def make_normalizer(cfg: Config, reference: np.ndarray | None):
    method = cfg.stain.method.lower()
    if method in {"none", "off", ""} or reference is None:
        return None
    if method == "reinhard":
        from wsipipe.stain.reinhard import ReinhardNormalizer

        return ReinhardNormalizer(reference)
    if method == "macenko":
        from wsipipe.stain.macenko import MacenkoNormalizer

        return MacenkoNormalizer(
            reference,
            beta=cfg.stain.beta,
            alpha=cfg.stain.alpha,
            max_candidates=cfg.stain.max_candidates,
            seed=cfg.seed,
        )
    raise ValueError(f"unknown stain method: {cfg.stain.method}")
