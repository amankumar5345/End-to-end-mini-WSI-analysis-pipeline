"""Survey all readable sample slides: tissue mask, tiles, QC pass rate.

Writes one QC report + heatmap per slide and a summary CSV/markdown table.
Real runs only; slides that fail to open are listed and skipped.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from wsipipe.config import Config
from wsipipe.io.reader import SlideReader
from wsipipe.pipeline import prepare_tissue, qc_slide, tile_slide
from wsipipe.stain.compare import list_slides
from wsipipe.utils import save_json, set_seed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", action="append", default=None, help="dir(s) with slides")
    ap.add_argument("--out", default="outputs/survey")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--max-tiles", type=int, default=400)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    cfg.tiling.max_tiles = args.max_tiles
    cfg.qc.max_tiles = args.max_tiles
    set_seed(args.seed)
    dirs = args.slides or ["data/raw/openslide-sample", "data/raw/openslide-extra"]
    slides = []
    for d in dirs:
        slides.extend(list_slides(Path(d)))
    if not slides:
        raise SystemExit("no readable slides found")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    overlays = []
    for path in slides:
        print(f"survey {path.name}")
        try:
            with SlideReader(path) as reader:
                tissue, _ = prepare_tissue(reader, cfg)
                grid = tile_slide(reader, tissue, cfg)
                _qc_df, summary, paths = qc_slide(reader, grid, tissue, cfg, out / path.stem)
                info = reader.info()
                thumb = reader.thumbnail(max_px=640)
                mask_small = cv2.resize(
                    tissue.mask, (thumb.shape[1], thumb.shape[0]), interpolation=cv2.INTER_NEAREST
                )
                from wsipipe.tissue.detect import overlay_mask

                overlays.append((path.stem, overlay_mask(thumb, mask_small)))
        except Exception as exc:
            print(f"  FAILED: {exc}")
            rows.append({"slide": path.name, "status": f"failed: {exc}"})
            continue
        rows.append(
            {
                "slide": path.name,
                "status": "ok",
                "vendor": info.vendor,
                "width": info.width,
                "height": info.height,
                "levels": info.level_count,
                "mpp_x": info.mpp_x,
                "objective_power": info.objective_power,
                "tissue_fraction": round(tissue.tissue_fraction, 4),
                "tiles_total": len(grid.tiles),
                "tiles_qc": summary["tile_count"],
                "qc_pass_rate": round(summary["pass_rate"], 4),
                "pct_blurred": round(summary["percent_blurred"], 4),
                "pct_ink": round(summary["percent_ink"], 4),
                "pct_fold": round(summary["percent_fold"], 4),
                "pct_low_contrast": round(summary["percent_low_contrast"], 4),
                "lap_var_median": round(
                    summary.get("metric_stats", {}).get("lap_var", {}).get("median", float("nan")),
                    2,
                ),
                "tiles_parquet": str(out / path.stem / "tiles.parquet"),
                "qc_json": str(paths["json"]),
                "qc_heatmap": str(paths["heatmap"]),
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out / "summary.csv", index=False)
    save_json(out / "summary.json", {"slides": rows})

    # Multi-slide mask montage.
    if overlays:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        n = len(overlays)
        cols = 3
        rows_n = int(np.ceil(n / cols))
        fig, axes = plt.subplots(rows_n, cols, figsize=(4 * cols, 4.2 * rows_n), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, (name, img) in zip(axes.flat, overlays, strict=False):
            ax.imshow(img)
            ax.set_title(name, fontsize=8)
        fig.suptitle("Tissue masks on sample slides (green = tissue)")
        fig.tight_layout()
        fig.savefig(out / "tissue_masks_montage.png", dpi=130)
        plt.close(fig)

    print(df.to_string(index=False))
    print(f"wrote {out / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
