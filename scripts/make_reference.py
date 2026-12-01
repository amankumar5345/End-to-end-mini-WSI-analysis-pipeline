"""Create the stain-normalization reference tile from a sample slide.

Deterministic: uses the saturation-rich tile with >=80% tissue. The resulting
PNG is committed under assets/ so every run reuses exactly the same reference.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from wsipipe.config import Config
from wsipipe.io.reader import SlideReader
from wsipipe.pipeline import prepare_tissue, tile_slide
from wsipipe.utils import set_seed


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--slide", default="data/raw/openslide-sample/CMU-1-Small-Region.svs"
    )
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="assets/stain_reference.png")
    args = ap.parse_args()

    cfg = Config.load(args.config)
    cfg.tiling.tissue_threshold = 0.8
    cfg.tiling.max_tiles = 0
    set_seed(cfg.seed)
    with SlideReader(args.slide) as reader:
        tissue, _ = prepare_tissue(reader, cfg)
        grid = tile_slide(reader, tissue, cfg)
        if grid.tiles.empty:
            raise SystemExit("no tiles found; cannot build reference")
        best_score = -1.0
        best_rgb = None
        for row in grid.tiles.itertuples(index=False):
            rgb = reader.read_region(row.x, row.y, row.size, row.size, row.level)
            hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
            score = float(hsv[:, :, 1].mean())
            if score > best_score:
                best_score = score
                best_rgb = rgb
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    assert best_rgb is not None
    cv2.imwrite(str(out), cv2.cvtColor(best_rgb, cv2.COLOR_RGB2BGR))
    print(f"wrote {out} from {args.slide} (mean saturation={best_score:.1f})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
