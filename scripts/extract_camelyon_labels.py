"""Extract CAMELYON16 tumour/normal tiles from slides + XML annotations.

This script requires the real dataset (registration + >2 GB download). It was
NOT executed in this repository's environment; its core logic is unit-tested
with synthetic annotations. See README "What is NOT RUN" for download steps.

Expected layout (official CAMELYON16 archive):

    training/
      tumour/        tumor_001.tif ...
      normal/        normal_001.tif ...
      annotations/   tumor_001.xml ...

Usage:
    python scripts/extract_camelyon_labels.py \
        --training-dir data/raw/camelyon16/training \
        --out data/processed/camelyon16 \
        --config configs/default.yaml
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from wsipipe.config import Config
from wsipipe.data.labels import class_balance, label_tiles, parse_camelyon_xml
from wsipipe.data.split import (
    assert_no_slide_overlap,
    split_slides,
    split_summary,
    write_split_files,
)
from wsipipe.io.reader import SlideReader
from wsipipe.pipeline import prepare_tissue
from wsipipe.tiling.tiler import build_tiles
from wsipipe.utils import save_json, set_seed

SLIDE_SUFFIXES = {".tif", ".tiff", ".svs", ".ndpi"}


def _find_slides(directory: Path) -> list[Path]:
    if not directory.exists():
        return []
    return sorted(
        p for p in directory.rglob("*") if p.suffix.lower() in SLIDE_SUFFIXES and p.is_file()
    )


def cap_labelled_tiles(labelled: pd.DataFrame, max_tiles: int, seed: int = 42) -> pd.DataFrame:
    """Cap a labelled slide while keeping both classes represented.

    Randomly capping all tissue tiles can miss a small metastasis. For tumour
    slides, take up to half the cap from tumour tiles and the rest from normal
    tiles, then fill any remainder. Deterministic for a given seed.
    """
    if max_tiles <= 0 or len(labelled) <= max_tiles:
        return labelled.reset_index(drop=True)
    rng = np.random.default_rng(seed)
    selected: list[int] = []
    if {0, 1}.issubset(set(labelled["label"].astype(int))):
        by_label = {
            int(label): group.index.to_numpy() for label, group in labelled.groupby("label")
        }
        n_tumour = min(len(by_label[1]), max_tiles // 2)
        n_normal = min(len(by_label[0]), max_tiles - n_tumour)
        selected.extend(rng.choice(by_label[1], size=n_tumour, replace=False).tolist())
        selected.extend(rng.choice(by_label[0], size=n_normal, replace=False).tolist())
    if len(selected) < max_tiles:
        remaining = np.setdiff1d(labelled.index.to_numpy(), np.asarray(selected))
        extra = min(max_tiles - len(selected), len(remaining))
        selected.extend(rng.choice(remaining, size=extra, replace=False).tolist())
    return labelled.loc[sorted(set(selected))].reset_index(drop=True)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--training-dir", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--max-tiles-per-slide", type=int, default=0)
    ap.add_argument("--tumour-threshold", type=float, default=0.5)
    ap.add_argument("--min-tissue-fraction", type=float, default=None)
    ap.add_argument("--min-object-px", type=int, default=None)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--test-fraction", type=float, default=0.15)
    ap.add_argument(
        "--split-file",
        default=None,
        help="optional saved slide_id,slide_label,split CSV for exact reproduction",
    )
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    training = Path(args.training_dir)
    tumor_dir = training / "tumour"
    if not tumor_dir.exists():
        tumor_dir = training / "tumor"
    normal_dir = training / "normal"
    ann_dir = training / "annotations"

    tumor_slides = _find_slides(tumor_dir)
    normal_slides = _find_slides(normal_dir)
    if not tumor_slides and not normal_slides:
        raise SystemExit(f"no slides found under {training}")

    cfg = Config.load(args.config)
    # Build all tissue tiles first so class-balanced capping can keep small
    # metastases; reading pixels still happens lazily later.
    cfg.tiling.max_tiles = 0
    if args.min_tissue_fraction is not None:
        cfg.tissue.min_tissue_fraction = args.min_tissue_fraction
    if args.min_object_px is not None:
        cfg.tissue.min_object_px = args.min_object_px
    set_seed(args.seed)

    out = Path(args.out)
    (out / "tiles").mkdir(parents=True, exist_ok=True)
    manifests = []
    slide_rows = []

    for slide_path, is_tumor in [(p, True) for p in tumor_slides] + [
        (p, False) for p in normal_slides
    ]:
        slide_id = slide_path.stem
        with SlideReader(slide_path) as reader:
            tissue, _ = prepare_tissue(reader, cfg)
            grid = build_tiles(
                reader, tissue, cfg.tiling, slide_id=slide_id, target_mpp=cfg.io.target_mpp
            )
            level_downsamples = dict(enumerate(reader.level_downsamples))
        if grid.tiles.empty:
            print(f"skip {slide_id}: no tissue tiles")
            continue

        if is_tumor:
            xml_path = ann_dir / f"{slide_id}.xml"
            if not xml_path.exists():
                print(f"skip {slide_id}: tumour slide without annotation XML")
                continue
            polygons = parse_camelyon_xml(xml_path)
            labelled = label_tiles(
                grid.tiles,
                polygons,
                downsample_by_level=level_downsamples,
                tumour_threshold=args.tumour_threshold,
            )
        else:
            labelled = grid.tiles.copy()
            labelled["tumour_fraction"] = 0.0
            labelled["label"] = 0

        if labelled.empty:
            print(f"skip {slide_id}: no unambiguous tiles")
            continue
        labelled = cap_labelled_tiles(labelled, args.max_tiles_per_slide, args.seed)
        labelled["slide_label"] = int(is_tumor)
        labelled.to_parquet(out / "tiles" / f"{slide_id}.parquet", index=False)
        manifests.append(labelled)
        slide_rows.append(
            {"slide_id": slide_id, "path": str(slide_path.resolve()), "is_tumour_slide": is_tumor}
        )
        print(
            f"{slide_id}: {len(labelled)} tiles, tumour {int(labelled['label'].sum())} "
            f"({labelled['label'].mean():.3f})"
        )

    if not manifests:
        raise SystemExit("no labelled tiles were produced")

    manifest = pd.concat(manifests, ignore_index=True)
    manifest.to_parquet(out / "manifest.parquet", index=False)
    pd.DataFrame(slide_rows).to_csv(out / "slides.csv", index=False)

    if args.split_file:
        splits = pd.read_csv(args.split_file)
        required = {"slide_id", "slide_label", "split"}
        if not required.issubset(splits.columns):
            raise SystemExit(f"split file needs columns {sorted(required)}")
        assert_no_slide_overlap(splits)
        missing = set(manifest["slide_id"]) - set(splits["slide_id"])
        if missing:
            raise SystemExit(f"slides missing from saved split: {sorted(missing)}")
        splits = splits[splits["slide_id"].isin(set(manifest["slide_id"]))].reset_index(drop=True)
    else:
        splits = split_slides(
            manifest,
            val_fraction=args.val_fraction,
            test_fraction=args.test_fraction,
            seed=args.seed,
        )
    write_split_files(splits, manifest, out)
    summary = split_summary(splits)
    print(summary.to_string(index=False))

    balance = class_balance(manifest, splits)
    save_json(out / "class_balance.json", balance)
    print(f"wrote manifest ({len(manifest)} tiles), splits and class balance to {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
