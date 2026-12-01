"""Slide-level split and leakage tests (hard requirement)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from wsipipe.data.split import (
    assert_no_slide_overlap,
    attach_split,
    split_slides,
    validate_tile_splits,
    write_split_files,
)


def synthetic_manifest(n_slides: int = 40, tiles_per_slide: int = 6) -> pd.DataFrame:
    rows = []
    for i in range(n_slides):
        label = int(i % 2)  # balanced slide-level classes
        for j in range(tiles_per_slide):
            rows.append(
                {
                    "tile_id": f"s{i}_{j}",
                    "slide_id": f"s{i}",
                    "x": j * 256,
                    "y": 0,
                    "level": 0,
                    "size": 256,
                    "mpp": 0.5,
                    "tissue_fraction": 0.8,
                    "label": label,
                }
            )
    return pd.DataFrame(rows)


def test_no_slide_appears_in_more_than_one_split():
    manifest = synthetic_manifest()
    splits = split_slides(manifest, seed=42)
    assert_no_slide_overlap(splits)

    membership = splits.groupby("slide_id")["split"].nunique()
    assert (membership == 1).all(), "a slide id appears in more than one split"

    chatty = splits.groupby("slide_id").size()
    assert (chatty == 1).all()


def test_every_slide_is_assigned_exactly_once():
    manifest = synthetic_manifest(n_slides=30)
    splits = split_slides(manifest, seed=7)
    assert set(splits["slide_id"]) == set(manifest["slide_id"])
    assert len(splits) == 30
    assert set(splits["split"]) == {"train", "val", "test"}


def test_split_is_stratified_and_reproducible():
    manifest = synthetic_manifest(n_slides=60)
    a = split_slides(manifest, seed=42)
    b = split_slides(manifest, seed=42)
    c = split_slides(manifest, seed=43)
    assert a.equals(b)
    assert not a.equals(c)
    for split in ["train", "val", "test"]:
        labels = a.loc[a["split"] == split, "slide_label"]
        if len(labels):
            # Stratification should keep both classes represented.
            assert set(labels.unique()) == {0, 1}


def test_tile_level_leakage_is_detected():
    manifest = synthetic_manifest(n_slides=4, tiles_per_slide=3)
    splits = split_slides(manifest, seed=0)
    tiles = attach_split(manifest, splits)
    validate_tile_splits(tiles)

    leaked = tiles.copy()
    first_slide = leaked["slide_id"].iloc[0]
    leaked.loc[leaked.index[0], "split"] = "test" if leaked["split"].iloc[0] != "test" else "train"
    with pytest.raises(AssertionError):
        validate_tile_splits(leaked)
    assert first_slide is not None


def test_duplicate_slide_in_split_table_is_rejected():
    splits = pd.DataFrame(
        {
            "slide_id": ["a", "b", "a"],
            "slide_label": [1, 0, 1],
            "split": ["train", "test", "test"],
        }
    )
    with pytest.raises(AssertionError):
        assert_no_slide_overlap(splits)


def test_attach_split_rejects_unassigned_slides():
    manifest = synthetic_manifest(n_slides=4)
    splits = split_slides(manifest, seed=0).iloc[:-1]
    with pytest.raises(ValueError):
        attach_split(manifest, splits)


def test_write_split_files_roundtrip(tmp_path):
    manifest = synthetic_manifest(n_slides=20)
    splits = split_slides(manifest, seed=42)
    paths = write_split_files(splits, manifest, tmp_path)
    loaded = pd.read_parquet(paths["tiles"])
    validate_tile_splits(loaded)
    assert set(loaded["split"].unique()) <= {"train", "val", "test"}
    assert np.isfinite(loaded["label"].astype(int)).all()
