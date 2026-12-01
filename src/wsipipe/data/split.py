"""Slide-level, stratified train/val/test splitting with leakage checks."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd


def slide_labels(manifest: pd.DataFrame) -> pd.DataFrame:
    """Collapse a tile manifest to one row per slide.

    If the manifest carries a true ``slide_label`` (from the tumour/normal
    directory), that is used; otherwise a slide is positive if any tile is
    labelled tumour. Splitting must always happen at slide granularity.
    """
    required = {"slide_id"}
    if not required.issubset(manifest.columns):
        raise ValueError(f"manifest needs columns {required}")
    if "slide_label" in manifest.columns:
        grouped = manifest.groupby("slide_id", as_index=False)["slide_label"].max()
    elif "label" in manifest.columns:
        grouped = manifest.groupby("slide_id", as_index=False)["label"].max()
        grouped = grouped.rename(columns={"label": "slide_label"})
    else:
        raise ValueError("manifest needs a slide_label or label column")
    return grouped


def split_slides(
    manifest: pd.DataFrame,
    *,
    val_fraction: float = 0.15,
    test_fraction: float = 0.15,
    seed: int = 42,
) -> pd.DataFrame:
    """Assign each slide to exactly one of train/val/test, stratified by label."""
    if not 0 <= val_fraction < 1 or not 0 <= test_fraction < 1:
        raise ValueError("fractions must be in [0, 1)")
    if val_fraction + test_fraction >= 1:
        raise ValueError("val_fraction + test_fraction must be < 1")
    labels = slide_labels(manifest)
    rng = np.random.default_rng(seed)
    splits = pd.Series("train", index=labels.index, dtype=object)

    for label_value in sorted(labels["slide_label"].unique()):
        idx = labels.index[labels["slide_label"] == label_value].to_numpy().copy()
        rng.shuffle(idx)
        n = len(idx)
        n_test = round(n * test_fraction)
        n_val = round(n * val_fraction)
        # Guarantee at least one held-out slide per class when possible.
        if n >= 3:
            n_test = max(1, n_test)
            n_val = max(1, n_val)
            while n_test + n_val >= n:
                if n_val > n_test:
                    n_val -= 1
                else:
                    n_test -= 1
        splits.loc[idx[:n_test]] = "test"
        splits.loc[idx[n_test : n_test + n_val]] = "val"

    out = labels.copy()
    out["split"] = splits.to_numpy()
    out = out.sort_values("slide_id").reset_index(drop=True)
    assert_no_slide_overlap(out)
    return out[["slide_id", "slide_label", "split"]]


def assert_no_slide_overlap(splits: pd.DataFrame) -> None:
    """Raise if any slide id occurs in more than one split."""
    if splits["slide_id"].duplicated().any():
        dupes = splits.loc[splits["slide_id"].duplicated(), "slide_id"].unique().tolist()
        raise AssertionError(f"slide ids present more than once: {dupes[:10]}")
    sets = {s: set(splits.loc[splits["split"] == s, "slide_id"]) for s in splits["split"].unique()}
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]] & sets[names[j]]
            if overlap:
                raise AssertionError(
                    f"slide leakage between {names[i]} and {names[j]}: {sorted(overlap)[:5]}"
                )


def validate_tile_splits(tiles: pd.DataFrame) -> None:
    """Assert that every slide appears in exactly one split at tile level."""
    if "split" not in tiles.columns:
        raise ValueError("tile frame has no 'split' column")
    n_splits = tiles.groupby("slide_id")["split"].nunique()
    if (n_splits > 1).any():
        bad = n_splits[n_splits > 1].index.tolist()
        raise AssertionError(f"slide tiles appear in multiple splits: {bad[:5]}")


def attach_split(manifest: pd.DataFrame, splits: pd.DataFrame) -> pd.DataFrame:
    """Merge slide-level splits into a tile manifest and verify no leakage."""
    assert_no_slide_overlap(splits)
    out = manifest.merge(
        splits[["slide_id", "split"]], on="slide_id", how="left", validate="many_to_one"
    )
    if out["split"].isna().any():
        missing = out.loc[out["split"].isna(), "slide_id"].unique()[:5]
        raise ValueError(f"tiles for unassigned slides: {list(missing)}")
    validate_tile_splits(out)
    return out


def split_summary(splits: pd.DataFrame) -> pd.DataFrame:
    out = (
        splits.groupby(["split", "slide_label"])
        .size()
        .rename("slides")
        .reset_index()
        .pivot(index="split", columns="slide_label", values="slides")
        .fillna(0)
        .astype(int)
    )
    out.columns = ["slides_normal" if c == 0 else "slides_tumour" for c in out.columns]
    out["slides_total"] = out.sum(axis=1)
    return out.reset_index()


def write_split_files(
    splits: pd.DataFrame, manifest: pd.DataFrame, out_dir: str | Path
) -> dict[str, Path]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    split_path = out_dir / "splits.csv"
    splits.to_csv(split_path, index=False)
    labelled = attach_split(manifest, splits)
    tile_path = out_dir / "tiles_with_split.parquet"
    labelled.to_parquet(tile_path, index=False)
    return {"splits": split_path, "tiles": tile_path}
