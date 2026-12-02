"""Tests for the real-data downloader selection and slide-level evaluation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from scripts.download_camelyon_subset import choose_balanced, choose_explicit, human_size
from scripts.evaluate_checkpoint_tta import sweep_threshold
from scripts.evaluate_slide_level import aggregate_slides, attach_true_labels, slide_metrics
from scripts.extract_camelyon_labels import cap_labelled_tiles


def _catalog() -> dict[str, int]:
    catalog = {}
    for index, size in enumerate([900, 1000, 1100, 1200], start=1):
        catalog[f"CAMELYON16/images/normal_{index:03d}.tif"] = size
    for index, size in enumerate([1400, 1500, 1600, 1700], start=1):
        catalog[f"CAMELYON16/images/tumor_{index:03d}.tif"] = size
    # Known non-exhaustive annotation; must be excluded by default.
    catalog["CAMELYON16/images/tumor_010.tif"] = 100
    return catalog


def test_balanced_selection_picks_smallest():
    selected = choose_balanced(_catalog(), n_per_class=2, exclude_tumor=set())
    assert len(selected) == 4
    assert {obj.kind for obj in selected} == {"normal", "tumor"}
    assert [obj.size for obj in selected if obj.kind == "normal"] == [900, 1000]
    assert [obj.size for obj in selected if obj.kind == "tumor"] == [100, 1400]


def test_balanced_selection_excludes_non_exhaustive_tumor():
    catalog = _catalog()
    selected = choose_balanced(catalog, n_per_class=3)
    names = {obj.name for obj in selected if obj.kind == "tumor"}
    assert "tumor_010.tif" not in names
    assert len(names) == 3


def test_explicit_selection_and_missing():
    selected = choose_explicit(_catalog(), ["normal_002", "tumor_003.tif"])
    assert {obj.name for obj in selected} == {"normal_002.tif", "tumor_003.tif"}
    with pytest.raises(ValueError):
        choose_explicit(_catalog(), ["does_not_exist"])


def test_human_size():
    assert human_size(1024**3).endswith("GB")
    assert human_size(1024**2).endswith("MB")


def _predictions() -> pd.DataFrame:
    rows = []
    for slide in range(6):
        label = slide % 2
        for _tile in range(5):
            rows.append(
                {
                    "slide_id": f"s{slide}",
                    "label": label,
                    "prob": 0.9 if label else 0.1,
                }
            )
    return pd.DataFrame(rows)


def test_aggregate_and_slide_metrics(tmp_path):
    predictions = _predictions()
    slides = aggregate_slides(predictions)
    assert len(slides) == 6
    assert slides.loc[slides["slide_id"] == "s0", "mean_prob"].iloc[0] == pytest.approx(0.1)
    slides = attach_true_labels(slides, None)
    metrics = slide_metrics(slides, "mean_prob", 0.5)
    assert metrics["auc"] == 1.0
    assert metrics["slides"] == 6

    splits = tmp_path / "splits.csv"
    pd.DataFrame(
        {
            "slide_id": [f"s{i}" for i in range(6)],
            "slide_label": [i % 2 for i in range(6)],
        }
    ).to_csv(splits, index=False)
    with_true = attach_true_labels(slides, splits)
    assert with_true["label_source"].iloc[0] == "split file"
    assert with_true["true_slide_label"].tolist() == [0, 1, 0, 1, 0, 1]


def test_cap_labelled_tiles_keeps_both_classes():
    rows = []
    for index in range(100):
        rows.append(
            {
                "tile_id": f"t{index}",
                "slide_id": "s",
                "label": 1 if index < 10 else 0,
            }
        )
    frame = pd.DataFrame(rows)
    capped = cap_labelled_tiles(frame, 20, seed=1)
    assert len(capped) == 20
    assert capped["label"].sum() == 10
    assert capped["tile_id"].is_unique
    assert cap_labelled_tiles(frame, 0, seed=1).equals(frame)


def test_cap_labelled_tiles_single_class():
    frame = pd.DataFrame([{"tile_id": f"t{i}", "slide_id": "s", "label": 0} for i in range(50)])
    capped = cap_labelled_tiles(frame, 10, seed=2)
    assert len(capped) == 10
    assert capped["label"].sum() == 0


def test_threshold_sweep_prefers_a_separating_threshold():
    labels = np.array([0] * 20 + [1] * 20)
    scores = np.concatenate([np.linspace(0.02, 0.45, 20), np.linspace(0.55, 0.98, 20)])
    threshold, f1 = sweep_threshold(labels, scores)
    assert 0.45 < threshold < 0.56
    assert f1 == pytest.approx(1.0)
