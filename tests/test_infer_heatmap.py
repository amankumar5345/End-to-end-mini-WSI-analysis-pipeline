"""Inference/heatmap unit tests that do not need a checkpoint."""

from __future__ import annotations

import numpy as np
import pandas as pd

from wsipipe.infer.heatmap import build_probability_map, render_heatmap
from wsipipe.infer.predict import summarize_probabilities


def _preds() -> pd.DataFrame:
    return pd.DataFrame(
        [
            {"tile_id": "a", "slide_id": "s", "x": 0, "y": 0, "level": 0, "size": 256, "prob": 0.9},
            {
                "tile_id": "b",
                "slide_id": "s",
                "x": 256,
                "y": 0,
                "level": 0,
                "size": 256,
                "prob": 0.1,
            },
        ]
    )


def test_build_probability_map():
    thumb = np.full((100, 100, 3), 200, dtype=np.uint8)
    prob, covered = build_probability_map(_preds(), thumb.shape[:2], (512, 512), {0: 1.0})
    assert prob.shape == (100, 100)
    assert covered.sum() > 0
    covered_values = prob[covered]
    assert {round(float(v), 2) for v in covered_values} <= {0.1, 0.9}


def test_render_heatmap_writes_files(tmp_path):
    thumb = np.full((100, 100, 3), 230, dtype=np.uint8)
    overlay, raw = render_heatmap(
        thumb, _preds(), (512, 512), {0: 1.0}, tmp_path / "heatmap.png", title="test"
    )
    assert overlay.exists()
    assert raw.exists()
    assert overlay.stat().st_size > 500


def test_summarize_probabilities():
    summary = summarize_probabilities(_preds(), threshold=0.5)
    assert summary["tiles_scored"] == 2
    assert summary["mean_probability"] == 0.5
    assert summary["fraction_above_threshold"] == 0.5
    assert summary["slide_prediction"] == "tumour"


def test_summarize_empty():
    summary = summarize_probabilities(pd.DataFrame(), threshold=0.5)
    assert summary["tiles_scored"] == 0
    assert summary["mean_probability"] is None
