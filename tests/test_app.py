"""AppTest coverage: every page loads with a slide and with no data."""

from __future__ import annotations

from pathlib import Path

import pytest
from app import state
from app.services import inference_service
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parents[1]
HOME = str((ROOT / "app" / "Home.py").resolve())
PAGES = [
    "pages/1_Slide_Explorer.py",
    "pages/2_Tissue_Detection.py",
    "pages/3_Quality_Control.py",
    "pages/4_Stain_Normalization.py",
    "pages/5_Prediction_Heatmap.py",
    "pages/6_Tile_Inspector.py",
    "pages/7_Benchmarks_and_Results.py",
    "pages/8_About_and_Method.py",
]


def _home() -> AppTest:
    at = AppTest.from_file(HOME, default_timeout=120).run()
    assert not at.exception, [error.message for error in at.exception]
    return at


def test_home_loads_with_bundled_slide():
    at = _home()
    assert at.title[0].value == "Whole-slide analysis, end to end"
    assert any("Research prototype" in markdown.value for markdown in at.markdown)
    assert at.session_state[state.SS_SLIDE] is not None


@pytest.mark.parametrize("page", PAGES)
def test_page_loads_with_sample_slide(page):
    at = _home()
    at.switch_page(page).run()
    assert not at.exception, [error.message for error in at.exception]


def test_pages_show_empty_state_without_slide():
    at = _home()
    at.session_state[state.SS_AUTOLOAD] = False
    at.session_state[state.SS_SLIDE] = None
    at.session_state[state.SS_BUNDLE] = None
    at.run()
    assert not at.exception
    for page in PAGES:
        at.switch_page(page).run()
        assert not at.exception, (page, [error.message for error in at.exception])


@pytest.mark.slow
def test_home_pipeline_runs_end_to_end():
    if not (ROOT / "weights" / "model_fp32.onnx").exists():
        pytest.skip("ONNX model not present")
    at = _home()
    at.get_by_key("home.run_pipeline").click().run(timeout=300)
    assert not at.exception, [error.message for error in at.exception]
    summary = at.session_state[state.SS_LAST_SUMMARY]
    assert summary is not None
    assert summary["tiles_total"] > 0
    assert summary["tiles_scored"] > 0


def test_prediction_page_handles_missing_model(monkeypatch, tmp_path):
    monkeypatch.setattr(
        inference_service,
        "MODEL_SPECS",
        [("fp32", "FP32", tmp_path / "missing.onnx")],
    )
    at = _home()
    at.switch_page("pages/5_Prediction_Heatmap.py").run()
    assert not at.exception
    assert at.warning, "missing-model warning should be visible"
