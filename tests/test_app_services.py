"""Unit tests for app services on synthetic images (labelled synthetic)."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import pytest
from app.services import (
    inference_service,
    jobs,
    pipeline_service,
    qc_service,
    slides,
    stain_service,
    tissue_service,
)

from tests.conftest import pink_tissue
from wsipipe.config import Config, QCThresholds


@pytest.fixture()
def synthetic_image(tmp_path):
    image = pink_tissue(512)
    path = tmp_path / "synthetic_region.png"
    cv2.imwrite(str(path), cv2.cvtColor(image, cv2.COLOR_RGB2BGR))
    return path


def test_image_reader_and_handle(synthetic_image):
    handle = slides.handle_from_path(synthetic_image, source="upload")
    assert handle.kind == "image"
    with slides.open_reader(handle) as reader:
        assert reader.dimensions == (512, 512)
        tile = reader.read_region(0, 0, 64, 64)
        assert tile.shape == (64, 64, 3)
        assert reader.thumbnail(max_px=128).shape[:2] == (128, 128)


def test_tissue_service(synthetic_image):
    handle = slides.handle_from_path(synthetic_image)
    with slides.open_reader(handle) as reader:
        rgb = reader.thumbnail(max_px=512)
    cfg = Config().tissue
    mask, debug = tissue_service.mask_for_image(rgb, cfg)
    assert mask.dtype == np.uint8
    assert mask.mean() > 0.1
    assert "thresh" in debug
    blended = tissue_service.overlay(rgb, mask, alpha=0.4)
    assert blended.shape == rgb.shape
    assert len(tissue_service.png_bytes(mask)) > 100


def test_qc_reapply_changes_status_not_metrics(synthetic_image):
    handle = slides.handle_from_path(synthetic_image)
    with slides.open_reader(handle) as reader:
        reader.thumbnail(max_px=512)
        tiles = pd.DataFrame(
            [
                {
                    "tile_id": "t0",
                    "slide_id": "s",
                    "x": 0,
                    "y": 0,
                    "level": 0,
                    "size": 128,
                    "mpp": 0.5,
                    "tissue_fraction": 0.9,
                }
            ]
        )
        raw = qc_service.raw_scores(reader, tiles, thresholds=QCThresholds())
    assert len(raw) == 1
    relaxed = qc_service.reapply(
        raw,
        QCThresholds(
            lap_var_min=0,
            tenengrad_min=0,
            fft_hf_ratio_min=0,
            gray_std_min=0,
            max_ink_fraction=1,
            max_fold_fraction=1,
            min_tissue_fraction=0,
        ),
    )
    assert relaxed.loc[0, "passed"]
    strict = qc_service.reapply(raw, QCThresholds(lap_var_min=1e12))
    assert not strict.loc[0, "passed"]
    assert strict.loc[0, "lap_var"] == raw.loc[0, "lap_var"]


def test_stain_service_identity_and_hed():
    image = pink_tissue(128)
    reinhard = stain_service.build_normalizer("reinhard", image, Config())
    out = stain_service.apply_normalizer(reinhard, image)
    assert out.shape == image.shape
    assert np.abs(out.astype(int) - image.astype(int)).max() <= 2
    channels = stain_service.hed_channels(image)
    assert set(channels) == {"haematoxylin", "eosin", "residual"}
    assert all(channel.shape == image.shape for channel in channels.values())
    rows = stain_service.stats_table(image, out)
    assert any(row["Statistic"] == "LAB a mean" for row in rows)


def test_pipeline_service_builds_bundle(synthetic_image):
    handle = slides.handle_from_path(synthetic_image)
    cfg = Config()
    cfg.tiling.tissue_threshold = 0.2
    cfg.tiling.max_tiles = 5
    bundle = pipeline_service.build_bundle(handle, cfg, max_tiles=5)
    assert bundle.tissue_fraction > 0
    assert bundle.tile_count > 0
    assert len(bundle.qc_raw) == bundle.tile_count
    assert bundle.tile_level == 0
    assert "qc" in bundle.stage_seconds


def test_preprocess_matches_expected_formula():
    rgb = np.full((32, 32, 3), 128, dtype=np.uint8)
    mean = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    std = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    out = inference_service.preprocess_rgb(rgb, 16, mean, std)
    assert out.shape == (3, 16, 16)
    expected = (128 / 255.0 - 0.5) / 0.5
    assert np.allclose(out, expected, atol=1e-5)


def test_heatmap_overlay_shapes():
    thumb = np.full((64, 64, 3), 240, dtype=np.uint8)
    prob = np.full((64, 64), np.nan, dtype=np.float32)
    prob[10:30, 10:30] = 0.9
    covered = np.isfinite(prob)
    blended = inference_service.overlay_probabilities(
        thumb, prob, covered, cmap="cividis", alpha=0.4
    )
    assert blended.shape == thumb.shape
    binary = inference_service.overlay_binary(thumb, prob, covered, 0.5)
    assert binary.shape == thumb.shape
    assert not np.array_equal(binary, thumb)


@pytest.mark.skipif(
    not (inference_service.WEIGHTS_DIR / "model_fp32.onnx").exists(),
    reason="FP32 ONNX model not present",
)
def test_real_onnx_inference_returns_probability():
    specs, _ = inference_service.model_specs()
    spec = next(spec for spec in specs if spec.key == "fp32")
    predictor = inference_service.get_predictor(spec)
    image = pink_tissue(224)
    prob = predictor.predict_batch([image])[0]
    assert 0.0 <= float(prob) <= 1.0
    assert spec.provenance in {"synthetic_smoke", "camelyon16"}


class _CountingSession:
    def __init__(self) -> None:
        self.calls = 0

    def get_inputs(self):
        return [type("Input", (), {"name": "input"})()]

    def run(self, _outputs, feed):
        self.calls += 1
        batch = next(iter(feed.values()))
        logits = np.zeros((batch.shape[0], 2), dtype=np.float32)
        logits[:, 1] = 1.0
        return [logits]


def test_onnx_predictor_applies_four_view_tta():
    session = _CountingSession()
    predictor = inference_service.OnnxPredictor(
        path="stub",
        meta={
            "input_size": 224,
            "mean": [0.485, 0.456, 0.406],
            "std": [0.229, 0.224, 0.225],
        },
        provenance="camelyon16",
        session=session,
    )
    image = pink_tissue(224)
    prob = predictor.predict_batch([image])
    assert session.calls == 4
    assert prob.shape == (1,)
    session.calls = 0
    predictor.predict_batch([image], tta=False)
    assert session.calls == 1


class _StubPredictor:
    def predict_batch(self, images):
        return np.full(len(images), 0.25, dtype=np.float32)


def test_background_inference_job_completes(synthetic_image):
    handle = slides.handle_from_path(synthetic_image)
    tiles = pd.DataFrame(
        [
            {
                "tile_id": "t0",
                "slide_id": "s",
                "x": 0,
                "y": 0,
                "level": 0,
                "size": 64,
            }
        ]
    )
    job = jobs.InferenceJob(
        handle=handle,
        tiles=tiles,
        predictor=_StubPredictor(),
        normalizer=None,
        model_key="fp32",
        stain_method="none",
        threshold=0.5,
        total=1,
    )
    jobs.start_job(job)
    assert job.thread is not None
    job.thread.join(timeout=20)
    assert job.finished
    assert job.error is None
    result = job.result()
    assert result.tiles_scored == 1
    assert result.frame.iloc[0]["prob"] == pytest.approx(0.25)


def test_background_inference_job_cancels(synthetic_image):
    handle = slides.handle_from_path(synthetic_image)
    tiles = pd.DataFrame(
        [
            {
                "tile_id": "t0",
                "slide_id": "s",
                "x": 0,
                "y": 0,
                "level": 0,
                "size": 64,
            }
        ]
    )
    job = jobs.InferenceJob(
        handle=handle,
        tiles=tiles,
        predictor=_StubPredictor(),
        normalizer=None,
        model_key="fp32",
        stain_method="none",
        threshold=0.5,
        total=1,
    )
    job.request_cancel()
    jobs.start_job(job)
    assert job.thread is not None
    job.thread.join(timeout=20)
    assert job.finished
    assert job.cancelled
    assert job.done == 0


def test_upload_validation_and_cleanup(synthetic_image, tmp_path):
    with pytest.raises(ValueError):
        slides.save_uploaded_file(b"not an image", "bad.exe", tmp_path)
    data = synthetic_image.read_bytes()
    handle = slides.save_uploaded_file(data, "tile.png", tmp_path)
    assert handle.kind == "image"
    assert Path(handle.path).exists()
    slides.cleanup_uploaded(handle)
    assert not Path(handle.path).exists()
