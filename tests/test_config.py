"""Phase 0 smoke test: package imports and config loading."""

from __future__ import annotations

from wsipipe import __version__
from wsipipe.config import Config, TrainPipelineConfig, load_config


def test_version():
    assert __version__ == "0.1.0"


def test_default_config_loads():
    cfg = load_config("configs/default.yaml")
    assert cfg.tiling.tile_size_px == 256
    assert cfg.io.target_mpp == 0.5
    assert cfg.qc.thresholds.lap_var_min > 0
    assert cfg.model.class_names == ["normal", "tumour"]


def test_unknown_keys_ignored():
    cfg = Config.load("configs/default.yaml")
    assert isinstance(cfg, Config)
    assert cfg.stain.method == "macenko"


def test_train_config_loads():
    cfg = TrainPipelineConfig.load("configs/train_smoke.yaml")
    assert cfg.data.manifest.endswith(".parquet")
