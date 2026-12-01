"""Configuration helpers shared by all pages."""

from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from functools import lru_cache
from pathlib import Path
from typing import Any

from wsipipe.config import Config, QCThresholds, TissueConfig

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CONFIG = ROOT / "configs" / "default.yaml"

TISSUE_KEYS = (
    "channel",
    "threshold_mode",
    "manual_threshold",
    "morph_kernel",
    "min_object_px",
    "min_tissue_fraction",
)


@lru_cache(maxsize=1)
def default_config_dict() -> dict[str, Any]:
    return Config.load(DEFAULT_CONFIG).to_dict()


def default_config() -> Config:
    return Config.from_dict(default_config_dict())


def config_dict(cfg: Config) -> dict[str, Any]:
    return cfg.to_dict()


def config_hash(cfg: Config | dict[str, Any]) -> str:
    payload = config_dict(cfg) if isinstance(cfg, Config) else cfg
    blob = json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha1(blob.encode("utf-8")).hexdigest()[:16]


def with_tissue_params(cfg: Config, params: dict[str, Any]) -> Config:
    allowed = {k: v for k, v in params.items() if k in TISSUE_KEYS}
    return replace(cfg, tissue=replace(cfg.tissue, **allowed))


def tissue_params(cfg: Config) -> dict[str, Any]:
    return {key: getattr(cfg.tissue, key) for key in TISSUE_KEYS}


def thresholds_from_dict(data: dict[str, Any]) -> QCThresholds:
    allowed = QCThresholds.__dataclass_fields__.keys()
    return QCThresholds(**{k: float(v) for k, v in data.items() if k in allowed})


def thresholds_dict(thresholds: QCThresholds) -> dict[str, float]:
    return {key: float(getattr(thresholds, key)) for key in thresholds.__dataclass_fields__}


def describe_tissue(cfg: TissueConfig) -> str:
    mode = f"manual {cfg.manual_threshold}" if cfg.threshold_mode == "manual" else "Otsu"
    return f"{cfg.channel} / {mode} / kernel {cfg.morph_kernel}"
