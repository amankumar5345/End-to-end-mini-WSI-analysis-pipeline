"""Typed, YAML-driven configuration for the wsipipe pipeline."""

from __future__ import annotations

import dataclasses
from dataclasses import field
from pathlib import Path
from typing import Any, TypeVar, get_type_hints

import yaml

T = TypeVar("T")


def _build(cls: type[T], data: dict[str, Any] | None) -> T:
    """Build a dataclass from a dict, ignoring unknown keys (forward compatible)."""
    data = data or {}
    hints = get_type_hints(cls)
    kwargs: dict[str, Any] = {}
    for f in dataclasses.fields(cls):
        if f.name not in data:
            continue
        value = data[f.name]
        ftype = hints[f.name]
        if dataclasses.is_dataclass(ftype) and isinstance(value, dict):
            kwargs[f.name] = _build(ftype, value)  # type: ignore[arg-type]
        else:
            kwargs[f.name] = value
    return cls(**kwargs)


@dataclasses.dataclass
class IOConfig:
    target_mpp: float = 0.5
    thumbnail_max_px: int = 2048
    mask_max_px: int = 1024
    mask_target_downsample: float = 32.0


@dataclasses.dataclass
class TissueConfig:
    """Colour-channel thresholding + morphology tissue detection.

    Defaults reproduce the guide's saturation/Otsu recipe. The demo UI can
    switch the input channel and use a manual threshold; those options are
    persisted with the rest of the config.
    """

    sat_min: int = 8
    channel: str = "saturation"  # saturation | value | max_sv
    threshold_mode: str = "otsu"  # otsu | manual
    manual_threshold: int = 0
    otsu_scale: float = 1.0
    morph_kernel: int = 7
    fill_holes: bool = True
    min_object_px: int = 200
    min_tissue_fraction: float = 0.005


@dataclasses.dataclass
class TilingConfig:
    tile_size_px: int = 256
    tissue_threshold: float = 0.5
    max_tiles: int = 0  # 0 = no limit
    stride_px: int = 0  # 0 = tile_size_px (no overlap)


@dataclasses.dataclass
class QCThresholds:
    # Operating point chosen from the 5th/95th percentile of metrics on the
    # seven OpenSlide sample slides (see docs/experiments.md). These are heuristics
    # and were NOT validated against hand labels.
    lap_var_min: float = 100.0
    tenengrad_min: float = 100.0
    fft_hf_ratio_min: float = 0.005
    gray_std_min: float = 10.0
    max_ink_fraction: float = 0.05
    max_fold_fraction: float = 0.30
    min_tissue_fraction: float = 0.5


@dataclasses.dataclass
class QCConfig:
    enabled: bool = True
    thresholds: QCThresholds = field(default_factory=QCThresholds)
    # Cap the number of tiles analysed in the per-slide QC report (0 = all).
    max_tiles: int = 0


@dataclasses.dataclass
class StainConfig:
    method: str = "macenko"  # none | reinhard | macenko
    reference: str | None = None  # PNG path; built from sample slide if unset
    beta: float = 0.15
    alpha: float = 1.0
    max_candidates: int = 100000


@dataclasses.dataclass
class ModelConfig:
    arch: str = "resnet18"
    num_classes: int = 2
    pretrained: bool = False
    weights: str | None = None
    input_size: int = 224
    batch_size: int = 32
    device: str = "auto"
    class_names: list[str] = field(default_factory=lambda: ["normal", "tumour"])
    mean: list[float] = field(default_factory=lambda: [0.485, 0.456, 0.406])
    std: list[float] = field(default_factory=lambda: [0.229, 0.224, 0.225])


@dataclasses.dataclass
class InferenceConfig:
    heatmap_cmap: str = "jet"
    heatmap_alpha: float = 0.45
    threshold: float = 0.5
    num_workers: int = 0


@dataclasses.dataclass
class Config:
    seed: int = 42
    io: IOConfig = field(default_factory=IOConfig)
    tissue: TissueConfig = field(default_factory=TissueConfig)
    tiling: TilingConfig = field(default_factory=TilingConfig)
    qc: QCConfig = field(default_factory=QCConfig)
    stain: StainConfig = field(default_factory=StainConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    inference: InferenceConfig = field(default_factory=InferenceConfig)

    @classmethod
    def load(cls, path: str | Path) -> Config:
        with Path(path).open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return _build(cls, raw)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> Config:
        return _build(cls, data)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


def load_config(path: str | Path | None) -> Config:
    if path is None:
        return Config()
    return Config.load(path)


# --- training configs (separate file, Phase 6) ---


@dataclasses.dataclass
class DataConfig:
    manifest: str = "data/processed/tiles/manifest.parquet"
    split: str = "data/processed/tiles/splits.csv"
    slide_paths: str = "data/processed/tiles/slides.csv"
    num_classes: int = 2
    class_names: list[str] = field(default_factory=lambda: ["normal", "tumour"])
    num_workers: int = 0
    stain_method: str = "none"
    stain_reference: str | None = None
    provenance: str = "unspecified"
    synthetic: bool = False


@dataclasses.dataclass
class TrainConfig:
    epochs: int = 10
    batch_size: int = 32
    lr: float = 3e-4
    weight_decay: float = 0.01
    scheduler: str = "cosine"
    warmup_epochs: int = 0
    amp: bool = True
    label_smoothing: float = 0.0
    loss: str = "ce"  # ce | focal
    class_weights: list[float] | None = None
    use_class_weights: bool = True
    focal_gamma: float = 2.0
    early_stopping_patience: int = 5
    grad_clip: float = 0.0
    seed: int = 42
    output_dir: str = "weights/smoke"
    tensorboard: bool = True
    limit_train_batches: int = 0
    limit_val_batches: int = 0


@dataclasses.dataclass
class EvalConfig:
    bootstrap_n: int = 1000
    bootstrap_seed: int = 42
    confusion_threshold: float = 0.5


@dataclasses.dataclass
class TrainPipelineConfig:
    seed: int = 42
    data: DataConfig = field(default_factory=DataConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    train: TrainConfig = field(default_factory=TrainConfig)
    eval: EvalConfig = field(default_factory=EvalConfig)
    device: str = "auto"

    @classmethod
    def load(cls, path: str | Path) -> TrainPipelineConfig:
        with Path(path).open(encoding="utf-8") as fh:
            raw = yaml.safe_load(fh) or {}
        return _build(cls, raw)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> TrainPipelineConfig:
        return _build(cls, data)

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)
