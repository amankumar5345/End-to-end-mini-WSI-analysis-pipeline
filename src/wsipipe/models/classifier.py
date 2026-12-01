"""Patch-classifier model factory and checkpoint I/O."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

ARCHITECTURES = {
    "resnet18": ("resnet18", "ResNet18_Weights"),
    "resnet50": ("resnet50", "ResNet50_Weights"),
    "resnet34": ("resnet34", "ResNet34_Weights"),
}


def build_model(
    arch: str = "resnet18",
    num_classes: int = 2,
    *,
    pretrained: bool = False,
) -> nn.Module:
    import torchvision.models as tvm

    if arch not in ARCHITECTURES:
        raise ValueError(f"unsupported arch {arch}; choose from {sorted(ARCHITECTURES)}")
    factory_name, weights_name = ARCHITECTURES[arch]
    factory = getattr(tvm, factory_name)
    weights = getattr(tvm, weights_name).DEFAULT if pretrained else None
    model = factory(weights=weights)
    in_features = model.fc.in_features
    model.fc = nn.Linear(in_features, num_classes)
    return model


def save_checkpoint(
    path: str | Path,
    model: nn.Module,
    *,
    arch: str,
    num_classes: int,
    class_names: list[str],
    input_size: int,
    mean: list[float],
    std: list[float],
    provenance: str,
    config: dict[str, Any] | None = None,
    epoch: int | None = None,
    val_metrics: dict[str, Any] | None = None,
) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "model_state": model.state_dict(),
            "arch": arch,
            "num_classes": num_classes,
            "class_names": class_names,
            "input_size": input_size,
            "mean": mean,
            "std": std,
            "provenance": provenance,
            "config": config or {},
            "epoch": epoch,
            "val_metrics": val_metrics or {},
        },
        path,
    )
    return path


def load_checkpoint(path: str | Path, device: str = "cpu") -> tuple[nn.Module, dict[str, Any]]:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = build_model(
        ckpt.get("arch", "resnet18"), int(ckpt.get("num_classes", 2)), pretrained=False
    )
    model.load_state_dict(ckpt["model_state"])
    model.to(device)
    model.eval()
    return model, ckpt
