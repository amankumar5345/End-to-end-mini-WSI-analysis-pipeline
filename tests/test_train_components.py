"""Tests for training building blocks (metrics, model, losses, datasets)."""

from __future__ import annotations

import cv2
import numpy as np
import pandas as pd
import torch

from wsipipe.eval.metrics import (
    binary_metrics,
    bootstrap_ci_by_slide,
    confusion,
    roc_auc,
)
from wsipipe.models.classifier import build_model
from wsipipe.tiling.image_dataset import ImageTileDataset
from wsipipe.train.augment import build_eval_transform, build_train_transform
from wsipipe.train.losses import FocalLoss, build_loss, class_weights_from_labels


def test_auc_perfect_and_reversed():
    y = np.array([0, 0, 1, 1])
    assert roc_auc(y, np.array([0.1, 0.2, 0.8, 0.9])) == 1.0
    assert roc_auc(y, np.array([0.9, 0.8, 0.2, 0.1])) == 0.0


def test_auc_ties():
    y = np.array([0, 1, 0, 1])
    assert roc_auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_binary_metrics_confusion():
    y = np.array([0, 0, 1, 1])
    p = np.array([0.1, 0.6, 0.4, 0.9])
    m = binary_metrics(y, p, threshold=0.5)
    assert m["confusion"] == {"tn": 1, "fp": 1, "fn": 1, "tp": 1}
    assert m["precision"] == 0.5
    assert m["recall"] == 0.5
    assert m["f1"] == 0.5
    assert confusion(y, p >= 0.5) == m["confusion"]


def test_bootstrap_by_slide_has_intervals():
    rows = []
    for s in range(6):
        label = s % 2
        for i in range(10):
            rows.append(
                {"slide_id": f"s{s}", "label": label, "prob": 0.9 if label else 0.1}
            )
    df = pd.DataFrame(rows)
    ci = bootstrap_ci_by_slide(df, n_boot=50, seed=0)
    assert ci["auc"]["point"] == 1.0
    assert ci["auc"]["ci_low"] <= ci["auc"]["ci_high"]


def test_model_forward_shape():
    model = build_model("resnet18", num_classes=2, pretrained=False)
    model.eval()
    with torch.no_grad():
        out = model(torch.zeros(2, 3, 64, 64))
    assert out.shape == (2, 2)


def test_losses():
    logits = torch.tensor([[2.0, 0.0], [0.0, 2.0]])
    target = torch.tensor([0, 1])
    ce = build_loss("ce")(logits, target)
    focal = FocalLoss(gamma=2.0)(logits, target)
    assert ce.ndim == 0 and focal.ndim == 0
    assert focal.item() < 0.1
    weights = class_weights_from_labels(np.array([0, 0, 0, 1]), 2)
    assert weights.shape == (2,)
    assert weights[1] > weights[0]


def test_image_dataset_and_transforms(tmp_path):
    img = (np.random.default_rng(0).random((256, 256, 3)) * 255).astype(np.uint8)
    path = tmp_path / "tile.png"
    cv2.imwrite(str(path), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
    df = pd.DataFrame(
        [{"tile_id": "t", "slide_id": "s", "path": "tile.png", "label": 1}]
    )
    ds = ImageTileDataset(df, transform=build_eval_transform(224), root=tmp_path)
    item = ds[0]
    assert item["image"].shape == (3, 224, 224)
    assert item["label"] == 1

    train_ds = ImageTileDataset(df, transform=build_train_transform(224), root=tmp_path)
    assert train_ds[0]["image"].shape == (3, 224, 224)
