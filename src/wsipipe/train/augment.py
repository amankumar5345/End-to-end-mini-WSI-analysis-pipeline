"""Colour-space augmentations for H&E patches (HSV and HED jitter)."""

from __future__ import annotations

import random
from typing import Callable

import cv2
import numpy as np
import torch
from skimage import color

MEAN = torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1)


class TrainTransform:
    """Flips, 90-degree rotations, HSV/HED jitter, blur and slight zoom.

    Deterministic given the global RNG state; the training loop seeds Python,
    NumPy and PyTorch.
    """

    def __init__(
        self,
        input_size: int = 224,
        *,
        hsv_p: float = 0.8,
        hed_p: float = 0.5,
        blur_p: float = 0.2,
        zoom_p: float = 0.3,
        mean: list[float] | None = None,
        std: list[float] | None = None,
    ):
        self.input_size = input_size
        self.hsv_p = hsv_p
        self.hed_p = hed_p
        self.blur_p = blur_p
        self.zoom_p = zoom_p
        self.mean = torch.tensor(mean or MEAN.flatten().tolist()).view(3, 1, 1)
        self.std = torch.tensor(std or STD.flatten().tolist()).view(3, 1, 1)

    def _hsv_jitter(self, rgb: np.ndarray) -> np.ndarray:
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV).astype(np.float32)
        hsv[:, :, 0] = (hsv[:, :, 0] + random.uniform(-6, 6)) % 180
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * random.uniform(0.85, 1.15), 0, 255)
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * random.uniform(0.85, 1.15), 0, 255)
        return cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

    def _hed_jitter(self, rgb: np.ndarray) -> np.ndarray:
        hed = color.rgb2hed(rgb / 255.0)
        hed = hed + np.array(
            [random.uniform(-0.02, 0.02), random.uniform(-0.02, 0.02), random.uniform(-0.01, 0.01)]
        )
        hed = hed * random.uniform(0.95, 1.05)
        out = color.hed2rgb(hed)
        return np.clip(np.rint(out * 255.0), 0, 255).astype(np.uint8)

    def _zoom(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        scale = random.uniform(0.85, 1.0)
        crop = int(round(min(h, w) * scale))
        y0 = random.randint(0, h - crop)
        x0 = random.randint(0, w - crop)
        crop_img = rgb[y0 : y0 + crop, x0 : x0 + crop]
        return cv2.resize(crop_img, (w, h), interpolation=cv2.INTER_LINEAR)

    def __call__(self, rgb: np.ndarray) -> torch.Tensor:
        if random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[:, ::-1])
        if random.random() < 0.5:
            rgb = np.ascontiguousarray(rgb[::-1, :])
        if random.random() < 0.5:
            rgb = np.ascontiguousarray(np.rot90(rgb, k=random.randint(0, 3)))
        if random.random() < self.zoom_p:
            rgb = self._zoom(rgb)
        if random.random() < self.hsv_p:
            rgb = self._hsv_jitter(rgb)
        if random.random() < self.hed_p:
            rgb = self._hed_jitter(rgb)
        if random.random() < self.blur_p:
            rgb = cv2.GaussianBlur(rgb, (0, 0), sigmaX=random.uniform(0.3, 1.2))
        if rgb.shape[0] != self.input_size or rgb.shape[1] != self.input_size:
            rgb = cv2.resize(
                rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA
            )
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        return (tensor - self.mean) / self.std


class EvalTransform:
    def __init__(
        self,
        input_size: int = 224,
        mean: list[float] | None = None,
        std: list[float] | None = None,
    ):
        self.input_size = input_size
        self.mean = torch.tensor(mean or MEAN.flatten().tolist()).view(3, 1, 1)
        self.std = torch.tensor(std or STD.flatten().tolist()).view(3, 1, 1)

    def __call__(self, rgb: np.ndarray) -> torch.Tensor:
        if rgb.shape[0] != self.input_size or rgb.shape[1] != self.input_size:
            rgb = cv2.resize(rgb, (self.input_size, self.input_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        return (tensor - self.mean) / self.std


def build_train_transform(
    input_size: int, mean: list[float] | None = None, std: list[float] | None = None
) -> Callable:
    return TrainTransform(input_size, mean=mean, std=std)


def build_eval_transform(
    input_size: int, mean: list[float] | None = None, std: list[float] | None = None
) -> Callable:
    return EvalTransform(input_size, mean=mean, std=std)
