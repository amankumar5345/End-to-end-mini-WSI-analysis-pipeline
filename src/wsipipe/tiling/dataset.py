"""Lazy PyTorch dataset that reads tiles from an OpenSlide file on demand."""

from __future__ import annotations

import contextlib
import os
from collections.abc import Callable
from typing import Any

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from wsipipe.io.reader import SlideReader


class TileDataset(Dataset):
    """Read tiles described by a coordinate manifest.

    Parameters
    ----------
    tiles:
        DataFrame with at least ``slide_id, x, y, level, size``.
    slide_paths:
        Mapping ``slide_id -> path to .svs``. A ``slides.csv`` with columns
        ``slide_id,path`` is also accepted by :meth:`from_csv`.
    transform:
        Callable applied to the RGB uint8 tile. May return a tensor or array.
    stain:
        Optional object with ``transform(rgb) -> rgb`` (Reinhard/Macenko).
    """

    def __init__(
        self,
        tiles: pd.DataFrame,
        slide_paths: dict[str, str],
        transform: Callable[[np.ndarray], Any] | None = None,
        stain: Any | None = None,
        *,
        return_meta: bool = False,
    ):
        missing = set(tiles["slide_id"]) - set(slide_paths)
        if missing:
            raise KeyError(f"no path for slides: {sorted(missing)[:5]}")
        self.tiles = tiles.reset_index(drop=True)
        self.slide_paths = slide_paths
        self.transform = transform
        self.stain = stain
        self.return_meta = return_meta
        self._readers: dict[int, dict[str, SlideReader]] = {}

    @classmethod
    def from_csv(
        cls,
        tiles_path: str,
        slides_path: str,
        **kwargs: Any,
    ) -> TileDataset:
        tiles = (
            pd.read_parquet(tiles_path)
            if tiles_path.endswith(".parquet")
            else pd.read_csv(tiles_path)
        )
        slides = pd.read_csv(slides_path)
        mapping = dict(zip(slides["slide_id"].astype(str), slides["path"].astype(str), strict=True))
        return cls(tiles, mapping, **kwargs)

    def __len__(self) -> int:
        return len(self.tiles)

    def _reader(self, slide_id: str) -> SlideReader:
        pid = os.getpid()
        cache = self._readers.setdefault(pid, {})
        if slide_id not in cache:
            cache[slide_id] = SlideReader(self.slide_paths[slide_id])
        return cache[slide_id]

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.tiles.iloc[index]
        reader = self._reader(str(row["slide_id"]))
        rgb = reader.read_region(
            int(row["x"]), int(row["y"]), int(row["size"]), int(row["size"]), int(row["level"])
        )
        if self.stain is not None:
            rgb = self.stain.transform(rgb)
        image = self.transform(rgb) if self.transform is not None else rgb
        item: dict[str, Any] = {
            "image": image,
            "index": index,
            "tile_id": str(row["tile_id"]),
            "slide_id": str(row["slide_id"]),
        }
        if "label" in row and not pd.isna(row["label"]):
            item["label"] = int(row["label"])
        if self.return_meta:
            item["x"] = int(row["x"])
            item["y"] = int(row["y"])
            item["level"] = int(row["level"])
            item["size"] = int(row["size"])
        return item

    def __del__(self) -> None:  # pragma: no cover - best effort cleanup
        for cache in getattr(self, "_readers", {}).values():
            for reader in cache.values():
                with contextlib.suppress(Exception):
                    reader.close()


def build_transform(input_size: int, mean: list[float], std: list[float]) -> Callable:
    """Deterministic eval transform: resize + centre-friendly tensor conversion."""
    import cv2
    import torch

    mean_t = torch.tensor(mean, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(std, dtype=torch.float32).view(3, 1, 1)

    def _transform(rgb: np.ndarray) -> torch.Tensor:
        if rgb.shape[0] != input_size or rgb.shape[1] != input_size:
            rgb = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)
        tensor = torch.from_numpy(np.ascontiguousarray(rgb)).permute(2, 0, 1).float() / 255.0
        return (tensor - mean_t) / std_t

    return _transform
