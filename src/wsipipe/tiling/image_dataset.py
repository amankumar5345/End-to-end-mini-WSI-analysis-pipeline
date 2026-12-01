"""Lazy dataset for pre-extracted tile images (PNG/JPEG)."""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from torch.utils.data import Dataset


class ImageTileDataset(Dataset):
    """Read tiles from disk; used for cached CAMELYON tiles and smoke tests."""

    def __init__(
        self,
        tiles: pd.DataFrame,
        transform: Callable[[np.ndarray], Any] | None = None,
        stain: Any | None = None,
        *,
        root: str | Path = ".",
        return_meta: bool = False,
    ):
        if "path" not in tiles.columns:
            raise ValueError("manifest needs a 'path' column for ImageTileDataset")
        self.tiles = tiles.reset_index(drop=True)
        self.transform = transform
        self.stain = stain
        self.root = Path(root)
        self.return_meta = return_meta

    def __len__(self) -> int:
        return len(self.tiles)

    def _resolve(self, path: str) -> Path:
        p = Path(path)
        return p if p.is_absolute() else self.root / p

    def __getitem__(self, index: int) -> dict[str, Any]:
        row = self.tiles.iloc[index]
        path = self._resolve(str(row["path"]))
        bgr = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if bgr is None:
            raise FileNotFoundError(f"could not read tile image: {path}")
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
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
            for col in ("x", "y", "level", "size"):
                if col in row:
                    item[col] = int(row[col])
        return item
