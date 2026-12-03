"""Static INT8 quantization of an ONNX model with a calibration tile set."""

from __future__ import annotations

import argparse
import hashlib
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
from onnxruntime.quantization import CalibrationDataReader, QuantFormat, QuantType, quantize_static
from onnxruntime.quantization.shape_inference import quant_pre_process

from wsipipe.config import Config
from wsipipe.io.reader import SlideReader
from wsipipe.pipeline import prepare_tissue
from wsipipe.tiling.geometry import read_tile
from wsipipe.tiling.tiler import build_tiles
from wsipipe.utils import load_json, save_json


def preprocess(rgb: np.ndarray, input_size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    if rgb.shape[0] != input_size or rgb.shape[1] != input_size:
        rgb = cv2.resize(rgb, (input_size, input_size), interpolation=cv2.INTER_AREA)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


class TileReader(CalibrationDataReader):
    def __init__(
        self, images: list[np.ndarray], input_size: int, mean: np.ndarray, std: np.ndarray
    ):
        self._iter = iter([{"input": preprocess(img, input_size, mean, std)} for img in images])

    def get_next(self) -> dict | None:
        return next(self._iter, None)


def _load_images_from_manifest(manifest: Path, split: str | None, limit: int) -> list[np.ndarray]:
    import pandas as pd

    df = pd.read_parquet(manifest)
    if split and "split" in df.columns:
        df = df[df["split"] == split]
    if "path" not in df.columns:
        raise ValueError("calibration manifest needs a 'path' column")
    root = manifest.parent
    images = []
    for path in df["path"].head(limit):
        p = Path(path) if Path(path).is_absolute() else root / path
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
    return images


def _load_images_from_slide(slide: Path, cfg: Config, limit: int) -> list[np.ndarray]:
    images = []
    with SlideReader(slide) as reader:
        tissue, _ = prepare_tissue(reader, cfg)
        grid = build_tiles(reader, tissue, cfg.tiling, target_mpp=cfg.io.target_mpp)
        if grid.tiles.empty:
            return images
        step = max(1, len(grid.tiles) // max(limit, 1))
        for row in grid.tiles.iloc[::step].head(limit).itertuples(index=False):
            images.append(read_tile(reader, row))
    return images


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--meta", default=None, help="sidecar JSON (defaults to <onnx>.json)")
    ap.add_argument(
        "--calibration-manifest", default="data/processed/synthetic_smoke/manifest.parquet"
    )
    # Calibrate on training data: calibrating on the split you later evaluate on
    # leaks that split into the quantized model (default was "test" before 2026-12).
    ap.add_argument("--split", default="train")
    ap.add_argument("--slide", default=None, help="use tissue tiles from this slide instead")
    ap.add_argument("--limit", type=int, default=300)
    args = ap.parse_args()

    onnx_path = Path(args.onnx)
    meta_path = Path(args.meta) if args.meta else onnx_path.with_suffix(".json")
    meta = load_json(meta_path)
    mean = np.asarray(meta["mean"], dtype=np.float32)
    std = np.asarray(meta["std"], dtype=np.float32)
    input_size = int(meta["input_size"])

    if args.slide:
        images = _load_images_from_slide(
            Path(args.slide), Config.load("configs/default.yaml"), args.limit
        )
        source = args.slide
    else:
        images = _load_images_from_manifest(Path(args.calibration_manifest), args.split, args.limit)
        source = args.calibration_manifest
    if not images:
        raise SystemExit(f"no calibration images found from {source}")
    print(f"calibrating on {len(images)} tiles from {source}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # Shape inference makes the graph amenable to static quantization.
    prep = out.with_name(out.stem + "_preprocessed.onnx")
    quant_pre_process(str(onnx_path), str(prep), skip_symbolic_shape=True)

    quantize_static(
        str(prep),
        str(out),
        TileReader(images, input_size, mean, std),
        quant_format=QuantFormat.QDQ,
        activation_type=QuantType.QUInt8,
        weight_type=QuantType.QInt8,
        per_channel=True,
        reduce_range=False,
    )

    quant_meta = {
        **meta,
        "quantized": True,
        "quant_format": "QDQ",
        "activation_type": "QUInt8",
        "weight_type": "QInt8",
        "per_channel": True,
        "calibration_tiles": len(images),
        "calibration_source": str(source),
        "calibration_split": args.split,
        "source_onnx": str(args.onnx),
        # Hash of the quantized file itself (overrides the FP32 hash inherited from meta).
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    save_json(out.with_suffix(".json"), quant_meta)

    # Smoke-run the quantized model.
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    dummy = preprocess(images[0], input_size, mean, std)
    logits = session.run(None, {"input": dummy})[0]
    print(f"quantized model output shape: {logits.shape}; calibration tiles: {len(images)}")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
