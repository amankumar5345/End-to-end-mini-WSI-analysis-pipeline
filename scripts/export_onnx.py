"""Export a wsipipe checkpoint to ONNX and verify PyTorch/ONNX parity.

Usage:
    python scripts/export_onnx.py --weights weights/smoke/best.pt --out weights/model.onnx
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import torch

from wsipipe.models.classifier import load_checkpoint
from wsipipe.train.augment import build_eval_transform
from wsipipe.utils import save_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--opset", type=int, default=17)
    ap.add_argument("--parity-image", default="assets/stain_reference.png")
    args = ap.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    model, ckpt = load_checkpoint(args.weights, device="cpu")
    input_size = int(ckpt.get("input_size", 224))
    dummy = torch.randn(1, 3, input_size, input_size)
    torch.onnx.export(
        model,
        dummy,
        str(out),
        input_names=["input"],
        output_names=["logits"],
        dynamic_axes={"input": {0: "batch"}, "logits": {0: "batch"}},
        opset_version=args.opset,
        do_constant_folding=True,
        dynamo=False,
    )

    meta = {
        "arch": ckpt.get("arch"),
        "num_classes": int(ckpt.get("num_classes", 2)),
        "class_names": ckpt.get("class_names", ["normal", "tumour"]),
        "input_size": input_size,
        "mean": ckpt.get("mean", [0.485, 0.456, 0.406]),
        "std": ckpt.get("std", [0.229, 0.224, 0.225]),
        "provenance": ckpt.get("provenance", "unknown"),
        "opset": args.opset,
        "color_order": "RGB",
        "resize": "INTER_AREA",
        # Traceability: which checkpoint produced this file, and its exact bytes.
        "source_checkpoint": str(args.weights),
        "checkpoint_epoch": ckpt.get("epoch"),
        "sha256": hashlib.sha256(out.read_bytes()).hexdigest(),
    }
    save_json(out.with_suffix(".json"), meta)

    # Parity check on deterministic, tile-shaped inputs (random + real image).
    rng = np.random.default_rng(0)
    arrays = [rng.integers(0, 256, (input_size, input_size, 3), dtype=np.uint8) for _ in range(4)]
    p = Path(args.parity_image)
    if p.exists():
        img = cv2.cvtColor(cv2.imread(str(p), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        arrays.append(img)

    transform = build_eval_transform(input_size, meta["mean"], meta["std"])
    batch = torch.stack([transform(a) for a in arrays]).numpy()
    with torch.no_grad():
        torch_logits = model(torch.from_numpy(batch)).numpy()
    session = ort.InferenceSession(str(out), providers=["CPUExecutionProvider"])
    ort_logits = session.run(None, {"input": batch})[0]
    diff = np.abs(torch_logits - ort_logits)
    parity = {
        "n_inputs": len(batch),
        "max_abs_diff": float(diff.max()),
        "mean_abs_diff": float(diff.mean()),
        "passed_1e-4": bool(diff.max() < 1e-4),
        "provenance": meta["provenance"],
        "source_checkpoint": str(args.weights),
    }
    save_json(out.with_suffix(".parity.json"), parity)
    print(json.dumps(parity, indent=2))
    if not parity["passed_1e-4"]:
        raise SystemExit("ONNX parity check failed (max abs diff >= 1e-4)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
