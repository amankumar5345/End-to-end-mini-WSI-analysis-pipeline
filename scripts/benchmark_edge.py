"""Benchmark FP32 vs INT8 ONNX on a labelled tile set; emit parity inputs.

Metrics come from a real run on the specified tiles. By default this uses the
SYNTHETIC smoke-test tiles, which is stated in every output file.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort
import pandas as pd

from wsipipe.eval.metrics import binary_metrics
from wsipipe.utils import load_json, save_json


def preprocess(rgb: np.ndarray, size: int, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    if rgb.shape[0] != size or rgb.shape[1] != size:
        rgb = cv2.resize(rgb, (size, size), interpolation=cv2.INTER_AREA)
    arr = rgb.astype(np.float32) / 255.0
    arr = (arr - mean) / std
    return np.transpose(arr, (2, 0, 1))[None, ...].astype(np.float32)


def load_tiles(
    manifest: Path, split: str, limit: int
) -> tuple[list[np.ndarray], list[int], list[str]]:
    df = pd.read_parquet(manifest)
    if "split" in df.columns:
        df = df[df["split"] == split]
    df = df.head(limit)
    root = manifest.parent
    images, labels, names = [], [], []
    for row in df.itertuples(index=False):
        path = Path(row.path)
        p = path if path.is_absolute() else root / path
        bgr = cv2.imread(str(p), cv2.IMREAD_COLOR)
        if bgr is None:
            continue
        images.append(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB))
        labels.append(int(row.label))
        names.append(p.name)
    return images, labels, names


def benchmark_session(
    session: ort.InferenceSession, batch: np.ndarray, *, warmup: int = 5
) -> tuple[np.ndarray, dict]:
    for _ in range(warmup):
        session.run(None, {"input": batch[:1]})
    latencies = []
    probs = []
    for i in range(len(batch)):
        x = batch[i : i + 1]
        t0 = time.perf_counter()
        logits = session.run(None, {"input": x})[0]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        e = np.exp(logits[0] - logits[0].max())
        probs.append(float(e[1] / e.sum()))
    lat = np.asarray(latencies)
    return np.asarray(probs), {
        "latency_ms_mean": float(lat.mean()),
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "throughput_tiles_per_s": float(1000.0 / lat.mean()),
        "n": len(lat),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fp32", default="weights/edge/model.onnx")
    ap.add_argument("--int8", default="weights/edge/model_int8.onnx")
    ap.add_argument("--manifest", default="data/processed/synthetic_smoke/manifest.parquet")
    ap.add_argument("--split", default="test")
    ap.add_argument("--limit", type=int, default=300)
    ap.add_argument("--out", default="outputs/edge")
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    fp32_meta = load_json(Path(args.fp32).with_suffix(".json"))
    load_json(Path(args.int8).with_suffix(".json"))
    size = int(fp32_meta["input_size"])
    mean = np.asarray(fp32_meta["mean"], dtype=np.float32)
    std = np.asarray(fp32_meta["std"], dtype=np.float32)

    images, labels, names = load_tiles(Path(args.manifest), args.split, args.limit)
    if not images:
        raise SystemExit("no benchmark tiles found")
    batch = np.concatenate([preprocess(img, size, mean, std) for img in images], axis=0)
    y = np.asarray(labels)

    providers = ["CPUExecutionProvider"]
    fp32 = ort.InferenceSession(args.fp32, providers=providers)
    int8 = ort.InferenceSession(args.int8, providers=providers)
    p32, s32 = benchmark_session(fp32, batch)
    p8, s8 = benchmark_session(int8, batch)

    m32 = binary_metrics(y, p32)
    m8 = binary_metrics(y, p8)
    result = {
        "environment": {
            "platform": platform.platform(),
            "processor": platform.processor(),
            "python": platform.python_version(),
            "onnxruntime": ort.__version__,
            "providers": providers,
            # Recorded so latency numbers are interpretable (added 2026-12).
            "batch_size": 1,
            "intra_op_threads": "onnxruntime default (all physical cores)",
            "file_size_mb": {
                "fp32": round(Path(args.fp32).stat().st_size / 2**20, 2),
                "int8": round(Path(args.int8).stat().st_size / 2**20, 2),
            },
        },
        "synthetic_data": bool("synthetic" in str(args.manifest)),
        "provenance": fp32_meta.get("provenance"),
        "n_tiles": len(y),
        "fp32": {**s32, **m32},
        "int8": {**s8, **m8},
        "delta": {
            "auc": float(m8["auc"] - m32["auc"]),
            "f1": float(m8["f1"] - m32["f1"]),
            "speedup_mean_latency": float(s32["latency_ms_mean"] / s8["latency_ms_mean"]),
        },
    }
    save_json(out / "python_benchmark.json", result)
    print(json.dumps(result, indent=2))

    # Parity inputs for the C++ app: balance classes so the parity subset is
    # not trivially one-class.
    parity_idx: list[int] = []
    for cls in (0, 1):
        idx = np.where(y == cls)[0]
        parity_idx.extend(idx[:16].tolist())
    if not parity_idx:
        parity_idx = list(range(min(32, len(images))))
    parity_dir = out / "cpp_tiles"
    parity_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i in parity_idx:
        name = f"{i:03d}_{names[i]}"
        cv2.imwrite(str(parity_dir / name), cv2.cvtColor(images[i], cv2.COLOR_RGB2BGR))
        rows.append(
            {
                "path": name,
                "label": int(y[i]),
                "python_fp32": float(p32[i]),
                "python_int8": float(p8[i]),
            }
        )
    pd.DataFrame(rows).to_csv(out / "python_reference.csv", index=False)
    pd.DataFrame(rows)[["path", "label"]].to_csv(out / "cpp_manifest.csv", index=False)

    # Markdown table for the README.
    lines = [
        "| Build | Latency mean (ms) | p95 (ms) | Throughput (tiles/s) | AUC | F1 | Precision | Recall |",
        "|---|---|---|---|---|---|---|---|",
        f"| FP32 | {s32['latency_ms_mean']:.2f} | {s32['latency_ms_p95']:.2f} | {s32['throughput_tiles_per_s']:.1f} | {m32['auc']:.4f} | {m32['f1']:.4f} | {m32['precision']:.4f} | {m32['recall']:.4f} |",
        f"| INT8 | {s8['latency_ms_mean']:.2f} | {s8['latency_ms_p95']:.2f} | {s8['throughput_tiles_per_s']:.1f} | {m8['auc']:.4f} | {m8['f1']:.4f} | {m8['precision']:.4f} | {m8['recall']:.4f} |",
    ]
    (out / "python_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
