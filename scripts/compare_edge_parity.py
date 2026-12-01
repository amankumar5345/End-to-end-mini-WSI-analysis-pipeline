"""Compare C++ and Python ONNX Runtime outputs; build the edge benchmark table."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from wsipipe.eval.metrics import binary_metrics
from wsipipe.utils import load_json, save_json


def latency_stats(lat: np.ndarray) -> dict:
    return {
        "latency_ms_mean": float(lat.mean()),
        "latency_ms_p50": float(np.percentile(lat, 50)),
        "latency_ms_p95": float(np.percentile(lat, 95)),
        "throughput_tiles_per_s": float(1000.0 / lat.mean()) if lat.mean() > 0 else None,
        "n": len(lat),
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", default="outputs/edge")
    args = ap.parse_args()
    out = Path(args.dir)
    ref = pd.read_csv(out / "python_reference.csv")
    cpp32 = pd.read_csv(out / "cpp_fp32.csv")
    cpp8 = pd.read_csv(out / "cpp_int8.csv")

    m32 = cpp32.merge(ref, on="path", suffixes=("", "_py"))
    m8 = cpp8.merge(ref, on="path", suffixes=("", "_py"))

    diff32 = np.abs(m32["prob"] - m32["python_fp32"])
    diff8 = np.abs(m8["prob"] - m8["python_int8"])
    parity = {
        "n_tiles": len(m32),
        "cpp_vs_python_fp32": {
            "max_abs_diff": float(diff32.max()),
            "mean_abs_diff": float(diff32.mean()),
            "passed_1e-4": bool(diff32.max() < 1e-4),
        },
        "cpp_vs_python_int8": {
            "max_abs_diff": float(diff8.max()),
            "mean_abs_diff": float(diff8.mean()),
            "passed_1e-4": bool(diff8.max() < 1e-4),
        },
    }
    save_json(out / "cpp_parity.json", parity)

    py = load_json(out / "python_benchmark.json")
    y = m32["label"].to_numpy()
    c32_metrics = binary_metrics(y, m32["prob"].to_numpy())
    c8_metrics = binary_metrics(y, m8["prob"].to_numpy())
    c32_stats = latency_stats(m32["latency_ms"].to_numpy())
    c8_stats = latency_stats(m8["latency_ms"].to_numpy())

    table = {
        "synthetic_data": py.get("synthetic_data"),
        "provenance": py.get("provenance"),
        "python_host": py["environment"],
        "python_fp32": {**py["fp32"]},
        "python_int8": {**py["int8"]},
        "cpp_fp32": {**c32_stats, **c32_metrics},
        "cpp_int8": {**c8_stats, **c8_metrics},
        "python_cpp_parity": parity,
        "note": (
            "Python benchmarks ran on Windows; C++ benchmarks ran in WSL2 Ubuntu on the same "
            "machine. OS/runtime differences affect absolute latency; parity compares identical "
            "tiles and models."
        ),
    }
    save_json(out / "edge_benchmark.json", table)

    lines = [
        "| Runtime | Build | Latency mean (ms) | p95 (ms) | Throughput (tiles/s) | AUC | F1 |",
        "|---|---|---|---|---|---|---|",
        f"| Python ORT | FP32 | {py['fp32']['latency_ms_mean']:.2f} | {py['fp32']['latency_ms_p95']:.2f} | {py['fp32']['throughput_tiles_per_s']:.1f} | {py['fp32']['auc']:.4f} | {py['fp32']['f1']:.4f} |",
        f"| Python ORT | INT8 | {py['int8']['latency_ms_mean']:.2f} | {py['int8']['latency_ms_p95']:.2f} | {py['int8']['throughput_tiles_per_s']:.1f} | {py['int8']['auc']:.4f} | {py['int8']['f1']:.4f} |",
        f"| C++ ORT | FP32 | {c32_stats['latency_ms_mean']:.2f} | {c32_stats['latency_ms_p95']:.2f} | {c32_stats['throughput_tiles_per_s']:.1f} | {c32_metrics['auc']:.4f} | {c32_metrics['f1']:.4f} |",
        f"| C++ ORT | INT8 | {c8_stats['latency_ms_mean']:.2f} | {c8_stats['latency_ms_p95']:.2f} | {c8_stats['throughput_tiles_per_s']:.1f} | {c8_metrics['auc']:.4f} | {c8_metrics['f1']:.4f} |",
        "",
        f"Python vs C++ FP32 max |diff|: {parity['cpp_vs_python_fp32']['max_abs_diff']:.2e}",
        f"Python vs C++ INT8 max |diff|: {parity['cpp_vs_python_int8']['max_abs_diff']:.2e}",
    ]
    (out / "edge_benchmark.md").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(json.dumps(parity, indent=2))
    print("\n".join(lines))
    if not (
        parity["cpp_vs_python_fp32"]["passed_1e-4"] and parity["cpp_vs_python_int8"]["passed_1e-4"]
    ):
        raise SystemExit("C++/Python parity failed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
