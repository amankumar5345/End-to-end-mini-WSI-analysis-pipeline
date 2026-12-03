"""Tiny hand-encoded ONNX model used ONLY to exercise the inference code path in tests.

It is NOT a pathology model: it averages each colour channel and applies a fixed
3x2 linear layer. Its metadata says ``provenance: test_fixture`` so the app never
treats it as the real CAMELYON16 model. Encoding the protobuf by hand keeps the
tests free of the ``onnx`` package.
"""

from __future__ import annotations

import json
import struct
from pathlib import Path


def _varint(n: int) -> bytes:
    n &= (1 << 64) - 1
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        out.append(b | (0x80 if n else 0))
        if not n:
            return bytes(out)


def _key(field: int, wire: int) -> bytes:
    return _varint((field << 3) | wire)


def _v(field: int, value: int) -> bytes:
    return _key(field, 0) + _varint(value)


def _b(field: int, payload: bytes | str) -> bytes:
    if isinstance(payload, str):
        payload = payload.encode()
    return _key(field, 2) + _varint(len(payload)) + payload


def _tensor(name: str, dims: list[int], values: list[float]) -> bytes:
    raw = struct.pack(f"<{len(values)}f", *values)
    return b"".join(_v(1, d) for d in dims) + _v(2, 1) + _b(8, name) + _b(9, raw)


def _value_info(name: str, dims: list[int | str]) -> bytes:
    shape = b"".join(_b(1, _b(2, d) if isinstance(d, str) else _v(1, d)) for d in dims)
    tensor_type = _v(1, 1) + _b(2, shape)
    return _b(1, name) + _b(2, _b(1, tensor_type))


def _node(op: str, inputs: list[str], outputs: list[str], attrs: bytes = b"") -> bytes:
    return (
        b"".join(_b(1, i) for i in inputs)
        + b"".join(_b(2, o) for o in outputs)
        + _b(3, f"{op}_{outputs[0]}")
        + _b(4, op)
        + attrs
    )


def model_bytes(size: int = 224) -> bytes:
    axes_attr = _b(5, _b(1, "axes") + _v(20, 7) + _v(8, 2) + _v(8, 3))
    keep_attr = _b(5, _b(1, "keepdims") + _v(20, 2) + _v(3, 0))
    nodes = [
        _node("ReduceMean", ["input"], ["m"], axes_attr + keep_attr),
        _node("MatMul", ["m", "W"], ["z"]),
        _node("Add", ["z", "b"], ["logits"]),
    ]
    graph = (
        b"".join(_b(1, n) for n in nodes)
        + _b(2, "test_fixture")
        + _b(5, _tensor("W", [3, 2], [-1.0, 1.0, 0.5, -0.5, 0.0, 0.0]))
        + _b(5, _tensor("b", [2], [0.0, 0.0]))
        + _b(11, _value_info("input", ["batch", 3, size, size]))
        + _b(12, _value_info("logits", ["batch", 2]))
    )
    return _v(1, 7) + _b(2, "patholens-tests") + _b(7, graph) + _b(8, _b(1, "") + _v(2, 13))


def write_fixture_model(weights_dir: Path, *, provenance: str = "test_fixture", size: int = 224):
    weights_dir.mkdir(parents=True, exist_ok=True)
    path = weights_dir / "model_fp32.onnx"
    path.write_bytes(model_bytes(size))
    meta = {
        "arch": "test-fixture-linear",
        "input_size": size,
        "mean": [0.485, 0.456, 0.406],
        "std": [0.229, 0.224, 0.225],
        "provenance": provenance,
        "class_names": ["normal", "tumour"],
    }
    path.with_suffix(".json").write_text(json.dumps(meta))
    return path
