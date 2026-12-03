# C++ ONNX Runtime inference app

Loads a tile image, preprocesses it **identically to Python** and runs the ONNX
model. Used for the FP32 vs INT8 parity and latency benchmark.

## Preprocessing contract

1. `cv::imread(path, IMREAD_COLOR)` -> BGR
2. BGR -> RGB
3. resize to `input_size` x `input_size` with `INTER_AREA`
4. scale to `[0, 1]`, subtract `mean`, divide by `std` (per channel)
5. HWC -> CHW, batch 1

`mean`, `std` and `input_size` are read from the sidecar JSON written by
`scripts/export_onnx.py` (e.g. `weights/edge/model.json`).

## Build

Linux (Ubuntu 24.04/26.04), with OpenCV and ONNX Runtime dev packages:

```bash
sudo apt-get install -y build-essential cmake libopencv-dev libonnxruntime-dev
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
```

Windows: install the MSVC build tools, OpenCV and the ONNX Runtime Windows
release, then point CMake at them:

```powershell
cmake -S cpp -B cpp/build -DONNXRUNTIME_ROOT=C:\path\to\onnxruntime
cmake --build cpp/build --config Release
```

## Run

```bash
./cpp/build/wsipipe_infer \
  --model weights/edge/model.onnx \
  --meta  weights/edge/model.json \
  --manifest outputs/edge/cpp_manifest.csv \
  --out outputs/edge/cpp_fp32.csv \
  --threads 4
```

`cpp_manifest.csv` is produced by `scripts/benchmark_edge.py` and contains
`path,label` rows for the parity tiles.

## Verified parity (this repository, real run)

* Python vs C++ FP32 max abs diff: **5.23e-07**
* Python vs C++ INT8 max abs diff: **4.75e-07**

See `docs/experiments.md` for the full benchmark table and environment details.
