# Results snapshot (read-only)

These files are copies of artefacts produced by real runs in this repository.
The demo's **Benchmarks & results** page reads only this directory and never
invents numbers.

| File | Source | Provenance |
|---|---|---|
| `synthetic_smoke_metrics.json` | `weights/smoke/metrics.json` | **SYNTHETIC** smoke run (12 synthetic slides/360 tiles) |
| `synthetic_smoke_history.csv` | `weights/smoke/history.csv` | same synthetic run |
| `synthetic_smoke_roc.csv` | `weights/smoke/test_roc.csv` | same synthetic run |
| `synthetic_smoke_training_curves.png` | `weights/smoke/training_curves.png` | same synthetic run |
| `edge_benchmark.json` | `outputs/edge/edge_benchmark.json` | FP32/INT8 benchmark on synthetic tiles |
| `cpp_parity.json` | `outputs/edge/cpp_parity.json` | C++/Python ONNX parity, 32 tiles |
| `onnx_parity.json` | `weights/edge/model.parity.json` | PyTorch/ONNX export parity |
| `qc_blur_summary.json` | `outputs/figures/qc_blur_summary.json` | real tiles + synthetic blur |
| `survey_summary.csv` | `outputs/survey/summary.csv` | six public sample slides |

**No real CAMELYON16 model metrics exist in this repository.** The Benchmarks
page shows NOT RUN for those and explains how to generate them.

To refresh after a new run, copy the new files into this directory and keep the
provenance labels accurate.
