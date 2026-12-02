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
| `camelyon16_metrics.json` | `weights/camelyon16/metrics_tta.json` | **REAL** 12-slide CAMELYON16 run, 4-view TTA + validation threshold |
| `camelyon16_slide_metrics.json` | `weights/camelyon16/metrics_tta.json` | same run, slide-level aggregation |
| `camelyon16_history.csv` | `weights/camelyon16/history.csv` | same run, training history |
| `camelyon16_roc.csv` | `weights/camelyon16/test_predictions_tta.csv` | same run, held-out TTA tile ROC |
| `camelyon16_training_curves.png` | `weights/camelyon16/training_curves.png` | same run |
| `camelyon16_splits.csv` | `data/processed/camelyon16/splits.csv` | exact content-stratified slide split used for the run |

The CAMELYON16 files come from a **12-slide subset** (6 normal / 6 tumour,
4 held-out slides), not the full 399-slide challenge. The F1 threshold was
selected on the two validation slides and applied unchanged to the four
held-out slides. Do not compare them to published CAMELYON16 results. The
synthetic smoke files are retained only as a code-path test.

To refresh after a new run, copy the new files into this directory and keep the
provenance labels accurate.
