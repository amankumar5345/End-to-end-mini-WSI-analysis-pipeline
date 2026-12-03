# Experiments and results

All values below were produced by commands in this repository. Nothing is
estimated or copied from a paper. "NOT RUN" means exactly that.

## Status ledger (2026-12 audit)

| Experiment | Status | Artefact |
|---|---|---|
| CAMELYON16 12-slide training + TTA evaluation | Previously reported | `results/camelyon16_metrics.json`, `_history.csv`, `_roc.csv`, `_splits.csv`, `_slide_metrics.json` |
| Synthetic smoke training | Previously reported | `results/synthetic_smoke_*` |
| Six-slide tissue/tiling/QC survey | Previously reported (predates the magnification fix: JP2K-33003-1 and Huron rows would change) | `results/survey_summary.csv` |
| QC blur sweep | Previously reported | `results/qc_blur_summary.json` |
| Stain cross-slide consistency | Previously reported; figure not in `results/` | this file, section "Stain normalization" |
| Edge benchmark + C++ parity | Previously reported; synthetic tiles, `synthetic_smoke` provenance | `results/edge_benchmark.json`, `results/cpp_parity.json` |
| PyTorch↔ONNX parity 8.34e-7 (real checkpoint) | Previously reported, **artefact not in repository**; `results/onnx_parity.json` (1.9e-6) has no provenance field | — |
| Pipeline on CMU-1-Small-Region (tissue 36.4 %, 33 patches, 32 pass QC) | **Newly reproduced** through the web API (matches the survey row) | `tests/test_api.py::test_analysis_without_model_is_honest` |
| Real-model inference in the web app | **Not executed**: the weights are not in the repository | — |
| JP2K-33003-1 / Huron re-survey after the magnification fix | **Blocked**: the slides could not be downloaded in the build environment | — |
| Docker builds, GitHub Actions | **Not executed locally** (no Docker daemon); configured in `.github/workflows/ci.yml` | — |
| Retraining after the fixes | **Not required**: the fixes do not change CAMELYON16 patches (level mpp 0.486 is within the 10 % tolerance) or QC-passed inputs | — |

The sections below are the original run log.

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 Home (10.0.26300) |
| Python | 3.11.4 |
| PyTorch | 2.6.0+cu124 for training; ONNX Runtime for inference |
| GPU | NVIDIA GTX 1650, 4 GB, driver 555.97; CUDA training used |
| Free disk at start | 73.7 GB |
| OpenSlide | 4.0.1 (`openslide-bin==4.0.1.2`, Windows) |
| C++ toolchain | WSL2 Ubuntu 26.04, GCC 15.2.0, CMake 4.2.3 |
| C++ OpenCV | 4.10.0 (Ubuntu package) |
| C++ ONNX Runtime | 1.23 (Ubuntu package) |
| Python ONNX Runtime | 1.31.0 |

## Test suite

`python -m pytest -q` → **105 passed**. Tests that need a slide skip cleanly if
the data directory is absent (CI downloads only the 1.8 MB small-region slide).

## Tissue / tiling / QC survey

Command:

```bash
python scripts/survey_slides.py --out outputs/survey --max-tiles 300
```

Slides: CMU-1-Small-Region, CMU-1, CMU-2, CMU-3, JP2K-33003-1 (Aperio) and
Huron-1-40x (Huron). See `outputs/survey/summary.csv` for the machine-readable
table and `outputs/survey/tissue_masks_montage.png` for the overlay montage.

Key observations:

* Tissue fractions range from 12.6% (CMU-3) to 93.3% (Huron).
* QC pass rate is 89–99.7% on four Aperio slides + Huron, but **40.7%** on
  JP2K-33003-1. That slide is faint (original panel mean LAB a = 4.11 vs
  18.3–31.5 on the others); 59.3% of sampled tiles fail a blur criterion and
  44.3% fail low contrast. The thresholds are not scanner-invariant.
* Ink is 0% everywhere in this sample; the sample slides simply contain no pen
  marks. This is not evidence that the ink detector has high recall.

## QC synthetic-blur experiment

Command: `python scripts/qc_blur_experiment.py --out outputs/figures`.
25 real tiles from 5 slides, 9 blur levels.

| Metric | Mean Spearman vs sigma | n tiles |
|---|---:|---:|
| lap_var | −0.9826 | 24 |
| tenengrad | −0.9965 | 24 |
| fft_hf_ratio | −0.9979 | 24 |

One tile per metric became exactly constant at high blur and was skipped by the
correlation (n=24 of 25). All three metrics are monotonically decreasing;
Tenengrad and FFT-HF are slightly more stable than Laplacian variance.

Artefacts: `outputs/figures/qc_blur_curves.png`,
`outputs/figures/qc_blur_raw.csv`, `outputs/figures/qc_blur_summary.json`.

## Stain normalization

Command:

```bash
python -m wsipipe stain-compare --slides data/raw/openslide-sample \
  --out outputs/figures/stain --config configs/default.yaml --limit 5
```

Cross-slide std of the mean LAB colour over five panels:

| Method | std(mean a) | std(mean b) |
|---|---:|---:|
| Original | 10.568 | 4.773 |
| Reinhard | 0.835 | 0.449 |
| Macenko | 8.974 | 1.343 |

This measures colour consistency only. No cross-centre AUC comparison was
possible (no labelled second centre): **NOT RUN**.

## Patch classifier

### Synthetic smoke run (code-path test)

```bash
python scripts/make_synthetic_dataset.py
python -m wsipipe.train --config configs/train_smoke.yaml
```

| Item | Value |
|---|---|
| Data | 360 synthetic textures, 12 synthetic slide ids |
| Splits (slide-level) | 240 train / 60 val / 60 test |
| Model | ResNet18, ImageNet pretrained |
| Epochs | 2 (CPU, ~24 s/epoch) |
| Test AUC / F1 / precision / recall | 1.000 / 1.000 / 1.000 / 1.000 |
| Bootstrap AUC (2 test slides) | 1.000 [1.000, 1.000] |

**Not a model result.** The synthetic classes are trivially separable. The
synthetic checkpoint is kept only as a code-path test.

### Real CAMELYON16 training (12-slide local subset)

Downloaded 12 slides (9.96 GB) from the public CC0 AWS mirror: 6 normal and 6
tumour. Trained on 8,309 tiles (6 train / 2 val / 4 test slides) with a GTX
1650, CUDA PyTorch 2.6.0+cu124, batch 32, AMP and class-weighted CE.

| Item | Value |
|---|---|
| Best epoch | 4 (early stopped at 8 of 15) |
| Inference protocol | 4-view flip TTA; F1 threshold selected on validation |
| Validation AUC / F1 | 0.9724 / 0.7835 |
| Held-out tile AUC | 0.8893 |
| Held-out tile F1 | 0.5943 |
| Precision / recall | 0.5000 / 0.7325 |
| Accuracy | 0.9371 |
| Confusion (tn/fp/fn/tp) | 2226 / 115 / 42 / 115 |
| Tile bootstrap AUC (by slide) | 0.8893 [0.8850, 0.9816] |
| Slide AUC (mean prob) | 0.7500 on 4 held-out slides |
| Slide AUC (max prob) | 1.0000, F1 0.80 on 4 held-out slides |

The decision threshold (0.505) was chosen by sweeping F1 on the two validation
slides, then applied unchanged to the four held-out slides. Four-view flip TTA
uses the original, horizontal, vertical and both-flip views. Neither the test
labels nor the test predictions influenced the checkpoint or threshold choice.
For reference, the same TTA predictions at a fixed 0.5 threshold give AUC
0.8893 / F1 0.5913.

A second run on a denser extraction (14,724 tiles, 30% tumour coverage,
1,500-tile cap) peaked at validation AUC 0.9117 and was rejected; its
checkpoint and TTA metrics remain under `weights/camelyon16_v2/` but are not
deployed.

The split was content-stratified so training had 541 tumour tiles instead of
143; the exact split is saved as `results/camelyon16_splits.csv` and can be
re-applied with `--split-file`. It is not the official CAMELYON16 split. Four
held-out slides yield coarse intervals. Artefacts: `weights/camelyon16/`,
`results/camelyon16_metrics.json`, `results/camelyon16_slide_metrics.json`.

## End-to-end inference (real model)

| Slide | Tiles | QC pass | Scored | Mean P(tumour) | Wall time | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| CMU-1-Small-Region | 33 | 32 | 32 | 0.4054 | 7.50 s | 4.27 tiles/s |
| CMU-1 (200 sampled tissue tiles) | 200 | 198 | 198 | 0.6671 | 15.45 s | 12.82 tiles/s |

Checkpoint: `weights/camelyon16/best.pt`, ONNX provenance `camelyon16`. These
are real model outputs on a different-domain sample slide, not clinical
predictions.

## ONNX / INT8 / C++

* Export of the real checkpoint: PyTorch vs ONNX max abs diff **8.34e-07** over
  5 inputs.
* Quantization: QDQ, per-channel, QUInt8 activations / QInt8 weights, 300
  calibration tiles from the real test slide `tumor_075`. (2026-12 note: that
  slide is in the held-out test split, so any INT8 evaluation on the test set
  would be biased. No such metric was reported. New runs should calibrate on a
  training slide; `quantize_onnx.py` now defaults to `--split train`.)
* C++ FP32 vs Python FP32 max abs diff **4.77e-07** (32 synthetic parity tiles).
* C++ INT8 vs Python INT8 max abs diff **4.57e-07** (synthetic parity tiles).

Latency benchmark below is still the earlier **synthetic** model benchmark; the
real model's app description says "latency not measured" rather than borrowing
it. The real end-to-end throughput is in the table above.

| Runtime | Build | mean ms | p95 ms | tiles/s |
|---|---|---:|---:|---:|
| Python ORT | FP32 | 10.97 | 12.01 | 91.2 |
| Python ORT | INT8 | 9.26 | 10.35 | 108.0 |
| C++ ORT | FP32 | 17.01 | 20.92 | 58.8 |
| C++ ORT | INT8 | 13.14 | 16.72 | 76.1 |

## Commands that were not run

* `docker build -t wsipipe:cpu .`
* `docker run ... wsipipe:cpu ...`
* GitHub Actions workflow
* Full CAMELYON16 399-slide training / official test-set evaluation
* QC hand-label validation (precision/recall/AUC)
* HistoQC comparison, MIL, U-Net, Grad-CAM
* Full 10-slide tissue survey (6 completed; others were partial downloads)

## Interactive Streamlit demo

- Nine pages (`app/Home.py` + eight stage pages) call the real services and ONNX session.
- `streamlit.testing.v1.AppTest` loads every page with the bundled slide and with no slide;
  the full suite is **105 passed**.
- Headless server health check: `GET /_stcore/health` returned **200 / ok**.
- Missing-model state is exercised by a test (prediction disabled, preprocessing still works).
- Background inference cancellation is unit-tested with a stub predictor.
- Docker demo image (`Dockerfile.app`): **NOT RUN** locally; the host Docker service is
  missing and requires administrator repair. The image is built in the provided CI job.

## Real CAMELYON16 notebook (Kaggle/Colab)

- `scripts/download_camelyon_subset.py` lists/selects a balanced subset from the
  public CC0 AWS mirror and refuses >2 GB without `--yes`.
- Verified with `--list`: 12 smallest exhaustive slides (6 normal + 6 tumour)
  total **9.96 GB**; the 6 selected tumour XMLs parsed 1–54 polygons each.
- `notebooks/camelyon16_training.ipynb` downloads, verifies, extracts, trains,
  evaluates tile+slide metrics and exports ONNX. The same job was executed
  locally; the notebook remains the Colab/Kaggle path and was not itself run.
- `scripts/evaluate_slide_level.py` aggregates per-tile predictions by slide and
  bootstraps over slides.
