# Results — runs performed in this repository

All values below were produced by commands in this repository. Nothing is
estimated or copied from a paper. "NOT RUN" means exactly that.

## Environment

| Item | Value |
|---|---|
| OS | Windows 11 Home (10.0.26300) |
| Python | 3.11.4 |
| PyTorch | 2.12.1+cpu |
| GPU | NVIDIA GTX 1650, 4 GB (CUDA 12.5 driver); **no CUDA PyTorch** |
| Free disk at start | 73.7 GB |
| OpenSlide | 4.0.1 (`openslide-bin==4.0.1.2`, Windows) |
| C++ toolchain | WSL2 Ubuntu 26.04, GCC 15.2.0, CMake 4.2.3 |
| C++ OpenCV | 4.10.0 (Ubuntu package) |
| C++ ONNX Runtime | 1.23 (Ubuntu package) |
| Python ONNX Runtime | 1.31.0 |

## Test suite

`python -m pytest -q` → **103 passed**. Tests that need a slide skip cleanly if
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

### Synthetic smoke run (the only training run)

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
| Confusion (tn/fp/fn/tp) | 30 / 0 / 0 / 30 |
| Bootstrap AUC (2 test slides) | 1.000 [1.000, 1.000] |
| Bootstrap F1 (2 test slides) | 1.000 [0.000, 1.000] |

**Not a model result.** The synthetic classes are trivially separable and the
bootstrap has only two slides. See the contact sheet in
`data/processed/synthetic_smoke/contact_sheet.png`.

### Real CAMELYON16 training

**NOT RUN.** Dataset access and >2 GB download require the human steps in the
README. The Kaggle/Colab notebook is ready but was not executed.

## End-to-end inference

| Slide | Tiles | QC pass | Scored | Mean P(tumour) | Wall time | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| CMU-1-Small-Region (all tissue tiles) | 33 | 32 | 32 | 0.8613 | 7.21 s | 4.44 tiles/s |
| CMU-1 (200 random tissue tiles) | 200 | 198 | 198 | 0.8860 | 21.84 s | 9.07 tiles/s |

Checkpoint: synthetic smoke model. `metrics.json` includes
`"synthetic_trained": true` and a warning; the heatmaps have no clinical
meaning.

## ONNX / INT8 / C++

* Export: `scripts/export_onnx.py` → PyTorch vs ONNX max abs diff **1.91e-06**
  over 5 inputs.
* Quantization: QDQ, per-channel, QUInt8 activations / QInt8 weights,
  300 calibration tiles from the synthetic training distribution.
* C++ FP32 vs Python FP32 max abs diff **4.77e-07** (32 balanced tiles).
* C++ INT8 vs Python INT8 max abs diff **4.57e-07**.

Latency (single-stream, CPU, 4 threads for C++):

| Runtime | Build | mean ms | p95 ms | tiles/s |
|---|---|---:|---:|---:|
| Python ORT | FP32 | 10.97 | 12.01 | 91.2 |
| Python ORT | INT8 | 9.26 | 10.35 | 108.0 |
| C++ ORT | FP32 | 17.01 | 20.92 | 58.8 |
| C++ ORT | INT8 | 13.14 | 16.72 | 76.1 |

Accuracy is 1.0 on the synthetic test tiles for both builds; this is expected
and not evidence of generalization.

## Commands that were not run

* `docker build -t wsipipe:cpu .`
* `docker run ... wsipipe:cpu ...`
* GitHub Actions workflow
* `python -m wsipipe.train --config configs/train_camelyon.yaml`
* QC hand-label validation (precision/recall/AUC)
* HistoQC comparison, MIL, U-Net, Grad-CAM, web demo
* Full 10-slide tissue survey (6 completed; others were partial downloads)

## Interactive Streamlit demo

- Nine pages (`app/Home.py` + eight stage pages) call the real services and ONNX session.
- `streamlit.testing.v1.AppTest` loads every page with the bundled slide and with no slide;
  the full suite is **103 passed**.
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
  evaluates tile+slide metrics and exports ONNX. **NOT RUN here**; user chose
  the notebook-only path.
- `scripts/evaluate_slide_level.py` aggregates per-tile predictions by slide and
  bootstraps over slides.
