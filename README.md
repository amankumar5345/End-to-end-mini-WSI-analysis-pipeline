# wsipipe â€” Mini WSI Analysis Pipeline

> **Research prototype. Not a medical device. Not clinically validated.
> Do not use for diagnosis, treatment decisions, or patient care.**

An end-to-end whole-slide-image (WSI) pipeline:

```
slide (.svs/.tif/.ndpi)
  -> tissue mask (HSV + Otsu + morphology)
  -> coordinate tiles (256 px @ 20x, >=50% tissue)
  -> quality control (focus, ink, folds, contrast)
  -> stain normalization (Reinhard / Macenko)
  -> patch classifier (ResNet18/50)
  -> probability heatmap + metrics JSON
  -> ONNX FP32/INT8 + C++ inference app
```

Built from the attached *Mini WSI Analysis Pipeline: Complete Build Guide*.
Every number below comes from a run in this repository; commands and raw
artefacts are listed. Things that were not executed are marked **NOT RUN**.

---

## 1. Status at a glance

| Area | Status |
|---|---|
| OpenSlide reader, metadata-driven level selection | Done, tested |
| Tissue detection + blank-slide handling | Done, tested, 6 sample slides |
| Coordinate tiling + lazy datasets | Done, tested |
| QC metrics + synthetic-blur experiment + per-slide reports | Done, tested |
| Reinhard + Macenko from scratch | Done, tested, 5-slide figure |
| CAMELYON16 XML labels + slide-level splits | Done; verified on real XML and real slides |
| Slide leakage test | Done (`tests/test_split_leakage.py`) |
| Training loop (ResNet18, AMP, cosine, TB, early stop) | Done; synthetic smoke + real 12-slide run |
| Real CAMELYON16 training | Done on a 12-slide local subset; full dataset not run |
| End-to-end inference + heatmap + metrics | Done on real sample slides with the real model |
| ONNX export + PyTorch parity < 1e-4 | Done (8.34e-7 on the real checkpoint) |
| INT8 static quantization | Done (real model, real-slide calibration) |
| C++ ONNX Runtime app + Python/C++ parity | Done (4.77e-7 FP32, 4.57e-7 INT8) |
| Streamlit demo (9 pages, real ONNX, AppTest coverage) | Done; Docker demo image **NOT RUN** locally |
| FP32 vs INT8 benchmark | Done on synthetic tiles (see caveat) |
| Docker build/run | **NOT RUN locally** (Docker service missing, needs admin); CI config provided |
| GitHub Actions | Workflow provided; **not executed here** |
| Optional MIL / U-Net / Grad-CAM / HistoQC | **NOT RUN** |

---

## 2. Results (real runs)

### 2.1 Environment

* Windows 11 Home, Python 3.11.4.
* NVIDIA GTX 1650 (4 GB), driver 555.97. Training used **CUDA PyTorch
  2.6.0+cu124** (`requirements-cuda.txt`); the app/ONNX path stays CPU-only.
* OpenSlide 4.0.1 supplied by `openslide-bin==4.0.1.2` on Windows.
* C++ app built and run in **WSL2 Ubuntu 26.04** (GCC 15.2, OpenCV 4.10,
  ONNX Runtime 1.23 from Ubuntu). Python used ONNX Runtime 1.31.0.

### 2.2 Tissue detection / tiling / QC survey (`outputs/survey/summary.csv`)

Six readable OpenSlide sample slides (2 vendors). Tile sampling capped at 300
tissue tiles per slide; QC is calculated on the sampled tiles.

| Slide | Vendor | Dimensions | mpp | Tissue % | Sampled tiles | QC pass | Blur % | Ink % | Fold % | Low contrast % |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| CMU-1-Small-Region | Aperio | 2220Ã—2967 | 0.499 | 36.38 | 33 | 96.97 | 0.00 | 0.00 | 3.03 | 0.00 |
| CMU-1 | Aperio | 46000Ã—32914 | 0.499 | 18.71 | 300 | 99.33 | 0.00 | 0.00 | 0.67 | 0.00 |
| CMU-2 | Aperio | 78000Ã—30462 | 0.499 | 25.30 | 300 | 99.67 | 0.33 | 0.00 | 0.00 | 0.00 |
| CMU-3 | Aperio | 66000Ã—45402 | 0.499 | 12.59 | 300 | 89.00 | 10.67 | 0.00 | 0.33 | 5.33 |
| JP2K-33003-1 | Aperio | 15374Ã—17497 | 0.250 | 40.15 | 300 | 40.67 | 59.33 | 0.00 | 0.00 | 44.33 |
| Huron-1-40x | Huron | 12040Ã—21006 | 0.200 | 93.25 | 300 | 96.00 | 4.00 | 0.00 | 0.00 | 0.00 |

Figure: `outputs/survey/tissue_masks_montage.png`. Per-slide QC JSON and
heatmaps are under `outputs/survey/<slide>/`.

The JP2K slide is visibly faint/desaturated (original tissue mean LAB a = 4.11
vs 18â€“32 on the others) and fails the current focus/contrast thresholds. This
is a real threshold-transfer failure, not hidden â€” see Limitations.

### 2.3 Focus metrics vs synthetic blur

25 real tissue tiles from 5 slides; Gaussian blur Ïƒ = 0, 0.5, 1, 1.5, 2, 3, 4,
6, 8 px. Only the blur is synthetic.

| Metric | Mean Spearman vs Ïƒ | Tiles |
|---|---:|---:|
| Variance of Laplacian | âˆ’0.9826 | 24 |
| Tenengrad | âˆ’0.9965 | 24 |
| FFT high-frequency ratio | âˆ’0.9979 | 24 |

One tile was excluded from each correlation because its metric became constant
(zero) under heavy blur. Figure: `outputs/figures/qc_blur_curves.png`;
raw data: `outputs/figures/qc_blur_raw.csv`.

### 2.4 Stain normalization across slides

Five sample slides, one 512 px tissue panel per slide
(`outputs/figures/stain/stain_comparison.png`). Cross-slide standard deviation
of the mean LAB colour of the panel:

| Method | std(mean a) | std(mean b) |
|---|---:|---:|
| Original | 10.568 | 4.773 |
| Reinhard | 0.835 | 0.449 |
| Macenko | 8.974 | 1.343 |

Reinhard collapses cross-slide mean colour variance as expected. Macenko
reduces the b-axis variance but not the a-axis; the downstream AUC effect
across centres is **NOT RUN** (requires labelled data from another centre).

### 2.5 Patch classifier — real CAMELYON16 12-slide run

Local run on an NVIDIA GTX 1650 (4 GB) with CUDA PyTorch 2.6.0+cu124, batch 32,
AMP, class-weighted CE, AdamW and a cosine schedule. Data: 12 CAMELYON16 slides
(6 normal / 6 tumour) downloaded from the public CC0 AWS mirror.

| Item | Value |
|---|---|
| Tiles | 8,309 (6 normal + 6 tumour slides) |
| Slide split | 6 train / 2 val / 4 test (2 normal + 2 tumour held out) |
| Tile labels | 541 tumour in train, 180 val, 157 test |
| Best epoch | 4 (of 15; early stopped at 8) |
| Inference protocol | 4-view flip TTA; F1 threshold selected on validation |
| Validation AUC / F1 | 0.9724 / 0.7835 |
| Held-out tile AUC | **0.8893** |
| Held-out tile F1 | **0.5943** |
| Precision / recall | **0.5000 / 0.7325** |
| Accuracy | 0.9371 |
| Confusion | tn=2226, fp=115, fn=42, tp=115 |
| Tile bootstrap AUC (by slide) | 0.8893 [0.8850, 0.9816] |
| Slide AUC (mean tile probability) | 0.7500 |
| Slide AUC (max tile probability) | 1.0000 (F1 0.80) |

The F1 threshold (0.505) was selected on the validation slides and then applied
unchanged to the held-out slides; the test set was never used for model or
threshold selection. The app applies the same 4-view flip TTA at inference time.
A second run with 14,724 tiles (30% tumour coverage, 1,500-tile cap) peaked at
validation AUC 0.9117 and was rejected, so it is not deployed.

The subset is intentionally small and split by slide. It is **not** comparable
to the full CAMELYON16 benchmark or published results, and the 4-slide
held-out set gives wide/coarse intervals. Artefacts:
`weights/camelyon16/`, `results/camelyon16_metrics.json`,
`results/camelyon16_slide_metrics.json`.

A separate **synthetic smoke run** (360 generated tiles, 2 epochs, AUC 1.000)
still exists at `weights/smoke/` and is labelled `synthetic_smoke`; it is only a
code-path test and is never used for the demo predictions.

### 2.6 End-to-end inference on real slides (real model)

| Slide | Tiles | QC passed | Scored | Mean P(tumour) | Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| CMU-1-Small-Region | 33 | 32 | 32 | 0.4054 | 7.50 s | 4.27 tiles/s |
| CMU-1 (200-tile sample) | 200 | 198 | 198 | 0.6671 | 15.45 s | 12.82 tiles/s |

These are outputs of the real CAMELYON16 checkpoint on OpenSlide sample slides
(different domain), not clinical predictions. Artefacts:
`outputs/real_demo_small/`, `outputs/real_demo_cmu1/`, `outputs/real_demo/`.

### 2.7 ONNX and edge benchmark

PyTorch vs ONNX parity on 5 inputs for the real checkpoint: **max abs diff
8.34e-07** (< 1e-4).

Benchmark on the 60-tile synthetic test split (Python) and a class-balanced
32-tile parity subset (C++). Accuracy is 1.0 because the synthetic task is
trivial; treat the latency columns as the meaningful result.

| Runtime | Build | Latency mean (ms) | p95 (ms) | Throughput (tiles/s) | AUC | F1 |
|---|---|---:|---:|---:|---:|---:|
| Python ORT | FP32 | 10.97 | 12.01 | 91.2 | 1.0000 | 1.0000 |
| Python ORT | INT8 | 9.26 | 10.35 | 108.0 | 1.0000 | 1.0000 |
| C++ ORT | FP32 | 17.01 | 20.92 | 58.8 | 1.0000 | 1.0000 |
| C++ ORT | INT8 | 13.14 | 16.72 | 76.1 | 1.0000 | 1.0000 |

* Python vs C++ FP32 max abs diff: **4.77e-07**
* Python vs C++ INT8 max abs diff: **4.57e-07**
* INT8 speed-up: 1.18Ã— (Python), 1.29Ã— (C++) in this single-threaded loop.

Raw: `outputs/edge/edge_benchmark.json`, `.md`, `cpp_parity.json`.

---


## Interactive demo (Streamlit)

A multi-page demo lives in `app/` and calls the same `wsipipe` modules and real
ONNX session. Run it with:

```bash
pip install -r requirements-demo.txt
streamlit run app/Home.py        # or: make app
```

Tests: `make test-app` (AppTest page coverage + service tests). Deployment,
Docker and hosting instructions are in `README_demo.md`. The app uses the real 12-slide CAMELYON16 ONNX checkpoint;
the synthetic smoke model remains only as a code-path test. Docker build
for the demo is **NOT RUN** locally because the Docker Desktop service is
missing and requires administrator repair.
## 3. Install

### Linux (recommended)

```bash
sudo apt-get install -y libopenslide0
python3.11 -m venv .venv
. .venv/bin/activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-dev.txt
pip install -e . --no-deps
```

`openslide-bin` supplies the OpenSlide DLLs on Windows; no admin install is
needed. On Linux the system `libopenslide0` is used.

### Sample data (1.25 GB total, public test images)

```bash
python scripts/download_samples.py           # all Aperio samples
python scripts/download_samples.py --only CMU-1-Small-Region.svs   # 1.8 MB
```

### Make targets

`make setup`, `make test`, `make lint`, `make run`, `make train`,
`make smoke-train`, `make tiles`, `make qc`, `make stain`, `make figures`,
`make export`, `make benchmark`, `make docker-build`, `make docker-run`.
On Windows, `make` is not preinstalled; this repo was developed with a
portable GNU make placed in `tools/` (gitignored).

---

## 4. Reproduce

Random seeds are fixed (`seed: 42`) in configs; CLI runs call `set_seed`.

```bash
# 1. tests (105 passed locally)
pytest -q

# 2. mask -> tiles -> QC on one slide
python -m wsipipe mask --slide data/raw/openslide-sample/CMU-1-Small-Region.svs \
  --config configs/default.yaml --out outputs/repro/mask
python -m wsipipe tiles --slide data/raw/openslide-sample/CMU-1-Small-Region.svs \
  --config configs/default.yaml --out outputs/repro/tiles
python -m wsipipe qc --slide data/raw/openslide-sample/CMU-1-Small-Region.svs \
  --config configs/default.yaml --out outputs/repro/qc

# 3. blur experiment and stain comparison
python scripts/qc_blur_experiment.py --out outputs/repro/figures
python -m wsipipe stain-compare --slides data/raw/openslide-sample \
  --out outputs/repro/stain --config configs/default.yaml --limit 5

# 4. real CAMELYON16 training (downloads are separate; see section 6)
python scripts/extract_camelyon_labels.py \
  --training-dir data/raw/camelyon16/training \
  --out data/processed/camelyon16 --max-tiles-per-slide 800 \
  --val-fraction 0.2 --test-fraction 0.3 \
  --min-tissue-fraction 0.0005 --min-object-px 50 \
  --split-file results/camelyon16_splits.csv
python -m wsipipe.train --config configs/train_camelyon_local.yaml
python scripts/evaluate_slide_level.py \
  --predictions weights/camelyon16/test_predictions.csv \
  --splits data/processed/camelyon16/splits.csv \
  --out weights/camelyon16/slide_metrics.json

# 5. synthetic smoke training (CPU, optional code-path test, ~50 s)
python scripts/make_synthetic_dataset.py
python -m wsipipe.train --config configs/train_smoke.yaml

# 6. end-to-end inference + heatmap + metrics
python -m wsipipe run --slide data/raw/openslide-sample/CMU-1-Small-Region.svs \
  --config configs/default.yaml --out outputs/repro/run

# 7. ONNX export, INT8, benchmark
python scripts/export_onnx.py --weights weights/camelyon16/best.pt --out weights/model_fp32.onnx
python scripts/quantize_onnx.py --onnx weights/model_fp32.onnx \
  --out weights/model_int8.onnx \
  --slide data/raw/camelyon16/training/tumor/tumor_075.tif --limit 300
python scripts/benchmark_edge.py --manifest data/processed/synthetic_smoke/tiles_with_split.parquet \
  --split test --out outputs/edge
```

C++ build/run: see `cpp/README.md`. On Linux:

```bash
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release
cmake --build cpp/build -j
./cpp/build/wsipipe_infer --model weights/edge/model.onnx --meta weights/edge/model.json \
  --manifest outputs/edge/cpp_manifest.csv --out outputs/edge/cpp_fp32.csv
python scripts/compare_edge_parity.py --dir outputs/edge
```

### Full-slide inference

`--max-tiles 0` in `configs/default.yaml` disables the cap. On CPU this is slow
for a 46kÃ—33k slide (~23k tiles; measured 4â€“9 tiles/s including I/O), so the
demo caps at 200 sampled tiles. A GPU or tile cache is recommended.

---

## 5. Data

* **OpenSlide test data** (Aperio CMU-1/2/3, JP2K, Huron), openly redistributable
  test images: <https://openslide.cs.cmu.edu/download/openslide-testdata/>.
  These are **not** clinical datasets.
* **CAMELYON16**: CC0; a balanced 12-slide subset (9.96 GB) was downloaded
  locally from the public AWS mirror for training. It is **not committed**
  (`data/` is gitignored). The full 399-slide dataset was not downloaded.
  See the download/training sections below and `notebooks/camelyon16_training.ipynb`.

Public sample slides and the 12-slide CAMELYON16 subset were downloaded; the
full CAMELYON16 archive was not.

---

## 6. What is NOT RUN / human actions required

1. **Full CAMELYON16 dataset (not run).**
   A balanced 12-slide subset was downloaded locally from the public CC0 AWS
   bucket and used for the real training/evaluation above. The full 399-slide
   dataset (~700 GB) was **not** downloaded, and the 12-slide results are not
   comparable to the official benchmark. The Kaggle/Colab notebook can be
   re-run on a larger subset; `scripts/download_camelyon_subset.py` is the
   resumable downloader (it refuses >2 GB without `--yes`).
   `scripts/evaluate_slide_level.py` reports slide-level metrics and bootstrap CIs.

2. **CUDA PyTorch (installed for this run).** The GTX 1650 used
   `torch==2.6.0+cu124` / `torchvision==0.21.0+cu124` via
   `requirements-cuda.txt`. The CPU pins in `requirements.txt` remain the
   default for environments without a compatible GPU.

3. **Docker.** `Dockerfile` and CI are provided, but the local Docker Desktop
   installation has no `com.docker.service` and cannot be started without
   administrator repair. To reproduce the container run:

   ```bash
   # as administrator: repair/reinstall Docker Desktop, then:
   make docker-build
   make docker-run     # mounts data/, outputs/, weights/
   ```

   `docker build` / `docker run`: **NOT RUN** locally.

4. **Hand-labelled QC tiles (~300).** To report precision/recall/AUC for the QC
   filters, export tiles and label them good/bad. These labels do not exist in
   this repo, so QC accuracy is **NOT RUN**.

5. **Verify the CAMELYON XML group convention** on the first real annotation
   file. This has been checked against official `tumor_001.xml`, `tumor_002.xml`,
   `tumor_111.xml` and `test_001.xml`: they use `PartOfGroup="Tumor"` directly;
   numeric exports use `_0`/`_1` as tumour and `_2` as cut-out/non-tumour.

6. **Optional items**: attention MIL, U-Net nuclei segmentation, Grad-CAM and
   HistoQC comparison — all **NOT RUN**. The Streamlit demo is implemented and
   tested.

---

## 7. Limitations

* The demo checkpoint was trained on only 12 CAMELYON16 slides (4 held-out
  test slides). Its metrics are real but do not generalise to CAMELYON16 or
  clinical practice.
* QC thresholds are heuristics calibrated on these sample slides and transfer
  poorly across scanners/magnifications: JP2K-33003-1 (40Ã—, faint) has a 40.7%
  pass rate, while the other Aperio slides are 89â€“99.7%. QC accuracy against
  hand labels is unmeasured.
* Ink/fold detectors are simple HSV heuristics, not validated; ink false
  positives on purple nuclei were reduced but not eliminated.
* Macenko is fitted per tile with a fixed reference; it can fail on tiles with
  little stain, and stain-specific AUC gains are unmeasured.
* Tiles are labelled tumour only when â‰¥50% of the tile is inside a tumour
  polygon; ambiguous tiles are dropped. This is a coarse label definition.
* Heatmaps are at 256 px tile resolution; there is no sub-tile localization.
* Tile bootstrap CIs exist for the real model, but the slide-level interval is
  based on 4 held-out slides and is coarse. The synthetic smoke-run CI is
  degenerate for the same reason.
* Training used one 4 GB GPU; inference measurements are CPU-only and depend
  on hardware/thread count. INT8 gave only 1.18–1.29× speed-up for this small
  ResNet18.
* 6 sample slides were surveyed, not the guide's target of 10, because several
  downloads from the public mirror repeatedly stalled/truncated.
* No truly tissue-free slide was available in the sample set; blank-slide
  handling is unit-tested with synthetic white/near-white images and an empty
  mask through the tiler, not on a real blank scan.

---

## 8. Repository layout

```
configs/            YAML configs (inference, smoke training, CAMELYON training)
src/wsipipe/
  io/reader.py      OpenSlide wrapper (no full level-0 reads)
  tissue/detect.py  HSV + Otsu + morphology
  tiling/           coordinates, lazy slide/image datasets
  qc/               metrics + per-slide reports
  stain/            Reinhard, Macenko, comparison figure
  data/             CAMELYON XML labels, slide-level splits
  models/           ResNet factory, checkpoint I/O
  train/            augmentations, losses, engine
  infer/            batch inference, heatmap, end-to-end run
  eval/metrics.py   AUC/F1/confusion + slide bootstrap
  cli.py            mask | tiles | qc | run | stain-compare
cpp/                CMake + ONNX Runtime + OpenCV app
scripts/            downloads, figures, export, quantization, benchmarks
tests/              105 tests, including the slide-leakage assertion
docs/               decisions, results, failure analysis, model card
```

`docs/decisions.md` records every deviation from the build guide.

---

## 9. Disclaimer

This software is a **research prototype** for method development. It is not a
medical device, has not been cleared or approved by any regulator, and has not
been clinically validated. Do not use it for diagnosis, triage, treatment
decisions, or any patient-facing application.

## 10. License

MIT. Sample slides retain their original licenses from the OpenSlide project.

