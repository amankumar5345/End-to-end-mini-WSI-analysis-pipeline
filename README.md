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
| CAMELYON16 XML labels + slide-level splits | Implemented, unit-tested on synthetic XML |
| Slide leakage test | Done (`tests/test_split_leakage.py`) |
| Training loop (ResNet18, AMP, cosine, TB, early stop) | Done; **synthetic smoke run only** |
| Real CAMELYON16 training | **NOT RUN** (no dataset access) |
| End-to-end inference + heatmap + metrics | Done on real sample slides |
| ONNX export + PyTorch parity < 1e-4 | Done (1.91e-6) |
| INT8 static quantization | Done |
| C++ ONNX Runtime app + Python/C++ parity | Done (4.77e-7 FP32, 4.57e-7 INT8) |
| Streamlit demo (9 pages, real ONNX, AppTest coverage) | Done; Docker demo image **NOT RUN** locally |
| FP32 vs INT8 benchmark | Done on synthetic tiles (see caveat) |
| Docker build/run | **NOT RUN locally** (Docker service missing, needs admin); CI config provided |
| GitHub Actions | Workflow provided; **not executed here** |
| Optional MIL / U-Net / Grad-CAM / web demo | **NOT RUN** |

---

## 2. Results (real runs)

### 2.1 Environment

* Windows 11 Home, Python 3.11.4, 73.7 GB free disk.
* NVIDIA GTX 1650 (4 GB) present, driver CUDA 12.5, but the installed PyTorch is
  **CPU-only** (`2.12.1+cpu`). All runs below are CPU.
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

### 2.5 Patch classifier â€” SYNTHETIC smoke test only

The only training run performed uses 360 **synthetic texture tiles** from 12
synthetic slide ids (`scripts/make_synthetic_dataset.py`), split by slide:

* train 240 tiles / 8 slides, val 60 / 2, test 60 / 2
* ResNet18 (ImageNet pretrained), 2 epochs, batch 16, AdamW, cosine, CPU
* test AUC 1.000, F1 1.000, precision 1.000, recall 1.000, accuracy 1.000
  (confusion tn=30, fp=0, fn=0, tp=30)
* bootstrap over **2** test slides: AUC CI [1.000, 1.000]; F1 CI [0.000, 1.000]

**These numbers are not a model result.** The synthetic classes are visually
trivial (see `data/processed/synthetic_smoke/contact_sheet.png`), and a 2-slide
bootstrap is degenerate. They prove the training/eval/checkpointing code runs.
Artefacts: `weights/smoke/{best.pt,metrics.json,history.csv,training_curves.png}`.

Real CAMELYON16 training and its held-out slide-level metrics: **NOT RUN**.

### 2.6 End-to-end inference on real slides

| Slide | Tiles | QC passed | Scored | Mean P(tumour) | Time | Throughput |
|---|---:|---:|---:|---:|---:|---:|
| CMU-1-Small-Region | 33 | 32 | 32 | 0.8613 | 7.21 s | 4.44 tiles/s |
| CMU-1 (200-tile sample of ~23k) | 200 | 198 | 198 | 0.8860 | 21.84 s | 9.07 tiles/s |

The model is the **synthetic smoke checkpoint**, so the probabilities are
meaningless for real tissue. Every `metrics.json` carries
`model.provenance = "synthetic_smoke"` and a warning. The run demonstrates the
plumbing: mask, QC report, heatmap, probability map, per-tile CSV and metrics.

Artefacts: `outputs/phase7/` (full small-region run) and `outputs/demo_cmu1/`.

### 2.7 ONNX and edge benchmark

PyTorch vs ONNX parity on 5 inputs: **max abs diff 1.91e-06** (< 1e-4).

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
Docker and hosting instructions are in `README_demo.md`. The bundled checkpoint
is synthetic-trained; the UI states this on every prediction view. Docker build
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
# 1. tests (103 passed locally)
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

# 4. synthetic smoke training (CPU, ~50 s)
python scripts/make_synthetic_dataset.py
python -m wsipipe.train --config configs/train_smoke.yaml

# 5. end-to-end inference + heatmap + metrics
python -m wsipipe run --slide data/raw/openslide-sample/CMU-1-Small-Region.svs \
  --config configs/default.yaml --out outputs/repro/run

# 6. ONNX export, INT8, benchmark
python scripts/export_onnx.py --weights weights/smoke/best.pt --out weights/edge/model.onnx
python scripts/quantize_onnx.py --onnx weights/edge/model.onnx \
  --out weights/edge/model_int8.onnx --limit 300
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
* **CAMELYON16**: registration required; not included. See below.

Only public sample slides were downloaded (< 2 GB). CAMELYON16 was **not**
downloaded.

---

## 6. What is NOT RUN / human actions required

1. **CAMELYON16 training data (biggest gap).**
   The official challenge page asks for registration, but the dataset is also
   available under CC0 from the public AWS Open Data bucket
   (<https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/>). A balanced
   10-12 slide subset is ~8-10 GB, so it was still **not downloaded** here
   under the >2 GB guard rail.

   The selected path is **Kaggle/Colab only**:
   `notebooks/camelyon16_training.ipynb` downloads 12 slides (~10 GB), verifies
   slides and XML, extracts labels, trains, evaluates and exports ONNX.
   `scripts/download_camelyon_subset.py` is the resumable AWS downloader; it
   prints the selection and refuses >2 GB unless `--yes` is passed.
   `scripts/evaluate_slide_level.py` reports slide-level mean/max metrics and
   slide-bootstrap intervals.

   Manual path once the files exist:

   ```bash
   python scripts/extract_camelyon_labels.py \
     --training-dir data/raw/camelyon16/training \
     --out data/processed/camelyon16 --max-tiles-per-slide 800 \
     --val-fraction 0.2 --test-fraction 0.3
   python -m wsipipe.train --config configs/train_camelyon.yaml
   python scripts/evaluate_slide_level.py \
     --predictions weights/camelyon16/test_predictions.csv \
     --splits data/processed/camelyon16/splits.csv \
     --out weights/camelyon16/slide_metrics.json
   ```

   The split and leakage assertions run inside extraction. The notebook was
   **not executed** here; no real CAMELYON16 metrics exist yet.

2. **CUDA PyTorch (optional, for real training).** The GPU is a 4 GB GTX 1650.
   Install a matching CUDA wheel, e.g.:

   ```bash
   pip install torch==2.12.1 torchvision==0.27.1 \
     --index-url https://download.pytorch.org/whl/cu124
   ```

   Use batch 16â€“32 at 224 px or train on Colab/Kaggle. No GPU run exists in this
   repository.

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

6. **Optional items**: attention MIL, U-Net nuclei segmentation, Grad-CAM,
   Streamlit demo, HistoQC comparison â€” all **NOT RUN**.

---

## 7. Limitations

* The only trained checkpoint is a **synthetic smoke model**; the demo heatmaps
  have no clinical meaning. Real metrics await CAMELYON16.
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
* Bootstrap CIs for the real model do not exist. The smoke-run CI is degenerate
  because the synthetic test split has two slides.
* CPU-only measurements; absolute latency depends heavily on hardware and
  thread count. INT8 gave only 1.18â€“1.29Ã— speed-up for this small ResNet18.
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
tests/              103 tests, including the slide-leakage assertion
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

