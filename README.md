<div align="center">

# PathoLens AI

### Whole Slide Image Intelligence & Research Workspace

**End-to-end mini WSI analysis pipeline** · analysis engine: [`wsipipe`](src/wsipipe)

[![CI](https://github.com/amankumar5345/End-to-end-mini-WSI-analysis-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/amankumar5345/End-to-end-mini-WSI-analysis-pipeline/actions/workflows/ci.yml)
![Python 3.11](https://img.shields.io/badge/python-3.11-3776AB?logo=python&logoColor=white)
![React + TypeScript](https://img.shields.io/badge/frontend-React%20%2B%20TypeScript-61DAFB?logo=react&logoColor=black)
![PyTorch](https://img.shields.io/badge/training-PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![ONNX Runtime](https://img.shields.io/badge/inference-ONNX%20Runtime-005CED?logo=onnx&logoColor=white)
![OpenSlide](https://img.shields.io/badge/slides-OpenSlide-6B7280)
![License: MIT](https://img.shields.io/badge/license-MIT-22C55E)

</div>

PathoLens AI takes a scanned microscope slide — an image that can contain billions of pixels — and walks it through the same steps a computational-pathology research pipeline uses: find the tissue, cut it into small patches, discard poor-quality patches, standardise the colours, score each patch with a deep-learning model, and paint those scores back onto the slide as an interactive map. Everything runs on an ordinary CPU, and every number it shows is either measured live or read from a saved experiment file.

> [!WARNING]
> **Research and educational prototype.** This project is not a medical device, has not been clinically validated, and must not be used for diagnosis, triage, treatment decisions or patient care.

<p align="center">
  <img src="assets/screenshots/overview.webp" alt="PathoLens overview dashboard showing session metrics, the pipeline diagram and the model evaluation summary" width="100%">
  <br><sub>The overview dashboard after analysing the bundled sample slide. The model card shows previously reported CAMELYON16 results; the session cards show values measured in this run.</sub>
</p>

There is no hosted demo. Run it locally in about two minutes; see [Quick start](#l-quick-start).

---

## Contents

[What is this project?](#b-what-is-this-project) · [Why was it built?](#c-why-was-this-project-built) · [Key features](#d-key-features) · [How it works](#e-how-the-project-works) · [Data](#f-what-data-is-used) · [Screenshots](#g-application-screenshots) · [Model](#h-model-architecture) · [Results](#i-experiment-results) · [Tech stack](#j-technology-stack) · [Architecture](#k-system-architecture) · [Quick start](#l-quick-start) · [Usage](#m-how-to-use-the-application) · [Advanced usage](#n-advanced-usage) · [Repository](#o-repository-structure) · [Testing](#p-testing-and-reproducibility) · [Limitations](#q-limitations) · [Future work](#r-future-improvements) · [Responsible use](#s-responsible-use) · [License](#t-license-acknowledgements-and-references)

---

## B. What is this project?

A microscope slide holds a very thin slice of tissue. Hospitals and research labs scan these slides into extremely large digital images called **Whole Slide Images (WSIs)**. A single slide can contain billions of pixels, so it cannot be processed in one piece; it is stored as a *pyramid* of the same picture at several zoom levels.

This project shows how a computer can automatically:

1. identify where the tissue is,
2. divide it into small square pieces (**patches**),
3. check each piece for blur, ink marks, folds and faint staining,
4. even out colour differences between labs,
5. apply an AI model that gives each piece a score, and
6. turn those scores into a research-oriented probability map.

**What it does:** processes real WSI files (Aperio SVS, TIFF and other OpenSlide formats) or plain images; streams a gigapixel viewer; runs every preprocessing step on demand; runs a small ResNet18 trained on 12 slides from the public CAMELYON16 dataset (when its weights are installed); shows reported training and evaluation results with their uncertainty.

**What it does not do:** diagnose anything; give pixel-level outlines of tumours; claim clinical accuracy; train models when you analyse a slide (training happened once, offline).

## C. Why was this project built?

| Challenge | How the project addresses it |
|---|---|
| Whole slide images are enormous (up to ~10⁹–10¹⁰ pixels). | Only coordinates are stored; pixels are read region-by-region from the slide pyramid, and the viewer streams only visible tiles. |
| Most of a slide is empty glass. | Tissue detection removes background before any expensive step. |
| Some regions are blurry, inked, folded or faint. | Six cheap quality measurements reject patches before the model sees them. |
| Staining varies between laboratories. | Reinhard and Macenko stain normalization, implemented from scratch. |
| Neural networks need small, fixed-size inputs. | 256 px patches at 0.5 µm/pixel (≈20×), resized to the model's 224 px input. |
| Large models are slow to deploy. | ONNX export, INT8 quantization and a C++ ONNX Runtime app, with measured latency and Python/C++ parity. |
| Results are easy to over-interpret. | Slide-level data splits, validation-only threshold selection, bootstrap confidence intervals and a strict separation of real, synthetic and benchmark results. |

The project does not solve clinical diagnosis and does not replace pathologists.

## D. Key features

- **Gigapixel slide explorer** — zoom from the whole slide to individual cells with mouse, keyboard or touch; minimap, coordinates in pixels and millimetres, and toggleable overlays that stay aligned at every zoom level.
- **Live, honest pipeline progress** — each step's status, duration and counts stream from the server as the work actually happens (Server-Sent Events); there are no simulated progress bars.
- **Tissue detection lab** — before/after slider, binary mask, detection signal, and adjustable settings that genuinely re-run the pipeline.
- **Patch extraction workspace** — grid overlay, a virtualised gallery and a coordinate inspector; when only a sample of patches is analysed, every page says so.
- **Quality-control dashboard** — rejection reasons, metric histograms with thresholds, a filterable gallery of rejected patches and a threshold explorer that never alters the saved run.
- **Stain normalization lab** — the same real patch through Reinhard and Macenko, LAB colour statistics and distributions, timings and fallback status.
- **Model inference and probability heatmap** — checksummed ONNX models, validation-selected threshold, 4-view test-time augmentation, an accessible viridis colour map and distinct styling for unscored or QC-rejected patches.
- **Model performance and edge benchmark dashboards** — ROC curve, confusion matrix, bootstrap intervals, training history and latency comparisons, rendered only from saved artefacts.
- **Beginner and expert modes** — every page and term has a plain-language explanation and the technical detail behind it.
- **Dark and light themes**, keyboard navigation, reduced-motion support and layouts from 375 px phones to 1920 px desktops.

## E. How the project works

### Analysing a slide

```mermaid
flowchart LR
    A[Whole Slide Image] --> B[Slide reading]
    B --> C[Tissue detection]
    C --> D[Patch extraction]
    D --> E[Quality control]
    E --> F[Stain normalization]
    F --> G[AI inference]
    G --> H[Probability heatmap]
    H --> I[Research results]
```

Think of it as studying a huge aerial photograph: first you find where the land is (tissue detection), then you cut it into small squares (patches), throw away the blurry squares (quality control), fix the colours so photos from different cameras match (stain normalization), ask an expert system to score each square (inference), and finally colour the map by those scores (heatmap).

| Step | What happens | Why it is necessary | Output |
|---|---|---|---|
| Slide reading | OpenSlide reads the image pyramid and its scanner metadata (size, microns per pixel, magnification). | The physical scale decides which zoom level to read. | Metadata, overview image |
| Tissue detection | Colour saturation is thresholded automatically (Otsu) and cleaned up with morphology. | Skips empty glass, often more than half the slide. | Binary tissue mask |
| Patch extraction | A grid of 256 px squares at 0.5 µm/px; squares with ≥ 50 % tissue are kept. | Models need small, fixed-size inputs. | Patch coordinates |
| Quality control | Sharpness, contrast, ink and fold measurements per patch. | Bad patches give meaningless scores. | Pass/reject with reasons |
| Stain normalization | Macenko (default) or Reinhard colour matching to a reference. | Reduces lab-to-lab colour variation; the model was trained on Macenko-normalised patches. | Normalised patches |
| AI inference | ResNet18 (ONNX, CPU) scores each patch; 4 flipped views are averaged. | Produces a model-predicted tumour probability per patch. | Probability per patch |
| Probability heatmap | Scores are painted at patch resolution onto the slide. | Shows where higher-scoring research regions are. | Interactive overlay, PNG |
| Results | Summary metrics, timings, CSV/JSON export. | Makes the run reproducible and auditable. | `outputs/patholens/<run>/` |

### Developing the model (done once, offline)

```mermaid
flowchart LR
    A[Public dataset] --> B[Annotation processing]
    B --> C[Patch labelling]
    C --> D[Slide-level splitting]
    D --> E[Model training]
    E --> F[Validation]
    F --> G[Held-out testing]
    G --> H[ONNX export]
    H --> I[INT8 quantization]
    I --> J[Python and C++ inference]
```

Pathologists' tumour outlines (XML polygons) label each patch as tumour (≥ 50 % inside an outline) or normal (no overlap). Whole slides — never individual patches — are assigned to training, validation or test, so the model is always evaluated on slides it has never seen. Validation slides choose the best training epoch and the decision threshold; the test slides are used once, at the end.

| Step | What happens | Output |
|---|---|---|
| Annotation processing | ASAP XML polygons are parsed; tumour groups kept, exclusion groups dropped. | Tumour polygons |
| Patch labelling | Each patch's overlap with the polygons is measured. | 8,309 labelled patches |
| Slide-level split | 6 training, 2 validation, 4 test slides. | `results/camelyon16_splits.csv` |
| Training | ResNet18 with ImageNet initialisation, class-weighted loss, early stopping. | Checkpoint |
| Validation | Best epoch by AUC; F1-optimal threshold with TTA. | Epoch 4, threshold 0.505 |
| Held-out testing | One evaluation on 4 unseen slides. | `results/camelyon16_metrics.json` |
| ONNX / INT8 / C++ | Portable export, 8-bit quantization, native app. | Latency and parity measurements |

## F. What data is used?

Three separate data sources are used. Only CAMELYON16 has expert labels.

| | CAMELYON16 subset | OpenSlide test slides | Synthetic smoke set |
|---|---|---|---|
| **Source** | [CAMELYON16 challenge](https://camelyon16.grand-challenge.org/Data/), public [AWS mirror](https://registry.opendata.aws/camelyon/) | [OpenSlide test data](https://openslide.cs.cmu.edu/download/openslide-testdata/) | `scripts/make_synthetic_dataset.py` |
| **Description** | H&E-stained sentinel lymph-node WSIs from Radboud UMC and UMC Utrecht | Public scanner test images (Aperio, Huron) | Generated textures, not microscopy |
| **Format** | Pyramidal TIFF + ASAP XML annotations | SVS, TIFF | PNG tiles |
| **Labels** | Slide: normal / tumour; tumour polygons | None | Synthetic "classes" |
| **Used here** | 12 slides (6 normal, 6 tumour), ≈ 9.96 GB, 8,309 patches | 6 slides surveyed; 1 bundled | 360 tiles, 12 synthetic slides |
| **Purpose** | Train and evaluate the real model | Exercise preprocessing, viewer and inference | Prove code paths run |
| **License** | CC0 1.0 | OpenSlide test data terms | Generated by this repo (MIT) |
| **Storage** | ≈ 10 GB subset; full set several hundred GB | ≈ 957 MB for all six | < 10 MB |
| **In Git?** | No (`data/` is gitignored) | Only `CMU-1-Small-Region.svs` (1.8 MB) | No (regenerated from a seed) |

**The CAMELYON16 experiment** used 12 of roughly 400 slides. It is a deliberately small subset; the complete dataset was not used.

```mermaid
pie showData
    title Slide-level split (12 CAMELYON16 slides)
    "Training (3 tumour, 3 normal)" : 6
    "Validation (1 tumour, 1 normal)" : 2
    "Held-out test (2 tumour, 2 normal)" : 4
```

**Why slides, not patches, are split:** neighbouring patches from one slide look alike. If some went to training and others to testing, the model would be tested on near-copies of what it learned and its score would be inflated (*data leakage*). The rule is enforced in [`src/wsipipe/data/split.py`](src/wsipipe/data/split.py) and tested in [`tests/test_split_leakage.py`](tests/test_split_leakage.py).

The OpenSlide slides are **not** a labelled test set: running the classifier on them does not measure its accuracy. The synthetic data exists only to check that code runs; its perfect scores mean nothing about pathology. Details and download instructions: [docs/datasets.md](docs/datasets.md).

## G. Application screenshots

All screenshots were captured from the running application with [`scripts/capture_screenshots.py`](scripts/capture_screenshots.py) after a real analysis of the bundled `CMU-1-Small-Region.svs`. The real CAMELYON16 model weights were **not** available in the capture environment, so the inference and heatmap pages show their genuine "model not installed" state rather than invented scores.

| | |
|---|---|
| <img src="assets/screenshots/new-analysis.webp" alt="New analysis page with upload area and sample slide gallery"><br><sub>**New analysis** — drag-and-drop upload and the sample gallery with real metadata and availability.</sub> | <img src="assets/screenshots/explorer.webp" alt="Slide explorer with tissue mask and patch grid overlays"><br><sub>**Slide explorer** — streamed pyramid tiles with the tissue mask and extracted-patch overlays; minimap at bottom right.</sub> |
| <img src="assets/screenshots/tissue.webp" alt="Tissue detection page with before/after slider"><br><sub>**Tissue detection** — 36.4 % tissue in 2 regions, with the before/after comparison and re-run settings.</sub> | <img src="assets/screenshots/patches.webp" alt="Patch extraction page with grid and virtualised gallery"><br><sub>**Patch extraction** — 33 patches on the slide, the virtualised gallery and the coordinate inspector.</sub> |
| <img src="assets/screenshots/qc.webp" alt="Quality control dashboard"><br><sub>**Quality control** — 32 of 33 patches pass; histograms show where each threshold sits.</sub> | <img src="assets/screenshots/stain.webp" alt="Stain normalization lab"><br><sub>**Stain normalization** — the same patch through Reinhard and Macenko, with LAB distributions.</sub> |
| <img src="assets/screenshots/heatmap.webp" alt="Probability heatmap page in its model-unavailable state"><br><sub>**Probability heatmap** — honest empty state: without the trained weights, no probabilities are shown.</sub> | <img src="assets/screenshots/performance.webp" alt="Model performance dashboard"><br><sub>**Model performance** — reported held-out results, ROC curve, confusion matrix and bootstrap intervals.</sub> |
| <img src="assets/screenshots/edge.webp" alt="Edge benchmark dashboard"><br><sub>**Edge benchmark** — FP32 vs INT8, Python vs C++ latency, clearly marked as measured on synthetic tiles.</sub> | <img src="assets/screenshots/datasets.webp" alt="Dataset explorer"><br><sub>**Dataset explorer** — the three data sources and the slide-level split.</sub> |

## H. Model architecture

**What the model does.** It is an image *classifier*: given one 224 × 224 colour patch, it outputs two numbers that are turned into a probability between 0 and 1 that the patch resembles the tumour patches it was trained on.

**ResNet in plain words.** A ResNet is a stack of convolutional layers that learn increasingly abstract visual patterns — edges, then textures, then cell arrangements. "Residual" shortcuts let very deep stacks train reliably. ResNet18 has 18 layers and about 11.7 million parameters.

| | Detail |
|---|---|
| Trained and deployed | **ResNet18**, ImageNet-initialised, 2-class head (`normal`, `tumour`) |
| Supported but not trained | ResNet50 (selectable in `wsipipe.models.classifier`) |
| Input | 224 × 224 RGB, INTER_AREA resize, scaled to [0, 1], ImageNet mean/std |
| Output | 2 logits → softmax → P(tumour); averaged over 4 flip views (TTA) |
| Training | 6 slides, batch 32, AdamW (lr 3e-4, wd 0.01), cosine schedule, class-weighted cross-entropy, mixed precision, Macenko normalization, HSV/HED colour augmentation, max 15 epochs, early stopping (patience 4) |
| Validation use | Choose the best epoch (4 of 8 run) and the decision threshold (0.505, F1-optimal) |
| Test use | One final evaluation on 4 unseen slides |
| ONNX | Portable graph (opset 17, dynamic batch) so the same model runs from Python, C++ or other runtimes without PyTorch |
| INT8 | Weights and activations stored as 8-bit integers: smaller and usually faster on CPU, at a small accuracy risk |
| C++ app | Shows the model can be deployed natively (e.g. on edge devices) with identical preprocessing; parity is measured |

Full details: [docs/model-card.md](docs/model-card.md) and [docs/model-training.md](docs/model-training.md).

## I. Experiment results

All values below are read from files in [`results/`](results/). They were produced by earlier runs on the author's machine (status: **previously reported**); they were not re-run in the environment that produced this version of the README.

**Real data — CAMELYON16 12-slide subset, held-out test**

| Experiment | Dataset | Sample size | Split | Model | Metric | Result |
|---|---|---|---|---|---|---:|
| Tile classification | CAMELYON16 subset | 2,498 patches (157 tumour) | 6 / 2 / 4 slides | ResNet18 + TTA | ROC-AUC | **0.8893** |
| | | | | | F1 (threshold 0.505) | **0.5943** |
| | | | | | Precision / recall | 0.5000 / 0.7325 |
| | | | | | Accuracy | 0.9371 |
| | | | | | Bootstrap 95 % CI (AUC) | 0.8850 – 0.9816 |
| | | | | | Bootstrap 95 % CI (F1) | 0.0000 – 0.7483 |
| Slide classification | same | 4 slides | | max patch score | AUC / F1 | 1.000 / 0.800 |
| | | | | mean patch score | AUC / F1 | 0.750 / 0.000 |

**What the metrics mean**

- **ROC-AUC (0.889):** if you pick one tumour and one normal patch at random, the model gives the tumour patch the higher score about 89 % of the time.
- **Precision (0.50):** half of the patches the model flagged were labelled tumour.
- **Recall (0.73):** the model flagged about three quarters of the labelled tumour patches.
- **F1 (0.59):** a single balance of precision and recall.
- **Accuracy (0.94)** looks high only because 94 % of patches are normal; always answering "normal" would score about the same.

**Interpretation and uncertainty.** With only four held-out slides, one slide can swing the result: the F1 interval runs from 0 to 0.75, and slide-level AUC can only take a handful of values. The threshold was chosen on validation slides and never on the test set. These numbers are **not** comparable to the official CAMELYON16 benchmark and are **not** evidence of clinical effectiveness.

**Other results (kept separate)**

| Experiment | Data | Result | Status |
|---|---|---|---|
| QC focus metrics vs synthetic blur | 25 real tiles, synthetic Gaussian blur | Spearman ρ: Laplacian −0.983, Tenengrad −0.997, FFT −0.998 | previously reported |
| Stain colour consistency | 5 sample slides | sd(mean a*): 10.57 → Reinhard 0.84, Macenko 8.97 | previously reported |
| Edge latency (batch 1, CPU) | **synthetic** tiles, smoke model | Python FP32 10.97 ms → INT8 9.26 ms; C++ 17.01 → 13.14 ms | previously reported |
| Python vs C++ parity | 32 synthetic tiles | max abs diff 4.8e-7 (FP32), 4.6e-7 (INT8) | previously reported |
| Synthetic smoke training | 360 generated tiles | AUC 1.000 (trivial task; code-path check only) | previously reported |
| Pipeline on CMU-1-Small-Region | bundled sample | 36.4 % tissue, 33 patches, 32 pass QC (97 %) | **newly reproduced** (matches `results/survey_summary.csv`) |

See [docs/experiments.md](docs/experiments.md) for every experiment, its command and artefact, and the status of anything not executed.

## J. Technology stack

| Purpose | Technology | What it contributes |
|---|---|---|
| User interface | React 19 + TypeScript, bundled by esbuild | Fast single-page workspace; hand-built design system, canvas slide viewer and SVG charts (no UI framework dependency) |
| Virtualised lists | TanStack Virtual | Smooth patch galleries with thousands of items |
| Backend | Starlette + Uvicorn + Server-Sent Events, Pydantic | JSON API, real-time stage events, request validation |
| Legacy demo | Streamlit | Original multi-page demo, still runnable |
| Slide reading | OpenSlide | Region reads from SVS/TIFF/NDPI pyramids |
| Image processing | OpenCV, scikit-image, SciPy, NumPy | Tissue detection, QC metrics, colour spaces |
| Data processing | pandas, PyArrow, Shapely | Patch manifests, CAMELYON XML polygons |
| Deep learning | PyTorch, torchvision, timm | Model definition and training |
| Model inference | ONNX Runtime (CPU) | Same model in Python and C++ without PyTorch |
| Model optimisation | ONNX Runtime quantization | Static INT8 (QDQ) |
| Native inference | C++17, CMake, OpenCV | Edge-style app with measured parity |
| Testing | pytest, Playwright, Ruff, Black | Unit, regression, API, rendered-UI checks |
| Deployment | Docker, Docker Compose, GitHub Actions | Reproducible builds and CI |

## K. System architecture

```mermaid
flowchart TB
    subgraph Browser["Browser · React + TypeScript"]
        UI[Pages: overview, explorer, QC, stain, heatmap, results]
        V[Canvas slide viewer + overlays]
    end
    subgraph Server["PathoLens API · Starlette (src/patholens)"]
        R[REST + SSE routes]
        AM[Analysis manager<br/>1 background worker]
        SR[Slide registry<br/>tile cache]
        MR[Model registry<br/>SHA-256, provenance]
        RS[Results reader]
    end
    subgraph Engine["wsipipe engine (src/wsipipe)"]
        RD[OpenSlide reader]
        TD[Tissue detection]
        TL[Tiling geometry]
        QC[QC metrics]
        SN[Stain normalization]
    end
    ORT[ONNX Runtime CPU]
    subgraph Storage["Files"]
        SL[(Slides: app/sample_data, data/raw, uploads)]
        W[(weights/*.onnx + .json)]
        RES[(results/*.json, *.csv)]
        OUT[(outputs/patholens/run)]
    end
    UI -->|fetch / EventSource| R
    V -->|tile JPEGs| R
    R --> AM & SR & MR & RS
    AM --> RD & TD & TL & QC & SN
    AM --> ORT
    SR --> RD
    RD --> SL
    MR --> W
    ORT --> W
    RS --> RES
    AM --> OUT
```

The browser never runs analysis code: all algorithms live in `wsipipe` and are called by the API. Training, the CLI and the C++ app are independent of the web app. More: [docs/architecture.md](docs/architecture.md) and [docs/api.md](docs/api.md).

## L. Quick start

**Prerequisites:** Python 3.10+ (3.11 used in CI), the OpenSlide native library, and Node.js 20+ to build the web interface (or Docker instead of all three).

### Option 1 — Docker (simplest)

```bash
git clone https://github.com/amankumar5345/End-to-end-mini-WSI-analysis-pipeline.git
cd End-to-end-mini-WSI-analysis-pipeline
docker compose up --build
# open http://localhost:8000
```

### Option 2 — local install

```bash
git clone https://github.com/amankumar5345/End-to-end-mini-WSI-analysis-pipeline.git
cd End-to-end-mini-WSI-analysis-pipeline

# 1. native OpenSlide
#    Linux:   sudo apt-get install -y libopenslide0
#    macOS:   brew install openslide
#    Windows: nothing extra (openslide-bin wheel is installed by requirements)

# 2. Python environment (web app only: no PyTorch needed)
python -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements-demo.txt
pip install -e . --no-deps

# 3. web interface
cd web && npm install && npm run build && cd ..

# 4. run
python -m patholens                # open http://127.0.0.1:8000
```

The bundled 1.8 MB sample slide works immediately. To enable AI inference, place the exported CAMELYON16 model at `weights/model_fp32.onnx` (+ `.json`); see [docs/model-training.md](docs/model-training.md). Larger sample slides: `python scripts/download_samples.py --only CMU-1.svs` (169 MB — never downloaded automatically).

## M. How to use the application

1. **Open** `http://127.0.0.1:8000`. The overview explains the pipeline.
2. **Select a slide:** *New Analysis* → *Use this slide* on CMU-1 Small Region, or drag in your own `.svs`/`.tif`/`.png`.
3. **Inspect it** in *Slide Explorer* — scroll to zoom, drag to pan, `0` to fit.
4. **Start the analysis** with the default settings (400-patch cap, Macenko, inference on).
5. **Watch tissue detection and patch extraction** complete in the live pipeline; open *Tissue Detection* and *Patch Extraction* for detail.
6. **Review quality control:** rejection reasons, histograms and rejected patches.
7. **Examine normalised images** in *Stain Normalization*.
8. **Run the AI model:** if weights are installed it runs automatically; *Model Inference* shows the model, checksum and timing. Without weights the step is skipped and the page explains how to add them.
9. **Explore the probability map** in *Probability Heatmap* (threshold, opacity, hover, selection).
10. **Export** patch-level CSV, summary JSON and heatmap PNG from *Analysis Results*.

On the bundled sample, expect about 36 % tissue, 33 patches and 32 passing QC in roughly 1–2 seconds on a laptop CPU. Common errors and fixes are in [docs/troubleshooting.md](docs/troubleshooting.md).

## N. Advanced usage

All commands run from the repository root. Full-pipeline commands need `pip install -r requirements-dev.txt` (includes PyTorch).

```bash
# datasets
python scripts/download_samples.py --only CMU-1-Small-Region.svs          # public test slides
python scripts/download_camelyon_subset.py --help                          # CAMELYON16 subset (asks before >2 GB)

# preprocessing on one slide (CLI)
python -m wsipipe mask  --slide data/raw/openslide-sample/CMU-1-Small-Region.svs --config configs/default.yaml --out outputs/repro/mask
python -m wsipipe tiles --slide data/raw/openslide-sample/CMU-1-Small-Region.svs --config configs/default.yaml --out outputs/repro/tiles
python -m wsipipe qc    --slide data/raw/openslide-sample/CMU-1-Small-Region.svs --config configs/default.yaml --out outputs/repro/qc
python -m wsipipe stain-compare --slides data/raw/openslide-sample --out outputs/repro/stain --config configs/default.yaml --limit 5

# CAMELYON16 labels, training, evaluation
python scripts/extract_camelyon_labels.py --training-dir data/raw/camelyon16/training \
  --out data/processed/camelyon16 --max-tiles-per-slide 800 --val-fraction 0.2 --test-fraction 0.3 \
  --min-tissue-fraction 0.0005 --min-object-px 50 --split-file results/camelyon16_splits.csv
python -m wsipipe.train --config configs/train_camelyon_local.yaml
python scripts/evaluate_checkpoint_tta.py --help
python scripts/evaluate_slide_level.py --help

# synthetic smoke training (CPU, ~1 min)
python scripts/make_synthetic_dataset.py && python -m wsipipe.train --config configs/train_smoke.yaml

# end-to-end inference with the PyTorch checkpoint
python -m wsipipe run --slide data/raw/openslide-sample/CMU-1-Small-Region.svs --config configs/default.yaml --out outputs/repro/run

# ONNX export, INT8 quantization, benchmark
python scripts/export_onnx.py --weights weights/camelyon16/best.pt --out weights/model_fp32.onnx
python scripts/quantize_onnx.py --onnx weights/model_fp32.onnx --out weights/model_int8.onnx \
  --slide data/raw/camelyon16/training/tumor/tumor_082.tif --limit 300   # a TRAINING slide
python scripts/benchmark_edge.py --fp32 weights/model_fp32.onnx --int8 weights/model_int8.onnx \
  --manifest data/processed/synthetic_smoke/tiles_with_split.parquet --split test --out outputs/edge

# C++ inference (Linux/WSL; needs OpenCV and ONNX Runtime dev packages)
cmake -S cpp -B cpp/build -DCMAKE_BUILD_TYPE=Release && cmake --build cpp/build -j
./cpp/build/wsipipe_infer --model weights/model_fp32.onnx --meta weights/model_fp32.json \
  --manifest outputs/edge/cpp_manifest.csv --out outputs/edge/cpp_fp32.csv
python scripts/compare_edge_parity.py --dir outputs/edge

# tests
pytest -q                      # everything available in your environment
make test-api                  # API + regression tests only
cd web && npm run typecheck && npm run build
```

The legacy Streamlit demo remains available: `pip install -r requirements-demo.txt && streamlit run app/Home.py` (see [README_demo.md](README_demo.md)).

## O. Repository structure

```
src/wsipipe/        analysis engine: io/ tissue/ tiling/ qc/ stain/ data/ models/ train/ infer/ eval/ cli.py
src/patholens/      web API: server.py (routes), analysis.py (runs + events), slides.py (registry, tiles),
                    models.py (ONNX registry), results.py, stainlab.py
web/                React + TypeScript frontend (src/pages, src/components, src/styles), esbuild build
app/                legacy Streamlit demo + bundled sample slide (app/sample_data)
configs/            YAML configs for inference and training
scripts/            downloads, labels, training helpers, export, quantization, benchmarks, screenshots
cpp/                C++ ONNX Runtime inference app (CMake)
results/            read-only snapshot of real experiment artefacts used by the UI
tests/              pytest suite (engine, leakage, API, regressions, Streamlit AppTest)
docs/               architecture, pipeline, datasets, training, experiments, model card, API, deployment
assets/             stain reference image, README screenshots
notebooks/          CAMELYON16 training notebook (Kaggle/Colab)
```

## P. Testing and reproducibility

| Category | Files | What it checks |
|---|---|---|
| Engine units | `test_reader`, `test_tissue`, `test_tiler`, `test_qc`, `test_stain`, `test_infer_heatmap`, `test_config` | Coordinates, masks, QC math, stain numerics, heatmap placement |
| Data integrity | `test_labels`, `test_split_leakage`, `test_real_data_tools` | XML parsing, slide-level splits, no leakage |
| Training | `test_train_components` | Losses, augmentation, engine wiring |
| Regressions | `test_regressions` | Every bug fixed in the 2026-12 audit |
| API | `test_api` | Real pipeline on the bundled slide, honest skips, uploads, cancellation, security headers |
| Legacy UI | `test_app`, `test_app_services` | Streamlit AppTest on every page |

**Verified in the environment that produced this version** (Linux, Python 3.13, OpenSlide 4 native library, no PyTorch/Streamlit/Shapely/PyArrow available): 77 tests passed, 1 skipped; 7 test modules could not be imported for lack of those packages and 1 test needs PyArrow — these run in CI. The web bundle built and type-checked (against a minimal React type shim, as `@types/react` could not be installed), and every page was rendered and inspected with Playwright at 375, 768, 1024, 1440 and 1920 px with no console errors or horizontal overflow.

**Not verified here:** Docker builds (no Docker daemon), GitHub Actions (runs on push), real-model inference (weights are not in the repository).

Reproducibility: seed `42` in every config (patch sampling, splits, training, Macenko subsampling); exact slide split in `results/camelyon16_splits.csv`; training configuration embedded in `results/camelyon16_metrics.json`; original training hardware: Windows 11, NVIDIA GTX 1650 (4 GB), CUDA PyTorch 2.6. See [docs/experiments.md](docs/experiments.md).

## Q. Limitations

- **Small training set:** 12 slides; the model has seen 6 slides' worth of tumour examples.
- **Limited held-out evaluation:** 4 test slides give very wide confidence intervals.
- **Scanner and domain differences:** QC thresholds and the model were tuned on few scanners; JP2K-33003-1 (faint, 40×) passed QC only 40.7 % of the time in the survey.
- **Heuristic quality control:** never validated against hand-labelled patches; ink/fold rules are simple colour heuristics.
- **Stain normalization can fail** on patches with little stain (they are now left unchanged), and better colour consistency was never shown to improve accuracy.
- **Patch-resolution heatmaps** (≈ 128 µm squares), not segmentation.
- **Cross-centre generalisation was not measured.**
- **Benchmarks are hardware-dependent** and were measured on synthetic tiles with the smoke-test model.
- **Optional experiments not run:** attention MIL, U-Net, Grad-CAM, HistoQC comparison.
- **No clinical validation of any kind.**

Full list with evidence: [docs/limitations.md](docs/limitations.md).

## R. Future improvements

Not implemented — proposals only:

- Larger CAMELYON16 experiments using the official train/test split
- Cross-centre evaluation (train on one hospital, test on the other)
- Attention-based multiple-instance learning for slide-level prediction
- Grad-CAM explanations per patch
- U-Net segmentation for sub-patch localisation
- QC validated against hand-labelled patches; contrast-normalised focus metrics
- Batched, multi-threaded edge inference and on-device benchmarks
- Distributed processing of whole slides

## S. Responsible use

> **This project is a research and educational prototype. It is not a medical device, has not been clinically validated, and must not be used for diagnosis, triage, treatment decisions or patient care.**

The same disclaimer is shown in the application. Use public research images for demonstrations. Uploaded files stay on the server that runs the app (in a temporary folder) and are never sent to third parties; do not upload patient-identifiable data. The software has not been assessed against any medical privacy standard.

## T. License, acknowledgements and references

- **Software:** MIT License, see [LICENSE](LICENSE).
- **CAMELYON16:** CC0 1.0. Litjens G. et al., *1399 H&E-stained sentinel lymph node sections of breast cancer patients: the CAMELYON dataset*, GigaScience 7(6), 2018. Data from Radboud University Medical Center and University Medical Center Utrecht.
- **OpenSlide test data and library:** [openslide.org](https://openslide.org/) — Goode A. et al., *OpenSlide: A vendor-neutral software foundation for digital pathology*, J Pathol Inform 4:27, 2013. Sample slides keep their original terms.
- **Methods:** Reinhard E. et al., *Color transfer between images*, IEEE CG&A 2001 · Macenko M. et al., *A method for normalizing histology slides for quantitative analysis*, ISBI 2009 · He K. et al., *Deep residual learning for image recognition*, CVPR 2016 · Otsu N., *A threshold selection method from gray-level histograms*, IEEE TSMC 1979.
- **Libraries:** PyTorch, torchvision, timm, ONNX, ONNX Runtime, OpenCV, scikit-image, SciPy, NumPy, pandas, Shapely, Starlette, Uvicorn, sse-starlette, Pydantic, Streamlit, Plotly, React, TanStack Virtual, esbuild.
- **Author:** [@amankumar5345](https://github.com/amankumar5345).
