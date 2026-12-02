# wsipipe interactive demo

A multi-page Streamlit product tour over the real `wsipipe` pipeline. The app
calls the package modules and the exported ONNX session directly; there are no
mock predictions.

> **Research prototype. Not a medical device. Not clinically validated.**
> The demo now uses a **real 12-slide CAMELYON16 checkpoint**; it is a small
> research model, not a clinical tool. The synthetic smoke checkpoint remains
> only as a code-path test.

## What you can do

| Page | What it shows |
|---|---|
| Home | Source selection, pipeline diagram, one-click full run, stage timings, summary KPIs |
| Slide explorer | Real OpenSlide metadata, pyramid levels, Plotly zoom/pan thumbnail, level-aware region extraction |
| Tissue detection | Live Otsu/manual threshold, saturation/value channels, morphology, mask download |
| Quality control | Cached tile metrics, instant threshold sliders, QC heatmap, rejection counts, histograms, real blur sweep |
| Stain normalization | Reinhard/Macenko before/after, fixed or slide reference, LAB stats, RGB histograms, HED channels |
| Prediction heatmap | FP32/INT8 ONNX selection, cancellable background inference, probability/binary maps, downloads |
| Tile inspector | Filter/sort/paginate real tiles, per-tile QC and probability, ad-hoc uploaded-tile scoring |
| Benchmarks & results | Read-only render of `results/`; missing files show NOT RUN |
| About & method | Algorithms, datasets, model card, limitations, failure analysis |

## Local run

```powershell
cd wsi-pipeline
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements-demo.txt
streamlit run app/Home.py
```

Linux/macOS uses `.venv/bin/activate` and the same `streamlit run`.

The app also runs from a source checkout without installing `wsipipe`: each page
adds `src/` to `sys.path`. `make app` does the same thing.

### Required files

* `app/sample_data/CMU-1-Small-Region.svs` — bundled 1.8 MB public sample.
* `weights/model_fp32.onnx` + `weights/model_fp32.json` — FP32 model.
* `weights/model_int8.onnx` + `weights/model_int8.json` — optional INT8 model.
* `results/` — real result files used by the Benchmarks page.

If the model files are absent, the UI shows the exact paths and disables
inference while preprocessing pages keep working. To regenerate the weights:

```bash
python scripts/export_onnx.py --weights weights/smoke/best.pt --out weights/model_fp32.onnx
python scripts/quantize_onnx.py --onnx weights/model_fp32.onnx \
  --out weights/model_int8.onnx --limit 300
```

> The demo checkpoint was trained on 12 CAMELYON16 slides (4 held-out slides).
> Its metrics are real but do not generalise to the full dataset or to clinical
> practice.

## Tests

```bash
python -m pytest tests/test_app.py tests/test_app_services.py -q
make test-app
```

`tests/test_app.py` uses `streamlit.testing.v1.AppTest` to load every page both
with the bundled slide and with no slide (empty states), plus an end-to-end Home
run when the ONNX model is present. Service tests use synthetic images only,
except one real ONNX smoke inference guarded by the model file.

## Docker

`Dockerfile.app` builds the demo with system OpenSlide, no torch, and ONNX
Runtime CPU only. Weights are mounted, not baked in.

```bash
docker build -f Dockerfile.app -t wsipipe-demo .
docker run --rm -p 8501:8501 \
  -v "$(pwd)/weights:/app/weights:ro" \
  wsipipe-demo
# open http://localhost:8501
```

On Windows PowerShell use `${PWD}/weights:/app/weights:ro`.

**Status in this repository: Docker build/run is NOT RUN.** Docker Desktop on
the development machine is missing its Windows service and needs an
administrator repair. The Dockerfile is provided for a working daemon or CI.

## Deploy

### Streamlit Community Cloud

1. Push the repo to GitHub (the app lives in `app/`).
2. Create an app with **main file path** `app/Home.py`.
3. Python 3.11 is fine. `packages.txt` installs `libopenslide0`.
4. Add `weights/model_fp32.onnx` and `weights/model_fp32.json` to the repo if
   they fit (≈43 MB) or host them as a GitHub release and commit/download them
   in a startup step you control. Git LFS is an option; verify the platform
   checks out LFS pointers before assuming it works.
5. Streamlit Cloud has a 1 GB memory limit. The demo caps tiles at 400 by
   default; keep it low on the free tier.

### Hugging Face Spaces

Use the **Docker** SDK and point the Space at this repository/Dockerfile:

```bash
# in a Space repo with Dockerfile.app as Dockerfile
docker build -t wsipipe-demo .
```

Add the weights to the Space repository (or download them at container start
from your own release URL). The Space container has no GPU requirement.

### Where the weights live

The app never downloads models silently. Put them at:

```
weights/model_fp32.onnx
weights/model_fp32.json
weights/model_int8.onnx      # optional
weights/model_int8.json
```

The `weights/` directory is gitignored in this repository because the files are
derived artefacts. For a public deployment, either commit them (≈53 MB total,
Git LFS recommended) or fetch them from a release asset in a controlled startup
step. If neither is done, the app remains fully usable for preprocessing and
shows a clear missing-model state on inference pages.

## Data, limits and privacy

* Bundled sample: `app/sample_data/CMU-1-Small-Region.svs`, 1.8 MB, from the
  public OpenSlide test-data mirror. See `app/sample_data/README.md`.
* Total bundled sample data is < 50 MB.
* Uploads: max 200 MB (Streamlit server limit), validated with OpenSlide/OpenCV,
  written to a per-session temp directory, and deleted when the session ends or
  the slide is replaced. Uploaded content is never executed.
* Tile uploads: PNG/JPEG, max 10 MB each, max 20 per batch.
* CPU-only; ONNX Runtime `CPUExecutionProvider`; no network calls at inference.
* Tile cap: 400 by default (adjustable to 100–800 on Home). The app states when
  the cap applies.

## What is disabled / not run

* Full CAMELYON16 399-slide training: not run. A real 12-slide subset is
  trained and the Benchmarks page shows its metrics.
* Grad-CAM: not implemented; the Tile inspector explicitly hides it rather than
  faking an explanation.
* Docker execution in this checkout: not run (missing Docker service).
* Hand-labelled QC validation: not run.

## Files

```
app/
  Home.py                 # entrypoint, navigation, landing page
  pages/                  # 1..8 stage pages
  components/             # theme, layout, charts, diagram
  services/               # slides, tissue, QC, stain, inference, jobs, results, cache
  state.py                # typed session-state helpers
  styles.css
.streamlit/config.toml    # theme, upload limit, headless server
requirements-demo.txt
packages.txt
Dockerfile.app
```
