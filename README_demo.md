# Running the interactive apps

There are two interfaces over the same `wsipipe` engine.

| | PathoLens web app (recommended) | Legacy Streamlit demo |
|---|---|---|
| Code | `web/` (React + TypeScript) + `src/patholens/` (Starlette API) | `app/` |
| Start | `python -m patholens` → http://127.0.0.1:8000 | `streamlit run app/Home.py` → http://localhost:8501 |
| Docker | `docker compose up --build` (`Dockerfile.web`) | `Dockerfile.app` |
| Viewer | Streaming canvas viewer with aligned overlays | Plotly thumbnail zoom |
| Progress | Live server-sent stage events | Polling fragment |

> **Research prototype. Not a medical device. Not clinically validated.**
> Inference uses the 12-slide CAMELYON16 checkpoint when it is installed in `weights/`. The synthetic smoke checkpoint is never used in its place.

## PathoLens web app

```bash
pip install -r requirements-demo.txt
pip install -e . --no-deps
cd web && npm install && npm run build && cd ..
python -m patholens            # --host 0.0.0.0 --port 8000 to expose on a network (adds no auth)
```

Pages: Overview · New Analysis · Slide Explorer · Analysis Results · Tissue Detection · Patch Extraction · Quality Control · Stain Normalization · Model Inference · Probability Heatmap · Model Performance · Edge Benchmark · Dataset Explorer · Pipeline Documentation · Settings.

The API reference is in [docs/api.md](docs/api.md); configuration variables are in the same file. Tests: `pytest tests/test_api.py tests/test_regressions.py`.

## Required and optional files

* `app/sample_data/CMU-1-Small-Region.svs`: bundled 1.8 MB public sample, always available.
* `weights/model_fp32.onnx` + `weights/model_fp32.json`: optional real model (≈ 43 MB). Without it, every preprocessing page works and inference is skipped with an explanation.
* `weights/model_int8.onnx` + `.json`: optional INT8 model.
* `results/`: real result files used by the performance, benchmark and dataset pages.

The apps never download models. See [docs/model-training.md](docs/model-training.md) to produce the files.

## Legacy Streamlit demo

```bash
pip install -r requirements-demo.txt
streamlit run app/Home.py
```

The Streamlit pages are unchanged apart from the shared engine fixes (patch resampling, QC sampling, stain fallback). Its AppTest suite is `tests/test_app.py` and `tests/test_app_services.py` (`make test-app`). These tests were not run in the environment that produced the 2026-12 redesign, because Streamlit could not be installed there; CI runs them.

## Data, limits and privacy

* Uploads are streamed to a temporary directory under a sanitised, hash-prefixed name and validated by OpenSlide or PIL. They are never executed or sent elsewhere. Upload limit: 2048 MB in the web app (`PATHOLENS_MAX_UPLOAD_MB`), 200 MB in Streamlit.
* CPU-only ONNX Runtime; no network calls at inference.
* Patch cap: 400 by default in the web app (up to 3,000). The UI states the sample size whenever the cap applies.
* Do not upload patient-identifiable data. The software has not been assessed against any medical privacy standard.

## Hosting

See [docs/deployment.md](docs/deployment.md) for Docker, resource needs and hosting limits. No public deployment exists.
