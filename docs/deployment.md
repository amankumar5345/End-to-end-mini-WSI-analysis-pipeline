# Deployment

| Option | Command | Verified? |
|---|---|---|
| Local web app | `python -m patholens` after building `web/` | Yes: run and exercised with Playwright (Linux, Python 3.13) |
| Docker Compose (web app) | `docker compose up --build` | Not run here (no Docker daemon); CI builds the image and health-checks it |
| Docker web image | `docker build -f Dockerfile.web -t patholens .` | As above |
| Docker CLI image | `docker build -t wsipipe:cpu .` | CI only |
| Legacy Streamlit image | `docker build -f Dockerfile.app -t wsipipe-demo .` | CI only. The previous CI failure (`COPY docs` excluded by `.dockerignore`) is fixed |

## Local development

```bash
pip install -r requirements-demo.txt && pip install -e . --no-deps
cd web && npm install && npm run dev        # esbuild watch -> web/dist
python -m patholens --port 8000             # in another terminal; reload the page after edits
```

## Docker Compose

```bash
docker compose up --build
```

- Port 8000. The container runs as a non-root user and has a health check on `/api/health`.
- `./weights` is mounted read-only. Put `model_fp32.onnx` and its `.json` there to enable inference.
- `./data/raw/openslide-sample` is mounted read-only for extra sample slides.
- Run outputs are kept in the `patholens-outputs` volume.
- The image contains no datasets and no model weights. The bundled 1.8 MB sample is the only slide.

## Lightweight research demo (no GPU, no dataset)

`Dockerfile.web` needs about 1 CPU and 1 GB RAM for the bundled sample, and has no PyTorch. Any container host that runs a Docker image and exposes one port can serve it, for example a Hugging Face Docker Space or a small VM.

Before hosting it publicly:

| Constraint | Detail |
|---|---|
| Memory | ≈ 300–600 MB for the small sample. Large slides need more for thumbnails and tile caches (bounded by LRU). |
| CPU | Analyses run on one worker thread. Inference with TTA costs about 4 × model time per patch. |
| Storage | Uploads go to `PATHOLENS_UPLOAD_DIR` (temporary). Sample slides cost 1.8 MB, or ≈ 957 MB for all six. |
| Upload limit | `PATHOLENS_MAX_UPLOAD_MB` (default 2048). Reverse proxies often impose a smaller limit. |
| Execution time | 400 patches take seconds without a model and longer with TTA inference. The cap is `PATHOLENS_MAX_TILES_LIMIT`. |
| Model size | About 43 MB FP32 and about 11 MB INT8. Mount the files or download them in a startup step you control. The app never downloads models. |
| Security | There is no authentication. Put an authenticating reverse proxy in front of any public deployment, and do not accept patient data. |

No public deployment exists for this project.
