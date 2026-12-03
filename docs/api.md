# PathoLens HTTP API

Base URL: `http://127.0.0.1:8000` (`python -m patholens --host 127.0.0.1 --port 8000`).
All JSON. Errors always have this shape (no tracebacks are ever returned):

```json
{"error": {"code": "slide_unreadable", "title": "This file could not be read as a slide",
           "detail": "'x.svs' could not be opened (SlideError).",
           "hint": "The file may be corrupted ...", "retryable": false}}
```

## System

| Method | Path | Description |
|---|---|---|
| GET | `/api/health` | `{"status": "ok", "version": ...}` |
| GET | `/api/system` | Versions (Python, OpenSlide, ONNX Runtime), limits, supported formats, pipeline defaults from `configs/default.yaml` |
| GET | `/api/models` | ONNX models in `weights/`: availability, provenance, SHA-256 (+ match against sidecar `sha256`), input size, decision threshold and its source; `default` is a **real** (`provenance == camelyon16`) model or `null` |
| GET | `/api/results` | Parsed `results/` artefacts grouped by provenance (`camelyon16` real, `synthetic_smoke`, `edge` synthetic, `survey`, `qc_blur`) |
| GET | `/api/recent` | Live runs in memory and up to 5 summaries saved under `outputs/patholens/` |

## Slides

| Method | Path | Description |
|---|---|---|
| GET | `/api/samples` | The six OpenSlide samples with status `bundled` / `local` / `remote`, size, survey metadata and download command. Nothing is downloaded. |
| POST | `/api/samples/{name}/open` | Register a local sample; returns slide metadata. `404 sample_not_downloaded` if absent. |
| POST | `/api/slides/upload?filename=x.svs` | Raw request body is the file. Name sanitised, size limited (`PATHOLENS_MAX_UPLOAD_MB`), streamed to the upload directory, validated with OpenSlide/PIL. `415` unsupported type, `413` too large, `422` unreadable. |
| GET | `/api/slides` | Registered slides |
| GET / DELETE | `/api/slides/{sid}` | Metadata / remove (uploads are deleted from disk; `409` while an analysis runs) |
| GET | `/api/slides/{sid}/thumbnail.jpg?max=1024` | Overview JPEG (64–2048 px) |
| GET | `/api/slides/{sid}/tiles/{k}/{tx}/{ty}.jpg` | 512 px viewer tile at display level `k` (downsample 2^k) |

Slide metadata includes `width`, `height`, `mpp`, `mpp_assumed` (true for plain images), `objective_power`, `vendor`, native `levels` and the `viewer` pyramid.

## Analyses

`POST /api/analyses`

```json
{"slide_id": "…", "max_tiles": 400, "stain_method": "macenko",
 "model_key": null, "run_inference": true, "tta": true,
 "tissue": {"channel": "saturation", "threshold_mode": "otsu", "manual_threshold": 20,
            "morph_kernel": 7, "min_object_px": 200}}
```

- `model_key: null` means: use a real CAMELYON16 model if present, otherwise **skip inference** (a synthetic model is never chosen automatically).
- Returns `202` with a snapshot; `409 analysis_in_progress` if this slide already has a queued/running run; `422` for invalid parameters.

| Method | Path | Description |
|---|---|---|
| GET | `/api/analyses/{aid}` | Snapshot: `status`, 9 `stages` (`status`, `seconds`, `message`, `progress`, `metrics`), `notices`, `error`, `tiling`, `tissue`, `model`, `summary`, `thresholds` |
| GET | `/api/analyses/{aid}/events?after=-1` | SSE stream: `status`, `stage`, `progress`, `log`, `done` events with increasing `id` |
| POST | `/api/analyses/{aid}/cancel` | Cooperative cancel (checked every 8 QC tiles / 16 inference tiles) |
| GET | `/api/analyses/{aid}/tiles` | Every patch: coordinates, `size`, `read_size`, `level`, `mpp`, `tissue_fraction`, six QC metrics, `passed`, `reasons`, `prob` (null when not scored) |
| GET | `/api/analyses/{aid}/tiles/{index}.jpg` | The patch pixels exactly as the model reads them (before stain normalization) |
| GET | `/api/analyses/{aid}/images/{name}.png` | `tissue_thumbnail`, `tissue_mask`, `tissue_overlay`, `tissue_signal`, `heatmap` |
| POST | `/api/analyses/{aid}/qc/explore` | Body: QC thresholds. Re-applies them to stored metrics; returns pass flags/reasons/counts. Never changes the run. |
| GET | `/api/analyses/{aid}/stain/{index}` | Original, Reinhard and Macenko versions of one patch (data URLs), LAB stats/histograms, timings, fallback flags |
| GET | `/api/analyses/{aid}/export/patches.csv` | Per-patch CSV |
| GET | `/api/analyses/{aid}/export/summary.json` | Snapshot + disclaimer |

## Configuration (environment variables)

| Variable | Default | Meaning |
|---|---|---|
| `PATHOLENS_CONFIG` | `configs/default.yaml` | Pipeline configuration |
| `PATHOLENS_WEIGHTS_DIR` | `weights/` | Where `model_fp32.onnx` / `model_int8.onnx` (+ `.json`) live |
| `PATHOLENS_RESULTS_DIR` | `results/` | Saved experiment artefacts |
| `PATHOLENS_OUTPUT_DIR` | `outputs/patholens/` | Run summaries and CSVs |
| `PATHOLENS_UPLOAD_DIR` | system temp `/patholens-uploads` | Uploaded slides |
| `PATHOLENS_WEB_DIST` | `web/dist/` | Built frontend |
| `PATHOLENS_MAX_UPLOAD_MB` | `2048` | Upload limit |
| `PATHOLENS_MAX_TILES` / `_LIMIT` | `400` / `3000` | Default / maximum patches per run |
| `PATHOLENS_MAX_ANALYSES` | `6` | Finished runs kept in memory |
| `PATHOLENS_CORS_ORIGINS` | empty | Comma-separated origins; empty = same-origin only |

## Security notes

- Responses carry `Content-Security-Policy` (`default-src 'self'`, no inline or eval scripts), `X-Frame-Options: DENY`, `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`.
- CORS is off unless `PATHOLENS_CORS_ORIGINS` is set.
- Upload names are reduced to `[A-Za-z0-9._-]`, prefixed with a content hash, and checked to stay inside the upload directory. Uploaded content is never executed.
- Models are loaded only from the local `weights/` directory; nothing is downloaded. ONNX graphs are data, not pickles (no `torch.load` in the web path).
- The server binds to `127.0.0.1` by default. There is no authentication: do not expose it on a public network without a reverse proxy that adds it.
