# Troubleshooting

| Symptom | Likely cause | Fix |
|---|---|---|
| Browser shows "PathoLens API is running … frontend has not been built" | `web/dist` is missing | `cd web && npm install && npm run build`, then reload |
| Top bar shows **API offline** | Server stopped or wrong port | Start `python -m patholens` and open the URL it prints |
| `OpenSlide is not installed` (503) | Native library missing | Linux `sudo apt-get install libopenslide0`; macOS `brew install openslide`; Windows `pip install openslide-bin` |
| `This file could not be read as a slide` (422) | Corrupted or truncated download, or a format your OpenSlide build lacks | Re-download (`scripts/download_samples.py` resumes), or try an `.svs` |
| `Unsupported file type` (415) | Extension is not in the supported list | Use `.svs .tif .tiff .ndpi .mrxs .scn .bif .vms .vmu .png .jpg .jpeg` |
| `File too large` (413) | Above `PATHOLENS_MAX_UPLOAD_MB` | Raise the variable, or copy the file into `data/raw/openslide-sample/` and open it as a sample |
| `Sample not downloaded` | Only the 1.8 MB sample is bundled | `python scripts/download_samples.py --only CMU-1.svs` |
| `Slide resolution unknown` | No mpp and no objective power in the metadata | Use a slide with scanner metadata. Plain PNG/JPEG get 0.5 µm/px assumed |
| Inference stage **skipped**: "No real CAMELYON16 model found" | `weights/model_fp32.onnx` + `.json` are absent, or the JSON provenance is not `camelyon16` | See `docs/model-training.md`, then press **Re-scan weights/** |
| Model listed as unavailable: SHA-256 mismatch | The ONNX file differs from the hash in its JSON | Re-export, or restore the matching file |
| `An analysis is already running for this slide` (409) | Duplicate run prevented | Wait, or press **Cancel analysis** |
| "No tissue detected" | Blank or very faint slide | On *Tissue Detection* try channel **Max** or a lower manual threshold, then **Apply & re-run** |
| Very low QC pass rate on one scanner | Contrast-dependent heuristics (see limitations) | Inspect the rejected patches and histograms. Use **Explore thresholds** to understand the effect; do not loosen defaults blindly |
| `Not enough memory` | Very large slide or patch limit | Lower the patch limit; close other runs |
| Viewer tiles load slowly on huge slides | First access decodes pyramid regions | Tiles are cached after first view; JPEG 2000 slides are slower to decode |
| `npm run typecheck` fails after upgrading React | Type changes in `@types/react` | Pin the versions in `web/package.json` |
| Windows: `make` not found | Not preinstalled | Run the commands from the Makefile directly, or install GNU make |
| Tests skip with "sample slide unavailable" | `data/raw/openslide-sample/CMU-1-Small-Region.svs` missing | `python scripts/download_samples.py --only CMU-1-Small-Region.svs` (the API tests use the bundled copy) |

Server logs (`python -m patholens --log-level debug`) contain full tracebacks. The browser only sees the friendly message and a log reference.
