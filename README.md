# wsipipe — Mini WSI Analysis Pipeline

> **Research prototype. Not a medical device. Not validated for clinical use.**

Slide -> tissue mask -> tiles -> QC -> stain normalization -> patch classifier
-> heatmap -> metrics, with ONNX export and a C++ inference app.

Full documentation, real results and reproduction steps are added in Phase 9.
This README is intentionally incomplete until then.

## Quick start (development)

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
pip install -r requirements-dev.txt
pip install -e . --no-deps
python scripts/download_samples.py
python -m pytest
```

See `docs/decisions.md` for implementation choices and deviations from the
build guide.
