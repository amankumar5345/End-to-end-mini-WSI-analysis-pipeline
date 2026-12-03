# Reproducing the CAMELYON16 model

Training happens once, offline. Analysing a slide in the app never trains anything.

## Requirements

- A GPU is recommended. The reported run used an NVIDIA GTX 1650 (4 GB) with CUDA PyTorch 2.6 (`requirements-cuda.txt`). The CPU works, but slowly.
- About 10 GB of disk for the 12-slide subset.
- `pip install -r requirements-dev.txt && pip install -e . --no-deps`

## Steps

```bash
# 1. Download a balanced subset from the public CC0 AWS mirror (lists first; asks before > 2 GB)
python scripts/download_camelyon_subset.py --help

# 2. Labels: tissue mask -> tiles -> XML polygon coverage -> slide-level split.
#    --split-file reuses the exact split behind the reported results.
python scripts/extract_camelyon_labels.py \
  --training-dir data/raw/camelyon16/training --out data/processed/camelyon16 \
  --max-tiles-per-slide 800 --val-fraction 0.2 --test-fraction 0.3 \
  --min-tissue-fraction 0.0005 --min-object-px 50 \
  --split-file results/camelyon16_splits.csv

# 3. Train (seed 42, ResNet18 ImageNet init, Macenko, class-weighted CE, AMP, cosine, early stop)
python -m wsipipe.train --config configs/train_camelyon_local.yaml

# 4. Evaluate with 4-view TTA; threshold chosen on validation F1, then applied to test
python scripts/evaluate_checkpoint_tta.py --config configs/train_camelyon_local.yaml \
  --weights weights/camelyon16/best.pt --out weights/camelyon16

# 5. Slide-level metrics and bootstrap
python scripts/evaluate_slide_level.py --predictions weights/camelyon16/test_predictions.csv \
  --splits data/processed/camelyon16/splits.csv --out weights/camelyon16/slide_metrics.json

# 6. Export for the app (writes model_fp32.json with sha256, provenance, source checkpoint)
python scripts/export_onnx.py --weights weights/camelyon16/best.pt --out weights/model_fp32.onnx
python scripts/quantize_onnx.py --onnx weights/model_fp32.onnx --out weights/model_int8.onnx \
  --slide data/raw/camelyon16/training/tumor/tumor_082.tif --limit 300   # a TRAINING slide

# 7. Refresh the read-only snapshot the UI uses (keep provenance labels accurate)
python scripts/promote_evaluation.py --help
```

## Safeguards built into these steps

| Risk | Safeguard |
|---|---|
| Patches of one slide in two splits | `split_slides` assigns whole slides; `attach_split`/`validate_tile_splits` and `fit()` assert it; `tests/test_split_leakage.py` |
| Test set used for selection | Best epoch by **validation** AUC; threshold by **validation** F1; the test set is evaluated once |
| Calibration leakage into evaluation | The deployed INT8 model was calibrated on `tumor_075`, which is a **test** slide. No INT8 metric on real test data was ever reported, and FP32 test metrics are unaffected, but INT8 test-set numbers from that file would be biased. The commands above now calibrate on a training slide (`tumor_082`), and `quantize_onnx.py` defaults to `--split train` |
| Stain reference from held-out data | `assets/stain_reference.png` was built from a public OpenSlide sample, not from CAMELYON16 |
| Train/inference preprocessing mismatch | Same Macenko reference and ImageNet mean/std; the ONNX JSON records input size, mean, std, colour order and resize; parity is checked on export |
| Untraceable checkpoints | Checkpoints embed the full config and provenance; ONNX JSON records the source checkpoint and SHA-256 |

## Getting the model into the app

The web app looks for `weights/model_fp32.onnx` + `weights/model_fp32.json` and, optionally, the INT8 pair. Only a model whose JSON says `"provenance": "camelyon16"` is selected automatically. If the JSON contains `sha256`, the file must match it, or the model is disabled. Press **Re-scan weights/** on the *Model Inference* page after copying files.

The trained weights are not distributed with the repository (`weights/` is gitignored).
