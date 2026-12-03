# Limitations

None of these have been removed to make the project look better. Each item says what evidence supports it.

## Data and evaluation

- **Small training set.** 12 of about 400 CAMELYON16 slides were used: 6 for training, 2 for validation, 4 for testing. There were 541 tumour patches in training.
- **Limited held-out evaluation.** Four test slides (2,498 patches, 157 tumour). The slide-bootstrap 95 % interval for tile F1 is 0.00–0.75. Slide-level AUC on four slides can only take a few values: 1.0 with max-pooling and 0.75 with mean-pooling.
- **Not the official benchmark.** The split was content-stratified, not the official CAMELYON16 train/test split. Results are not comparable to published CAMELYON16 numbers.
- **Coarse labels.** A patch is tumour if ≥ 50 % lies inside an annotation and normal if it has 0 % overlap. Patches in between are dropped, so borderline cases are never evaluated.
- **Cross-centre generalisation was not measured.** Training and test slides come from the same two centres. No external cohort was used.
- **INT8 calibration used a test slide** (`tumor_075`). No INT8 test metric was reported, but the INT8 model must not be evaluated on that test set. Calibration patches were also not stain-normalised, while inference patches are.

## Image processing

- **Heuristic quality control.** Thresholds came from percentiles on a few sample slides and were never checked against hand-labelled patches. QC precision and recall are unknown.
- **Scanner dependence.** In the survey, JP2K-33003-1 (faint, 40×) passed QC only 40.7 % of the time, against 89–99.7 % for the other slides. Two causes were identified. The first, a magnification bug, is now fixed but was not re-measured. The second is that Tenengrad and grey-level std depend on contrast. That limitation remains. See `docs/failure-analysis.md`.
- **Ink and fold detectors** are simple HSV rules. Ink false positives on dark purple nuclei were reduced but not eliminated.
- **Stain normalization can fail** on patches with little stain. These patches are now returned unchanged and counted. Better colour consistency (Reinhard sd(mean a*) 10.6 → 0.8) was never shown to improve accuracy.
- **Plain images** (PNG/JPEG) carry no scale, so 0.5 µm/px is assumed.
- **No truly blank scanner slide was available.** Blank handling is tested with synthetic white images.

## Model output

- **Patch-resolution heatmaps.** One value per 256 px patch (≈ 128 µm). There is no pixel-level segmentation.
- **Domain shift.** The model saw only H&E lymph-node tissue from CAMELYON16. Scores on the OpenSlide samples, or on other organs and scanners, have no validated meaning.
- **No calibration study.** Probabilities are softmax outputs, not calibrated risks.
- **Sampling.** The web app analyses at most 400 patches by default (3,000 maximum) and says so whenever it samples. Use the CLI for whole slides.

## Performance figures

- Latency was measured on one Windows laptop CPU (Python) and WSL2 (C++), with the synthetic smoke model, on synthetic tiles, at batch size 1. INT8 speed-up was 1.18× (Python) and 1.29× (C++). These numbers do not transfer to other hardware.
- PyTorch latency was not measured.

## Engineering

- The web server has no authentication and binds to localhost by default.
- One analysis runs at a time. Results live in memory (6 runs) plus summaries on disk.
- Docker images and the GitHub Actions workflow were not executed in the environment that produced the 2026-12 redesign.

## Not implemented

Attention-based MIL, Grad-CAM, U-Net segmentation, HistoQC comparison, hand-labelled QC validation and full-dataset training. None of them was implemented.

## Clinical

There is no clinical validation, no regulatory clearance and no prospective study. **Not a medical device. Not for diagnosis, triage, treatment decisions or patient care.**
