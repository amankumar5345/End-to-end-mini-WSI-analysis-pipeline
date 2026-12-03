# Pipeline reference

Defaults are in `configs/default.yaml`. Every value below was checked against the code.

## 1. Slide reading — `wsipipe.io.reader.SlideReader`

- Opens files with OpenSlide. Base resolution comes from `openslide.mpp-x`, or from `10 / objective-power` when mpp is missing. A slide with neither cannot be tiled at a known resolution: the API reports `missing_mpp`, and the CLI raises `SlideError`.
- `level_for_mpp(target)` picks the coarsest level whose downsample is ≤ `target / base_mpp × 1.05`.
- `read_region(x, y, w, h, level)` takes level-0 coordinates and a size in level pixels, converts RGBA to RGB, and pads with white outside the slide.
- `thumbnail(max_px)` uses the smallest sufficient level, decoded in blocks when it exceeds 16.7 MP.

## 2. Tissue detection — `wsipipe.tissue.detect`

Input: thumbnail ≤ `io.mask_max_px` (1024). Steps:

1. RGB → HSV. Signal = saturation (default), inverted value, or max of both.
2. If max saturation < `sat_min` (8), the slide is blank → empty mask.
3. Otsu threshold, or `manual_threshold`.
4. Elliptical close then open with `morph_kernel` (7) → fill holes → drop components < `min_object_px` (200).
5. If the tissue fraction is below `min_tissue_fraction` (0.5 %), the mask is cleared.

The mask maps to level 0 by per-axis `scale_x/scale_y`.

## 3. Patch extraction — `wsipipe.tiling`

- Target resolution `io.target_mpp` = 0.5 µm/px (≈ 20×), `tile_size_px` = 256, `stride_px` = 0 (no overlap).
- `read_size_for`: if the chosen level's mpp is more than 10 % finer than the target, patches are read at `256 × target/level_mpp` px and resized to 256 (INTER_AREA). Within 10 %, the native level is used unchanged; this covers Aperio 0.499 and CAMELYON16 level 1 at 0.486.
- A patch is kept when its tissue-mask coverage is ≥ `tissue_threshold` (0.5).
- Manifest columns: `tile_id, slide_id, x, y, level, size, read_size, mpp, tissue_fraction`. `mpp` is the effective resolution of the stored 256 px patch. The footprint at level 0 is `read_size × level_downsample`.
- Caps (`tiling.max_tiles`, the web app's patch limit) take a seeded uniform random sample in raster order. The web app reports `available` versus `sampled`.
- `read_tile(reader, row)` is the only function that turns a row into pixels.

## 4. Quality control — `wsipipe.qc.metrics`

| Metric | Computation | Reject if | Default |
|---|---|---|---|
| `lap_var` | variance of the grey Laplacian | < `lap_var_min` | 100 |
| `tenengrad` | mean of Sobel gx² + gy² | < `tenengrad_min` | 100 |
| `fft_hf_ratio` | spectral energy above 0.15 cycles/px ÷ total | < `fft_hf_ratio_min` | 0.005 |
| `gray_std` | grey-level standard deviation | < `gray_std_min` | 10 |
| `ink_fraction` | HSV blue, green or black pixels | > `max_ink_fraction` | 0.05 |
| `fold_fraction` | pixels with V < 90 and S > 90 | > `max_fold_fraction` | 0.30 |
| tissue | mask coverage | < `min_tissue_fraction` | 0.5 |

These are heuristics set from the 5th and 95th percentiles on sample slides. They were never validated against hand labels. Tenengrad and `gray_std` depend on contrast, so faint slides can fail even when they are in focus (see `docs/limitations.md`).

## 5. Stain normalization — `wsipipe.stain`

- **Reinhard**: per-channel LAB mean and std are matched to the reference.
- **Macenko**: OD = −log10((I+1)/255). Pixels with OD > β (0.15) in all channels are kept. Eigenvectors are oriented to positive OD. Stain angles are taken at the α (1 %) and 99 % percentiles. Concentrations are found by least squares and scaled to the reference's 99th percentile.
- Reference: `assets/stain_reference.png`, fitted once per run.
- **Fallback**: patches whose stained-pixel count (max-channel OD > 0.15) is below max(64 px, 1 %) are returned unchanged and counted.

## 6. Inference — `src/patholens/models.py` (web) and `wsipipe.infer` (CLI)

- Preprocessing: RGB, INTER_AREA resize to 224, divide by 255, ImageNet mean/std, CHW. This matches `scripts/export_onnx.py`, `scripts/benchmark_edge.py` and `cpp/src/main.cpp`.
- Output: softmax of 2 logits, class index 1 = tumour (class names in the model JSON).
- TTA: mean over identity, horizontal flip, vertical flip and both flips. This is the protocol behind the reported metrics. It is on by default in the web app and can be turned off.
- Threshold: 0.505 for the real model. It was F1-optimal on the validation slides and is read from `results/camelyon16_metrics.json`. Other models use 0.5, and the UI says so.
- The CLI (`python -m wsipipe run`) uses the PyTorch checkpoint, a single view and `inference.threshold` from the config (0.5).

## 7. Heatmap

One value per scored patch, rasterised over its exact level-0 footprint and displayed with viridis. QC-rejected patches are hatched, unscored patches are outlined, and tissue outside the analysed sample is tinted. Background stays uncoloured. The map has patch resolution (256 px at 0.5 µm ≈ 128 µm).
