# What failed and why

This page records real failures encountered while building the pipeline and
how they were diagnosed. It is intentionally specific; it is also the most
useful page for anyone extending the code.

## 1. Macenko produced black-and-white speckle

**Symptom.** `wsipipe stain-compare` produced a plausible Reinhard panel but a
Macenko panel that looked like salt-and-pepper noise with flat purple patches.

**Diagnosis.** The two recovered "stain vectors" were almost identical:

```
[[0.491 0.487]
 [0.784 0.786]
 [0.380 0.381]]
```

In `_stain_matrix`, the optical-density points were projected onto the top two
PCA eigenvectors and the polar angle was taken with `atan2`. Eigenvector signs
from `np.linalg.eigh` are arbitrary; with this tile, the first projection was
negative for almost every pixel, so angles clustered around ±π. The 1st and
99th percentiles straddled the `atan2` branch cut (`-3.139` and `+3.139`), which
are almost the **same direction**, so both recovered vectors collapsed together.
The resulting pseudo-inverse amplified noise.

**Fix.** Orient each eigenvector so its components sum positive before
projecting. Angles then live around 0 instead of ±π. The recovered vectors
became the plausible H/E pair below and the panels were stable:

```
[[0.684 0.318]
 [0.637 0.866]
 [0.354 0.385]]
```

**Test.** `tests/test_stain.py::test_macenko_identity_on_reference` and
`test_macenko_is_stable_when_reapplied`.

## 2. Macenko overflow warning

`10.0 ** (-od) * 255 - 1` overflowed for tiles with negative concentrations.
Optical density is physically bounded by the 8-bit range (0–2.408). The inverse
now clips OD to `[-0.01, 2.5]` before exponentiation. The small negative lower
bound preserves white (255), which has OD ≈ −0.0017.

## 3. Tissue panel picked a blank region (found via suspicious statistics)

**Symptom.** The stain figure showed a blank white CMU-1 panel, and the LAB
statistics for that slide were `a=0.01, b=0.06` (pure white).

**Diagnosis.** In `_tissue_panel` the target resolution was written as

```python
max(2.0, reader.base_mpp or 0.5) * 4
```

which multiplies 2.0 by 4, requesting an 8 µm/px overview instead of ~2 µm/px.
The coarse grid then used 8192-pixel steps, missed all tissue, and selected a
region whose mask fraction was only 0.535 (mask/thumbnail aliasing). The panel
was white.

**Fix.** `panel_mpp = max(2.0, (base_mpp or 0.5) * 4.0)`. Re-running gave the
real CMU-1 panel and LAB `a=31.5`.

**Lesson.** The failure was caught by looking at the colour statistics, not by
the code raising an exception. Checking derived numbers is part of testing.

## 4. Pandas 3 returns read-only NumPy arrays

`np.random.default_rng(...).shuffle(idx)` raised `ValueError: array is
read-only` because `Series.to_numpy()` returns a read-only view in pandas 3.
Fixed with `.to_numpy().copy()` in `split_slides`. The leakage tests exercise
this path.

## 5. Blank slides and compression noise

Otsu on an all-white slide with JPEG noise can produce speckle. Two guards were
added: an early `max(saturation) < sat_min` return of an empty mask, and a
minimum tissue/object area. Unit tests cover pure white and near-white noise.

## 6. QC false positives on normal nuclei

The first ink rule (blue hue 90–140, saturation > 70) labelled 72.7% of real
tissue tiles as "ink": haematoxylin nuclei are violet (hue ≈ 138–160) and fell
inside the blue range. The blue range was narrowed to 90–125 with saturation
> 120, and the fold threshold was calibrated from the observed distribution.
Ink on the sample slides is now 0%. This is a heuristic fix; it is **not** a
validated detector, and the sample slides contain no real pen marks to test
against.

## 7. Slide downloads stalled or truncated

`curl` on Windows failed with `CRYPT_E_REVOCATION_OFFLINE`; `--ssl-no-revoke`
fixed that. The CMU mirror then repeatedly closed connections mid-file
(`curl: (56)` / `(18)`). `scripts/download_samples.py` retries and resumes with
HTTP Range requests. Several large files still needed multiple attempts; two
(JP2K-33003-2, CMU-1-JP2K-33005) were not completed in time, so the survey uses
six readable slides rather than the guide's ten. Zeiss `.zvi` from the test set
is not readable by this OpenSlide build and was skipped.

## 8. ONNX Runtime C++ "Schema error ... already registered"

Running the C++ app with Ubuntu's ONNX Runtime 1.23 prints many duplicate
schema-registration messages from ONNX before inference. It is noisy but
harmless: the app processed all 32 tiles, and FP32/INT8 parity with Python was
4.8e-7 / 4.6e-7. The messages are suppressed with `2>/dev/null` in the recorded
commands; they are not an inference failure.

## 9. ONNX export API deprecation

PyTorch 2.12 warns that the legacy TorchScript ONNX exporter is deprecated. The
legacy path was kept because it produced a verified model (parity 1.9e-6)
without adding `onnxscript`. A future migration to `dynamo=True` should re-run
`scripts/export_onnx.py` and the C++ parity check.

## 10. C++/Docker toolchain

The Windows machine has no MSVC, no CMake on PATH, an ancient MinGW 6.3, and
Docker Desktop is installed without its Windows service (`com.docker.service`),
which requires administrator repair. The C++ app was therefore built with
WSL2 Ubuntu (GCC 15.2, OpenCV 4.10, ORT 1.23) and run on /mnt/c paths. Docker
build/run remains **NOT RUN**; the Dockerfile and CI are provided for an
environment with a working daemon.

## 11. Bootstrap with two slides

The synthetic smoke test split has two slides. Resampling two slides sometimes
yields a single-class sample; AUC is undefined for those replicates and the F1
CI spans [0, 1]. This is correctly reported, not hidden. A real CAMELYON16
split (dozens of slides) is required for meaningful CIs.

## 12. Heatmap colourbar on small thumbnails

Unit tests used a 100×100 thumbnail; the colourbar code computed a negative
`y0`, producing an empty slice and a broadcast error in `render_heatmap`. The
bar geometry is now clamped. This was a real test-discovered bug.

## What would be tested next

1. Hand-label ~300 tiles and report QC precision/recall/AUC; fit thresholds per
   scanner/magnification.
2. Real CAMELYON16 slide-level training and evaluation with the provided
   notebook, including cross-centre testing.
3. Compare downstream AUC with no normalization / Reinhard / Macenko on a second
   centre.
4. Full-slide inference throughput with tile caching, GPU, and INT8.
5. MIL and nuclei segmentation as separate, independently evaluated modules.

## 13. CAMELYON16 annotation groups were mapped backwards

When preparing real-data training, the official annotation files were inspected
instead of trusting the earlier assumption. `tumor_001.xml`, `tumor_002.xml`,
`tumor_111.xml` and `test_001.xml` all use `PartOfGroup="Tumor"` directly, and
the CAMELYON data description states that numeric groups `_0` and `_1` are
tumour while `_2` is cut-out/non-tumour.

The original parser treated `_2` as tumour and ignored direct `"Tumor"` parts,
which would have produced zero tumour labels on the real files. The parser now:

* recognises direct `Tumor`/`Tumour` parts,
* treats `_0`/`_1` as tumour and `_2` as exclusion,
* always honours Exclude/Normal group names,
* is unit-tested for all three cases and smoke-checked on the four official XML
  files (30, 2, 1 and 9 tumour polygons parsed respectively).

This bug was caught before any real training run, so no metric was affected.

---

# 2026-12 audit: confirmed bugs

Each bug below was reproduced, fixed and covered by a regression test in
`tests/test_regressions.py` unless stated otherwise.

## A. 40x slides tiled at the wrong magnification

**Symptom.** JP2K-33003-1 (0.2498 um/px, levels at downsample 1/4/16) and
Huron-1-40x (0.2 um/px) produced 256 px patches at 40x and 50x, not 20x. Each
patch covered a quarter (or less) of the intended tissue area, and the model and
QC thresholds saw a different scale than for 20x slides.

**Cause.** `level_for_mpp` correctly returned level 0 (no level near 0.5 um/px),
but `build_tiles` never resampled. The comment in `read_region_at_mpp` ("the
caller can resize") was never acted on.

**Fix.** `read_size` per tile plus `wsipipe.tiling.geometry.read_tile`, used by
QC, inference, datasets, scripts and both apps (decision D19).

**Relation to the JP2K QC failure.** This bug partly explains the 40.7 % pass
rate. The other part is real: Tenengrad (squared gradients) and grey-level
std scale with contrast, and this slide is very faint (LAB a* ≈ 4). The survey
was not re-run because the slide could not be downloaded in the audit
environment. Thresholds were not changed.

## B. QC cap biased to the top of the slide

`tiles.iloc[: cfg.qc.max_tiles]` kept the first rows in raster order. With
`tiling.max_tiles: 0` and `qc.max_tiles: 1500`, only the top band of a large
slide was QC'd and therefore scored. Fixed with a seeded uniform sample (D20).

## C. Stain normalization on background patches

A pure white patch became ≈ RGB(10, 1, 22) under Macenko. Fitted stain
vectors on glass are noise, and dividing by a ~1e-8 concentration percentile
explodes. Reinhard recoloured near-white noise to tissue pink. Fixed with a
stained-pixel guard (D21).

## D. Physical area metric counted the downsample twice

`run.py` computed `scored_tissue_area_mm2` from `(size * downsample * mpp)^2`,
where `mpp` is already the level's mpp. For level-1 tiles (CAMELYON16) the area
was over-reported 4x. It is now `(size * mpp)^2`. The Streamlit
`SlideBundle.tile_area_um2` had the same formula and was fixed the same way.
No regression test: the CLI path needs PyTorch.

## E. Thumbnails decoded a whole level

`SlideReader.thumbnail` read the selected level in one `read_region`. For a
single-level slide that is the full-resolution image (gigabytes). Levels above
16.7 MP are now downsampled block by block.

## F. Docker demo image could not build (CI failure on `main`)

`Dockerfile.app` runs `COPY docs ./docs`, but `.dockerignore` excluded `docs`
("failed to calculate checksum ... /docs: not found" in the last Actions run).
`docs` is no longer ignored.

## G. Traceability gaps

- `quantize_onnx.py` copied the FP32 sidecar into the INT8 sidecar. Any future
  hash field would have been wrong. It now writes the INT8 file's own SHA-256.
- `results/onnx_parity.json` has no provenance. The README's 8.34e-7
  real-checkpoint parity has no artefact in the repository. Both facts are now
  stated in the docs and UI, and `export_onnx.py` records provenance in the
  parity file.
- The README had mojibake (`â€”`, `Ã—`) from a double UTF-8 encoding, and
  `.gitignore`/`README.md` started with a byte-order mark. Both are fixed.
- The `wsipipe.data.labels` docstring still said real CAMELYON16 XML had not been
  used for training. It is now updated.
