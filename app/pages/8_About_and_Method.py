"""About the pipeline, methods, datasets, model card and limitations."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
ROOT = APP_DIR.parent
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import streamlit as st  # noqa: E402
from app import state  # noqa: E402
from app.components import layout  # noqa: E402
from app.services import results_service  # noqa: E402

state.init_state()
layout.page_header(
    "About and method",
    "What each stage does, which data were used, what the model is and is not, and the "
    "failure cases found while building the pipeline.",
    step=8,
)
layout.disclaimer()

tabs = st.tabs(["Pipeline", "Datasets", "Model card", "Limitations", "Links"])

with tabs[0]:
    st.markdown(
        "The app is a thin UI over the `wsipipe` package. No stage is mocked: every image "
        "and probability is computed from the selected slide and the real ONNX session."
    )
    stages = [
        (
            "1 · Slide reader",
            "OpenSlide reads metadata (MPP, objective, pyramid) and explicit regions only. "
            "Level 0 is never loaded whole. Plain image uploads use a single-level adapter "
            "with an explicit 0.5 µm/px assumption.",
        ),
        (
            "2 · Tissue detection",
            "A colour channel (saturation by default, or inverted value) is thresholded with "
            "Otsu or a manual value, then closed/opened and filtered by object size. "
            "Blank and near-white slides return an empty mask.",
        ),
        (
            "3 · Tiling",
            "A grid of 256 px tiles at 20× (0.5 µm/px) is mapped from the mask. Coordinates "
            "are stored in level-0 pixels with the pyramid level; pixels are read lazily. "
            "Tiles below 50% tissue are dropped by default.",
        ),
        (
            "4 · Quality control",
            "Variance of Laplacian, Tenengrad, FFT high-frequency ratio, HSV ink, a dark/saturated "
            "fold heuristic and grayscale contrast. Thresholds are heuristics calibrated on public "
            "sample slides, not a validated QC classifier.",
        ),
        (
            "5 · Stain normalization",
            "Reinhard matches LAB mean/std to a reference. Macenko estimates H/E stain vectors "
            "from optical density via SVD, then rescales concentrations to the reference maxima. "
            "The reference is fixed in assets/stain_reference.png for reproducibility.",
        ),
        (
            "6 · Patch classifier",
            "ResNet18 with an ImageNet backbone and a two-class head, exported to ONNX. Inference "
            "runs on QC-passed tiles with ONNX Runtime CPUExecutionProvider. The local demo model "
            "was trained on 12 real CAMELYON16 slides (8,309 tiles, slide-held-out test).",
        ),
        (
            "7 · Heatmap and reporting",
            "Tile probabilities are rasterised on the slide thumbnail, a decision threshold creates "
            "a binary map, and per-tile probabilities plus run metrics are downloadable as CSV/JSON.",
        ),
        (
            "8 · Edge path",
            "FP32 export is checked for PyTorch/ONNX parity; static INT8 quantization uses calibration "
            "tiles; a C++ ONNX Runtime/OpenCV app reproduces Python preprocessing and predictions.",
        ),
    ]
    for title, text in stages:
        with st.expander(title, icon=":material/arrow_forward:"):
            st.write(text)

with tabs[1]:
    st.markdown("**Real training data**")
    st.write(
        "The local demo model was trained on 12 real CAMELYON16 slides from the public CC0 AWS "
        "mirror: 6 normal and 6 tumour, 8,309 extracted tiles, split 6 train / 2 validation / "
        "4 test slides. The 20 tumour slides with non-exhaustive annotations were excluded."
    )
    st.markdown("**Local sample slides**")
    st.write(
        "Six readable public OpenSlide test slides (Aperio CMU-1/2/3, JP2K-33003-1, the "
        "1.8 MB CMU-1 small region, and a Huron 40× slide) are used for the non-CAMELYON demos. "
        "They contain no diagnostic labels and are not a clinically representative cohort."
    )
    st.markdown("**Synthetic data**")
    st.write(
        "The separate smoke run uses 360 generated texture tiles from 12 synthetic slide ids. "
        "It is labelled SYNTHETIC in every artefact and is never presented as model performance."
    )
    st.markdown("**Bundled sample licence**")
    st.write(
        "app/sample_data/CMU-1-Small-Region.svs comes from the OpenSlide public test-data mirror. "
        "It is 1.8 MB and included only to make the demo runnable; see app/sample_data/README.md."
    )

with tabs[2]:
    st.markdown("**Deployed CAMELYON16 checkpoint**")
    metrics = results_service.camelyon_metrics()
    rows = [
        {"Field": "Architecture", "Value": "ResNet18, 2-class head"},
        {"Field": "Input", "Value": "224×224 RGB, ImageNet mean/std"},
        {"Field": "Training data", "Value": "12 CAMELYON16 slides / 8,309 tiles"},
        {"Field": "Split", "Value": "6 train / 2 val / 4 test slides"},
        {"Field": "Provenance", "Value": "camelyon16"},
        {"Field": "Clinical validation", "Value": "None"},
    ]
    if metrics:
        test = metrics.get("test", {})
        rows.extend(
            [
                {"Field": "Test AUC", "Value": f"{test.get('auc', float('nan')):.4f}"},
                {"Field": "Test F1", "Value": f"{test.get('f1', float('nan')):.4f}"},
                {
                    "Field": "Test precision / recall",
                    "Value": f"{test.get('precision', float('nan')):.4f} / "
                    f"{test.get('recall', float('nan')):.4f}",
                },
                {"Field": "Test slides", "Value": "4 (2 normal / 2 tumour)"},
            ]
        )
    st.dataframe(rows, hide_index=True, width="stretch")
    st.warning(
        "This is a 12-slide research model with 4 held-out slides. The confidence intervals are "
        "wide and the model is not clinically validated.",
        icon=":material/warning:",
    )
    if metrics:
        st.caption(
            "Full model card: docs/model-card.md. Raw metrics: results/camelyon16_metrics.json "
            "and results/camelyon16_slide_metrics.json."
        )

with tabs[3]:
    st.markdown(
        "Known limitations, recorded from real runs:\n\n"
        "- The CAMELYON16 model was trained on only 12 slides; its 4-slide held-out test gives "
        "wide confidence intervals and is not clinical evidence.\n"
        "- QC thresholds transfer poorly across scanners: the faint 40× JP2K sample passes only "
        "40.7% of sampled tiles, versus 89–99.7% on the other Aperio slides.\n"
        "- Ink and fold detectors are simple HSV heuristics and have not been validated against "
        "hand labels. The sample slides contain no real pen marks.\n"
        "- Macenko can fail on tiles with little stain; downstream AUC effects are unmeasured.\n"
        "- Tile labels (in the real-data path) are coarse: ≥50% tumour coverage, ambiguous tiles dropped.\n"
        "- Heatmaps are 256 px tile-resolution; there is no sub-tile localization.\n"
        "- The demo caps tiles (default 400) and uses CPU inference only.\n"
        "- Six sample slides were surveyed, not the guide's ten; some downloads truncated."
    )
    failure_path = ROOT / "docs" / "failure-analysis.md"
    if failure_path.exists():
        with st.expander(
            "Failure analysis (docs/failure-analysis.md)", icon=":material/bug_report:"
        ):
            st.markdown(failure_path.read_text(encoding="utf-8"))
    else:
        st.caption("docs/failure-analysis.md is missing from this checkout.")

with tabs[4]:
    st.markdown(
        "- [OpenSlide test data](https://openslide.cs.cmu.edu/download/openslide-testdata/) — public "
        "sample slides used here.\n"
        "- [CAMELYON16](https://camelyon16.grand-challenge.org/Data/) — CC0; a 12-slide subset was "
        "used for the real training run (data not committed).\n"
        "- [OpenSlide documentation](https://openslide.org/) — reader and properties.\n"
        "- [ONNX Runtime](https://onnxruntime.ai/) — CPU inference, FP32/INT8.\n"
    )
    st.markdown("**Repository docs**")
    for relative in [
        "README.md",
        "README_demo.md",
        "docs/experiments.md",
        "docs/failure-analysis.md",
        "docs/model-card.md",
        "docs/decisions.md",
    ]:
        path = ROOT / relative
        st.caption(f"{relative} — {'present' if path.exists() else 'missing'}")
    st.markdown(
        "**GitHub:** "
        "[amankumar5345/End-to-end-mini-WSI-analysis-pipeline]"
        "(https://github.com/amankumar5345/End-to-end-mini-WSI-analysis-pipeline)"
    )
    st.caption(layout.DISCLAIMER)
