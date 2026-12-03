"""wsipipe demo entrypoint: landing page and multipage navigation."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

# --- make the app work from a source checkout without pip-installing wsipipe ---
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import cv2  # noqa: E402
import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402

from app import state  # noqa: E402
from app.components import diagram, layout  # noqa: E402
from app.services import (  # noqa: E402
    cache,
    config_service,
    inference_service,
    pipeline_service,
    qc_service,
    slides,
    stain_service,
)
from app.services.types import PredictionResult  # noqa: E402

logger = logging.getLogger("wsipipe.app")

st.set_page_config(
    page_title="wsipipe · whole-slide analysis",
    page_icon=":material/science:",
    layout="wide",
    initial_sidebar_state="expanded",
)


def _load_reference(cfg) -> np.ndarray | None:
    if cfg.stain.reference:
        path = config_service.ROOT / cfg.stain.reference
        if path.exists():
            try:
                return stain_service.load_reference_image(path)
            except OSError:
                return None
    return None


def _run_prediction(bundle, qc_df, cfg, model_spec):
    predictor = inference_service.get_predictor(model_spec)
    normaliser = None
    if state.stain_method().lower() not in {"none", "off", ""}:
        reference = _load_reference(cfg)
        if reference is not None:
            normaliser = cache.normalizer(
                state.stain_method(), reference, config_service.config_dict(cfg)
            )
    passed = qc_df[qc_df["passed"]].copy()
    if passed.empty:
        return PredictionResult(
            frame=passed,
            elapsed_seconds=0.0,
            cancelled=False,
            model_key=model_spec.key,
            stain_method=state.stain_method(),
            threshold=float(cfg.inference.threshold),
        )
    with slides.open_reader(bundle.slide) as reader:
        progress = st.progress(0.0, text=f"Running {model_spec.label} ONNX on QC-passed tiles")
        progress_offset = 0.65

        def update(done: int, total: int) -> None:
            progress.progress(
                progress_offset + (1 - progress_offset) * (done / max(total, 1)),
                text=f"Inference {done}/{total} tiles",
            )

        frame, elapsed, cancelled = inference_service.predict_tiles(
            reader,
            passed[["tile_id", "slide_id", "x", "y", "level", "size", "read_size"]],
            predictor,
            normalizer=normaliser,
            chunk_size=16,
            progress_cb=update,
        )
    progress.empty()
    return PredictionResult(
        frame=frame,
        elapsed_seconds=elapsed,
        cancelled=cancelled,
        model_key=model_spec.key,
        stain_method=state.stain_method(),
        threshold=float(cfg.inference.threshold),
    )


def _render_summary(bundle, qc_df) -> None:
    summary = st.session_state.get(state.SS_LAST_SUMMARY)
    prediction = None
    if summary:
        key = state.prediction_key(
            summary.get("model_key") or "none",
            summary.get("stain_method") or "none",
        )
        prediction = state.get_prediction(key)

    if summary is None:
        predictions = st.session_state.get(state.SS_PREDICTIONS, {})
        if predictions:
            prediction = next(iter(predictions.values()))
    tumour = summary.get("tumour_tile_fraction") if summary else None
    tiles_total = summary.get("tiles_total", bundle.tile_count) if summary else bundle.tile_count
    tiles_passed = summary.get("tiles_passed", 0) if summary else 0
    layout.metric_cards(
        [
            ("Tissue area", layout.format_percent(bundle.tissue_fraction), "Of the thumbnail"),
            (
                "Tiles kept",
                f"{tiles_passed} / {tiles_total}",
                "QC-passed / sampled tissue tiles",
            ),
            (
                "QC pass rate",
                layout.format_percent(summary.get("qc_pass_rate") if summary else None),
                "Threshold-dependent",
            ),
            (
                "Predicted tumour tiles",
                layout.format_percent(tumour) if tumour is not None else "—",
                "Tiles above the decision threshold",
            ),
            (
                "Runtime",
                layout.format_seconds(summary.get("runtime_seconds") if summary else None),
                "Measured, CPU-only",
            ),
        ]
    )
    if summary and summary.get("stage_seconds"):
        stages = [
            {"Stage": name, "Seconds": round(value, 3)}
            for name, value in summary["stage_seconds"].items()
        ]
        if prediction is not None:
            stages.append({"Stage": "inference", "Seconds": round(prediction.elapsed_seconds, 3)})
        st.dataframe(stages, hide_index=True, width="stretch")
    if bundle.notices:
        for notice in bundle.notices:
            st.caption(notice)


def _slide_picker() -> None:
    options = layout.sample_options()
    labels = [layout.slide_choice_label(handle) for handle in options]
    current = state.get_slide()
    default_index = 0
    if current is not None:
        for index, handle in enumerate(options):
            if handle.signature == current.signature:
                default_index = index
                break

    if options:
        selected = st.selectbox(
            "Bundled and local samples",
            labels,
            index=default_index,
            key="home.sample_choice",
            help="Bundled CMU-1-Small-Region is public OpenSlide test data (1.8 MB).",
        )
        if st.button(
            "Use selected sample",
            icon=":material/check:",
            disabled=selected is None,
            key="home.use_sample",
        ):
            handle = options[labels.index(selected)]
            state.set_slide(handle)
            st.rerun()
    else:
        st.info(
            "No sample slide found. Put a public OpenSlide test slide in "
            "app/sample_data/ or data/raw/openslide-sample/.",
            icon=":material/folder_off:",
        )

    st.session_state.setdefault("home.upload_slide", None)
    st.session_state.setdefault("home.upload_tiles", None)


def _upload_slide() -> None:
    st.caption(
        f"Accepted: {', '.join(sorted(slides.ALLOWED_SUFFIXES))}. Maximum "
        f"{slides.MAX_UPLOAD_MB} MB. The file is validated with OpenSlide/OpenCV and "
        "deleted when the session ends."
    )
    with st.form("upload_slide_form", clear_on_submit=False):
        uploaded = st.file_uploader(
            "Slide or image",
            type=[suffix.lstrip(".") for suffix in sorted(slides.ALLOWED_SUFFIXES)],
            key="home.slide_uploader",
            help="A small .svs/.ndpi slide or a PNG/JPEG/TIFF image.",
        )
        submitted = st.form_submit_button(
            "Validate and load", icon=":material/upload:", type="primary"
        )
    if submitted:
        if uploaded is None:
            st.error("Choose a file first.", icon=":material/error:")
            return
        try:
            handle = slides.save_uploaded_file(uploaded.getvalue(), uploaded.name, state.temp_dir())
        except Exception as exc:
            logger.exception("upload validation failed")
            st.error(f"Could not use that file: {exc}", icon=":material/error:")
            return
        state.set_slide(handle)
        st.success(f"Loaded {handle.display_name}.", icon=":material/check_circle:")
        st.rerun()


def _upload_tiles() -> None:
    st.caption(
        "PNG/JPEG tiles only, max 10 MB each. Uploaded tiles are analysed with the "
        "real ONNX model in Tile inspector; they are never executed."
    )
    with st.form("upload_tiles_form", clear_on_submit=True):
        files = st.file_uploader(
            "Tile images",
            type=["png", "jpg", "jpeg"],
            accept_multiple_files=True,
            key="home.tile_uploader",
        )
        submitted = st.form_submit_button(
            "Add tiles", icon=":material/add_photo_alternate:", type="primary"
        )
    if submitted:
        if not files:
            st.error("Choose at least one tile.", icon=":material/error:")
            return
        ready: list[dict] = []
        for uploaded in files[:20]:
            data = uploaded.getvalue()
            if len(data) > 10 * 1024 * 1024:
                st.warning(f"{uploaded.name}: larger than 10 MB, skipped.")
                continue
            array = np.frombuffer(data, dtype=np.uint8)
            bgr = cv2.imdecode(array, cv2.IMREAD_COLOR)
            if bgr is None:
                st.warning(f"{uploaded.name}: could not decode, skipped.")
                continue
            ready.append({"name": uploaded.name, "bytes": data})
        if ready:
            state.set_uploaded_tiles(state.uploaded_tiles() + ready)
            st.success(
                f"Added {len(ready)} tile(s). Open Tile inspector to preview and score them.",
                icon=":material/check_circle:",
            )


def _render_pipeline() -> None:
    handle = state.get_slide()
    if handle is None:
        layout.missing_slide_card()
        return

    cfg = state.get_config()
    available, missing = inference_service.model_specs()
    model_spec = None
    if available:
        preferred = st.session_state.get(state.SS_ACTIVE_MODEL)
        model_spec = next((model for model in available if model.key == preferred), available[0])

    st.caption(
        f"Current source: **{handle.display_name}** · {handle.kind} · "
        f"cap {state.max_tiles()} tiles · stain {state.stain_method()}."
    )
    if model_spec is None:
        layout.missing_model_card(missing)
    elif model_spec.is_synthetic:
        st.warning(
            "The only checkpoint is the synthetic smoke model. Prediction views "
            "demonstrate the pipeline; the probabilities are not clinically meaningful.",
            title="Synthetic-trained model",
            icon=":material/warning:",
        )

    if st.button(
        "Run full pipeline",
        type="primary",
        icon=":material/play_arrow:",
        key="home.run_pipeline",
        disabled=handle is None,
    ):
        progress = st.progress(0.0, text="Tissue mask, tiles and QC")
        try:
            bundle = cache.load_bundle(handle, config_service.config_dict(cfg), state.max_tiles())
            progress.progress(0.55, text="Applying QC thresholds")
            qc_df = qc_service.reapply(bundle.qc_raw, state.get_thresholds())
            progress.progress(0.65, text="Preprocessing complete")
            prediction = None
            if model_spec is not None:
                prediction = _run_prediction(bundle, qc_df, cfg, model_spec)
            progress.progress(1.0, text="Done")
            progress.empty()
            state.set_bundle(bundle)
            summary = pipeline_service.run_summary(
                bundle, qc_df, prediction, cfg.inference.threshold
            )
            state.set_last_summary(summary)
            if prediction is not None and not prediction.frame.empty:
                state.cache_prediction(
                    state.prediction_key(
                        prediction.model_key,
                        prediction.stain_method,
                    ),
                    prediction,
                )
            st.rerun()
        except Exception as exc:
            logger.exception("pipeline run failed")
            progress.empty()
            st.error(f"Pipeline failed: {exc}", icon=":material/error:")


def render_home() -> None:
    state.init_state()
    with st.container(key="hero"):
        layout.page_header(
            "Whole-slide analysis, end to end",
            "From a gigapixel slide to a tissue mask, QC-checked tiles, "
            "stain-normalized patches, real ONNX predictions and an inspectable heatmap.",
            step=None,
        )
        st.markdown(
            "Pick the bundled public sample slide and run the pipeline. Each page opens "
            "one stage of `wsipipe`: read the slide, detect tissue, cut coordinate tiles, "
            "reject artefacts, normalize stains, then score QC-passed patches."
        )
    diagram.render_pipeline_diagram()
    layout.disclaimer()

    left, right = st.columns([1.15, 1], gap="large")
    with left:
        layout.section("1 · Choose a slide source", "Shared across all pages.")
        source = st.segmented_control(
            "Slide source",
            ["Bundled or local sample", "Upload slide or image", "Upload tiles"],
            default="Bundled or local sample",
            key="home.source",
            label_visibility="collapsed",
        )
        if source == "Upload slide or image":
            _upload_slide()
        elif source == "Upload tiles":
            _upload_tiles()
        else:
            _slide_picker()
            st.caption(
                "Local slides are discovered from data/raw/openslide-sample/ and "
                "data/raw/openslide-extra/. They are never uploaded."
            )
        layout.section("2 · Run the pipeline")
        _render_pipeline()

    with right:
        layout.section("What this app is", "A working pipeline, not a mock.")
        with st.container(border=True):
            st.markdown(
                "**Real modules.** The pages call `wsipipe` directly: OpenSlide reader, "
                "HSV/Otsu tissue mask, coordinate tiler, QC metrics, Reinhard/Macenko "
                "normalization and the ONNX patch classifier."
            )
            st.markdown(
                "**Real model.** Predictions come from the exported ResNet18 ONNX session "
                "(`CPUExecutionProvider`). If the files are missing, inference is disabled."
            )
            st.markdown(
                "**Honest results.** Benchmarks are read from `results/`; absent files "
                "show NOT RUN. The demo uses the real 12-slide CAMELYON16 checkpoint; "
                "the synthetic smoke run is kept separately for code-path tests."
            )
        layout.section("Demo limits")
        st.caption(
            f"Up to {state.max_tiles()} tiles per slide are analysed to stay responsive. "
            "Only CPU inference is used. Uploads are capped at "
            f"{slides.MAX_UPLOAD_MB} MB and are deleted at session end."
        )
        cap = st.select_slider(
            "Tile cap for this session",
            options=[100, 200, 400, 800],
            value=state.max_tiles() if state.max_tiles() in [100, 200, 400, 800] else 400,
            key="home.tile_cap",
        )
        if int(cap) != state.max_tiles():
            state.set_max_tiles(int(cap))
            st.caption("Tile cap updated. Re-run the pipeline to apply it.")

    current = state.get_slide()
    bundle = state.get_bundle()
    if current is not None and bundle is not None and bundle.slide.signature == current.signature:
        qc_df = qc_service.reapply(bundle.qc_raw, state.get_thresholds())
        st.space("medium")
        layout.section("Run summary", "Measured on this slide with the current settings.")
        _render_summary(bundle, qc_df)
    elif current is not None:
        st.caption("Run the pipeline to populate the summary. Stages are cached by slide + config.")


def main() -> None:
    state.init_state()
    layout.render_sidebar()
    navigation = st.navigation(
        [
            st.Page(render_home, title="Home", icon=":material/home:", default=True),
            st.Page("pages/1_Slide_Explorer.py", title="Slide explorer", icon=":material/search:"),
            st.Page(
                "pages/2_Tissue_Detection.py", title="Tissue detection", icon=":material/layers:"
            ),
            st.Page(
                "pages/3_Quality_Control.py",
                title="Quality control",
                icon=":material/health_and_safety:",
            ),
            st.Page(
                "pages/4_Stain_Normalization.py",
                title="Stain normalization",
                icon=":material/palette:",
            ),
            st.Page(
                "pages/5_Prediction_Heatmap.py",
                title="Prediction heatmap",
                icon=":material/analytics:",
            ),
            st.Page(
                "pages/6_Tile_Inspector.py", title="Tile inspector", icon=":material/grid_view:"
            ),
            st.Page(
                "pages/7_Benchmarks_and_Results.py",
                title="Benchmarks & results",
                icon=":material/assessment:",
            ),
            st.Page("pages/8_About_and_Method.py", title="About & method", icon=":material/info:"),
        ]
    )
    navigation.run()


if __name__ == "__main__":
    main()
