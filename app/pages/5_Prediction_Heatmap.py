"""Prediction heatmap: real ONNX inference, cancellable background job."""

from __future__ import annotations

import json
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
from app.components import layout, visuals  # noqa: E402
from app.services import (  # noqa: E402
    cache,
    config_service,
    inference_service,
    jobs,
    qc_service,
    stain_service,
)

CMAP_LABELS = {
    "cividis": "Cividis (colour-blind safe)",
    "viridis": "Viridis (colour-blind safe)",
    "magma": "Magma",
    "inferno": "Inferno",
}


def _load_bundle(handle, cfg):
    with st.spinner("Preparing tiles and QC scores…"):
        bundle = cache.load_bundle(handle, config_service.config_dict(cfg), state.max_tiles())
    current = state.get_bundle()
    if current is None or current.slide.signature != handle.signature:
        state.set_bundle(bundle)
        st.session_state[state.SS_PREDICTIONS] = {}
    return bundle


def _reference(cfg):
    if cfg.stain.reference:
        path = config_service.ROOT / cfg.stain.reference
        if path.exists():
            try:
                return stain_service.load_reference_image(path)
            except OSError:
                return None
    return None


@st.fragment(run_every=1.0)
def _monitor_job() -> None:
    job = state.get_infer_job()
    if job is None:
        return
    st.progress(job.progress, text=f"Inference {job.done}/{job.total} tiles")
    if not job.finished:
        if st.button(
            "Cancel inference",
            icon=":material/stop_circle:",
            key="pred.cancel",
        ):
            job.request_cancel()
            st.toast(
                "Cancellation requested; stopping after the current batch.",
                icon=":material/stop_circle:",
            )
        st.caption("Cancellation is checked between 16-tile batches.")
        return
    if job.error:
        st.error(f"Inference failed: {job.error}", icon=":material/error:")
        if st.button("Dismiss", key="pred.dismiss_error"):
            state.set_infer_job(None)
            st.rerun(scope="app")
        return
    if job.cancelled:
        st.warning(
            "Inference cancelled; partial predictions were discarded.",
            icon=":material/stop_circle:",
        )
        if st.button("Dismiss", key="pred.dismiss_cancel"):
            state.set_infer_job(None)
            st.rerun(scope="app")
        return
    result = job.result()
    state.cache_prediction(state.prediction_key(job.model_key, job.stain_method), result)
    state.set_infer_job(None)
    st.success(
        f"Scored {result.tiles_scored} tiles in {result.elapsed_seconds:.1f} s.",
        icon=":material/check_circle:",
    )
    st.rerun(scope="app")


state.init_state()
layout.page_header(
    "Prediction heatmap",
    "Run the real ONNX patch classifier on QC-passed tiles, then explore the probability "
    "map and a live decision threshold. Inference runs off the UI thread and is cancellable.",
    step=5,
)
layout.disclaimer()

handle = state.get_slide()
if handle is None:
    layout.missing_slide_card()
    st.stop()

specs, missing = inference_service.model_specs()
if not specs:
    layout.missing_model_card(missing)
    st.stop()

cfg = state.get_config()
try:
    bundle = _load_bundle(handle, cfg)
except Exception as exc:
    st.error(f"Could not preprocess this slide: {exc}", icon=":material/error:")
    st.stop()
if bundle.tile_count == 0:
    layout.empty_state(
        "No tissue tiles", "Adjust tissue detection first.", icon=":material/crop_free:"
    )
    st.stop()

thresholds = state.get_thresholds()
qc_df = qc_service.reapply(bundle.qc_raw, thresholds)
passed = qc_df[qc_df["passed"]].copy()
st.caption(
    f"{len(passed):,} of {len(qc_df):,} sampled tiles pass the current QC thresholds "
    f"(cap {state.max_tiles()} tiles)."
)
if bundle.notices:
    for notice in bundle.notices:
        st.caption(notice)

with st.container(border=True):
    job_active = state.get_infer_job() is not None
    c1, c2, c3 = st.columns([1.2, 1, 1])
    active = st.session_state.get(state.SS_ACTIVE_MODEL)
    labels = [spec.label for spec in specs]
    default_label = next((spec.label for spec in specs if spec.key == active), labels[0])
    chosen_label = c1.segmented_control(
        "ONNX model",
        labels,
        default=default_label,
        key="pred.model",
        disabled=job_active,
    )
    spec = next((item for item in specs if item.label == chosen_label), specs[0])
    st.session_state[state.SS_ACTIVE_MODEL] = spec.key

    threshold = c2.slider(
        "Decision threshold",
        min_value=0.05,
        max_value=0.95,
        value=float(cfg.inference.threshold),
        step=0.01,
        key="pred.threshold",
        help="Only changes the binary map and tile counts; inference is not re-run.",
    )
    use_stain = c3.toggle(
        f"Stain normalization ({state.stain_method()})",
        value=state.stain_method().lower() not in {"none", "off", ""},
        key="pred.use_stain",
        help="Runs the same model on normalized tiles; useful for comparing cached runs.",
        disabled=state.stain_method().lower() in {"none", "off", ""} or job_active,
    )
    stain_method = state.stain_method() if use_stain else "none"

st.caption(
    f"{spec.description} · provenance `{spec.provenance}` · "
    f"{spec.meta.get('input_size', '?')} px RGB · CPUExecutionProvider"
)
if spec.is_synthetic:
    st.warning(
        "This checkpoint was trained on synthetic textures. Heatmap values demonstrate "
        "the pipeline and must not be read as tumour probabilities.",
        title="Synthetic-trained checkpoint",
        icon=":material/warning:",
    )

key = state.prediction_key(spec.key, stain_method)
result = state.get_prediction(key)
running = state.get_infer_job() is not None

if st.button(
    "Run inference on QC-passed tiles",
    type="primary",
    icon=":material/play_arrow:",
    disabled=running or passed.empty,
    key="pred.run",
):
    normaliser = None
    if stain_method.lower() not in {"none", "off", ""}:
        reference = _reference(cfg)
        if reference is None:
            st.error(
                "Stain normalization is enabled but assets/stain_reference.png is missing. "
                "Restore the asset or switch normalization off.",
                icon=":material/error:",
            )
            st.stop()
        normaliser = cache.normalizer(stain_method, reference, config_service.config_dict(cfg))
    predictor = inference_service.get_predictor(spec)
    job = jobs.InferenceJob(
        handle=handle,
        tiles=passed[["tile_id", "slide_id", "x", "y", "level", "size"]],
        predictor=predictor,
        normalizer=normaliser,
        model_key=spec.key,
        stain_method=stain_method,
        threshold=float(cfg.inference.threshold),
        total=len(passed),
    )
    state.set_infer_job(jobs.start_job(job))
    st.rerun()

if state.get_infer_job() is not None:
    _monitor_job()

result = state.get_prediction(state.prediction_key(spec.key, stain_method))
if result is None:
    if state.get_infer_job() is not None:
        st.caption("Inference is running in the background; progress is shown above.")
        st.stop()
    layout.empty_state(
        "No predictions yet",
        "Run inference to score the QC-passed tiles with the selected ONNX model. "
        f"Up to {state.max_tiles()} tiles are processed; the run is cancellable.",
        icon=":material/play_circle:",
    )
    st.stop()

predictions = result.frame
prob, covered = inference_service.probability_maps(bundle, predictions)
stats = inference_service.summary(predictions, threshold, result.elapsed_seconds)

layout.metric_cards(
    [
        (
            "Predicted tumour tiles",
            f"{stats['tumour_fraction'] * 100:.1f}%",
            f"≥ threshold {threshold:.2f}",
        ),
        ("Mean probability", f"{stats['mean']:.4f}", "Across scored tiles"),
        ("Max probability", f"{stats['max']:.4f}", "Single highest tile"),
        ("Tiles analysed", f"{stats['tiles']:,}", f"{result.elapsed_seconds:.1f} s"),
        (
            "Throughput",
            f"{stats['throughput']:.1f} tiles/s" if stats["throughput"] else "—",
            "Measured in this run",
        ),
    ]
)

left, right = st.columns([1.4, 1], gap="large")
with left:
    layout.section("Probability map", "Overlay uses the selected colour map and opacity.")
    c1, c2 = st.columns([1.2, 1])
    cmap = c1.selectbox(
        "Colour map",
        list(inference_service.CMAP_CHOICES),
        format_func=CMAP_LABELS.get,
        key="pred.cmap",
    )
    alpha = c2.slider("Overlay opacity", 0.0, 0.9, 0.45, 0.05, key="pred.alpha")
    overlay = inference_service.overlay_probabilities(
        bundle.thumbnail, prob, covered, cmap=cmap, alpha=float(alpha)
    )
    visuals.show_image_figure(
        overlay,
        title=f"{handle.display_name} · P(tumour) overlay",
        alt="Predicted tumour probability over the slide thumbnail",
        height=620,
        key="pred.overlay",
    )
    st.caption("Cividis/Viridis: dark = low probability, light/yellow = high probability.")

with right:
    layout.section("Binary map", f"Tiles at or above {threshold:.2f} are highlighted.")
    binary = inference_service.overlay_binary(bundle.thumbnail, prob, covered, float(threshold))
    visuals.show_image_figure(
        binary,
        title=f"Tiles ≥ {threshold:.2f}",
        alt="Binary tumour map at the decision threshold",
        height=400,
        key="pred.binary",
    )
    layout.legend([("Above threshold", "#D55E00")])

    layout.section("Cached comparisons", "Runs kept for this slide in this session.")
    cached = st.session_state.get(state.SS_PREDICTIONS, {})
    rows = []
    for cached_result in cached.values():
        if cached_result.frame.empty:
            continue
        probs = cached_result.frame["prob"].astype(float)
        rows.append(
            {
                "model": cached_result.model_key,
                "stain": cached_result.stain_method,
                "tiles": len(probs),
                "mean P(tumour)": round(float(probs.mean()), 4),
                "tile % ≥ threshold": round(float((probs >= threshold).mean()) * 100, 1),
                "seconds": round(cached_result.elapsed_seconds, 2),
            }
        )
    if rows:
        st.dataframe(rows, hide_index=True, width="stretch")
    else:
        st.caption("Run with normalization off and on to populate a comparison.")

layout.section("Downloads")
download_columns = st.columns(3)
download_columns[0].download_button(
    "Overlay PNG",
    data=inference_service.png_bytes(overlay),
    file_name=f"{Path(handle.display_name).stem}_heatmap.png",
    mime="image/png",
    icon=":material/download:",
    width="stretch",
)
download_columns[1].download_button(
    "Probabilities CSV",
    data=predictions.to_csv(index=False).encode("utf-8"),
    file_name=f"{Path(handle.display_name).stem}_probabilities.csv",
    mime="text/csv",
    icon=":material/table_view:",
    width="stretch",
)
download_columns[2].download_button(
    "Results JSON",
    data=json.dumps(
        {
            "slide": handle.display_name,
            "model": spec.key,
            "provenance": spec.provenance,
            "synthetic_trained": spec.is_synthetic,
            "stain_method": stain_method,
            "threshold": threshold,
            "metrics": stats,
            "tiles_scored": len(predictions),
            "disclaimer": layout.DISCLAIMER,
        },
        indent=2,
        default=float,
    ),
    file_name=f"{Path(handle.display_name).stem}_predictions.json",
    mime="application/json",
    icon=":material/download:",
    width="stretch",
)
st.caption(
    "Every probability above comes from the ONNX session on the tiles shown in the table. "
    "If the checkpoint is synthetic-trained, the values have no clinical meaning."
)
