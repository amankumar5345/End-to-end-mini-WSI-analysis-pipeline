"""Quality-control dashboard: cached raw scores, live thresholds, blur panel."""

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

import numpy as np  # noqa: E402
import streamlit as st  # noqa: E402
from app import state  # noqa: E402
from app.components import layout, visuals  # noqa: E402
from app.services import cache, config_service, qc_service, slides  # noqa: E402

from wsipipe.config import QCThresholds  # noqa: E402

THRESHOLD_KEYS = [
    "lap_var_min",
    "tenengrad_min",
    "fft_hf_ratio_min",
    "gray_std_min",
    "max_ink_fraction",
    "max_fold_fraction",
    "min_tissue_fraction",
]

REASON_LABELS = {
    "blur_laplacian": "Blur (Laplacian)",
    "blur_tenengrad": "Blur (Tenengrad)",
    "blur_fft": "Blur (FFT)",
    "ink": "Ink",
    "fold": "Fold",
    "low_contrast": "Low contrast",
    "low_tissue": "Low tissue",
}


def _save_thresholds() -> None:
    values = {key: float(st.session_state[f"qc.{key}"]) for key in THRESHOLD_KEYS}
    state.set_thresholds(QCThresholds(**values))


def _load_bundle(handle, cfg):
    with st.spinner("Reading tiles and measuring QC metrics (cached per slide and config)…"):
        bundle = cache.load_bundle(handle, config_service.config_dict(cfg), state.max_tiles())
    current = state.get_bundle()
    if current is None or current.slide.signature != handle.signature:
        state.set_bundle(bundle)
        st.session_state[state.SS_PREDICTIONS] = {}
    return bundle


state.init_state()
layout.page_header(
    "Quality control",
    "Focus, ink, fold and contrast metrics are measured once; thresholds re-apply instantly "
    "without re-reading tiles.",
    step=3,
)
layout.disclaimer()

handle = state.get_slide()
if handle is None:
    layout.missing_slide_card()
    st.stop()

cfg = state.get_config()
try:
    bundle = _load_bundle(handle, cfg)
except Exception as exc:
    st.error(f"Could not preprocess this slide: {exc}", icon=":material/error:")
    st.stop()

if bundle.tile_count == 0:
    layout.empty_state(
        "No tissue tiles above the threshold",
        "Lower the tiling tissue threshold or adjust tissue detection, then re-run.",
        icon=":material/crop_free:",
    )
    st.stop()

defaults = config_service.thresholds_dict(state.get_thresholds())
for key in THRESHOLD_KEYS:
    st.session_state.setdefault(f"qc.{key}", defaults[key])

with st.expander("QC thresholds", expanded=True, icon=":material/tune:"):
    c1, c2, c3 = st.columns(3)
    c1.slider(
        "Laplacian variance min",
        0.0,
        3000.0,
        key="qc.lap_var_min",
        on_change=_save_thresholds,
    )
    c1.slider(
        "Tenengrad min",
        0.0,
        100000.0,
        key="qc.tenengrad_min",
        on_change=_save_thresholds,
    )
    c1.slider(
        "FFT high-frequency ratio min",
        0.0,
        0.2,
        format="%.3f",
        key="qc.fft_hf_ratio_min",
        on_change=_save_thresholds,
    )
    c2.slider(
        "Gray std min (contrast)",
        0.0,
        100.0,
        key="qc.gray_std_min",
        on_change=_save_thresholds,
    )
    c2.slider(
        "Max ink fraction",
        0.0,
        0.5,
        format="%.3f",
        key="qc.max_ink_fraction",
        on_change=_save_thresholds,
    )
    c2.slider(
        "Max fold fraction",
        0.0,
        1.0,
        format="%.3f",
        key="qc.max_fold_fraction",
        on_change=_save_thresholds,
    )
    c3.slider(
        "Min tissue fraction",
        0.0,
        1.0,
        key="qc.min_tissue_fraction",
        on_change=_save_thresholds,
    )
    st.caption(
        "Defaults come from configs/default.yaml and were calibrated on public sample "
        "slides; they have not been validated against hand labels."
    )

thresholds = state.get_thresholds()
qc_df = qc_service.reapply(bundle.qc_raw, thresholds)
summary = qc_service.summary(bundle, qc_df, thresholds)
passed = int(qc_df["passed"].sum())

layout.metric_cards(
    [
        ("Tiles analysed", f"{len(qc_df):,}", "Sampled tissue tiles"),
        ("QC pass rate", f"{summary['pass_rate'] * 100:.1f}%", f"{passed:,} passed"),
        ("Blurred", f"{summary['percent_blurred'] * 100:.1f}%", "Any blur metric"),
        ("Ink", f"{summary['percent_ink'] * 100:.1f}%", "HSV heuristic"),
        ("Fold", f"{summary['percent_fold'] * 100:.1f}%", "Dark + saturated heuristic"),
        (
            "Usable tissue area",
            f"{summary['usable_tissue_area_fraction'] * 100:.1f}%",
            "Passing tile area / mask area",
        ),
    ]
)

left, right = st.columns([1.45, 1], gap="large")
with left:
    layout.section("QC map", "Tile colour shows the primary rejection reason.")
    heatmap = qc_service.draw_heatmap(
        bundle.thumbnail,
        qc_df,
        (bundle.info["width"], bundle.info["height"]),
        bundle.level_downsamples,
    )
    visuals.show_image_figure(
        heatmap,
        title=f"{handle.display_name} · QC status",
        alt="QC heatmap over the slide thumbnail",
        height=620,
        key="qc.heatmap",
    )
    layout.legend(
        [
            ("Pass", "#2ECC71"),
            ("Blur", "#E74C3C"),
            ("Ink", "#F39C12"),
            ("Fold", "#9B59B6"),
            ("Low contrast", "#95A5A6"),
            ("Low tissue", "#BDC3C7"),
        ]
    )

with right:
    layout.section("Rejections by reason", "One tile can have several reasons.")
    counts = qc_service.reason_counts(qc_df)
    if counts.empty:
        st.caption("No rejected tiles at the current thresholds.")
    else:
        counts["reason"] = counts["reason"].map(lambda key: REASON_LABELS.get(key, key))
        st.dataframe(counts, hide_index=True, width="stretch")

    layout.section("Score distribution")
    metric = st.selectbox(
        "Metric",
        qc_service.METRIC_COLUMNS,
        key="qc.metric",
        format_func={
            "lap_var": "Variance of Laplacian",
            "tenengrad": "Tenengrad",
            "fft_hf_ratio": "FFT high-frequency ratio",
            "gray_std": "Gray std (contrast)",
            "ink_fraction": "Ink fraction",
            "fold_fraction": "Fold fraction",
        }.get,
    )
    threshold_for_metric = {
        "lap_var": ("min", thresholds.lap_var_min),
        "tenengrad": ("min", thresholds.tenengrad_min),
        "fft_hf_ratio": ("min", thresholds.fft_hf_ratio_min),
        "gray_std": ("min", thresholds.gray_std_min),
        "ink_fraction": ("max", thresholds.max_ink_fraction),
        "fold_fraction": ("max", thresholds.max_fold_fraction),
    }[metric]
    fig = visuals.histogram(
        qc_service.histogram_values(qc_df, metric),
        title=f"{metric.replace('_', ' ')} distribution",
        xlabel=f"{metric.replace('_', ' ')} (a.u.)",
        thresholds=[
            (
                f"{threshold_for_metric[0]} {threshold_for_metric[1]:.3g}",
                threshold_for_metric[1],
                "#D55E00",
            )
        ],
    )
    st.plotly_chart(fig, width="stretch", theme="streamlit", alt=f"{metric} histogram")

st.download_button(
    "Download QC report JSON",
    data=json.dumps(
        summary,
        indent=2,
        default=lambda value: float(value) if isinstance(value, np.floating) else str(value),
    ),
    file_name=f"{Path(handle.display_name).stem}_qc_report.json",
    mime="application/json",
    icon=":material/download:",
)
st.download_button(
    "Download per-tile QC CSV",
    data=qc_df.to_csv(index=False).encode("utf-8"),
    file_name=f"{Path(handle.display_name).stem}_qc_tiles.csv",
    mime="text/csv",
    icon=":material/table_view:",
)

layout.section("Blur sensitivity", "Pick a sharp tile and drag the Gaussian sigma slider.")
sharp = qc_df[qc_df["passed"]].sort_values("lap_var", ascending=False).head(40)
if sharp.empty:
    sharp = qc_df.sort_values("lap_var", ascending=False).head(40)
tile_id = st.selectbox(
    "Tile",
    sharp["tile_id"].tolist(),
    key="qc.blur_tile",
    format_func=lambda value: (
        f"{value} · lap_var={float(sharp.loc[sharp['tile_id'] == value, 'lap_var'].iloc[0]):.0f}"
    ),
)
row = sharp.loc[sharp["tile_id"] == tile_id].iloc[0]
with slides.open_reader(handle) as reader:
    tile = reader.read_region(
        int(row["x"]), int(row["y"]), int(row["size"]), int(row["size"]), int(row["level"])
    )
import cv2  # noqa: E402  (kept local to the blur widget)

sigma = st.slider("Gaussian blur sigma (px)", 0.0, 8.0, 0.0, 0.1, key="qc.sigma")
blurred = cv2.GaussianBlur(tile, (0, 0), sigmaX=float(sigma)) if sigma > 0 else tile
current = cache.blurred_metrics(tile, (float(sigma),)).iloc[0]
layout.metric_cards(
    [
        ("Laplacian variance", f"{current['lap_var']:.1f}", "a.u."),
        ("Tenengrad", f"{current['tenengrad']:.1f}", "a.u."),
        ("FFT high-frequency", f"{current['fft_hf_ratio']:.5f}", "energy ratio"),
    ]
)
image_columns = st.columns(2)
image_columns[0].image(tile, caption="Original tile", width="stretch", alt="Sharp tile")
image_columns[1].image(
    blurred,
    caption=f"Gaussian sigma = {sigma:.1f} px",
    width="stretch",
    alt="Blurred tile",
)
curve = cache.blurred_metrics(tile, tuple(float(s) for s in np.arange(0, 8.01, 0.5)))
normalised = curve.copy()
for column in ("lap_var", "tenengrad", "fft_hf_ratio"):
    normalised[column] = normalised[column] / max(float(normalised[column].iloc[0]), 1e-9)
fig = visuals.multi_line(
    normalised,
    x="sigma",
    y_columns={
        "lap_var": "Laplacian variance",
        "tenengrad": "Tenengrad",
        "fft_hf_ratio": "FFT high-frequency",
    },
    title="Focus metrics vs synthetic Gaussian blur",
    xlabel="Gaussian sigma (px)",
    ylabel="Metric relative to the sharp tile (a.u.)",
    height=360,
)
st.plotly_chart(fig, width="stretch", theme="streamlit", alt="Focus metrics versus blur")
st.caption(
    "Real computation on the selected tile. Laplacian variance is content-dependent; "
    "the synthetic-blur experiment in results/qc_blur_summary.json formalises this."
)
