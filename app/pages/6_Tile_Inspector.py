"""Tile inspector: filter, paginate and inspect real tiles and predictions."""

from __future__ import annotations

import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
ROOT = APP_DIR.parent
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402
from app import state  # noqa: E402
from app.components import layout  # noqa: E402
from app.services import (  # noqa: E402
    cache,
    config_service,
    inference_service,
    qc_service,
    stain_service,
)

from wsipipe.tiling.geometry import tile_read_size  # noqa: E402

PAGE_SIZE = 8


def _load_bundle(handle, cfg):
    with st.spinner("Preparing tiles and QC scores…"):
        bundle = cache.load_bundle(handle, config_service.config_dict(cfg), state.max_tiles())
    current = state.get_bundle()
    if current is None or current.slide.signature != handle.signature:
        state.set_bundle(bundle)
    return bundle


def _latest_predictions() -> pd.DataFrame | None:
    predictions = st.session_state.get(state.SS_PREDICTIONS, {})
    if not predictions:
        return None
    # Most recently cached run is the last insertion.
    result = next(reversed(predictions.values()))
    if result.frame.empty:
        return None
    return result.frame[["tile_id", "prob"]].copy()


def _reference(cfg):
    if not cfg.stain.reference:
        return None
    path = config_service.ROOT / cfg.stain.reference
    if not path.exists():
        return None
    try:
        return stain_service.load_reference_image(path)
    except OSError:
        return None


state.init_state()
layout.page_header(
    "Tile inspector",
    "Browse QC results and predictions tile by tile. Filters operate on the cached tile table; "
    "pixels are read on demand.",
    step=6,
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
        "No tissue tiles", "Adjust tissue detection first.", icon=":material/crop_free:"
    )
    st.stop()

qc_df = qc_service.reapply(bundle.qc_raw, state.get_thresholds())
predictions = _latest_predictions()
merged = (
    qc_df.merge(predictions, on="tile_id", how="left") if predictions is not None else qc_df.copy()
)
if "prob" not in merged:
    merged["prob"] = np.nan

specs, missing = inference_service.model_specs()
spec = None
if specs:
    active = st.session_state.get(state.SS_ACTIVE_MODEL)
    spec = next((item for item in specs if item.key == active), specs[0])
else:
    layout.missing_model_card(missing)

layout.section("Filters")
f1, f2, f3, f4, f5 = st.columns([1, 1.4, 1, 1, 1])
status_filter = f1.selectbox("QC status", ["All", "Pass", "Fail"], key="tiles.status")
reasons = sorted(
    {reason for value in merged["reasons"].fillna("") for reason in str(value).split("|") if reason}
)
reason_filter = f2.multiselect("Rejection reason contains", reasons, key="tiles.reasons")
if merged["prob"].notna().any():
    prob_range = f3.slider("Probability range", 0.0, 1.0, (0.0, 1.0), 0.01, key="tiles.prob")
else:
    prob_range = (0.0, 1.0)
    f3.caption("No predictions cached yet.")
sort_by = f4.selectbox(
    "Sort by",
    ["Tile id", "Probability high", "Probability low", "Laplacian high", "Tissue high"],
    key="tiles.sort",
)

filtered = merged.copy()
if status_filter == "Pass":
    filtered = filtered[filtered["passed"]]
elif status_filter == "Fail":
    filtered = filtered[~filtered["passed"]]
for reason in reason_filter:
    filtered = filtered[filtered["reasons"].fillna("").str.contains(reason, regex=False)]
if merged["prob"].notna().any():
    filtered = filtered[
        filtered["prob"].isna()
        | ((filtered["prob"] >= prob_range[0]) & (filtered["prob"] <= prob_range[1]))
    ]
if sort_by == "Probability high":
    filtered = filtered.sort_values("prob", ascending=False, na_position="last")
elif sort_by == "Probability low":
    filtered = filtered.sort_values("prob", ascending=True, na_position="last")
elif sort_by == "Laplacian high":
    filtered = filtered.sort_values("lap_var", ascending=False)
elif sort_by == "Tissue high":
    filtered = filtered.sort_values("tissue_fraction", ascending=False)
else:
    filtered = filtered.sort_values("tile_id")
filtered = filtered.reset_index(drop=True)

layout.metric_cards(
    [
        ("Tiles matching", f"{len(filtered):,}", "Current filters"),
        ("QC passed", f"{int(merged['passed'].sum()):,}", f"of {len(merged):,}"),
        (
            "With predictions",
            f"{int(merged['prob'].notna().sum()):,}",
            "From the latest cached run",
        ),
        ("Page size", str(PAGE_SIZE), "Gallery tiles"),
    ]
)

if filtered.empty:
    layout.empty_state(
        "No tiles match",
        "Relax the QC status, reason or probability filters.",
        icon=":material/filter_alt_off:",
    )
    st.stop()

max_page = max(1, (len(filtered) + PAGE_SIZE - 1) // PAGE_SIZE)
st.session_state["tiles.page"] = min(int(st.session_state.get("tiles.page", 1)), max_page)
page = f5.number_input("Page", min_value=1, max_value=max_page, value=1, step=1, key="tiles.page")
start = (int(page) - 1) * PAGE_SIZE
page_rows = filtered.iloc[start : start + PAGE_SIZE]

layout.section(
    f"Gallery · page {page} of {max_page}",
    "Thumbnails are decoded from the slide at tile coordinates, not stored copies.",
)
columns = st.columns(4)
for index, row in enumerate(page_rows.itertuples(index=False)):
    column = columns[index % 4]
    image = cache.tile_rgb(
        handle, int(row.x), int(row.y), int(row.size), int(row.level), tile_read_size(row)
    )
    prob_text = f"{float(row.prob):.3f}" if pd.notna(row.prob) else "—"
    status = "pass" if bool(row.passed) else "fail"
    column.image(
        image,
        caption=f"{row.tile_id} · {status} · P={prob_text}",
        width="stretch",
        alt=f"Tile {row.tile_id}, QC {status}, probability {prob_text}",
    )

layout.section("Tile detail")
selected = st.selectbox(
    "Select tile",
    filtered["tile_id"].tolist(),
    index=(
        filtered["tile_id"].tolist().index(state.selected_tile())
        if state.selected_tile() in filtered["tile_id"].tolist()
        else 0
    ),
    key="tiles.selected",
)
state.set_selected_tile(selected)
row = filtered.loc[filtered["tile_id"] == selected].iloc[0]
tile = cache.tile_rgb(
    handle, int(row["x"]), int(row["y"]), int(row["size"]), int(row["level"]), tile_read_size(row)
)

reference = _reference(cfg)
normalized = (
    cache.stain_preview(tile, reference, state.stain_method(), config_service.config_dict(cfg))
    if reference is not None and state.stain_method().lower() not in {"none", "off", ""}
    else tile
)

image_columns = st.columns(2)
image_columns[0].image(tile, caption="Original tile", width="stretch", alt="Selected tile")
image_columns[1].image(
    normalized,
    caption=f"Normalized · {state.stain_method()}",
    width="stretch",
    alt="Selected tile after stain normalization",
)

detail_left, detail_right = st.columns([1, 1], gap="large")
with detail_left:
    st.markdown("**Tile metadata**")
    st.dataframe(
        [
            {"Field": "Tile id", "Value": row["tile_id"]},
            {"Field": "Coordinates", "Value": f"({int(row['x'])}, {int(row['y'])})"},
            {"Field": "Level", "Value": str(int(row["level"]))},
            {"Field": "Size", "Value": f"{int(row['size'])} px"},
            {"Field": "Tissue fraction", "Value": f"{float(row['tissue_fraction']):.3f}"},
            {"Field": "QC status", "Value": "pass" if row["passed"] else "fail"},
            {"Field": "Reasons", "Value": row["reasons"] or "none"},
            {
                "Field": "P(tumour)",
                "Value": f"{float(row['prob']):.4f}" if pd.notna(row["prob"]) else "not scored",
            },
        ],
        hide_index=True,
        width="stretch",
    )
with detail_right:
    st.markdown("**QC scores**")
    st.dataframe(
        [
            {"Metric": "Laplacian variance", "Value": f"{float(row['lap_var']):.2f}"},
            {"Metric": "Tenengrad", "Value": f"{float(row['tenengrad']):.2f}"},
            {
                "Metric": "FFT high-frequency ratio",
                "Value": f"{float(row['fft_hf_ratio']):.5f}",
            },
            {"Metric": "Gray std", "Value": f"{float(row['gray_std']):.2f}"},
            {"Metric": "Ink fraction", "Value": f"{float(row['ink_fraction']):.4f}"},
            {"Metric": "Fold fraction", "Value": f"{float(row['fold_fraction']):.4f}"},
        ],
        hide_index=True,
        width="stretch",
    )
st.caption("QC metrics are measured from the tile pixels at the stored coordinates.")

layout.section("Ad hoc tile inference", "Upload a tile or score tiles added on Home.")
if spec is None:
    st.caption("Add the ONNX model files to enable ad hoc scoring.")
else:
    normalizer = None
    if reference is not None and state.stain_method().lower() not in {"none", "off", ""}:
        normalizer = cache.normalizer(
            state.stain_method(), reference, config_service.config_dict(cfg)
        )
    predictor = inference_service.get_predictor(spec)
    upload = st.file_uploader(
        "PNG/JPEG tile",
        type=["png", "jpg", "jpeg"],
        key="tiles.upload",
        accept_multiple_files=False,
    )
    if upload is not None and st.button(
        "Score uploaded tile", type="primary", icon=":material/play_arrow:"
    ):
        try:
            rgb, prob = inference_service.predict_uploaded_tile(
                upload.getvalue(), upload.name, predictor, normalizer=normalizer
            )
        except Exception as exc:
            st.error(f"Could not score tile: {exc}", icon=":material/error:")
        else:
            st.image(rgb, caption=upload.name, width="content", alt="Uploaded tile")
            st.metric("P(tumour)", f"{prob:.4f}", help=f"Model {spec.label}")

    uploaded = state.uploaded_tiles()
    if uploaded:
        choice = st.selectbox(
            "Uploaded tiles from Home",
            [item["name"] for item in uploaded],
            key="tiles.uploaded_choice",
        )
        item = next(entry for entry in uploaded if entry["name"] == choice)
        if st.button("Score selected uploaded tile", icon=":material/play_arrow:"):
            try:
                rgb, prob = inference_service.predict_uploaded_tile(
                    item["bytes"], item["name"], predictor, normalizer=normalizer
                )
            except Exception as exc:
                st.error(f"Could not score tile: {exc}", icon=":material/error:")
            else:
                st.image(rgb, caption=item["name"], width="content", alt="Uploaded tile")
                st.metric("P(tumour)", f"{prob:.4f}", help=f"Model {spec.label}")
