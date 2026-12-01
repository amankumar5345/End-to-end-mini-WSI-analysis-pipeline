"""Stain normalization and HED comparison."""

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
from app.components import layout, visuals  # noqa: E402
from app.services import cache, config_service, slides, stain_service  # noqa: E402

METHOD_LABELS = {
    "none": "None",
    "reinhard": "Reinhard",
    "macenko": "Macenko",
}
CHANNELS = {"red": 0, "green": 1, "blue": 2}


def _load_bundle(handle, cfg):
    with st.spinner("Preparing tile coordinates and QC scores…"):
        bundle = cache.load_bundle(handle, config_service.config_dict(cfg), state.max_tiles())
    current = state.get_bundle()
    if current is None or current.slide.signature != handle.signature:
        state.set_bundle(bundle)
    return bundle


state.init_state()
layout.page_header(
    "Stain normalization",
    "Compare a patch before and after Reinhard or Macenko normalization, inspect the HED "
    "decomposition, and see the LAB colour shift.",
    step=4,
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

tiles = bundle.tiles.sort_values("tissue_fraction", ascending=False).head(200)
tile_labels = tiles["tile_id"].tolist()

with st.container(border=True):
    c1, c2, c3 = st.columns([1.2, 1, 1])
    selected_tile_id = c1.selectbox(
        "Tile",
        tile_labels,
        key="stain.tile",
        help="Only tiles with at least 50% tissue by default.",
    )
    method = c2.segmented_control(
        "Method",
        ["none", "reinhard", "macenko"],
        default=state.stain_method(),
        format_func=METHOD_LABELS.get,
        key="stain.method",
    )
    reference_mode = c3.segmented_control(
        "Reference",
        ["Fixed asset", "This slide"],
        default="Fixed asset",
        key="stain.reference_mode",
    )

method = method or state.stain_method() or "none"
reference_mode = reference_mode or "Fixed asset"
if method != state.stain_method():
    state.set_stain_method(method)

row = tiles.loc[tiles["tile_id"] == selected_tile_id].iloc[0]
with slides.open_reader(handle) as reader:
    tile = reader.read_region(
        int(row["x"]), int(row["y"]), int(row["size"]), int(row["size"]), int(row["level"])
    )

if reference_mode == "This slide":
    reference_id = st.selectbox(
        "Reference tile",
        tile_labels,
        index=min(1, len(tile_labels) - 1),
        key="stain.reference_tile",
    )
    ref_row = tiles.loc[tiles["tile_id"] == reference_id].iloc[0]
    with slides.open_reader(handle) as reader:
        reference = reader.read_region(
            int(ref_row["x"]),
            int(ref_row["y"]),
            int(ref_row["size"]),
            int(ref_row["size"]),
            int(ref_row["level"]),
        )
    reference_label = f"Tile {reference_id}"
else:
    reference_path = config_service.ROOT / "assets/stain_reference.png"
    try:
        reference = stain_service.load_reference_image(reference_path)
        reference_label = "assets/stain_reference.png"
    except OSError:
        reference = tile
        reference_label = f"Tile {selected_tile_id} (asset missing, using selected tile)"
        st.warning(
            "assets/stain_reference.png is missing; the selected tile is used as reference.",
            icon=":material/warning:",
        )

cfg_dict = config_service.config_dict(cfg)
normalized = cache.stain_preview(tile, reference, method, cfg_dict)

layout.metric_cards(
    [
        ("Method", METHOD_LABELS.get(method, method), "Normalization applied per tile"),
        ("Reference", reference_label, "Lab target"),
        ("Tile size", f"{int(row['size'])} px", f"Level {int(row['level'])}"),
        (
            "Tile tissue",
            f"{float(row['tissue_fraction']) * 100:.1f}%",
            "Mask fraction at extraction",
        ),
    ]
)

images = st.columns(3)
images[0].image(tile, caption="Original tile", width="stretch", alt="Original H&E tile")
images[1].image(
    normalized,
    caption=f"After {METHOD_LABELS.get(method, method)}",
    width="stretch",
    alt="Normalized H&E tile",
)
images[2].image(
    reference,
    caption=f"Reference · {reference_label}",
    width="stretch",
    alt="Stain reference tile",
)

left, right = st.columns([1.1, 1], gap="large")
with left:
    layout.section("Colour statistics", "Mean and spread in CIELAB, computed on the pixels.")
    st.dataframe(
        stain_service.stats_table(tile, normalized),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        "Reinhard matches the LAB mean/std. Macenko estimates H/E stain vectors from "
        "optical density and rescales concentrations to the reference."
    )

with right:
    layout.section("Colour histogram")
    channel = st.segmented_control(
        "RGB channel", list(CHANNELS), default="red", key="stain.channel"
    )
    index = CHANNELS[channel]
    fig = visuals.compare_histogram(
        tile[:, :, index],
        normalized[:, :, index],
        title=f"{channel.capitalize()} channel before vs after",
        xlabel=f"{channel.capitalize()} intensity (0–255)",
    )
    st.plotly_chart(
        fig, width="stretch", theme="streamlit", alt="Colour histogram before and after"
    )

layout.section("HED decomposition", "Colour deconvolution into haematoxylin, eosin and residual.")
after_channels = stain_service.hed_channels(normalized)
columns = st.columns(3)
for column, (name, image) in zip(columns, after_channels.items(), strict=True):
    column.image(
        image, caption=f"{name.capitalize()} (normalized)", width="stretch", alt=f"{name} channel"
    )

with st.expander("HED channels before normalization", icon=":material/compare:"):
    before_channels = stain_service.hed_channels(tile)
    columns = st.columns(3)
    for column, (name, image) in zip(columns, before_channels.items(), strict=True):
        column.image(
            image, caption=f"{name.capitalize()} (original)", width="stretch", alt=f"{name} before"
        )

st.caption(
    "Stain normalization changes colour, not pixel geometry. The downstream AUC effect of "
    "each method was not measured because labelled multi-centre data were unavailable — "
    "see Benchmarks & results for what is NOT RUN."
)
