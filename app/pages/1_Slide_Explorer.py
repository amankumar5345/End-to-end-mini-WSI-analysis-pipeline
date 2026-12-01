"""Slide explorer: real metadata, thumbnail zoom/pan, level-aware region reads."""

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
import streamlit as st  # noqa: E402
from app import state  # noqa: E402
from app.components import layout, visuals  # noqa: E402
from app.services import cache, slides, tissue_service  # noqa: E402

ROI_KEY = "slide.explorer.roi"

state.init_state()
layout.page_header(
    "Slide explorer",
    "Read a real whole-slide image through OpenSlide: metadata, pyramid levels, "
    "and explicit region reads. Level 0 is never loaded whole.",
    step=1,
)
layout.disclaimer()

handle = state.get_slide()
if handle is None:
    layout.missing_slide_card()
    st.stop()

try:
    payload = cache.slide_info(handle)
except Exception as exc:
    st.error(f"Could not read slide metadata: {exc}", icon=":material/error:")
    st.stop()

info = payload["info"]
levels = list(payload["level_dimensions"])
downsamples = list(payload["level_downsamples"])
thumbnail = cache.preview_thumbnail(handle, 1200)

layout.metric_cards(
    [
        ("Dimensions", f"{info.width:,} × {info.height:,}", "Level 0 pixels"),
        ("Pyramid levels", str(info.level_count), "OpenSlide level count"),
        (
            "Objective",
            f"{info.objective_power:g}×" if info.objective_power else "unknown",
            "From slide metadata",
        ),
        (
            "MPP",
            f"{info.mpp_x:.3f} µm/px" if info.mpp_x else "unknown",
            "Microns per pixel at level 0",
        ),
        ("Vendor", info.vendor or "unknown", "OpenSlide vendor property"),
        ("File size", f"{handle.size_bytes / (1024 * 1024):.1f} MB", handle.source),
    ]
)
if handle.kind == "image":
    st.info(
        "This is a single ordinary image, not a scanner pyramid. The demo assumes "
        "0.5 µm/px (20×); physical sizes are therefore approximate.",
        icon=":material/info:",
    )

left, right = st.columns([1.55, 1], gap="large")
with left:
    layout.section("Thumbnail", "Drag to pan, scroll or pinch to zoom, double-click to reset.")
    visuals.show_image_figure(
        thumbnail,
        title=f"{handle.display_name} · {thumbnail.shape[1]}×{thumbnail.shape[0]} px thumbnail",
        alt=f"Thumbnail of {handle.display_name}",
        height=620,
        key="explorer.thumbnail",
    )
    st.caption(
        "Generated with OpenSlide's pyramid; the full level-0 image is never loaded " "into memory."
    )

with right:
    layout.section("Pyramid levels")
    st.dataframe(
        [
            {
                "Level": index,
                "Dimensions": f"{width:,} × {height:,}",
                "Downsample": round(float(ds), 3),
            }
            for index, ((width, height), ds) in enumerate(zip(levels, downsamples, strict=True))
        ],
        hide_index=True,
        width="stretch",
    )

    layout.section("Region of interest", "Coordinates are in level-0 pixels.")
    level_labels = [
        f"Level {index} · {width:,}×{height:,} · {ds:.2f}× downsampled"
        for index, ((width, height), ds) in enumerate(zip(levels, downsamples, strict=True))
    ]
    with st.form("roi_form"):
        level_index = st.selectbox(
            "Read at level",
            options=list(range(len(level_labels))),
            format_func=lambda index: level_labels[index],
            index=min(1, len(level_labels) - 1),
            key="explorer.level",
        )
        size = st.select_slider(
            "Region size at that level (px)",
            options=[128, 256, 512, 1024],
            value=512,
            key="explorer.size",
        )
        x = st.number_input(
            "Top-left x (level 0 px)",
            min_value=0,
            max_value=max(0, info.width - 1),
            value=int(min(max(info.width // 2 - size // 2, 0), max(0, info.width - size))),
            step=256,
            key="explorer.x",
        )
        y = st.number_input(
            "Top-left y (level 0 px)",
            min_value=0,
            max_value=max(0, info.height - 1),
            value=int(min(max(info.height // 2 - size // 2, 0), max(0, info.height - size))),
            step=256,
            key="explorer.y",
        )
        submitted = st.form_submit_button(
            "Extract region", icon=":material/crop_free:", type="primary"
        )

    if submitted:
        ds = float(downsamples[level_index])
        physical = size * ds
        if size > 1024:
            st.warning("Region is too large for the demo; choose 1024 px or less.")
        elif x + physical > info.width or y + physical > info.height:
            st.warning(
                "The requested region extends past the slide edge; it will be padded white.",
                icon=":material/warning:",
            )
        try:
            with slides.open_reader(handle) as reader:
                crop = reader.read_region(
                    int(x), int(y), int(size), int(size), level=int(level_index)
                )
            st.session_state[ROI_KEY] = {
                "signature": handle.signature,
                "image": crop,
                "caption": (
                    f"Level {level_index} · origin ({int(x):,}, {int(y):,}) · "
                    f"{size}×{size} px · {physical:.0f} level-0 px across"
                ),
            }
        except Exception as exc:
            st.error(f"Could not read that region: {exc}", icon=":material/error:")

    roi = st.session_state.get(ROI_KEY)
    if roi and roi.get("signature") == handle.signature:
        image: np.ndarray = roi["image"]
        visuals.show_image_figure(
            image,
            title=roi["caption"],
            alt="Selected slide region",
            height=340,
            key="explorer.roi",
        )
        st.download_button(
            "Download region PNG",
            data=tissue_service.png_bytes(image),
            file_name=f"{Path(handle.display_name).stem}_region.png",
            mime="image/png",
            icon=":material/download:",
            width="stretch",
        )
    st.caption(
        "Regions are capped at 1024×1024 output pixels. Reading avoids the full-resolution "
        "slide and pads out-of-bounds areas white."
    )
