"""Tissue detection controls with live mask preview."""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

HERE = Path(__file__).resolve().parent
APP_DIR = HERE.parent
ROOT = APP_DIR.parent
for candidate in (ROOT, ROOT / "src"):
    if str(candidate) not in sys.path:
        sys.path.insert(0, str(candidate))

import cv2  # noqa: E402
import streamlit as st  # noqa: E402
from app import state  # noqa: E402
from app.components import layout  # noqa: E402
from app.services import cache, tissue_service  # noqa: E402

state.init_state()
layout.page_header(
    "Tissue detection",
    "Separate stained tissue from glass with a colour-channel threshold and morphology. "
    "All controls recompute the real mask on the current slide thumbnail.",
    step=2,
)
layout.disclaimer()

handle = state.get_slide()
if handle is None:
    layout.missing_slide_card()
    st.stop()

cfg = state.get_config()
thumbnail = cache.preview_thumbnail(handle, 1000)

with st.container(border=True):
    c1, c2, c3, c4 = st.columns([1.2, 1.1, 1, 1])
    with c1:
        channel = st.selectbox(
            "Colour channel",
            ["saturation", "value", "max_sv"],
            index=["saturation", "value", "max_sv"].index(cfg.tissue.channel),
            format_func={
                "saturation": "Saturation (guide default)",
                "value": "Value, inverted (dark tissue)",
                "max_sv": "Saturation or dark tissue",
            }.get,
            key="tissue.channel",
        )
    with c2:
        mode_label = st.segmented_control(
            "Threshold mode",
            ["Otsu", "Manual"],
            default="Otsu" if cfg.tissue.threshold_mode == "otsu" else "Manual",
            key="tissue.mode",
        )
    with c3:
        manual = st.slider(
            "Manual threshold",
            min_value=0,
            max_value=255,
            value=int(cfg.tissue.manual_threshold),
            disabled=mode_label != "Manual",
            key="tissue.manual",
            help="Only used in manual mode. Higher values keep fewer pixels.",
        )
    with c4:
        kernel = st.slider(
            "Morphology kernel",
            min_value=1,
            max_value=21,
            step=2,
            value=int(cfg.tissue.morph_kernel),
            key="tissue.kernel",
        )
    c5, c6 = st.columns([1, 2])
    min_object = c5.number_input(
        "Minimum object size (px)",
        min_value=0,
        max_value=5000,
        step=50,
        value=int(cfg.tissue.min_object_px),
        key="tissue.min_object",
        help="Connected components smaller than this are removed as speckle.",
    )
    opacity = c6.slider(
        "Overlay opacity",
        min_value=0.0,
        max_value=0.9,
        value=0.4,
        step=0.05,
        key="tissue.opacity",
    )

tissue_cfg = replace(
    cfg.tissue,
    channel=channel,
    threshold_mode="manual" if mode_label == "Manual" else "otsu",
    manual_threshold=int(manual),
    morph_kernel=int(kernel),
    min_object_px=int(min_object),
)
mask, debug = tissue_service.mask_for_image(thumbnail, tissue_cfg)
mask_display = tissue_service.mask_rgb(mask)
overlay = tissue_service.overlay(thumbnail, mask, alpha=float(opacity))
components = cv2.connectedComponentsWithStats(mask, connectivity=8)[0] - 1

layout.metric_cards(
    [
        ("Tissue area", f"{mask.mean() * 100:.2f}%", "Fraction of the thumbnail mask"),
        ("Threshold used", f"{float(debug['thresh']):.1f}", "Otsu value or manual slider"),
        (
            "Tissue pixels",
            f"{int(mask.sum()):,}",
            f"At {tissue_cfg.channel} channel",
        ),
        ("Components", f"{max(components, 0):,}", f"≥ {int(min_object)} px objects"),
    ]
)

columns = st.columns(3)
with columns[0]:
    st.image(
        thumbnail,
        caption=f"{handle.display_name} · thumbnail",
        width="stretch",
        alt="Slide thumbnail before tissue detection",
    )
with columns[1]:
    st.image(
        mask_display,
        caption="Binary tissue mask (white = tissue)",
        width="stretch",
        alt="Binary tissue mask",
    )
with columns[2]:
    st.image(
        overlay,
        caption=f"Overlay · {tissue_cfg.channel} / {tissue_cfg.threshold_mode}",
        width="stretch",
        alt="Tissue mask blended over the thumbnail",
    )

with st.container(border=True):
    st.markdown("**Apply these settings to the pipeline**")
    st.caption(
        "This updates the shared config for Home, QC, heatmap and tile inspector. "
        "Cached preprocessing is cleared."
    )
    if st.button(
        "Use these tissue settings",
        icon=":material/check_circle:",
        type="primary",
        key="tissue.apply",
    ):
        state.set_tissue_params(
            channel=channel,
            threshold_mode="manual" if mode_label == "Manual" else "otsu",
            manual_threshold=int(manual),
            morph_kernel=int(kernel),
            min_object_px=int(min_object),
        )
        st.success("Tissue settings saved for the pipeline.", icon=":material/check_circle:")

st.download_button(
    "Download mask PNG",
    data=tissue_service.png_bytes(mask),
    file_name=f"{Path(handle.display_name).stem}_tissue_mask.png",
    mime="image/png",
    icon=":material/download:",
    width="stretch",
)
st.caption(
    "The mask is computed on a ≤1000 px thumbnail, then mapped back to level-0 coordinates "
    "by the real tiler. The value channel is inverted because tissue is darker than glass."
)
