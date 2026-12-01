"""Consistent page chrome, cards, sidebar and empty states."""

from __future__ import annotations

from collections.abc import Iterable
from pathlib import Path
from typing import Any

import streamlit as st

from app import state
from app.components.theme import apply_theme
from app.services import config_service, slides

DISCLAIMER = (
    "Research prototype · not a medical device · not clinically validated · "
    "do not use for diagnosis or treatment decisions."
)


def page_header(title: str, subtitle: str, *, step: int | None = None) -> None:
    apply_theme()
    st.title(title)
    st.caption(subtitle)
    if step is not None:
        st.caption(f"Stage {step} of 8")


def disclaimer() -> None:
    with st.container(key="disclaimer"):
        st.markdown(
            f"**Research prototype.** {DISCLAIMER} "
            "The bundled checkpoint is a synthetic smoke model; prediction views "
            "demonstrate plumbing, not clinical performance."
        )


def metric_cards(items: Iterable[tuple[str, str, str | None]]) -> None:
    items = list(items)
    if not items:
        return
    # Keep cards wide enough for their labels on narrow desktop/sidebar layouts.
    for start in range(0, len(items), 3):
        chunk = items[start : start + 3]
        columns = st.columns(len(chunk))
        for column, (label, value, help_text) in zip(columns, chunk, strict=True):
            column.metric(label, value, help=help_text, border=True, height="stretch")


def empty_state(title: str, message: str, *, icon: str = ":material/info:") -> None:
    with st.container(border=True):
        st.subheader(title, icon=icon)
        st.write(message)


def section(title: str, caption: str | None = None) -> None:
    st.subheader(title)
    if caption:
        st.caption(caption)


def missing_slide_card() -> None:
    empty_state(
        "No slide selected",
        "Choose the bundled sample on Home, upload a small slide/image, or drop "
        "OpenSlide public test slides into data/raw/openslide-sample/. "
        "Only validated, readable files are accepted.",
        icon=":material/image_not_supported:",
    )


def missing_model_card(missing: list[dict[str, str]] | None = None) -> None:
    missing = missing or []
    st.warning(
        "Prediction is disabled because the ONNX model files are missing. "
        "Uploads and all preprocessing pages still work.",
        title="Model not available",
        icon=":material/model_training:",
    )
    if missing:
        for item in missing:
            st.markdown(f"- **{item['label']}**: `{item['path']}` ({item['reason']})")
    st.code(
        "python scripts/export_onnx.py --weights weights/smoke/best.pt "
        "--out weights/model_fp32.onnx\n"
        "python scripts/quantize_onnx.py --onnx weights/model_fp32.onnx "
        "--out weights/model_int8.onnx --limit 300",
        language="bash",
    )
    st.caption(
        "Both the .onnx file and its .json sidecar (input size, mean, std) are required. "
        "See README_demo.md for hosting weights on Streamlit Cloud or Hugging Face Spaces."
    )


def status_html(rows: list[tuple[str, bool]]) -> str:
    items = []
    for label, done in rows:
        cls = "done" if done else ""
        items.append(
            f'<div class="wsipipe-status-item">'
            f'<span class="wsipipe-status-dot {cls}"></span>{label}</div>'
        )
    return '<div class="wsipipe-status">' + "".join(items) + "</div>"


def legend(items: Iterable[tuple[str, str]]) -> None:
    swatches = "".join(
        f'<span><span class="wsipipe-legend-swatch" style="background:{color}"></span>{label}</span>'
        for label, color in items
    )
    st.html(f'<div class="wsipipe-legend">{swatches}</div>')


def render_sidebar() -> None:
    with st.sidebar:
        st.markdown("### wsipipe")
        st.caption("Whole-slide analysis demo")

        handle = state.get_slide()
        st.markdown("**Current slide**")
        if handle is None:
            st.caption("None selected")
        else:
            st.markdown(handle.display_name)
            st.caption(
                f"{handle.kind} · {handle.size_bytes / (1024 * 1024):.1f} MB · " f"{handle.source}"
            )

        st.markdown("**Configuration**")
        snapshot = state.config_snapshot()
        st.caption(
            f"{snapshot['tile_size_px']} px @ {snapshot['target_mpp']:.2f} µm/px · "
            f"cap {snapshot['max_tiles']}"
        )
        st.caption(f"Tissue {snapshot['channel']} · {snapshot['threshold_mode']}")
        st.caption(f"Stain {snapshot['stain']}")

        st.markdown("**Pipeline status**")
        st.html(status_html(state.pipeline_stages()))

        uploaded_tiles = state.uploaded_tiles()
        if uploaded_tiles:
            st.caption(f"{len(uploaded_tiles)} uploaded tile(s) available in Tile inspector")

        st.space("small")
        if st.button("Reset session", icon=":material/restart_alt:", width="stretch"):
            state.reset_session()
            st.rerun()

        st.caption(
            "CPU-only · ONNX Runtime CPUExecutionProvider · research prototype, "
            "not for clinical use."
        )


def format_percent(value: float | None) -> str:
    return "—" if value is None else f"{value * 100:.1f}%"


def format_seconds(value: float | None) -> str:
    return "—" if value is None else f"{value:.1f} s"


def relative_path(path: str | Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(config_service.ROOT))
    except ValueError:
        return str(path)


def slide_choice_label(handle) -> str:
    suffix = " (bundled)" if handle.source == "bundled" else ""
    size = handle.size_bytes / (1024 * 1024)
    return f"{handle.display_name}{suffix} · {size:.1f} MB"


def sample_options() -> list:
    return slides.all_sample_slides()


__all__ = [
    "DISCLAIMER",
    "Any",
    "disclaimer",
    "empty_state",
    "format_percent",
    "format_seconds",
    "legend",
    "metric_cards",
    "missing_model_card",
    "missing_slide_card",
    "page_header",
    "relative_path",
    "render_sidebar",
    "sample_options",
    "section",
    "slide_choice_label",
]
