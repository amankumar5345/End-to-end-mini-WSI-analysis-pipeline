"""Static pipeline diagram (semantic HTML, not a chart)."""

from __future__ import annotations

import streamlit as st

STAGES = [
    ("Slide", "OpenSlide reader"),
    ("Tissue", "HSV + Otsu"),
    ("Tiles", "256 px @ 20x"),
    ("QC", "focus · ink · folds"),
    ("Stain", "Reinhard / Macenko"),
    ("Classifier", "ResNet18 ONNX"),
    ("Heatmap", "tile probabilities"),
]


def pipeline_diagram() -> str:
    parts = []
    for index, (name, detail) in enumerate(STAGES):
        parts.append(f'<span class="wsipipe-stage" title="{detail}">{name}</span>')
        if index < len(STAGES) - 1:
            parts.append('<span class="wsipipe-arrow" aria-hidden="true">→</span>')
    return (
        '<div class="wsipipe-diagram" role="img" '
        'aria-label="Pipeline: slide, tissue mask, tiles, quality control, stain '
        'normalization, patch classifier, probability heatmap">' + "".join(parts) + "</div>"
    )


def render_pipeline_diagram() -> None:
    with st.container(key="pipeline-diagram"):
        st.html(pipeline_diagram())
