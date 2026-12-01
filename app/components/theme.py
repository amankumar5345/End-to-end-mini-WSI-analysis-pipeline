"""Inject the app stylesheet once per session."""

from __future__ import annotations

from pathlib import Path

import streamlit as st

CSS_PATH = Path(__file__).resolve().parents[1] / "styles.css"


@st.cache_resource(show_spinner=False)
def _stylesheet() -> str:
    return CSS_PATH.read_text(encoding="utf-8")


def apply_theme() -> None:
    st.html(f"<style>{_stylesheet()}</style>")
