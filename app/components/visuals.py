"""Plotly/native visual helpers with consistent colour and labelling."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

ACCENT = "#0F766E"
ACCENT_LIGHT = "#5FB3A8"
INK = "#15211E"
MUTED = "#60736D"
VERMILLION = "#D55E00"
BLUE = "#0072B2"
ORANGE = "#E69F00"
PURPLE = "#CC79A7"
GREEN = "#009E73"
GRID = "#E4EEE9"

CATEGORICAL = [GREEN, VERMILLION, BLUE, ORANGE, PURPLE, "#56B4E9", "#F0E442", "#999999"]


def _layout(
    fig: go.Figure,
    *,
    title: str | None = None,
    xlabel: str | None = None,
    ylabel: str | None = None,
    height: int = 360,
    showlegend: bool = False,
) -> go.Figure:
    fig.update_layout(
        title=(
            {"text": title, "x": 0, "xanchor": "left", "font": {"size": 15, "color": INK}}
            if title
            else None
        ),
        xaxis_title=xlabel,
        yaxis_title=ylabel,
        height=height,
        margin={"l": 8, "r": 8, "t": 48 if title else 12, "b": 8},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"color": INK, "size": 12},
        showlegend=showlegend,
        legend={"orientation": "h", "yanchor": "bottom", "y": 1.02, "x": 0},
        hoverlabel={"bgcolor": "white"},
    )
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def image_figure(rgb: np.ndarray, *, title: str | None = None, height: int = 520) -> go.Figure:
    fig = go.Figure(go.Image(z=rgb))
    fig.update_layout(
        title={"text": title, "x": 0, "xanchor": "left", "font": {"size": 14}} if title else None,
        height=height,
        margin={"l": 0, "r": 0, "t": 30 if title else 0, "b": 0},
        dragmode="pan",
        uirevision=title or "image",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    fig.update_xaxes(visible=False, fixedrange=False)
    fig.update_yaxes(visible=False, fixedrange=False, scaleanchor="x", scaleratio=1)
    fig.update_traces(hoverinfo="skip", hovertemplate=None)
    return fig


def show_image_figure(
    rgb: np.ndarray,
    *,
    title: str | None = None,
    alt: str,
    height: int = 520,
    key: str | None = None,
) -> None:
    st.plotly_chart(
        image_figure(rgb, title=title, height=height),
        width="stretch",
        theme="streamlit",
        key=key,
        alt=alt,
        config={
            "scrollZoom": True,
            "displaylogo": False,
            "modeBarButtonsToRemove": ["select2d", "lasso2d"],
        },
    )


def image_grid(items: Iterable[tuple[np.ndarray, str, str]]) -> None:
    items = list(items)
    if not items:
        return
    columns = st.columns(len(items))
    for column, (image, caption, alt) in zip(columns, items, strict=True):
        column.image(image, caption=caption, width="stretch", alt=alt, clamp=True)


def histogram(
    values: pd.Series | np.ndarray,
    *,
    title: str,
    xlabel: str,
    thresholds: Sequence[tuple[str, float, str]] = (),
    ylabel: str = "Tiles",
    height: int = 340,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=np.asarray(values, dtype=float),
            nbinsx=40,
            marker_color=ACCENT_LIGHT,
            marker_line_color=ACCENT,
            marker_line_width=1,
            opacity=0.85,
            name="Tiles",
        )
    )
    for label, value, color in thresholds:
        fig.add_vline(
            x=float(value),
            line_width=2,
            line_dash="dash",
            line_color=color,
            annotation_text=label,
            annotation_position="top",
            annotation_font_color=color,
        )
    return _layout(fig, title=title, xlabel=xlabel, ylabel=ylabel, height=height)


def line(
    df: pd.DataFrame,
    *,
    x: str,
    y: str,
    title: str,
    xlabel: str,
    ylabel: str,
    color: str = ACCENT,
    height: int = 340,
) -> go.Figure:
    fig = go.Figure(
        go.Scatter(
            x=df[x],
            y=df[y],
            mode="lines+markers",
            line={"color": color, "width": 2.5},
            marker={"size": 6},
            name=ylabel,
        )
    )
    return _layout(fig, title=title, xlabel=xlabel, ylabel=ylabel, height=height)


def multi_line(
    df: pd.DataFrame,
    *,
    x: str,
    y_columns: dict[str, str],
    title: str,
    xlabel: str,
    ylabel: str,
    height: int = 340,
) -> go.Figure:
    fig = go.Figure()
    for index, (column, label) in enumerate(y_columns.items()):
        fig.add_trace(
            go.Scatter(
                x=df[x],
                y=df[column],
                mode="lines+markers",
                name=label,
                line={"color": CATEGORICAL[index % len(CATEGORICAL)], "width": 2},
                marker={"size": 5},
            )
        )
    return _layout(fig, title=title, xlabel=xlabel, ylabel=ylabel, height=height, showlegend=True)


def roc_curve(df: pd.DataFrame, *, auc: float | None = None, height: int = 360) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Scatter(
            x=[0, 1],
            y=[0, 1],
            mode="lines",
            line={"color": "#AAB8B3", "dash": "dash"},
            name="Chance",
        )
    )
    fig.add_trace(
        go.Scatter(
            x=df["fpr"],
            y=df["tpr"],
            mode="lines",
            line={"color": ACCENT, "width": 2.5},
            fill="tozeroy",
            fillcolor="rgba(15,118,110,0.10)",
            name="ROC",
        )
    )
    title = "ROC — held-out synthetic tiles"
    if auc is not None:
        title += f" (AUC {auc:.3f})"
    fig = _layout(
        fig,
        title=title,
        xlabel="False positive rate",
        ylabel="True positive rate",
        height=height,
        showlegend=True,
    )
    fig.update_xaxes(range=[0, 1])
    fig.update_yaxes(range=[0, 1.02])
    return fig


def bars(
    labels: Sequence[str],
    values: Sequence[float],
    *,
    title: str,
    xlabel: str,
    ylabel: str,
    height: int = 340,
    color: str = ACCENT,
) -> go.Figure:
    fig = go.Figure(
        go.Bar(
            x=list(labels),
            y=list(values),
            marker_color=color,
            text=[f"{value:.1f}" for value in values],
            textposition="outside",
        )
    )
    return _layout(fig, title=title, xlabel=xlabel, ylabel=ylabel, height=height)


def compare_histogram(
    before: np.ndarray,
    after: np.ndarray,
    *,
    title: str,
    xlabel: str,
    bins: int = 64,
    height: int = 340,
) -> go.Figure:
    fig = go.Figure()
    fig.add_trace(
        go.Histogram(
            x=np.asarray(before).ravel(),
            nbinsx=bins,
            name="before",
            marker_color="#AAB8B3",
            opacity=0.65,
        )
    )
    fig.add_trace(
        go.Histogram(
            x=np.asarray(after).ravel(),
            nbinsx=bins,
            name="after",
            marker_color=ACCENT,
            opacity=0.65,
        )
    )
    fig.update_layout(barmode="overlay")
    return _layout(
        fig, title=title, xlabel=xlabel, ylabel="Pixel count", height=height, showlegend=True
    )


def confusion_matrix(
    matrix: Sequence[Sequence[int]],
    *,
    class_names: Sequence[str] = ("normal", "tumour"),
    title: str = "Confusion matrix",
    height: int = 340,
) -> go.Figure:
    matrix = np.asarray(matrix, dtype=int)
    fig = go.Figure(
        go.Heatmap(
            z=matrix,
            x=[f"pred {name}" for name in class_names],
            y=[f"actual {name}" for name in class_names],
            text=matrix,
            texttemplate="%{text}",
            colorscale=[[0, "#F1F6F4"], [0.5, "#6FB9AE"], [1, ACCENT]],
            showscale=False,
            hovertemplate="%{y}<br>%{x}<br>count=%{z}<extra></extra>",
        )
    )
    fig = _layout(fig, title=title, height=height)
    fig.update_yaxes(autorange="reversed")
    return fig
