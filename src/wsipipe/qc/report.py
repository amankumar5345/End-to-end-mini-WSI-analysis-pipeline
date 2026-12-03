"""Per-slide QC reports: JSON summary + tile-status heatmap."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from wsipipe.tiling.geometry import tile_read_size
from wsipipe.utils import save_json

REASON_COLORS = {
    "ok": (46, 204, 113),
    "blur_laplacian": (231, 76, 60),
    "blur_tenengrad": (231, 76, 60),
    "blur_fft": (231, 76, 60),
    "ink": (243, 156, 18),
    "fold": (155, 89, 182),
    "low_contrast": (149, 165, 166),
    "low_tissue": (189, 195, 199),
}


def qc_reason(row: pd.Series) -> str:
    """Map a row's reasons to one colour-coded primary reason (priority order)."""
    if not row.get("passed", False):
        reasons = row.get("reasons", "")
        if isinstance(reasons, str) and reasons:
            parts = reasons.split("|")
            for key in ("blur_laplacian", "blur_tenengrad", "blur_fft"):
                if key in parts:
                    return key
            for key in ("ink", "fold", "low_tissue", "low_contrast"):
                if key in parts:
                    return key
        return "low_contrast"
    return "ok"


def summarize_qc(
    tiles: pd.DataFrame,
    *,
    slide_id: str,
    thresholds: dict,
    tissue_area_px: float | None = None,
    tile_area_px: float | None = None,
    synthetic: bool = False,
) -> dict:
    """Aggregate per-tile QC rows into a JSON-serialisable summary."""
    n = len(tiles)
    if n == 0:
        return {
            "slide_id": slide_id,
            "tile_count": 0,
            "passed": 0,
            "pass_rate": 0.0,
            "percent_blurred": 0.0,
            "percent_ink": 0.0,
            "percent_fold": 0.0,
            "percent_low_contrast": 0.0,
            "usable_tissue_area_fraction": 0.0,
            "thresholds": thresholds,
            "synthetic": synthetic,
        }

    reason_str = tiles["reasons"].fillna("").astype(str) if "reasons" in tiles else ""
    if isinstance(reason_str, str):
        reason_str = pd.Series([""] * n)

    def pct(reason: str) -> float:
        return float(reason_str.str.contains(reason, regex=False).mean())

    passed = int(tiles["passed"].sum()) if "passed" in tiles else 0
    usable_area = 0.0
    if tissue_area_px and tile_area_px:
        usable_area = float(passed * tile_area_px / tissue_area_px)
    summary = {
        "slide_id": slide_id,
        "tile_count": n,
        "passed": passed,
        "pass_rate": passed / n,
        "percent_blurred": pct("blur"),
        "percent_ink": pct("ink"),
        "percent_fold": pct("fold"),
        "percent_low_contrast": pct("low_contrast"),
        "usable_tissue_area_fraction": min(usable_area, 1.0) if usable_area else 0.0,
        "thresholds": thresholds,
        "metric_stats": {},
        "synthetic": synthetic,
    }
    for col in [
        "lap_var",
        "tenengrad",
        "fft_hf_ratio",
        "gray_std",
        "ink_fraction",
        "fold_fraction",
    ]:
        if col in tiles:
            vals = tiles[col].astype(float)
            summary["metric_stats"][col] = {
                "mean": float(vals.mean()),
                "median": float(vals.median()),
                "p05": float(vals.quantile(0.05)),
                "p95": float(vals.quantile(0.95)),
                "min": float(vals.min()),
                "max": float(vals.max()),
            }
    return summary


def draw_qc_heatmap(
    thumbnail: np.ndarray,
    tiles: pd.DataFrame,
    slide_dimensions: tuple[int, int],
    out_path: str | Path,
    *,
    title: str = "",
    level_downsamples: dict[int, float] | None = None,
) -> Path:
    """Draw pass/fail tiles on the thumbnail and save a PNG."""
    import cv2

    level_downsamples = level_downsamples or {}
    out = thumbnail.copy()
    th, tw = out.shape[:2]
    sx = tw / slide_dimensions[0]
    sy = th / slide_dimensions[1]
    overlay = out.copy()
    for row in tiles.itertuples(index=False):
        reason = qc_reason(pd.Series(row._asdict()))
        color = REASON_COLORS.get(reason, (120, 120, 120))
        ds = float(level_downsamples.get(int(row.level), 1.0))
        extent = tile_read_size(row) * ds
        x0 = int(row.x * sx)
        y0 = int(row.y * sy)
        x1 = int((row.x + extent) * sx)
        y1 = int((row.y + extent) * sy)
        x1 = max(x1, x0 + 1)
        y1 = max(y1, y0 + 1)
        cv2.rectangle(overlay, (x0, y0), (x1, y1), color, -1)
    out = cv2.addWeighted(overlay, 0.45, out, 0.55, 0)
    out = cv2.cvtColor(out, cv2.COLOR_RGB2BGR)
    if title:
        cv2.putText(
            out, title, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
        )
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), out)
    return out_path


def write_qc_report(summary: dict, out_path: str | Path) -> Path:
    save_json(out_path, summary)
    return Path(out_path)


def tiles_to_qc_frame(records: list[dict]) -> pd.DataFrame:
    df = pd.DataFrame(records)
    if "reasons" in df:
        df["reasons"] = df["reasons"].apply(lambda r: "|".join(r) if isinstance(r, list) else r)
    return df


def heatmap_legend() -> np.ndarray:
    """Small RGB legend image for the QC heatmap."""
    import cv2

    items = list(REASON_COLORS.items())
    img = np.full((len(items) * 22 + 8, 260, 3), 255, dtype=np.uint8)
    for i, (name, color) in enumerate(items):
        y = 6 + i * 22
        cv2.rectangle(img, (8, y), (28, y + 14), color[::-1], -1)
        cv2.putText(
            img, name, (36, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA
        )
    return img
