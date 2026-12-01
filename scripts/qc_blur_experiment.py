"""Synthetic-blur experiment: which focus metric survives increasing blur?

Real tiles are taken from the OpenSlide sample slides; only the blur is
synthetic. Produces a CSV with raw metrics and a normalized metric-vs-sigma
plot, plus Spearman correlations per tile.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from wsipipe.config import Config
from wsipipe.io.reader import SlideReader
from wsipipe.pipeline import prepare_tissue
from wsipipe.qc.metrics import fft_high_frequency_ratio, tenengrad, variance_of_laplacian
from wsipipe.stain.compare import list_slides
from wsipipe.tiling.tiler import build_tiles

SIGMAS = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0]
METRICS = {
    "lap_var": variance_of_laplacian,
    "tenengrad": tenengrad,
    "fft_hf_ratio": fft_high_frequency_ratio,
}


def sample_tiles(slides: list[Path], cfg: Config, per_slide: int, seed: int) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    tiles: list[np.ndarray] = []
    for path in slides:
        with SlideReader(path) as reader:
            tissue, _ = prepare_tissue(reader, cfg)
            grid = build_tiles(
                reader,
                tissue,
                cfg.tiling,
                target_mpp=cfg.io.target_mpp,
                seed=seed,
            )
            if grid.tiles.empty:
                continue
            idx = rng.choice(len(grid.tiles), size=min(per_slide, len(grid.tiles)), replace=False)
            for i in sorted(idx):
                row = grid.tiles.iloc[int(i)]
                tiles.append(
                    reader.read_region(row.x, row.y, row.size, row.size, row.level)
                )
    return tiles


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", default="data/raw/openslide-sample")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--per-slide", type=int, default=6)
    args = ap.parse_args()

    cfg = Config.load(args.config)
    cfg.tiling.tissue_threshold = 0.6
    cfg.tiling.max_tiles = 80
    slides = list_slides(Path(args.slides))[:8]
    tiles = sample_tiles(slides, cfg, args.per_slide, cfg.seed)
    if not tiles:
        raise SystemExit("no tiles found for the blur experiment")

    rows = []
    for tile_idx, tile in enumerate(tiles):
        for sigma in SIGMAS:
            img = cv2.GaussianBlur(tile, (0, 0), sigmaX=sigma) if sigma > 0 else tile
            row = {"tile": tile_idx, "sigma": sigma}
            for name, fn in METRICS.items():
                row[name] = fn(img)
            rows.append(row)
    df = pd.DataFrame(rows)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "qc_blur_raw.csv", index=False)

    summary = {}
    fig, axes = plt.subplots(1, 3, figsize=(13, 3.8))
    for ax, name in zip(axes, METRICS, strict=True):
        grouped = df.groupby("sigma")[name]
        mean = grouped.mean()
        std = grouped.std().fillna(0.0)
        base = mean.loc[0.0] if 0.0 in mean.index else mean.iloc[0]
        norm_mean = mean / max(base, 1e-9)
        norm_std = std / max(base, 1e-9)
        ax.errorbar(mean.index, norm_mean, yerr=norm_std, marker="o", capsize=3)
        ax.set_title(name.replace("_", " "))
        ax.set_xlabel("Gaussian blur sigma (px)")
        ax.set_ylabel("normalized metric")
        ax.set_yscale("log")
        ax.grid(alpha=0.3)
        rho = []
        for _, grp in df.groupby("tile"):
            if grp[name].nunique() > 1:
                rho.append(spearmanr(grp["sigma"], grp[name]).statistic)
        summary[name] = {
            "mean_spearman_vs_sigma": float(np.nanmean(rho)),
            "min_spearman": float(np.nanmin(rho)),
            "n_tiles": int(len(rho)),
            "normalized_values": {str(k): float(v) for k, v in norm_mean.items()},
        }
    fig.suptitle("Focus metrics vs synthetic Gaussian blur (real tissue tiles)")
    fig.tight_layout()
    fig.savefig(out / "qc_blur_curves.png", dpi=150)
    plt.close(fig)

    # Visual example strip
    example = tiles[0]
    fig, axes = plt.subplots(1, len(SIGMAS), figsize=(2.0 * len(SIGMAS), 2.4))
    for ax, sigma in zip(axes, SIGMAS, strict=True):
        img = cv2.GaussianBlur(example, (0, 0), sigmaX=sigma) if sigma > 0 else example
        ax.imshow(img)
        ax.set_title(f"sigma={sigma:g}", fontsize=8)
        ax.axis("off")
    fig.suptitle("Synthetic blur sweep (example tile)", fontsize=9)
    fig.tight_layout()
    fig.savefig(out / "qc_blur_examples.png", dpi=130)
    plt.close(fig)

    summary["n_tiles_total"] = len(tiles)
    summary["sigmas"] = SIGMAS
    summary["source_slides"] = [p.name for p in slides]
    (out / "qc_blur_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2)[:1500])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
