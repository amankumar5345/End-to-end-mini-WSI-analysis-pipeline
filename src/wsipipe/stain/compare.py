"""Before/after stain-normalization comparison figure."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pandas as pd

from wsipipe.config import Config
from wsipipe.io.reader import SlideReader
from wsipipe.pipeline import load_stain_reference
from wsipipe.stain.macenko import MacenkoNormalizer
from wsipipe.stain.reinhard import ReinhardNormalizer
from wsipipe.tissue.detect import detect_tissue_slide

SLIDE_SUFFIXES = {".svs", ".tif", ".tiff", ".ndpi", ".mrxs", ".scn", ".bif"}


def _is_readable(path: Path) -> bool:
    try:
        with SlideReader(path):
            return True
    except Exception:  # noqa: BLE001 - partially downloaded / unsupported file
        return False


def list_slides(directory: Path) -> list[Path]:
    if directory.is_file():
        return [directory] if _is_readable(directory) else []
    candidates = sorted(
        p for p in directory.rglob("*") if p.suffix.lower() in SLIDE_SUFFIXES and p.is_file()
    )
    return [p for p in candidates if _is_readable(p)]


def _tissue_panel(reader: SlideReader, size: int = 512) -> np.ndarray:
    """Pick the most tissue-rich 512px panel from a coarse grid."""
    width, height = reader.dimensions
    ds = reader.level_downsamples[reader.level_for_mpp(max(2.0, reader.base_mpp or 0.5) * 4)]
    step = int(size * ds)
    best, best_frac = None, -1.0
    tissue = detect_tissue_slide(reader, max_px=1024)
    for y in range(0, max(1, height - int(size * ds)), step):
        for x in range(0, max(1, width - int(size * ds)), step):
            frac = tissue.fraction_in_region(x, y, x + int(size * ds), y + int(size * ds))
            if frac > best_frac:
                best_frac = frac
                best = (x, y)
            if best_frac > 0.95:
                break
    if best is None:
        best = (0, 0)
    x, y = best
    level = reader.level_for_mpp(max(2.0, (reader.base_mpp or 0.5) * 4))
    tile = reader.read_region(x, y, size, size, level=level)
    return tile


def color_stats(rgb: np.ndarray) -> dict:
    from skimage import color

    flat = rgb.reshape(-1, 3).astype(np.float64)
    lab = color.rgb2lab(flat / 255.0)
    return {
        "rgb_mean": float(flat.mean()),
        "rgb_std": float(flat.std()),
        "lab_L_mean": float(lab[:, 0].mean()),
        "lab_a_mean": float(lab[:, 1].mean()),
        "lab_b_mean": float(lab[:, 2].mean()),
        "lab_a_std": float(lab[:, 1].std()),
        "lab_b_std": float(lab[:, 2].std()),
    }


def run_stain_comparison(
    slides_path: Path, out_dir: Path, cfg: Config, *, limit: int = 4
) -> dict:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_dir.mkdir(parents=True, exist_ok=True)
    slides = list_slides(slides_path)[:limit]
    if not slides:
        raise FileNotFoundError(f"no slides found under {slides_path}")

    reference = load_stain_reference(cfg)
    if reference is None:
        with SlideReader(slides[0]) as reader:
            reference = _tissue_panel(reader)
        cv2.imwrite(
            str(Path("assets") / "stain_reference.png"),
            cv2.cvtColor(reference, cv2.COLOR_RGB2BGR),
        )
    reinhard = ReinhardNormalizer(reference)
    macenko = MacenkoNormalizer(
        reference,
        beta=cfg.stain.beta,
        alpha=cfg.stain.alpha,
        max_candidates=cfg.stain.max_candidates,
        seed=cfg.seed,
    )

    rows: list[dict] = []
    fig, axes = plt.subplots(len(slides), 3, figsize=(9, 3 * len(slides)), squeeze=False)
    for i, slide_path in enumerate(slides):
        with SlideReader(slide_path) as reader:
            panel = _tissue_panel(reader)
        variants = {
            "original": panel,
            "reinhard": reinhard.transform(panel),
            "macenko": macenko.transform(panel),
        }
        for j, (name, img) in enumerate(variants.items()):
            ax = axes[i, j]
            ax.imshow(img)
            ax.set_title(f"{slide_path.stem} — {name}", fontsize=8)
            ax.axis("off")
            stats = color_stats(img)
            rows.append(
                {"slide_id": slide_path.stem, "method": name, **stats}
            )
    fig.tight_layout()
    figure_path = out_dir / "stain_comparison.png"
    fig.savefig(figure_path, dpi=130)
    plt.close(fig)
    stats_path = out_dir / "stain_color_stats.csv"
    pd.DataFrame(rows).to_csv(stats_path, index=False)
    return {
        "slides": len(slides),
        "figure": str(figure_path),
        "stats": str(stats_path),
        "reference": cfg.stain.reference,
    }
