"""Regenerate the report figures from real data (blur sweep + stain comparison)."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

from wsipipe.config import Config
from wsipipe.stain.compare import run_stain_comparison


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--slides", default="data/raw/openslide-sample")
    ap.add_argument("--config", default="configs/default.yaml")
    ap.add_argument("--out", default="outputs/figures")
    ap.add_argument("--limit", type=int, default=6)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    slides = Path(args.slides)
    if not slides.exists():
        raise SystemExit(f"slides directory not found: {slides}")

    subprocess.run(
        [
            sys.executable,
            "scripts/qc_blur_experiment.py",
            "--slides",
            str(slides),
            "--config",
            args.config,
            "--out",
            str(out),
        ],
        check=True,
    )
    cfg = Config.load(args.config)
    result = run_stain_comparison(slides, out / "stain", cfg, limit=args.limit)
    print(f"stain comparison -> {result['figure']}")
    print(f"blur experiment   -> {out / 'qc_blur_curves.png'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
