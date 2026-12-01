"""Command-line interface: ``wsipipe <command> ...``."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from wsipipe import __version__
from wsipipe.config import load_config
from wsipipe.io.reader import SlideReader
from wsipipe.pipeline import (
    prepare_tissue,
    qc_slide,
    save_mask_outputs,
    save_tile_outputs,
    tile_slide,
)
from wsipipe.utils import save_json, set_seed


def _print_paths(title: str, paths: dict) -> None:
    print(title)
    for key, value in paths.items():
        print(f"  {key}: {value}")


def cmd_mask(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    set_seed(cfg.seed)
    with SlideReader(args.slide) as reader:
        tissue, _ = prepare_tissue(reader, cfg)
        paths = save_mask_outputs(reader, tissue, args.out, cfg)
        print(f"tissue fraction: {tissue.tissue_fraction:.4f}")
        _print_paths("mask outputs:", paths)
    return 0


def cmd_tiles(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.max_tiles is not None:
        cfg.tiling.max_tiles = args.max_tiles
    set_seed(cfg.seed)
    with SlideReader(args.slide) as reader:
        tissue, _ = prepare_tissue(reader, cfg)
        grid = tile_slide(reader, tissue, cfg)
        paths = save_tile_outputs(reader, grid, args.out, cfg)
        print(
            f"slide={grid.slide_id} level={grid.level} downsample={grid.downsample:.3f} "
            f"mpp={grid.mpp:.4f} tiles={len(grid.tiles)}"
        )
        _print_paths("tile outputs:", paths)
    return 0


def cmd_qc(args: argparse.Namespace) -> int:
    cfg = load_config(args.config)
    if args.max_tiles is not None:
        cfg.tiling.max_tiles = args.max_tiles
        cfg.qc.max_tiles = args.max_tiles
    set_seed(cfg.seed)
    with SlideReader(args.slide) as reader:
        tissue, _ = prepare_tissue(reader, cfg)
        grid = tile_slide(reader, tissue, cfg)
        qc_df, summary, paths = qc_slide(reader, grid, tissue, cfg, args.out)
        save_json(Path(args.out) / "run_meta.json", {"stage": "qc", "tiles": len(qc_df)})
        print(
            f"tiles={summary['tile_count']} pass_rate={summary['pass_rate']:.4f} "
            f"blurred={summary['percent_blurred']:.4f} ink={summary['percent_ink']:.4f} "
            f"fold={summary['percent_fold']:.4f}"
        )
        _print_paths("qc outputs:", paths)
    return 0


def cmd_run(args: argparse.Namespace) -> int:
    from wsipipe.infer.run import run_slide

    cfg = load_config(args.config)
    if args.max_tiles is not None:
        cfg.tiling.max_tiles = args.max_tiles
        cfg.qc.max_tiles = args.max_tiles
    if args.stain_method is not None:
        cfg.stain.method = args.stain_method
    set_seed(cfg.seed)
    result = run_slide(
        slide_path=args.slide,
        cfg=cfg,
        out_dir=args.out,
        weights=args.weights,
        device=args.device or cfg.model.device,
    )
    probs = result.get("probabilities", {})
    mean_prob = probs.get("mean_probability")
    base = f"tiles={result['tiles_total']} qc_passed={result['tiles_passed']} scored={result['tiles_scored']}"
    if mean_prob is not None:
        print(f"{base} mean_prob={mean_prob:.4f}")
    else:
        print(base)
    _print_paths("run outputs:", result["artifacts"])
    return 0


def cmd_stain_compare(args: argparse.Namespace) -> int:
    from wsipipe.stain.compare import run_stain_comparison

    cfg = load_config(args.config)
    set_seed(cfg.seed)
    result = run_stain_comparison(Path(args.slides), Path(args.out), cfg, limit=args.limit)
    print(f"compared {result['slides']} slides -> {result['figure']}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="wsipipe",
        description="Mini whole-slide-image analysis pipeline (research prototype, not for clinical use).",
    )
    p.add_argument("--version", action="version", version=f"wsipipe {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    def common(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--slide", required=True, help="path to .svs/.tif/.ndpi slide")
        sp.add_argument("--config", default="configs/default.yaml")
        sp.add_argument("--out", required=True, help="output directory")
        sp.add_argument("--max-tiles", type=int, default=None)

    sp = sub.add_parser("mask", help="tissue mask + overlay")
    common(sp)
    sp.set_defaults(func=cmd_mask)

    sp = sub.add_parser("tiles", help="generate tile coordinates")
    common(sp)
    sp.set_defaults(func=cmd_tiles)

    sp = sub.add_parser("qc", help="per-tile QC + per-slide report")
    common(sp)
    sp.set_defaults(func=cmd_qc)

    sp = sub.add_parser("run", help="end-to-end slide -> heatmap + metrics")
    common(sp)
    sp.add_argument("--weights", default=None, help="override model checkpoint")
    sp.add_argument("--device", default=None)
    sp.add_argument("--stain-method", default=None, choices=["none", "reinhard", "macenko"])
    sp.set_defaults(func=cmd_run)

    sp = sub.add_parser("stain-compare", help="before/after stain normalization figure")
    sp.add_argument("--slides", required=True, help="directory containing slides")
    sp.add_argument("--config", default="configs/default.yaml")
    sp.add_argument("--out", required=True)
    sp.add_argument("--limit", type=int, default=4)
    sp.set_defaults(func=cmd_stain_compare)

    return p


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    sys.exit(main())
