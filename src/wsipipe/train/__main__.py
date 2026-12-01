"""Run training: python -m wsipipe.train --config configs/train_smoke.yaml"""

from __future__ import annotations

import argparse
import sys

from wsipipe.config import TrainPipelineConfig
from wsipipe.train.engine import fit
from wsipipe.utils import save_json


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Train the wsipipe patch classifier")
    ap.add_argument("--config", required=True)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args(argv)
    cfg = TrainPipelineConfig.load(args.config)
    if args.epochs is not None:
        cfg.train.epochs = args.epochs
    if args.output_dir is not None:
        cfg.train.output_dir = args.output_dir
    metrics = fit(cfg)
    save_json(f"{cfg.train.output_dir}/run_summary.json", {"provenance": metrics.get("provenance")})
    print(f"best checkpoint: {cfg.train.output_dir}/best.pt")
    if metrics.get("test"):
        t = metrics["test"]
        print(
            f"test: auc={t.get('auc', float('nan')):.4f} f1={t.get('f1', float('nan')):.4f} "
            f"precision={t.get('precision', float('nan')):.4f} recall={t.get('recall', float('nan')):.4f}"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
