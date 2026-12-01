"""Create a slide-level split file from an existing tile manifest.

Useful for any dataset (CAMELYON16, local slides, synthetic smoke test):
    python scripts/make_splits.py --manifest M.parquet --out DIR
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from wsipipe.data.labels import class_balance
from wsipipe.data.split import split_slides, split_summary, write_split_files
from wsipipe.utils import save_json


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--val-fraction", type=float, default=0.15)
    ap.add_argument("--test-fraction", type=float, default=0.15)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    manifest = (
        pd.read_parquet(args.manifest)
        if args.manifest.endswith(".parquet")
        else pd.read_csv(args.manifest)
    )
    splits = split_slides(
        manifest,
        val_fraction=args.val_fraction,
        test_fraction=args.test_fraction,
        seed=args.seed,
    )
    out = Path(args.out)
    paths = write_split_files(splits, manifest, out)
    summary = split_summary(splits)
    print(summary.to_string(index=False))
    save_json(out / "class_balance.json", class_balance(manifest, splits))
    splits.to_csv(paths["splits"], index=False)
    print(f"wrote {paths['splits']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
