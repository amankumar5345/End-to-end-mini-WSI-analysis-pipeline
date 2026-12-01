"""Download the public OpenSlide sample slides (development data).

These are small, openly redistributable test images from the OpenSlide project
(not patient data). Total size is ~1.25 GB, well below the 2 GB guard rail.

Usage:
    python scripts/download_samples.py [--dest data/raw/openslide-sample]
"""

from __future__ import annotations

import argparse
import time
import urllib.request
from pathlib import Path

BASE = "https://openslide.cs.cmu.edu/download/openslide-testdata/Aperio"
FILES = [
    "CMU-1-Small-Region.svs",
    "CMU-1.svs",
    "CMU-2.svs",
    "CMU-3.svs",
    "JP2K-33003-1.svs",
    "JP2K-33003-2.svs",
    "CMU-1-JP2K-33005.svs",
]


def remote_size(url: str, retries: int = 5) -> int | None:
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, method="HEAD")
            with urllib.request.urlopen(req, timeout=60) as resp:
                return int(resp.headers.get("Content-Length", 0))
        except Exception as exc:
            print(f"  HEAD failed ({attempt + 1}/{retries}): {exc}")
            time.sleep(2 + attempt * 2)
    return None


def download(url: str, dest: Path, retries: int = 20) -> bool:
    expected = remote_size(url)
    if expected is None:
        print(f"  cannot determine size for {dest.name}")
        return False
    for attempt in range(retries):
        have = dest.stat().st_size if dest.exists() else 0
        if have >= expected:
            print(f"  {dest.name}: complete ({have / 1e6:.1f} MB)")
            return True
        headers = {"Range": f"bytes={have}-"} if have else {}
        req = urllib.request.Request(url, headers=headers)
        mode = "ab" if have else "wb"
        try:
            with urllib.request.urlopen(req, timeout=120) as resp, dest.open(mode) as fh:
                while True:
                    chunk = resp.read(1024 * 1024)
                    if not chunk:
                        break
                    fh.write(chunk)
        except Exception as exc:
            print(f"  {dest.name}: retry {attempt + 1}/{retries} after {exc}")
            time.sleep(3 + min(attempt, 10))
            continue
        if dest.stat().st_size >= expected:
            print(f"  {dest.name}: complete ({dest.stat().st_size / 1e6:.1f} MB)")
            return True
    print(f"  {dest.name}: FAILED after {retries} retries")
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/raw/openslide-sample")
    ap.add_argument("--only", nargs="*", default=None, help="subset of filenames to download")
    args = ap.parse_args()
    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    failures = []
    names = args.only if args.only else FILES
    for name in names:
        if name not in FILES:
            print(f"unknown sample: {name}")
            failures.append(name)
            continue
        print(f"downloading {name}")
        if not download(f"{BASE}/{name}", dest / name):
            failures.append(name)
    if failures:
        print("FAILED:", failures)
        return 1
    print("all sample slides downloaded")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
