"""Download a balanced CAMELYON16 subset from the public AWS Open Data bucket.

No Kaggle token or registration is needed for this mirror:

    https://camelyon-dataset.s3.amazonaws.com/CAMELYON16/

The notebook uses this script on Colab/Kaggle. It is resumable, verifies file
sizes, and refuses to start a download larger than --max-gb unless --yes is
given. Slides are 0.9-3.1 GB each.
"""

from __future__ import annotations

import argparse
import json
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

BASE = "https://camelyon-dataset.s3.amazonaws.com"
PREFIX = "CAMELYON16/images/"
ANNOTATION_PREFIX = "CAMELYON16/annotations/"

# Official README: these tumour slides have non-exhaustive annotations.
NON_EXHAUSTIVE_TUMOR = {
    "tumor_010",
    "tumor_015",
    "tumor_018",
    "tumor_020",
    "tumor_025",
    "tumor_029",
    "tumor_033",
    "tumor_034",
    "tumor_044",
    "tumor_046",
    "tumor_051",
    "tumor_054",
    "tumor_055",
    "tumor_056",
    "tumor_067",
    "tumor_079",
    "tumor_085",
    "tumor_092",
    "tumor_095",
    "tumor_110",
}


@dataclass(frozen=True)
class SlideObject:
    key: str
    size: int
    kind: str  # normal | tumor

    @property
    def name(self) -> str:
        return Path(self.key).name

    @property
    def stem(self) -> str:
        return Path(self.key).stem


def list_images(timeout: int = 60) -> dict[str, int]:
    """Return ``key -> size`` for every CAMELYON16 slide in the public bucket."""
    catalog: dict[str, int] = {}
    token: str | None = None
    while True:
        query = f"?list-type=2&prefix={PREFIX}&max-keys=1000"
        if token:
            query += f"&continuation-token={urllib.parse.quote(token, safe='')}"
        with urllib.request.urlopen(f"{BASE}/{query}", timeout=timeout) as response:
            root = ET.fromstring(response.read())
        namespace = {"s3": "http://s3.amazonaws.com/doc/2006-03-01/"}
        for item in root.findall("s3:Contents", namespace):
            key = item.findtext("s3:Key", default="", namespaces=namespace)
            size = int(item.findtext("s3:Size", default="0", namespaces=namespace))
            if key.endswith(".tif"):
                catalog[key] = size
        truncated = root.findtext("s3:IsTruncated", default="false", namespaces=namespace)
        if truncated != "true":
            break
        token = root.findtext("s3:NextContinuationToken", default=None, namespaces=namespace)
        if not token:
            break
    return catalog


def choose_balanced(
    catalog: dict[str, int],
    *,
    n_per_class: int = 5,
    exclude_tumor: set[str] | None = None,
) -> list[SlideObject]:
    """Pick the smallest exhaustive slides, balanced normal/tumour."""
    exclude = NON_EXHAUSTIVE_TUMOR if exclude_tumor is None else exclude_tumor
    chosen: list[SlideObject] = []
    for kind, prefix in (("normal", "normal_"), ("tumor", "tumor_")):
        candidates = []
        for key, size in catalog.items():
            name = Path(key).name
            if not name.startswith(prefix) or not name.endswith(".tif"):
                continue
            stem = Path(key).stem
            if kind == "tumor" and stem in exclude:
                continue
            candidates.append((size, key))
        candidates.sort()
        if len(candidates) < n_per_class:
            raise ValueError(
                f"only {len(candidates)} usable {kind} slides; asked for {n_per_class}"
            )
        for size, key in candidates[:n_per_class]:
            chosen.append(SlideObject(key=key, size=size, kind=kind))
    return chosen


def choose_explicit(catalog: dict[str, int], names: list[str]) -> list[SlideObject]:
    wanted = {name if name.endswith(".tif") else f"{name}.tif" for name in names}
    chosen = []
    for key, size in catalog.items():
        if Path(key).name in wanted:
            kind = "tumor" if Path(key).name.startswith("tumor_") else "normal"
            chosen.append(SlideObject(key=key, size=size, kind=kind))
    missing = wanted - {obj.name for obj in chosen}
    if missing:
        raise ValueError(f"slides not found in bucket: {sorted(missing)}")
    return chosen


def human_size(size: int) -> str:
    return f"{size / (1024**3):.2f} GB" if size >= 1024**3 else f"{size / (1024**2):.1f} MB"


def _download(url: str, dest: Path, expected: int, *, retries: int = 20) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size == expected:
        print(f"  exists: {dest.name} ({human_size(expected)})")
        return
    for attempt in range(1, retries + 1):
        have = dest.stat().st_size if dest.exists() else 0
        if have > expected:
            print(
                f"  {dest.name}: local file is {human_size(have)}, expected {human_size(expected)}; restarting"
            )
            dest.unlink(missing_ok=True)
            have = 0
        if have == expected:
            return
        headers = {"Range": f"bytes={have}-"} if have else {}
        request = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(request, timeout=120) as response:
                if have and getattr(response, "status", 200) == 200:
                    # Server ignored Range; restart cleanly.
                    have = 0
                    dest.unlink(missing_ok=True)
                mode = "ab" if have else "wb"
                with dest.open(mode) as fh:
                    total = have
                    next_report = 0
                    while True:
                        chunk = response.read(4 * 1024 * 1024)
                        if not chunk:
                            break
                        fh.write(chunk)
                        total += len(chunk)
                        if total >= next_report:
                            print(
                                f"  {dest.name}: {human_size(total)} / {human_size(expected)}",
                                flush=True,
                            )
                            next_report = total + 256 * 1024 * 1024
        except Exception as exc:
            print(f"  retry {attempt}/{retries} for {dest.name}: {exc}", flush=True)
            time.sleep(min(2 * attempt, 20))
            continue
        if dest.exists() and dest.stat().st_size == expected:
            print(f"  done: {dest.name} ({human_size(expected)})")
            return
    raise RuntimeError(f"download failed after {retries} retries: {url}")


def download_annotations(selected: list[SlideObject], dest: Path) -> list[Path]:
    annotation_dir = dest / "training" / "annotations"
    annotation_dir.mkdir(parents=True, exist_ok=True)
    out: list[Path] = []
    for obj in selected:
        if obj.kind != "tumor":
            continue
        url = f"{BASE}/{ANNOTATION_PREFIX}{obj.stem}.xml"
        target = annotation_dir / f"{obj.stem}.xml"
        if target.exists():
            out.append(target)
            continue
        with urllib.request.urlopen(url, timeout=60) as response:
            target.write_bytes(response.read())
        out.append(target)
        print(f"  annotation: {target.name} ({target.stat().st_size / 1024:.0f} KB)")
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dest", default="data/raw/camelyon16")
    ap.add_argument("--n-per-class", type=int, default=5)
    ap.add_argument("--slides", nargs="*", default=None)
    ap.add_argument("--max-gb", type=float, default=2.0)
    ap.add_argument("--yes", action="store_true", help="allow downloads above --max-gb")
    ap.add_argument("--list", action="store_true", help="print selection and exit")
    ap.add_argument("--annotations-only", action="store_true")
    args = ap.parse_args()

    print("Reading public CAMELYON16 bucket index (no credentials)…")
    catalog = list_images()
    print(f"found {len(catalog)} slides")

    selected = (
        choose_explicit(catalog, args.slides)
        if args.slides
        else choose_balanced(catalog, n_per_class=args.n_per_class)
    )
    total = sum(obj.size for obj in selected)
    print(f"\nselected {len(selected)} slides, total {human_size(total)}:")
    for obj in selected:
        print(f"  {obj.kind:6s} {obj.name:18s} {human_size(obj.size)}")

    if args.list:
        return 0
    if total > args.max_gb * 1024**3 and not args.yes:
        print(
            f"\nRefusing: {human_size(total)} exceeds --max-gb {args.max_gb:.1f}. "
            "Re-run with --yes after confirming disk/transfer."
        )
        return 2

    dest = Path(args.dest)
    manifest = {
        "source": f"{BASE}/CAMELYON16/",
        "license": "CC0 (CAMELYON16 public AWS Open Data)",
        "downloaded_at": datetime.now(timezone.utc).isoformat(),
        "slides": [asdict(obj) for obj in selected],
        "total_bytes": total,
    }
    if not args.annotations_only:
        for obj in selected:
            print(f"\ndownloading {obj.name}")
            _download(
                f"{BASE}/{obj.key}",
                dest / "training" / obj.kind / obj.name,
                obj.size,
            )
    download_annotations(selected, dest)
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "download_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nwrote {dest / 'download_manifest.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
