"""CAMELYON16 XML annotation parsing and tile labelling.

The XML format is ASAP: polygons with a ``PartOfGroup`` reference to an
``AnnotationGroup``. Official CAMELYON16 files either use
``PartOfGroup="Tumor"`` directly, or the numeric convention ``_0``/``_1`` =
tumour and ``_2`` = cut-out/non-tumour. Exclude/Normal groups are always
excluded. This was verified against the official ``tumor_001.xml``,
``tumor_002.xml``, ``tumor_111.xml`` and ``test_001.xml`` files.

The parser and labelling rules are unit-tested, were checked on those four
official files, and were used for the real 12-slide CAMELYON16 training run
(results/camelyon16_*). See docs/decisions.md D8.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np
import pandas as pd
from shapely.geometry import Polygon, box
from shapely.strtree import STRtree

from wsipipe.tiling.geometry import tile_read_size

EXCLUDED_NAMES = ("exclude", "exclusion", "normal", "negative")


@dataclass(frozen=True)
class AnnotationPolygon:
    polygon: Polygon
    group: str


def _is_tumour_group(part_of_group: str, groups: dict[str, str]) -> bool:
    """Decide whether an ASAP group is tumour.

    CAMELYON16 files use either ``PartOfGroup="Tumor"`` directly or the
    numeric convention ``_0``/``_1`` = tumour and ``_2`` = cut-out/non-tumour
    (confirmed against the official annotations and DIDSR's data description).
    Group names containing "Exclude"/"Normal" always win as exclusions.
    """
    part = (part_of_group or "").strip()
    name = groups.get(part, "").strip()
    combined = f"{part} {name}".lower()
    if any(bad in combined for bad in EXCLUDED_NAMES):
        return False
    if part in {"_0", "_1"}:
        return True
    if part == "_2":
        return False
    return "tumour" in combined or "tumor" in combined


def parse_camelyon_xml(xml_path: str | Path) -> list[AnnotationPolygon]:
    """Parse tumour polygons from an ASAP/CAMELYON16 XML file."""
    tree = ET.parse(xml_path)
    root = tree.getroot()

    groups: dict[str, str] = {}
    for group in root.findall(".//AnnotationGroups/Group"):
        part = group.attrib.get("PartOfGroup", "")
        name = group.attrib.get("Name", "")
        groups[part] = name

    polygons: list[AnnotationPolygon] = []
    for ann in root.findall(".//Annotations/Annotation"):
        part = ann.attrib.get("PartOfGroup", "")
        if not _is_tumour_group(part, groups):
            continue
        coords: list[tuple[float, float]] = []
        for coord in ann.findall(".//Coordinate"):
            coords.append((float(coord.attrib["X"]), float(coord.attrib["Y"])))
        if len(coords) < 3:
            continue
        poly = Polygon(coords).buffer(0)  # fixes self-intersections
        if poly.is_empty or poly.area <= 0:
            continue
        polygons.append(AnnotationPolygon(polygon=poly, group=groups.get(part, part)))
    return polygons


def parse_camelyon_xml_string(xml_text: str) -> list[AnnotationPolygon]:
    """Same as :func:`parse_camelyon_xml` but from a string (used by tests)."""
    root = ET.fromstring(xml_text)

    groups: dict[str, str] = {}
    for group in root.findall(".//AnnotationGroups/Group"):
        groups[group.attrib.get("PartOfGroup", "")] = group.attrib.get("Name", "")

    polygons: list[AnnotationPolygon] = []
    for ann in root.findall(".//Annotations/Annotation"):
        part = ann.attrib.get("PartOfGroup", "")
        if not _is_tumour_group(part, groups):
            continue
        coords = [
            (float(c.attrib["X"]), float(c.attrib["Y"])) for c in ann.findall(".//Coordinate")
        ]
        if len(coords) < 3:
            continue
        poly = Polygon(coords).buffer(0)
        if poly.is_empty or poly.area <= 0:
            continue
        polygons.append(AnnotationPolygon(polygon=poly, group=groups.get(part, part)))
    return polygons


def tumour_coverage(
    x: int,
    y: int,
    width: float,
    height: float,
    polygons: list[AnnotationPolygon],
    tree: STRtree | None = None,
) -> float:
    """Fraction of a tile rectangle covered by tumour polygons."""
    if not polygons:
        return 0.0
    tile = box(x, y, x + width, y + height)
    if tree is None:
        geoms = [p.polygon for p in polygons]
        tree = STRtree(geoms)
    else:
        geoms = [p.polygon for p in polygons]
    idxs = tree.query(tile, predicate="intersects")
    if len(idxs) == 0:
        return 0.0
    inter_area = 0.0
    for i in np.atleast_1d(idxs):
        inter_area += tile.intersection(geoms[int(i)]).area
    return float(min(inter_area / tile.area, 1.0))


def label_tiles(
    tiles: pd.DataFrame,
    polygons: list[AnnotationPolygon],
    *,
    downsample_by_level: dict[int, float],
    tumour_threshold: float = 0.5,
    keep_ambiguous: bool = False,
) -> pd.DataFrame:
    """Add ``label`` (0 normal, 1 tumour) and ``tumour_fraction`` columns.

    * tumour if coverage >= ``tumour_threshold``
    * normal if coverage == 0
    * ambiguous tiles in between are dropped unless ``keep_ambiguous``.
    """
    if tiles.empty:
        out = tiles.copy()
        out["tumour_fraction"] = pd.Series(dtype=float)
        out["label"] = pd.Series(dtype=int)
        return out
    geoms = [p.polygon for p in polygons]
    tree = STRtree(geoms) if geoms else None
    rows = []
    for row in tiles.itertuples(index=False):
        ds = float(downsample_by_level[int(row.level)])
        width = float(tile_read_size(row)) * ds
        height = width
        cov = tumour_coverage(int(row.x), int(row.y), width, height, polygons, tree)
        if cov >= tumour_threshold:
            label: int | None = 1
        elif cov == 0.0:
            label = 0
        else:
            label = None
        if label is None and not keep_ambiguous:
            continue
        d = row._asdict()
        d["tumour_fraction"] = cov
        d["label"] = label
        rows.append(d)
    out = pd.DataFrame(rows)
    if not out.empty:
        out["label"] = out["label"].astype(int)
    return out


def class_balance(manifest: pd.DataFrame, splits: pd.DataFrame | None = None) -> dict:
    """Tile- and slide-level class balance, optionally per split."""
    df = manifest.copy()
    if splits is not None:
        df = df.merge(
            splits[["slide_id", "split"]], on="slide_id", how="left", validate="many_to_one"
        )
        if df["split"].isna().any():
            raise ValueError("some tiles belong to slides missing from the split file")
        groups = df.groupby(["split", "label"]).size()
    else:
        groups = df.groupby("label").size()

    def block(sub: pd.DataFrame) -> dict:
        counts = sub["label"].value_counts().to_dict()
        total = len(sub)
        slides = sub.groupby("slide_id")["label"].max().to_dict()
        return {
            "tiles": total,
            "tiles_normal": int(counts.get(0, 0)),
            "tiles_tumour": int(counts.get(1, 0)),
            "tile_fraction_tumour": float(counts.get(1, 0) / total) if total else 0.0,
            "slides": int(sub["slide_id"].nunique()),
            "slides_tumour": int(sum(int(v) for v in slides.values())),
            "slides_normal": int(len(slides) - sum(int(v) for v in slides.values())),
        }

    out: dict = {"overall": block(df)}
    if splits is not None:
        out["by_split"] = {
            split: block(df[df["split"] == split]) for split in sorted(df["split"].unique())
        }
    out["counts"] = {str(k): int(v) for k, v in groups.items()}
    return out
