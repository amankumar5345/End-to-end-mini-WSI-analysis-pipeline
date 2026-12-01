"""Tests for CAMELYON16 annotation parsing and tile labelling (synthetic XML)."""

from __future__ import annotations

import pandas as pd

from wsipipe.data.labels import (
    _is_tumour_group,
    class_balance,
    label_tiles,
    parse_camelyon_xml_string,
    tumour_coverage,
)

SYNTHETIC_XML = """<?xml version="1.0"?>
<ASAP_Annotations>
  <Annotations>
    <Annotation Name="Annotation 0" Type="Polygon" PartOfGroup="Tumor" Coordinates="0">
      <Coordinates>
      <Coordinate Order="0" X="0" Y="0"/>
      <Coordinate Order="1" X="128" Y="0"/>
      <Coordinate Order="2" X="128" Y="64"/>
      <Coordinate Order="3" X="0" Y="64"/>
      </Coordinates>
    </Annotation>
    <Annotation Name="Annotation 1" Type="Polygon" PartOfGroup="_2" Coordinates="0">
      <Coordinates>
      <Coordinate Order="0" X="300" Y="300"/>
      <Coordinate Order="1" X="400" Y="300"/>
      <Coordinate Order="2" X="400" Y="400"/>
      <Coordinate Order="3" X="300" Y="400"/>
      </Coordinates>
    </Annotation>
  </Annotations>
  <AnnotationGroups>
    <Group Name="Tumor" PartOfGroup="None" Color="#F4FA58"/>
    <Group Name="Exclude" PartOfGroup="_2" Color="#000000"/>
  </AnnotationGroups>
</ASAP_Annotations>
"""


def _tiles() -> pd.DataFrame:
    base = {
        "slide_id": "slide_a",
        "level": 0,
        "mpp": 0.5,
        "tissue_fraction": 0.9,
    }
    return pd.DataFrame(
        [
            {**base, "tile_id": "tumor", "x": 0, "y": 0, "size": 64},
            {**base, "tile_id": "normal", "x": 512, "y": 512, "size": 64},
            {**base, "tile_id": "ambiguous", "x": 0, "y": 0, "size": 256},
            {**base, "tile_id": "half", "x": 0, "y": 0, "size": 128},
        ]
    )


def test_parse_only_tumour_groups():
    polys = parse_camelyon_xml_string(SYNTHETIC_XML)
    assert len(polys) == 1
    assert polys[0].group == "Tumor"
    assert polys[0].polygon.area == 128 * 64


def test_tumour_coverage():
    polys = parse_camelyon_xml_string(SYNTHETIC_XML)
    assert tumour_coverage(0, 0, 64, 64, polys) == 1.0
    assert tumour_coverage(512, 512, 64, 64, polys) == 0.0
    cov = tumour_coverage(0, 0, 256, 256, polys)
    assert abs(cov - (128 * 64) / (256 * 256)) < 1e-9


def test_tile_labels_and_ambiguity_removal():
    polys = parse_camelyon_xml_string(SYNTHETIC_XML)
    labelled = label_tiles(_tiles(), polys, downsample_by_level={0: 1.0})
    by_id = labelled.set_index("tile_id")
    assert by_id.loc["tumor", "label"] == 1
    assert by_id.loc["normal", "label"] == 0
    assert by_id.loc["half", "label"] == 1  # exactly 50% coverage meets threshold
    assert "ambiguous" not in by_id.index


def test_tile_labels_threshold_changes_result():
    polys = parse_camelyon_xml_string(SYNTHETIC_XML)
    labelled = label_tiles(_tiles(), polys, downsample_by_level={0: 1.0}, tumour_threshold=0.6)
    assert "half" not in labelled["tile_id"].tolist()
    assert "tumor" in labelled["tile_id"].tolist()


def test_downsample_scales_tile_area():
    polys = parse_camelyon_xml_string(SYNTHETIC_XML)
    tiles = pd.DataFrame(
        [{"tile_id": "x", "slide_id": "s", "x": 0, "y": 0, "level": 1, "size": 256}]
    )
    labelled = label_tiles(tiles, polys, downsample_by_level={1: 2.0})
    # 512x512 physical tile -> polygon covers only 128*64 / 512^2 = 3.1%
    assert labelled.empty


def test_class_balance_counts():
    manifest = pd.DataFrame(
        {
            "slide_id": ["s1", "s1", "s2", "s2"],
            "label": [1, 1, 0, 0],
        }
    )
    bal = class_balance(manifest)
    assert bal["overall"]["tiles"] == 4
    assert bal["overall"]["tiles_tumour"] == 2
    assert bal["overall"]["slides_tumour"] == 1


def test_camelyon_group_conventions():
    # Official CAMELYON16: direct "Tumor" annotations, or numeric _0/_1 tumor
    # and _2 cut-out/non-tumor.
    assert _is_tumour_group("Tumor", {"None": "Tumor"})
    assert _is_tumour_group("_0", {})
    assert _is_tumour_group("_1", {})
    assert not _is_tumour_group("_2", {})
    assert not _is_tumour_group("Exclude", {"Exclude": "Exclude"})
    assert not _is_tumour_group("Normal", {"Normal": "Normal"})
