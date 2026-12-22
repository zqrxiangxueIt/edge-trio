"""locate(): zone-calibrated location (design 5.4): foot point, priority, floor vs
other, VOC / COCO class names, error paths."""

import json
import os
import tempfile

import pytest

from pc.activity.location import (BED, CHAIR, DESK, FLOOR, OTHER, SOFA, Zone,
                                  canonical_zone_kind, foot_point, locate,
                                  load_zones, parse_zones, rest_zone_present)

BED_ZONE = Zone("bed", [0.0, 0.0, 300.0, 200.0])
SOFA_ZONE = Zone("sofa", [400.0, 0.0, 600.0, 150.0])
CHAIR_ZONE = Zone("chair", [700.0, 300.0, 800.0, 400.0])
ZONES = [BED_ZONE, SOFA_ZONE, CHAIR_ZONE]


def box_with_foot(fx, fy):
    """A person box whose bottom-centre is (fx, fy)."""
    return [fx - 40.0, fy - 300.0, fx + 40.0, fy]


def test_foot_point_is_the_bottom_centre():
    assert foot_point([10.0, 20.0, 30.0, 40.0]) == (20.0, 40.0)


@pytest.mark.parametrize("zone, want", [(BED_ZONE, BED), (SOFA_ZONE, SOFA), (CHAIR_ZONE, CHAIR)])
def test_foot_point_inside_a_zone(zone, want):
    x1, y1, x2, y2 = zone.box
    assert locate(box_with_foot((x1 + x2) / 2, (y1 + y2) / 2), ZONES) == want


def test_zone_edges_are_inclusive():
    assert locate(box_with_foot(300.0, 200.0), ZONES) == BED
    assert locate(box_with_foot(0.0, 0.0), ZONES) == BED


def test_only_the_foot_point_counts():
    """A standing person whose body overlaps the bed but whose feet are on the floor is on the floor."""
    assert locate([200.0, 0.0, 280.0, 400.0], ZONES) == FLOOR
    assert locate(box_with_foot(240.0, 160.0), ZONES) == BED


def test_no_hit_is_floor_when_the_room_has_zones():
    assert locate(box_with_foot(350.0, 450.0), ZONES) == FLOOR


def test_no_zones_means_other():
    assert locate(box_with_foot(350.0, 450.0), []) == OTHER
    assert locate(box_with_foot(350.0, 450.0), ()) == OTHER


def test_overlaps_resolve_in_the_order_bed_sofa_chair_desk():
    order = [BED, SOFA, CHAIR, DESK]
    for i, want in enumerate(order):
        zones = [Zone(k, [0.0, 0.0, 100.0, 100.0]) for k in order[i:]]
        assert locate(box_with_foot(50.0, 50.0), zones) == want
    zones = [Zone(DESK, [0, 0, 100, 100]), Zone(SOFA, [0, 0, 100, 100])]
    assert locate(box_with_foot(50.0, 50.0), zones) == SOFA


def test_rest_zone_needs_a_bed_or_a_sofa():
    assert rest_zone_present([BED_ZONE]) and rest_zone_present([SOFA_ZONE])
    assert rest_zone_present([CHAIR_ZONE, Zone("desk", [0, 0, 1, 1])]) is False
    assert rest_zone_present([]) is False


@pytest.mark.parametrize("name, want", [
    ("bed", BED), ("Bed", BED),
    ("sofa", SOFA), ("couch", SOFA), ("Couch", SOFA), ("SOFA", SOFA),   # VOC / COCO
    ("chair", CHAIR),
    ("desk", DESK), ("table", DESK),
    ("dining table", DESK), ("diningtable", DESK), ("dining_table", DESK), ("DiningTable", DESK),
])
def test_zone_kind_accepts_voc_and_coco_names(name, want):
    assert canonical_zone_kind(name) == want
    assert Zone(name, [0, 0, 1, 1]).kind == want


@pytest.mark.parametrize("name", ["armchair", "tvmonitor", "", "person", None, 3])
def test_unknown_zone_kind_raises(name):
    with pytest.raises(ValueError):
        canonical_zone_kind(name)


@pytest.mark.parametrize("box", [[10, 0, 0, 10], [0, 0, 10], [0, 0, 10, float("nan")], None])
def test_zone_validates_its_box(box):
    with pytest.raises(ValueError):
        Zone("bed", box)


def test_locate_validates_the_person_box():
    with pytest.raises(ValueError):
        locate([10, 0, 0, 10], ZONES)


def test_parse_zones_roundtrip():
    data = {"room1": [{"kind": "bed", "box": [0, 0, 300, 200]}, {"kind": "couch", "box": [1, 2, 3, 4]}],
            "room2": []}
    out = parse_zones(data)
    assert set(out) == {"room1", "room2"}
    assert [z.kind for z in out["room1"]] == [BED, SOFA]
    assert out["room1"][0].box == (0.0, 0.0, 300.0, 200.0)


@pytest.mark.parametrize("data", [[], {"room1": {}}, {"room1": [{"box": [0, 0, 1, 1]}]},
                                  {"room1": [{"kind": "bed"}]}, {"room1": [{"kind": "x", "box": [0, 0, 1, 1]}]}])
def test_parse_zones_rejects_malformed_input(data):
    with pytest.raises(ValueError):
        parse_zones(data)


def test_load_zones_from_a_file():
    # board-notes.md 3: pytest's tmp_path is not writable on this machine
    with tempfile.TemporaryDirectory() as d:
        path = os.path.join(d, "zones.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"room1": [{"kind": "bed", "box": [0, 0, 300, 200]}]}, f)
        out = load_zones(path)
        assert out == {"room1": [BED_ZONE]}

        with open(path, "w", encoding="utf-8") as f:
            f.write("{not json")
        with pytest.raises(ValueError):
            load_zones(path)

    with pytest.raises(OSError):
        load_zones(os.path.join(tempfile.gettempdir(), "does-not-exist-zones.json"))
