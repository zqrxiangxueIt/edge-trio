"""Where in the room a person is: the calibrated zones only (docs/design.md 5.4).

Labels: ``bed``, ``sofa``, ``chair``, ``desk``, ``floor``, ``other``.  There
is no unknown: the foot point (bottom-centre of the person box) is inside a
calibrated rectangle or it is not.

* Overlapping zones resolve in the order bed, sofa, chair, desk.
* No zone hit: ``floor`` when the room has at least one zone, ``other`` when
  it has none.
* The SSD ``chair`` / ``sofa`` boxes are NOT used for location (design 5.2,
  5.4); they are drawn on the dashboard and used in experiments only.

A zone rectangle is in ``obs`` pixels.  The background photo it is drawn on
is a ``capture`` -- same field of view and size as ``obs`` (design 5.4) -- so
the rectangle is used as is.  After the camera or the furniture moves, the
zones must be redrawn.

``data/zones.json`` (design 5.4) is one object per room, each a list of
``{"kind": ..., "box": [x1, y1, x2, y2]}``.  ``kind`` may be written with the
zone label or with the detector's class name in either spelling, VOC or COCO
(``sofa`` / ``couch``, ``diningtable`` / ``dining table``); the canonical
table itself lives in ``common/classes.py`` once that lands.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from .posture import as_box

BED, SOFA, CHAIR, DESK = "bed", "sofa", "chair", "desk"
FLOOR, OTHER = "floor", "other"
ZONE_ORDER = (BED, SOFA, CHAIR, DESK)          # priority when zones overlap
REST_ZONES = (BED, SOFA)                       # a room with one of these can judge falls
LOCATION_LABELS = ZONE_ORDER + (FLOOR, OTHER)

_ZONE_ALIASES = {
    "bed": BED,
    "sofa": SOFA, "couch": SOFA,            # VOC sofa, COCO couch (design 3.2)
    "chair": CHAIR,
    "desk": DESK, "table": DESK,
    "dining table": DESK, "diningtable": DESK,   # COCO / VOC spelling of the table class
}


def canonical_zone_kind(name: str) -> str:
    """Zone label for a kind written as a zone label or a VOC / COCO class name.

    Lower-cased, underscores and hyphens read as spaces; anything else is a
    ValueError rather than a silent ``other``.
    """
    if not isinstance(name, str):
        raise ValueError(f"zone kind must be a string, got {type(name).__name__}")
    key = name.strip().lower().replace("_", " ").replace("-", " ")
    try:
        return _ZONE_ALIASES[key]
    except KeyError:
        raise ValueError(
            f"unknown zone kind {name!r}, expected one of {sorted(_ZONE_ALIASES)}") from None


@dataclass(frozen=True)
class Zone:
    """A calibrated rectangle and what is on it."""

    kind: str
    box: tuple[float, float, float, float]

    def __post_init__(self) -> None:
        object.__setattr__(self, "kind", canonical_zone_kind(self.kind))
        object.__setattr__(self, "box", as_box(self.box))

    def contains(self, x: float, y: float) -> bool:
        x1, y1, x2, y2 = self.box
        return x1 <= x <= x2 and y1 <= y <= y2


def foot_point(box) -> tuple[float, float]:
    """Bottom-centre of a person box: the point that decides the location."""
    x1, _, x2, y2 = as_box(box)
    return (x1 + x2) / 2.0, y2


def locate(box, zones) -> str:
    """Location label of a person box given the room's zones (design 5.4)."""
    fx, fy = foot_point(box)
    for kind in ZONE_ORDER:
        if any(z.kind == kind and z.contains(fx, fy) for z in zones):
            return kind
    return FLOOR if len(zones) > 0 else OTHER


def rest_zone_present(zones) -> bool:
    """True when the room has a bed or a sofa zone: falls and inactivity can be judged."""
    return any(z.kind in REST_ZONES for z in zones)


def parse_zones(data) -> dict[str, list[Zone]]:
    """`{room: [{"kind": ..., "box": [...]}, ...]}` as read from zones.json."""
    if not isinstance(data, dict):
        raise ValueError("zones must be an object of room -> list")
    out: dict[str, list[Zone]] = {}
    for room, items in data.items():
        if not isinstance(items, list):
            raise ValueError(f"zones[{room!r}] must be a list, got {type(items).__name__}")
        try:
            out[room] = [Zone(item["kind"], item["box"]) for item in items]
        except (KeyError, TypeError) as e:
            raise ValueError(f"zones[{room!r}]: each zone needs a kind and a box") from e
    return out


def load_zones(path) -> dict[str, list[Zone]]:
    """Read data/zones.json.  A malformed file is a ValueError, not silence:
    a silently empty calibration would turn fall detection off unnoticed."""
    text = Path(path).read_text(encoding="utf-8")
    try:
        data = json.loads(text)
    except ValueError as e:
        raise ValueError(f"{path}: not valid JSON ({e})") from e
    return parse_zones(data)
