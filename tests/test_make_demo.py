"""scripts/make_demo.py: the cut is built from the moments detected in the recording."""
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]


def _load():
    if importlib.util.find_spec("PIL") is None:
        pytest.skip("needs Pillow")
    spec = importlib.util.spec_from_file_location("make_demo", REPO / "scripts" / "make_demo.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["make_demo"] = mod
    spec.loader.exec_module(mod)
    return mod


def _events():
    return {"power_on": None, "power_off": None, "alert": 70.67, "alert_off": 89.67,
            "room1_present": [[10.17, 107.83], [117.17, 130.9]],
            "room2_present": [[102.17, 103.83], [108.83, 111.5], [116.0, 124.0]]}


def test_the_steps_cover_the_recording_in_order_without_gaps():
    m = _load()
    steps = m.build_timeline(_events(), 130.9)
    assert [s["clip"] for s in steps] == ["power-on", "sitting", "alert", "stand-up", "room2", "back"]
    for a, b in zip(steps, steps[1:]):
        assert a["end"] == pytest.approx(b["start"])
    assert all(s["end"] > s["start"] for s in steps)
    assert steps[0]["start"] >= 0 and steps[-1]["end"] <= 130.9


def test_the_moments_come_from_the_detection():
    m = _load()
    steps = m.build_timeline(_events(), 130.9)
    by = {s["clip"]: s for s in steps}
    # the first person in room 1 is at 10.17 s: the power-on clip shows the seconds before it
    assert by["power-on"]["start"] == pytest.approx(10.17 - 7.0)
    assert by["power-on"]["end"] == pytest.approx(10.17 + 9.0)
    # the alert was detected at 70.67 s: its clip starts a little before the banner
    assert by["alert"]["start"] == pytest.approx(70.67 - 2.5)
    # room 2's longest presence is 116.0-124.0 s; the clip leads it by 1.5 s
    assert by["room2"]["start"] == pytest.approx(116.0 - 1.5)
    # the long stretch of sitting is sped up, the alert itself is not
    assert by["sitting"]["speed"] == 6.0 and by["alert"]["speed"] == 1.0


def test_without_detections_the_cut_still_falls_back_to_something():
    m = _load()
    empty = {"power_on": None, "power_off": None, "alert": None, "alert_off": None,
             "room1_present": [], "room2_present": []}
    steps = m.build_timeline(empty, 130.9)
    assert all(s["end"] > s["start"] for s in steps)
    assert steps[0]["start"] >= 0 and steps[-1]["end"] <= 130.9


def test_the_picture_detectors_recognise_a_banner_and_a_running_system():
    m = _load()
    import numpy as np
    page = np.full((1262, 2548, 3), 21, np.uint8)             # BGR (21, 21, 21): the page's near-black
    assert not m.banner_on(page) and not m.running(page)
    banner = page.copy()
    x0, y0, x1, y1 = m.BANNER
    banner[y0:y1, x0:x1] = (14, 44, 56)                     # the banner's dark amber
    assert m.banner_on(banner)
    on = page.copy()
    bx0, by0, bx1, by1 = m.POWER_BUTTON
    on[by0:by1, bx0:bx1] = (20, 40, 200)                    # the red "关机" button
    assert m.running(on)
