"""scripts/exp5_two_vs_three.py and scripts/plot_benchmarks.py: the beat rule that picks
the frames of the two-device simulation, the figures redrawn from the committed
docs/figures/evidence.json alone (no data/ needed), and that the evidence file carries no
machine's path or address.  Needs matplotlib for the drawing test; skipped without it."""

import importlib.util
import json
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
FIGURES = ("detection_posture.png", "keypoints_agreement.png", "latency_segments.png", "sit_timeline.png",
           "exp5_two_vs_three.png")


def load(name: str):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_the_two_device_simulation_keeps_every_other_frame_by_the_baseline_beat_rule():
    X = load("exp5_two_vs_three")
    # the camera's beat (board-notes 1.7): 32 / 32 / 36 ms, 30 frames/s
    gaps = [0.032, 0.032, 0.036] * 3000
    stamps, t = [1000.0], 1000.0
    for g in gaps[:-1]:
        t += g
        stamps.append(t)
    keep = X.kept_frames(stamps)
    assert keep[0] == 0 and len(keep) == 4500                         # every second frame at 15 frames/s
    assert all(b - a == 2 for a, b in zip(keep, keep[1:]))
    assert X.pct(1, 3) == 33.3 and X.pct(0, 0) is None
    assert X.mean([1.0, 2.0]) == 1.5 and X.mean([]) is None


def test_the_evidence_carries_no_machine_path_or_address():
    text = (REPO / "docs" / "figures" / "evidence.json").read_text(encoding="utf-8")
    # a drive letter, another machine's temp, a home directory of some user, a Tailscale (CGNAT) address
    for pattern in (r"[A-Za-z]:\\\\", r"/c/temp", r"Users[\\/]", r"/home/[^/]+/", r"\b100\.(?:6[4-9]|[7-9]\d|1[01]\d|12[0-7])\.\d+\.\d+\b"):
        assert not re.search(pattern, text), pattern
    ev = json.loads(text)
    assert set(ev) >= {"stills", "exp5", "latency", "sit_timeline", "pc_side", "sources"}
    sources = [v for v in ev["sources"].values() for v in (v.values() if isinstance(v, dict) else [v])]
    assert sources and all(str(v).startswith(("data/", "docs/")) for v in sources)
    for s in ev["stills"].values():
        assert set(s) == {"kps025", "kps040"} and all("agreement" in v for v in s.values())


def test_the_figures_redraw_from_the_committed_evidence_alone():
    pytest.importorskip("matplotlib")
    X = load("plot_benchmarks")
    ev = json.loads(X.EVIDENCE.read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory() as d:          # not pytest's tmp_path: not writable on this machine
        out = Path(d) / "figures"
        written = X.draw(ev, out)
        assert written == list(FIGURES)
        for name in FIGURES:
            data = (out / name).read_bytes()
            assert data[:8] == b"\x89PNG\r\n\x1a\n" and len(data) > 10000
    tr = X.Labels()
    assert isinstance(tr.zh, bool) and tr("坐", "sitting") in ("坐", "sitting")


def test_read_trace_keeps_the_changes_and_a_stride():
    X = load("plot_benchmarks")
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "trace.csv"
        rows = ["clip_t,t_pc,sit_s,occupancy,posture", "0.0,1.0,0.0,present,sitting", "0.1,1.1,0.1,present,sitting",
                "0.2,1.2,0.2,present,sitting", "0.3,1.3,0.3,present,standing", "0.4,1.4,0.0,empty,None",
                "0.5,1.5,0.0,empty,None", ",1.6,0.0,empty,None", "0.6,1.6,0.0,empty,None", "0.7,1.7,0.0,empty,None"]
        path.write_text("\n".join(rows) + "\n", encoding="utf-8")
        t = X.read_trace(path, stride=3)
        assert X.read_trace(path, stride=1)[-1][0] == 0.7             # the row without a clip time is skipped
    assert [r[0] for r in t] == [0.0, 0.3, 0.4, 0.6]                 # the stride, then every change of label or occupancy
    assert t[1] == [0.3, 0.3, "standing", "present"] and t[2] == [0.4, 0.0, "none", "empty"]
