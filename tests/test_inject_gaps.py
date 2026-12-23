"""scripts/inject_gaps.py: missed detections and outages put into a recording, and the
numbers of optimization-plan items 4 and 6 read off it -- on synthetic records paced by the
real capture timestamps of desk_walk (tests/fixtures/desk_walk_capture.ts: the recorder's
.ts, 9000 frames), through the real Pipeline, without a board.  The recording itself and the
clip are not in the repo; scripts/inject_gaps.py --run <run dir> does the same on them."""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest

import synth_obs as so
from a_edge.sources import read_capture_stamps
from common.protocol import decode_obs_message
from pc.records import Recording

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("inject_gaps", REPO / "scripts" / "inject_gaps.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["inject_gaps"] = mod
    spec.loader.exec_module(mod)
    return mod


X = load()

T0 = 1_800_000.0          # PC wall clock of clip time 0
OFF_BP = -1.0             # t_B - t_PC
LATENCY = 0.04            # capture to the PC's receive time
STAMPS = read_capture_stamps(REPO / "tests" / "fixtures" / "desk_walk_capture.ts")


def seated_recording(seconds: float, every: int = 2, stride: int = 1):
    """``(axis, records)``: one seated person, a record for every ``every``-th frame of the
    clip (B takes every second frame of the 30 fps source).  ``stride`` 1: A sent every frame,
    so ``a_seq`` is the clip's frame number; 2: A sent every second frame and numbered only
    those (``--sample-every 2``), so ``a_seq`` k is clip frame 2k - 1."""
    axis = X.ClipAxis(STAMPS, stride)
    recs, seq = [], 0
    for a_seq in range(1, len(STAMPS) // stride + 1):
        t = axis.at(a_seq)
        if t >= seconds:
            break
        if (a_seq - 1) % every:
            continue
        seq += 1
        recs.append((so.make_obs("room1", seq, T0 + t + OFF_BP, [so.SIT], a_seq=a_seq), T0 + t + LATENCY))
    return axis, recs


def in_window(records, axis, t0, gap_s):
    return [rec for rec, _ in records if axis.at(rec.a_seq) is not None and t0 <= axis.at(rec.a_seq) < t0 + gap_s]


def replay(records, config, axis, gaps=()):
    """``apply_gaps`` (if any), then through the pipeline; returns the metrics."""
    recs, done = X.apply_gaps(records, axis, gaps) if gaps else (records, [])
    res = X.replay(X.encode(recs), config, OFF_BP, T0, axis)
    return X.metrics(res, gaps), res, done


# ------------------------------------------------------------------ the axis --

def test_a_gap_is_t_colon_g():
    assert X.parse_gap("170:10.7") == (170.0, 10.7) and X.parse_gap("0:1") == (0.0, 1.0)
    for bad in ("170", "170:", ":3", "170:0", "-1:3", "a:3", "1:b"):
        with pytest.raises(ValueError):
            X.parse_gap(bad)


def test_clip_time_follows_the_frames_a_sent():
    """A numbers the frames it sends; with every frame sent (the replays before A's
    --sample-every 2) a_seq k is clip frame k - 1."""
    axis = X.ClipAxis(STAMPS)
    assert len(STAMPS) == 9000 and axis.at(1) == 0.0
    assert axis.at(2) == pytest.approx(STAMPS[1] - STAMPS[0])
    assert axis.at(9000) == pytest.approx(STAMPS[-1] - STAMPS[0])          # 300.05 s
    assert axis.at(9001) is None and axis.at(None) is None and axis.at(0) is None
    _, recs = seated_recording(4.0)
    assert axis.time_base(recs, OFF_BP) == pytest.approx(T0)
    every2, recs2 = seated_recording(4.0, every=1, stride=2)           # A sent every second frame and numbered those
    assert [r.a_seq for r, _ in recs2[:3]] == [1, 2, 3] and every2.at(2) == pytest.approx(STAMPS[2] - STAMPS[0])
    assert every2.time_base(recs2, OFF_BP) == pytest.approx(T0)
    with pytest.raises(ValueError):
        axis.time_base([], OFF_BP)
    with pytest.raises(ValueError):
        X.ClipAxis(STAMPS, 0)


# ------------------------------------------------------------------ injection --

def ids(records):
    return [tuple(p.id for p in r.persons) for r, _ in records]


def test_an_empty_gap_becomes_b_s_empty_records_at_b_s_cadence():
    axis, recs = seated_recording(40.0)
    window = in_window(recs, axis, 20.0, 3.0)
    assert 44 <= len(window) <= 46                                   # 3 s at 15 records/s
    first = next(i for i, (r, _) in enumerate(recs) if r is window[0])
    out = X.inject_empty(recs, axis, 20.0, 3.0)
    before, gap, after = out[:first], out[first:first + 3], out[first + 3:]
    assert before == recs[:first] and all(r.persons for r, _ in before)   # before: untouched
    assert len(gap) == 3 and all(not r.persons for r, _ in gap)            # the first at once, then one a second
    assert gap[0][0].seq == window[0].seq and gap[0][1] == pytest.approx(T0 + 20.0 + LATENCY)
    assert all(b[1] - a[1] >= 1.0 - 1e-9 for a, b in zip(gap, gap[1:]))
    assert [r.seq for r, _ in gap] == [window[0].seq, window[15].seq, window[30].seq]
    assert len(in_window(out, axis, 20.0, 3.0)) == 3                     # only the three empty records are left inside
    assert all(r.persons for r, _ in after)
    assert set(ids(after)) == {(1001,)}                               # 3 s is longer than the tracker's 2 s: a new id
    assert set(ids(X.inject_empty(recs, axis, 20.0, 1.5)[-10:])) == {(1,)}  # 1.5 s: the tracker still knows them
    with pytest.raises(ValueError):
        X.inject_empty(recs, axis, 20.0, 3.0, empty_fps=0.0)


def test_an_outage_removes_the_records_and_the_person_comes_back_renumbered():
    axis, recs = seated_recording(40.0)
    window = in_window(recs, axis, 20.0, 10.7)
    assert 159 <= len(window) <= 161                                 # 10.7 s at 15 records/s
    out = X.inject_outage(recs, axis, 20.0, 10.7)
    assert in_window(out, axis, 20.0, 10.7) == [] and len(out) == len(recs) - len(window)
    n_before = sum(1 for r, _ in recs if axis.at(r.a_seq) < 20.0)
    assert out[:n_before] == recs[:n_before]                         # before: untouched
    assert set(ids(out[n_before:])) == {(1001,)}                     # after: under a new id
    assert X.inject_outage(recs, axis, 20.0, 1.0)[-1][0].persons[0].id == 1   # under the tracker's 2 s: the same id
    records, done = X.apply_gaps(recs, axis, [("empty", 5.0, 2.0), ("outage", 20.0, 10.7)])
    n_empty = len(in_window(recs, axis, 5.0, 2.0))
    assert [(d["kind"], d["records_before"], d["records_after"]) for d in done] == [
        ("empty", n_empty, 2), ("outage", len(window), 0)]
    assert len(records) == len(recs) - n_empty + 2 - len(window)
    with pytest.raises(ValueError):
        X.apply_gaps(recs, axis, [("blackout", 1.0, 1.0)])


def test_the_injected_recording_round_trips_through_the_recording_format():
    axis, recs = seated_recording(12.0)
    out, _ = X.apply_gaps(recs, axis, [("outage", 3.0, 2.0)], id_offset=7)
    with tempfile.TemporaryDirectory() as d:                           # pytest's tmp_path is not writable here
        path = Path(d) / "gap.jsonl"
        assert X.write_recording(path, X.encode(out)) == len(out)
        back = Recording(path, strict=True)
    assert len(back) == len(out) and back.bad_lines == 0
    decoded = [decode_obs_message(parts) for parts, _ in back.messages]
    assert [(r.seq, [p.id for p in r.persons]) for r in decoded] == [(r.seq, [p.id for p in r.persons]) for r, _ in out]
    assert in_window([(r, 0.0) for r in decoded], axis, 3.0, 2.0) == [] and decoded[-1].persons[0].id == 8


# --------------------------------------------------------- through the pipeline

def test_as_recorded_the_seated_person_is_alerted_once_at_sit_min_s():
    axis, recs = seated_recording(200.0)
    m, _, _ = replay(recs, {"sit.min_s": 60.0}, axis)
    (ev,) = m["events"]
    assert ev["t_fired"] == pytest.approx(60.3, abs=0.2) and ev["sit_s_at_fire"] == pytest.approx(60.0, abs=0.2)
    assert m["ids"] == [1] and m["usage"]["sit_s"] == pytest.approx(199.7, abs=0.2)
    assert m["sit_counter_while_not_sitting"] == [] and m["after_last_sighting_s"] == pytest.approx(0.0, abs=0.05)


@pytest.mark.parametrize("kind, gap, counted, fires", [
    ("empty", 3.0, True, 60.3),          # a missed detection: held, the time is sat time
    ("empty", 5.0, True, 60.3),          # ... up to person.lost_s, then continued by box onto the old track
    ("outage", 10.7, False, 71.0),       # the link down: the timer is kept, the time counts for nothing (design 5.3)
])
def test_the_sit_timer_survives_a_gap(kind, gap, counted, fires):
    """optimization-plan item 6: before (person.lost_s 2 s, no continuation) a missed
    detection of 2.5 s or more, or any outage of 2 s or more, let the track go and the timer
    with it; now the timer is the same on both sides of the gap, plus the gap when it was sat
    time, and the alert comes once 60 s have actually been sat."""
    axis, recs = seated_recording(200.0)
    m, _, _ = replay(recs, {"sit.min_s": 60.0}, axis, [(kind, 20.0, gap)])
    (g,) = m["gap_sides"]
    assert g["sit_s_before"] == pytest.approx(19.7, abs=0.15)
    assert g["sit_s_after"] == pytest.approx(g["sit_s_before"] + (gap if counted else 0.0), abs=0.15)
    assert g["id_after"] == 1 and g["posture_after"] == "sitting"       # the same track to the pipeline
    assert m["ids"] == [1] and m["usage"]["sit_s"] == pytest.approx(199.7 - (0.0 if counted else gap), abs=0.3)
    (ev,) = m["events"]
    assert ev["t_fired"] == pytest.approx(fires, abs=0.3) and ev["sit_s_at_fire"] == pytest.approx(60.0, abs=0.2)
    assert ev["t_start"] == pytest.approx(0.3, abs=0.15)                # the original sit


def test_inside_an_outage_the_room_is_unknown_and_inside_a_miss_it_holds():
    axis, recs = seated_recording(40.0)
    m, _, _ = replay(recs, {"sit.min_s": 60.0}, axis, [("outage", 20.0, 10.7)])
    assert m["gap_sides"][0]["occupancy_inside"] == {}                  # no record at all
    m, _, _ = replay(recs, {"sit.min_s": 60.0}, axis, [("empty", 20.0, 3.0)])
    assert m["gap_sides"][0]["occupancy_inside"] == {"hold": 3}
    assert m["per_annotation_row"] == [] and "agreement" not in m        # no annotation given: not judged


def test_the_command_line_on_a_run_directory():
    """A run directory as scripts/replay_e2e.py leaves it, on the fixture's capture stamps."""
    axis, recs = seated_recording(100.0)
    with tempfile.TemporaryDirectory() as d:
        root = Path(d)
        (root / "clips" / "room1").mkdir(parents=True)
        (root / "run").mkdir()
        (root / "annot").mkdir()
        (root / "clips" / "room1" / "take.ts").write_text(
            "# mono_offset 1.0\n" + "".join(f"{s}\n" for s in STAMPS), encoding="utf-8")
        (root / "annot" / "take_room1.csv").write_text("t_start,t_end,posture,motion,location,event,note\n"
                                                       "0.00,100.00,sitting,still,desk,,synthetic\n", encoding="utf-8")
        X.write_recording(root / "run" / "obs.jsonl", X.encode(recs))
        (root / "run" / "summary.json").write_text(json.dumps({"clip": "take", "sit_min_s": 60.0, "extra_set": []}))
        (root / "run" / "pipeline.log").write_text(f"INFO off_bp {OFF_BP:.4f} s (rtt 30.0 ms, 10/10 pings)\n")
        common = ["--run", str(root / "run"), "--clips", str(root / "clips"), "--annotations", str(root / "annot")]
        assert X.main([*common, "--empty", "20:5", "--outage", "50:10.7", "--json", str(root / "n.json"),
                       "--out", str(root / "gap.jsonl")]) == 0
        report = json.loads((root / "n.json").read_text(encoding="utf-8"))
        assert report["config"]["sit.min_s"] == 60.0
        assert report["as_recorded"]["events"][0]["t_fired"] == pytest.approx(60.3, abs=0.2)
        assert report["as_recorded"]["per_annotation_row"][0]["annotation"] == "sitting"
        gaps = report["injected"]["gaps"]
        assert [(g["kind"], g["records_after"]) for g in gaps] == [("empty", 5), ("outage", 0)]
        assert 74 <= gaps[0]["records_before"] <= 76 and 159 <= gaps[1]["records_before"] <= 161
        # the 10.7 s outage from 50 s counts for nothing: the alert comes 10.7 s later, with the same 60 s sat
        assert report["injected"]["events"][0]["t_fired"] == pytest.approx(71.0, abs=0.3)
        assert Recording(root / "gap.jsonl", strict=True).bad_lines == 0
        assert X.main([*common, "--empty", "20:0"]) == 2                 # a bad gap is refused
        assert X.main(["--run", str(root / "nowhere"), "--clips", str(root / "clips")]) == 2   # no such run
