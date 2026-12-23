"""scripts/replay_timeline.py: a replay run directory (recording, history.db, log,
summary) put on the clip's time axis by a_seq and the clock offset, and what the
pipeline saw inside each annotation row -- checked on a synthetic run built here
from the same synthetic records, through the real Pipeline and HistoryStore."""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest

import synth_obs as so
import synth_pose as sp
from common.protocol import encode_obs_message
from pc.history import HistoryStore
from pc.pipeline import Pipeline
from pc.records import encode_recording_line

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("replay_timeline", REPO / "scripts" / "replay_timeline.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["replay_timeline"] = mod
    spec.loader.exec_module(mod)
    return mod


X = load()

T0 = 1_800_000.0          # PC wall clock of clip time 0
OFF_BP = -1.0             # t_B - t_PC: B's clock is 1 s behind the PC's
FPS = 30
# (t_start, t_end, what A's camera sees).  Out of view for 7 s: longer than person.lost_s (5 s
# since 2026-12-23), so that absence is debounced "nobody" inside the row and not one long hold.
SCENARIO = [(0.0, 10.0, "sit"), (10.0, 17.0, None), (17.0, 82.0, "sit"), (82.0, 88.0, "stand")]
KPS = {"sit": so.SIT_DESK, "stand": so.WALK}
LABEL = {"sit": "sitting", "stand": "standing"}


def poses_at(t: float):
    for a, b, what in SCENARIO:
        if a <= t < b:
            return [KPS[what]] if what else []
    return []


def build_run(root: Path) -> Path:
    """A run directory as scripts/replay_e2e.py leaves it: the clip's .ts, obs.jsonl
    (B takes every second frame at 15 fps while somebody is there, one empty record a
    second otherwise), history.db (a Pipeline fed the same messages), pipeline.log, summary.json."""
    clips, run, annot = root / "clips", root / "run", root / "annot"
    (clips / "room1").mkdir(parents=True)
    run.mkdir()
    annot.mkdir()
    n_frames = int(SCENARIO[-1][1] * FPS) + 30                 # the clip runs on a little past the scenario
    (clips / "room1" / "take.ts").write_text("# mono_offset 1.0\n" + "".join(f"{10 + i / FPS:.6f}\n"
                                                                           for i in range(n_frames)))
    (annot / "take_room1.csv").write_text("# draft\nt_start,t_end,posture,motion,location,event,note\n" + "".join(
        f"{a:.2f},{b:.2f},{'out_of_view' if w is None else LABEL[w]},,"
        f"{('out_of_view' if w is None else 'floor')},,gpu_draft\n" for a, b, w in SCENARIO))
    lines, messages, seq = [], [], 0
    for a_seq in range(1, n_frames + 1):
        t = (a_seq - 1) / FPS
        poses = poses_at(t)
        if poses:
            if (a_seq - 1) % 2:                                 # B's throttle: every second frame of the 30
                continue
        elif (a_seq - 1) % FPS:                                 # empty: one record a second
            continue
        seq += 1
        rec = so.make_obs("room1", seq, T0 + t + OFF_BP, poses, a_seq=a_seq)
        parts = encode_obs_message(rec)
        wall = T0 + t + 0.06                                    # received 60 ms after the capture
        lines.append(encode_recording_line("obs", wall, parts))
        messages.append((parts, wall))
    (run / "obs.jsonl").write_text("\n".join(lines) + "\n", encoding="utf-8")
    store = HistoryStore(run / "history.db")
    with Pipeline({"sit.min_s": 60}, clock_offset=OFF_BP, history=store) as pipe:   # live, the offset is measured
        rx0 = messages[0][1]
        for parts, wall in messages:
            pipe.feed_parts(parts, rx=wall - rx0, wall=wall)
        pipe.tick(messages[-1][1] - rx0 + 5.0, messages[-1][1] + 5.0)   # the room goes unknown after the clip
    store.close()                                               # Windows keeps an open handle locked
    (run / "pipeline.log").write_text("2026-12-23 08:00:00 INFO off_bp -1.0000 s (rtt 10.0 ms, 10/10 pings)\n")
    (run / "summary.json").write_text(json.dumps({"clip": "take", "sit_min_s": 60, "extra_set": []}))
    return run


def test_a_seq_counts_the_frames_sent_when_a_sends_every_other_frame():
    """summary.json's ``a_sample_every`` (2 since 2026-12-23, pc/power.py): A numbers
    the frames it sends, so record ``a_seq`` k is clip frame 2k - 1 (0-based 2(k - 1))
    and its clip time is that frame's, not frame k's.  A run directory without the
    key is one of before, where every frame was sent."""
    stamps = [100.0 + i / FPS for i in range(40)]
    assert (X.source_index(1, 2), X.source_index(2, 2), X.source_index(3, 2)) == (0, 2, 4)
    assert (X.source_index(1, 1), X.source_index(3, 1)) == (0, 2)
    assert X.source_index(None, 2) is None and X.source_index(0, 2) is None
    assert X.clip_time(1, stamps, 2) == 0.0 and X.clip_time(2, stamps, 2) == pytest.approx(2 / FPS)
    assert X.clip_time(2, stamps) == pytest.approx(1 / FPS)             # the default: every frame was sent
    assert X.clip_time(41, stamps, 1) is None and X.clip_time(21, stamps, 2) is None   # past the clip's end
    records = [(so.make_obs("room1", k, T0 + 2 * (k - 1) / FPS + OFF_BP, [so.SIT], a_seq=k), 0.0) for k in range(1, 9)]
    tb = X.time_base(records, stamps, OFF_BP, 2)
    assert tb["t0"] == pytest.approx(T0) and tb["records_placed"] == 8 and tb["pace_error_ms"]["max"] == 0.0
    wrong = X.time_base(records, stamps, OFF_BP, 1)                     # read as if every frame had been sent
    assert wrong["t0"] == pytest.approx(T0 + 3.5 / FPS) and wrong["pace_error_ms"]["max"] == pytest.approx(3500 / FPS, abs=0.1)


def test_a_run_is_put_on_the_clip_axis_and_read_against_the_annotation(capsys):
    with tempfile.TemporaryDirectory() as d:
        run = build_run(Path(d))
        assert X.main(["--run", str(run), "--clips", str(Path(d) / "clips"),
                       "--annotations", str(Path(d) / "annot")]) == 0
        report = json.loads((run / "timeline.json").read_text(encoding="utf-8"))
        trace = (run / "trace.csv").read_text(encoding="utf-8").splitlines()
    assert report["off_bp_s"] == -1.0 and report["time_base"]["t0"] == pytest.approx(T0, abs=1e-3)
    assert report["time_base"]["pace_error_ms"]["max"] == 0.0          # placed exactly by a_seq
    assert report["a_seq_span"][0] == 1 and report["records_room1"] > 600
    assert len(trace) == report["offline"]["records"] + 1               # the header and one line per room1 record
    runs = [(r["posture"], round(r["t_start"]), round(r["t_end"])) for r in report["db_posture_runs"]
            if r["posture"] != "unknown"]
    # the first label confirms after posture.first_s (0.3 s; it was the 1 s hold), and a person who
    # is gone has their segment end at the last sighting (2026-12-23; the trailing hold used to stay)
    assert runs[0] == ("sitting", 0, 10) and runs[1] == ("sitting", 17, 83)
    assert ("standing", 83, 88) in runs
    assert report["offline"]["same_as_live_segments"] is True
    (ev,) = report["db_events"]
    assert ev["type"] == "prolonged_sit" and round(ev["clip_start"]) == 17 and round(ev["clip_fired"]) == 77
    assert ev["data"]["sit_s"] == pytest.approx(60.0, abs=0.2)
    rows = report["offline"]["per_annotation_row"]
    assert [r["annotation"] for r in rows] == ["sitting", "out_of_view", "sitting", "standing"]
    assert rows[0]["present_pct"] == 100.0 and rows[0]["alerts"] == 0
    assert rows[0]["posture_pct"] == {"sitting": 96.7, "unknown": 3.3}     # 0.3 s of unknown, then the label
    assert rows[0]["sit_s_max"] == pytest.approx(9.7, abs=0.2)         # sat since the label confirmed
    assert rows[1]["present_pct"] == 0.0 and rows[1]["hold_pct"] > 0 and rows[1]["empty_pct"] > 0
    assert rows[1]["first_empty_t"] == pytest.approx(15.0)             # five empty records at 1/s: person.lost_s
    assert rows[2]["alerts"] == 1 and rows[2]["sit_s_max"] == pytest.approx(64.7, abs=0.3)
    assert rows[3]["posture_pct"]["standing"] > 80 and rows[3]["posture_pct"].get("unknown", 0) == 0
    assert rows[3]["sit_s_max"] > 60                                   # a break under sit.break_s: the timer is kept (stopped)
    eps = report["offline"]["sit_episodes"]
    assert len(eps) == 2 and eps[0]["t_fired"] is None and eps[0]["ended_as"] == "empty/None"
    assert round(eps[1]["t_sit_began"]) == 17 and eps[1]["t_fired"] == pytest.approx(77.0, abs=0.5)
    out = capsys.readouterr().out
    assert "fired 77." in out and "same as live: True" in out


def test_pieces():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "pipeline.log"
        assert X.offset_from_log(log) is None                         # no such log: no offset
        log.write_text("nothing here\n")
        assert X.offset_from_log(log) is None                         # a log without a probe: no offset
        log.write_text("INFO off_bp -1.2680 s (rtt 30.0 ms, 10/10 pings)\n"
                       "INFO off_bp -1.2700 s (rtt 30.0 ms, 10/10 pings) adopted\n")
        assert X.offset_from_log(log) == -1.27                        # the one in force: the last
    runs = X.posture_runs([{"person_id": 1, "posture": "sitting", "t_start": 0.0, "t_end": 1.0},
                           {"person_id": 1, "posture": "sitting", "t_start": 1.0, "t_end": 2.0},
                           {"person_id": 1, "posture": "standing", "t_start": 2.0, "t_end": 3.0},
                           {"person_id": 2, "posture": "sitting", "t_start": 10.0, "t_end": 12.0}])
    assert [(r["posture"], r["t_start"], r["t_end"], r["segments"]) for r in runs] == [
        ("sitting", 0.0, 2.0, 2), ("standing", 2.0, 3.0, 1), ("sitting", 10.0, 12.0, 1)]
    assert X.clip_time(1, [5.0, 5.5, 6.0]) == 0.0 and X.clip_time(3, [5.0, 5.5, 6.0]) == 1.0
    assert X.clip_time(4, [5.0, 5.5]) is None and X.clip_time(None, [5.0]) is None
    row = lambda t, sit, **kw: dict({"clip_t": t, "sit_s": sit, "sit_alert": False, "sit_break_s": None,  # noqa: E731
                                     "occupancy": "present", "posture": "sitting", "person_id": 1}, **kw)
    trace = [row(0.0, 0.0), row(0.5, 0.0), row(1.0, 0.5), row(1.5, 1.0, sit_break_s=0.0), row(2.0, 1.5),
             row(3.0, 0.0, occupancy="empty", posture=None, person_id=None)]
    (ep,) = X.sit_episodes(trace)
    assert ep["t_sit_began"] == 0.5 and ep["t_fired"] is None and ep["breaks"] == [[1.5, 2.0]]
    assert ep["ended_as"] == "empty/None" and ep["t_ended"] == 3.0
    (ep,) = X.sit_episodes(trace[:3])
    assert ep["ended_as"] == "still counting when the recording ended"
    assert sp.sitting_front() is not None


def test_errors():
    with tempfile.TemporaryDirectory() as d:
        run = Path(d) / "run"
        run.mkdir()
        (run / "obs.jsonl").write_text("", encoding="utf-8")
        (run / "summary.json").write_text(json.dumps({"clip": "take", "sit_min_s": 60}))
        common = ["--clips", str(Path(d) / "clips"), "--annotations", str(Path(d) / "annot")]
        assert X.main(["--run", str(run)]) == 2                     # no such clip: an input is missing
        (Path(d) / "clips" / "room1").mkdir(parents=True)
        (Path(d) / "annot").mkdir()
        (Path(d) / "clips" / "room1" / "take.ts").write_text("# mono_offset 1.0\n0.0\n0.033\n")
        (Path(d) / "annot" / "take_room1.csv").write_text("t_start,t_end,posture\n0,1,out_of_view\n")
        assert X.main(["--run", str(run), *common]) == 1             # no room1 record
        (run / "obs.jsonl").write_text(encode_recording_line(
            "obs", T0 + 0.06, encode_obs_message(so.make_obs("room1", 1, T0 + OFF_BP, [so.SIT_DESK], a_seq=1))))
        assert X.main(["--run", str(run), *common]) == 2             # no off_bp anywhere
