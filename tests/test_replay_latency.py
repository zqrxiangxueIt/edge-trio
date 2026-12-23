"""scripts/replay_latency.py: the three latency figures on records whose timing is
known, and the clock offset it takes from a pipeline log (the one the pipeline
adopted, not the last one it measured)."""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import pytest

import synth_obs as so
from common.protocol import encode_obs_message
from pc.records import encode_recording_line

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("replay_latency", REPO / "scripts" / "replay_latency.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["replay_latency"] = mod
    spec.loader.exec_module(mod)
    return mod


X = load()

OFF_BP = -1.0             # t_B - t_PC: B's clock is 1 s behind the PC's
T0 = 1_800_000.0          # PC wall clock of clip time 0
TRANSPORT = 0.020         # capture -> B's worker starts on the frame: 20 ms
PROC = 0.030              # b_ms.total
HOP = 0.025               # B's t_proc -> the PC receives the record


def one(seq, a_seq, t_clip, *, transport=TRANSPORT, proc=PROC, hop=HOP, poses=(so.SIT,), t_cap=True):
    """A room1 record of the frame captured at clip time ``t_clip``, on B's clock
    captured at ``t_clip + OFF_BP``, processed ``transport + proc`` later, received by
    the PC ``hop`` after that."""
    t_cap = t_clip + OFF_BP if t_cap else None
    t_proc = t_clip + OFF_BP + transport + proc
    ms = proc * 1000.0                                   # b_ms is in milliseconds
    rec = so.make_obs("room1", seq, t_cap, poses, a_seq=a_seq, t_proc=t_proc,
                      b_ms={"dec": ms / 3, "pipe": ms / 3, "body": ms / 3, "post": 0.0, "total": ms})
    return rec, t_proc - OFF_BP + hop


def test_the_three_figures_on_records_whose_timing_is_known():
    free = one(1, 1, T0)                                  # the worker was free: transport counts
    rec2, rx2 = one(2, 3, T0 + 1.0, transport=0.050)      # 1 s later, free again: a slower transport
    busy = one(3, 5, T0 + 1.0 + 0.010)                    # captured 10 ms after frame 2 while frame 2 (50 ms) was still in the worker
    rec3, rx3 = busy
    assert rec2.t_proc > rec3.t_cap                       # ... so its slack is a wait in the slot, not transport
    unclocked, rx4 = one(4, 7, T0 + 3.0, t_cap=False)     # no t_cap: not placed, and the next one is not judged for slack
    rec5, rx5 = one(5, 9, T0 + 4.0, transport=0.040)
    out = X.latency([free, (rec2, rx2), busy, (unclocked, rx4), (rec5, rx5)], OFF_BP, sample_every=2)
    assert (out["records"], out["records_with_person"], out["t_cap_null"]) == (5, 5, 1)
    # transport: the two frames that arrived while the worker was free (50 and 40 ms); the one captured while
    # frame 2 was still in the worker is left out -- its wait was in the slot, not on the way.  The frame after
    # the unclocked record is judged like any other (its own t_cap is known)
    assert out["a_to_b_transport_ms"]["n"] == 2 and out["a_to_b_transport_ms"]["p50"] == pytest.approx(45.0, abs=0.2)
    assert out["a_to_b_transport_ms"]["max"] == pytest.approx(50.0, abs=0.1)
    # the hop and the way to the PC need t_cap and t_proc only (the unclocked record is out): 25 ms each,
    # and 20 + 30 + 25 = 75, 105, 75, 95 ms -- the median of four values is between the middle two
    assert out["b_to_pc_hop_ms"]["n"] == 4 and out["b_to_pc_hop_ms"]["p50"] == pytest.approx(25.0, abs=0.1)
    assert out["to_pc_ms"]["n"] == 4 and out["to_pc_ms"]["p50"] == pytest.approx(85.0, abs=0.2)
    assert out["b_clock_e2e_ms"]["p50"] == pytest.approx(60.0, abs=0.2)      # t_proc - t_cap: 50, 80, 50, 70 ms
    assert out["b_ms"]["total"]["p50"] == pytest.approx(PROC * 1000.0, abs=0.1) and out["b_ms"]["total"]["max"] == pytest.approx(PROC * 1000.0, abs=0.1)
    # a_seq gaps between records with a person: A numbers the frames it sends (1, 3, 5, 7, 9 here)
    assert out["a_seq_gaps_person_pairs"] == {"2": 4} and out["a_sample_every"] == 2
    assert out["kps_visible_median"] is not None and out["persons_total"] == 5
    nothing = X.latency([], OFF_BP)
    assert nothing["a_to_b_transport_ms"] == {"n": 0, "p50": None, "p95": None, "p99": None, "p999": None, "max": None,
                                              "over_60_ms": None}
    assert "-" in X.fmt(nothing, "empty")                 # nothing measured is printed as nothing, not as 0


def test_dist_counts_what_is_over_60_ms():
    d = X.dist([10.0, 59.9, 60.0, 60.1, 1000.0])            # numpy's linear percentiles, rounded to 0.1
    assert d == {"n": 5, "p50": 60.0, "p95": 812.0, "p99": 962.4, "p999": 996.2, "max": 1000.0, "over_60_ms": 2}
    assert X.dist([])["n"] == 0 and X.dist([5.0])["over_60_ms"] == 0


def test_the_offset_is_the_one_the_pipeline_adopted():
    with tempfile.TemporaryDirectory() as d:
        log = Path(d) / "pipeline.log"
        log.write_text("08:32:48 INFO off_bp -1.6016 s (rtt 24.8 ms, 4/10 pings) adopted\n"
                       "08:33:49 INFO off_bp -1.5976 s (rtt 35.0 ms, 5/10 pings)\n"
                       "08:37:51 INFO off_bp -1.6057 s (rtt 24.4 ms, 7/10 pings)\n")
        assert X.offset_from_log(log) == -1.6016         # measured again, not adopted (design.md 6: update_step_s)
        log.write_text("08:32:48 INFO off_bp -1.6016 s (rtt 24.8 ms, 4/10 pings)\n08:33:49 INFO off_bp -1.5976 s\n")
        assert X.offset_from_log(log) == -1.5976         # nothing says adopted: the last one logged
        assert X.offset_from_log(Path(d) / "none.log") is None


def test_main_reads_a_recording_and_needs_an_offset(capsys):
    rec, rx = one(1, 1, T0)
    rec2, rx2 = one(2, 3, T0 + 1.0)                      # a second one: the first record's slack is never judged
    with tempfile.TemporaryDirectory() as d:
        recs = Path(d) / "run" / "obs.jsonl"
        recs.parent.mkdir()
        recs.write_text("".join(encode_recording_line("obs", t, encode_obs_message(r)) + "\n" for r, t in ((rec, rx), (rec2, rx2))),
                        encoding="utf-8")
        assert X.main(["--run", str(recs.parent), "--no-write"]) == 2            # no offset anywhere
        assert X.main(["--run", str(recs.parent), "--no-write", "--offset", str(OFF_BP)]) == 0
        out = capsys.readouterr().out
        line = [ln for ln in out.splitlines() if "A -> B transport" in ln][0]
        assert "n     1" in line and "p50    20.0" in line and "B's status: no status.jsonl" in out
        assert X.main(["--run", str(recs.parent), "--offset", str(OFF_BP)]) == 0
        written = json.loads((recs.parent / "latency_room1.json").read_text(encoding="utf-8"))
        assert written["off_bp_s"] == OFF_BP and written["latency"]["to_pc_ms"]["p50"] == pytest.approx(75.0, abs=0.1)
        assert X.main(["--run", str(recs.parent), "--offset", str(OFF_BP), "--room", "room2"]) == 2   # no room2 record


def test_status_summary_reads_what_b_said():
    status = {"running": True, "session": "9f2c1a7e", "uptime_s": 20.0,
              "rooms": {"room1": {"producer": "bpu", "fps": 14.9, "dropped": 7, "dropped_due": 2, "seq": 100,
                                  "rx_kb_per_s": 670.0, "a_last_frame_age_s": 0.02,
                                  "ms_p50": {"dec": 10.0, "pipe": 7.0, "body": 15.0, "post": 1.0, "total": 33.0},
                                  "ms_p95": {"dec": 11.0, "pipe": 8.0, "body": 17.0, "post": 2.0, "total": 40.0},
                                  "frames": 149, "frames_with_person": 100},
                         "room2": {"producer": "bpu", "fps": 15.0, "dropped": 0, "dropped_due": 0, "seq": 120, "rx_kb_per_s": 400.0,
                                   "ms_p50": {"dec": 8.0, "pipe": 6.0, "body": 13.0, "post": 0.1, "total": 27.0},
                                   "ms_p95": {"dec": 9.0, "pipe": 7.0, "body": 14.0, "post": 0.2, "total": 30.0},
                                   "frames": 150, "frames_with_person": 0}},
              "cpu_pct": 40.0, "bpu": {"core_ratio": [0.2, 0.0], "restarts": 0}, "a_mode": "raw", "a_reachable": True,
              "off_ab": 0.01, "off_ab_age_s": 5.0, "config": {"kps_conf_min": 0.4}}
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "status.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            f.write(json.dumps({"t_rx": 1000.0, "error": "TimeoutError: no reply"}) + "\n")
            for t, fps in ((1001.0, 3.0), (1010.0, 14.9), (1020.0, 15.0)):        # the first reply is inside the skip
                s = json.loads(json.dumps(status))
                s["rooms"]["room1"]["fps"] = fps
                s["rooms"]["room1"]["dropped_due"] = 1 if t < 1020 else 2
                f.write(json.dumps({"t_rx": t, "status": s}) + "\n")
        st = X.status_summary(path, "room1", skip_s=15.0)
        assert st["replies"] == 1 and st["errors"] == 1 and st["fps"] == {"p5": 15.0, "p50": 15.0, "p95": 15.0}
        assert (st["dropped_last"], st["dropped_due_last"], st["dropped_due_max"]) == (7, 2, 2)
        assert st["frames_with_person_share"] == round(100 / 149, 4) and st["kps_conf_min"] == [0.4]
        assert st["ms_p50_total"] == {"min": 33.0, "max": 33.0} and st["bpu_core_ratio"] == [{"min": 0.2, "max": 0.2}, {"min": 0.0, "max": 0.0}]
        assert X.status_summary(path, "room1", skip_s=0.0)["fps"]["p50"] == 14.9
        assert X.status_summary(Path(d) / "nope.jsonl", "room1") == {}
    old = json.loads(json.dumps(status))
    for room in old["rooms"].values():
        for k in ("dropped_due", "frames", "frames_with_person"):
            del room[k]
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "status.jsonl"
        path.write_text(json.dumps({"t_rx": 1000.0, "status": old}) + "\n", encoding="utf-8")
        st = X.status_summary(path, "room1", skip_s=0.0)
        assert st["replies"] == 1 and st["dropped_due_last"] is None and st["frames_with_person_share"] is None    # a bridge before 2026-12-23
