"""pc.pipeline end to end on synthetic records: from a decoded obs to the
snapshot, without a board.  The scenarios the task names: sitting past the
threshold, standing up, a short break, one record a second, dropped records,
the debounce of empty records, a silent room, a session change, a null t_cap.
The control channel is exercised over real ZMQ on loopback."""

import json
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import zmq

import synth_obs as so
import synth_pose as sp
from common.protocol import CropHeader, ThumbHeader, encode_crop, encode_obs_message, encode_thumb
from pc.history import HistoryStore
from pc.pipeline import (PIPELINE_KEYS, ControlClient, ControlError, Pipeline, merge_config, parse_key_values,
                         summarize)

T0 = 1000.0                       # first t_cap on B's clock (= the PC's: offset 0 is given on purpose)
FPS = 15.0


def make(**cfg):
    """A pipeline with the demo's short threshold unless a test says otherwise;
    clock offset 0 given on purpose, so t_cap is on the PC's clock."""
    base = {"sit.min_s": 60.0, "sit.break_s": 20.0}
    base.update(cfg)
    return Pipeline(base, clock_offset=0.0)


def stream(room="room1"):
    return so.Stream(room)


def play(pipe, st, t0, seconds, kps, fps=FPS, lost=None):
    """Feed `seconds` of one pose from t0.  lost(i) says which records never
    reach the PC (B sent them: their seq is consumed).  Returns the end time."""
    n = int(round(seconds * fps))
    for i in range(n + 1):
        t = t0 + i / fps
        if lost is not None and lost(i):
            st.lost()
            continue
        so.feed(pipe, st.record(t, [] if kps is None else [kps]))
    return t0 + n / fps


def play_empty(pipe, st, t0, seconds, fps=FPS):
    n = int(round(seconds * fps))
    for i in range(1, n + 1):
        so.feed(pipe, st.record(t0 + i / fps, []))
    return t0 + n / fps


def sit_events(snap):
    return [e for e in snap["events"] if e["type"] == "prolonged_sit"]


def person(snap, room="room1", pid=1):
    (p,) = [p for p in snap["rooms"][room]["persons"] if p["id"] == pid]
    return p


def with_history(db, **cfg):
    """make() with a history store (which is not a config key)."""
    return Pipeline({"sit.min_s": 60.0, "sit.break_s": 20.0, **cfg}, clock_offset=0.0, history=db)


# --------------------------------------------------------------- prolonged sit

def test_sitting_past_the_threshold_raises_prolonged_sit_once():
    """design 5.3: sitting for sit.min_s alerts, once per sit; the alert says
    when and how long."""
    pipe = make()
    play(pipe, stream(), T0, 65.0, so.SIT)
    snap = pipe.snapshot()
    (ev,) = sit_events(snap)
    assert ev["room"] == "room1" and ev["person_id"] == 1
    # the first label confirms after posture.first_s (0.3 s; it was the 1 s hold before 2026-12-23)
    assert ev["t"] == pytest.approx(T0 + 60.3, abs=0.2)            # 0.3 s to the label + sit.min_s
    assert ev["t_start"] == pytest.approx(T0 + 0.3, abs=0.15) and ev["t_end"] is None   # still sitting
    assert ev["confidence"] == pytest.approx(0.9) and ev["data"]["sit_s"] == pytest.approx(60.0, abs=0.2)
    (alert,) = snap["sit_alerts"]
    assert alert["t_fired"] == pytest.approx(ev["t"]) and alert["sit_s_at_fire"] == pytest.approx(60.0, abs=0.2)
    assert alert["min_s"] == 60.0 and alert["sit_s"] == pytest.approx(64.7, abs=0.2)
    assert person(snap)["sit_s"] == pytest.approx(64.7, abs=0.2) and person(snap)["sit_break_s"] is None
    assert snap["usage"]["sit_s"] == pytest.approx(64.7, abs=0.2) and snap["usage"]["dwell_s"] == {"room1": 65.0}


def test_the_default_threshold_is_1800_s_and_it_is_a_config_key():
    assert PIPELINE_KEYS["sit.min_s"] == 1800.0 and PIPELINE_KEYS["sit.break_s"] == 20.0
    assert Pipeline().snapshot()["config"]["sit.min_s"] == 1800.0


def test_standing_up_clears_the_clock_and_ends_the_alert():
    pipe = make()
    play(pipe, stream(), T0, 70.0, so.SIT)                           # alert at 61 s
    assert len(sit_events(pipe.snapshot())) == 1
    t1 = play(pipe, stream(), T0 + 70.0, 25.0, so.STAND)             # up for longer than sit.break_s
    snap = pipe.snapshot()
    assert snap["sit_alerts"] == []
    p = person(snap)
    assert p["posture"] == "standing" and p["sit_s"] == 0.0 and p["sit_break_s"] is None and p["sit_alert"] is None
    (ev,) = sit_events(snap)
    assert ev["t_end"] == pytest.approx(T0 + 71.0, abs=0.3)          # the sit ended when they stood up
    u = snap["usage"]
    assert u["sit_s"] == pytest.approx(70.7, abs=0.4) and u["stand_s"] > 20.0   # 0.3 s to the label, 1 s lag at the end


def test_a_break_shorter_than_sit_break_s_neither_counts_nor_clears():
    """10 s up, under sit.break_s: the timer stops where it was (2026-12-23; it used to run
    on through the break) and goes on from there -- one sit, one alert, once 60 s have
    actually been sat."""
    pipe = make()
    play(pipe, stream(), T0, 30.0, so.SIT)
    play(pipe, stream(), T0 + 30.0, 10.0, so.STAND)                  # 10 s up: under sit.break_s (20)
    during = person(pipe.snapshot())
    assert during["sit_s"] == pytest.approx(30.7, abs=0.2) and during["sit_alert"] is None   # stopped, kept
    assert during["sit_break_s"] == pytest.approx(9.0, abs=0.2)
    play(pipe, stream(), T0 + 40.0, 35.0, so.SIT)
    snap = pipe.snapshot()
    (ev,) = sit_events(snap)                                          # one sit, one alert
    assert ev["t"] == pytest.approx(T0 + 70.3, abs=0.4)              # 30.7 + 1 s to the label + 29.3 sat
    assert ev["t_start"] == pytest.approx(T0 + 0.3, abs=0.15)        # the original sit
    assert person(snap)["sit_s"] == pytest.approx(64.7, abs=0.3) and snap["sit_alerts"]
    assert snap["usage"]["stand_s"] == pytest.approx(10.0, abs=0.5)   # the break is standing time


def test_a_person_back_under_a_new_id_after_a_miss_keeps_the_sit_timer():
    """B's tracker forgets a person after 2 s, person.lost_s is 5: after a 3 s missed
    detection the person is back under a new id and the PC continues them onto the old
    track (optimization-plan item 6).  Before: the timer was cleared at 2 s and a 70 s sit
    never reached 60 (measured on the desk_walk replay)."""
    pipe = make()
    play(pipe, stream(), T0, 30.0, so.SIT)
    play_empty(pipe, stream(), T0 + 30.0, 3.0)                      # 3 s of empties at 15/s: a 3 s miss
    held = person(pipe.snapshot())
    assert held["held"] is True and held["sit_s"] == pytest.approx(32.7, abs=0.2)   # the hold is sat time
    play(pipe, stream(), T0 + 33.0, 40.0, so.SIT)                   # back under B's next id (2)
    p = person(pipe.snapshot())
    assert p["id"] == 1 and p["held"] is False                       # the same track to the pipeline
    assert p["first_seen_t"] == pytest.approx(T0) and p["posture"] == "sitting"
    (ev,) = sit_events(pipe.snapshot())
    assert ev["t"] == pytest.approx(T0 + 60.3, abs=0.3) and ev["person_id"] == 1    # as if nothing had happened


def test_records_lost_in_transit_do_not_hand_the_interval_to_the_last_frame():
    """A one-frame label flip just before records that never arrived must not own the time after
    it: the pipeline tells the room the records were lost (a gap in seq) and the labels treat the
    interval like a hold; the time itself still counts (design 6)."""
    pipe = make(**{"sit.min_s": 100.0})
    play(pipe, stream(), T0, 30.0, so.SIT)
    st = stream()
    so.feed(pipe, st.record(T0 + 30.1, [so.STAND]))                 # one standing frame
    for _ in range(30):
        st.lost()                                                    # 2 s of records the PC never got
    so.feed(pipe, st.record(T0 + 32.1, [so.STAND]))
    p = person(pipe.snapshot())
    assert p["posture"] == "sitting" and p["posture_raw"] == "standing"
    assert p["sit_s"] == pytest.approx(29.7 + 0.07 + 2.0, abs=0.2)  # the clamped 2 s counts, as the confirmed label's
    assert pipe.snapshot()["link"]["rooms"]["room1"]["dropped"] == 30


def test_a_long_break_starts_a_new_sit():
    pipe = make()
    play(pipe, stream(), T0, 70.0, so.SIT)
    play(pipe, stream(), T0 + 70.0, 25.0, so.STAND)
    play(pipe, stream(), T0 + 95.0, 65.0, so.SIT)
    snap = pipe.snapshot()
    ev = sit_events(snap)
    assert len(ev) == 2
    assert ev[0]["t_end"] == pytest.approx(T0 + 71.0, abs=0.3)
    assert ev[1]["t_start"] == pytest.approx(T0 + 96.0, abs=0.3) and ev[1]["t"] == pytest.approx(T0 + 156.0, abs=0.3)


def test_one_record_a_second_still_counts_the_seconds():
    """design 3.2, 6: a person the gate misses arrives at the keepalive cadence;
    time is counted in seconds, not frames."""
    pipe = make()
    play(pipe, stream(), T0, 75.0, so.SIT, fps=1.0)
    snap = pipe.snapshot()
    (ev,) = sit_events(snap)
    assert ev["t"] == pytest.approx(T0 + 61.0, abs=1.0) and ev["data"]["sit_s"] == pytest.approx(60.0, abs=1.0)
    assert snap["usage"]["sit_s"] == pytest.approx(74.0, abs=1.0)
    assert snap["link"]["rooms"]["room1"]["fps"] == pytest.approx(1.0, abs=0.05)


# ------------------------------------------------------------------- link

def test_dropped_records_are_counted_by_seq_and_cost_no_time():
    pipe = make()
    st = stream()
    play(pipe, st, T0, 64.0, so.SIT, lost=lambda i: i % 4 == 3)
    link = pipe.snapshot()["link"]["rooms"]["room1"]
    assert link["dropped"] == 240 and link["records"] == 721            # 961 sent, every 4th lost
    assert link["fps"] == pytest.approx(11.25, abs=0.3) and link["a_dropped"] == 240
    (ev,) = sit_events(pipe.snapshot())
    assert ev["t"] == pytest.approx(T0 + 60.3, abs=0.3)              # the same instant: dt carries the gaps
    assert pipe.snapshot()["usage"]["sit_s"] == pytest.approx(63.7, abs=0.3)   # and no time is lost


def test_link_statistics_and_the_end_to_end_delay():
    pipe = make()
    play(pipe, stream(), T0, 3.0, so.STAND)
    link = pipe.snapshot()["link"]["rooms"]["room1"]
    assert link["b_ms_p50"] == {"dec": 9.7, "pipe": 18.9, "body": 15.6, "post": 1.3, "total": 35.0}
    assert link["e2e_p50_s"] == pytest.approx(0.04)                 # capture to PC arrival
    assert link["fps"] == pytest.approx(15.0, abs=0.2) and link["dropped"] == 0 and link["since_record_s"] == pytest.approx(0.0)
    assert pipe.snapshot()["link"]["rooms"]["room2"]["fps"] == 0.0   # never heard of


# ------------------------------------------------------- empty and debounce

def test_empty_records_shorter_than_person_lost_s_are_a_missed_detection():
    """design 3.2: the PC debounces; a hold keeps posture, motion, location and
    the timers."""
    pipe = make(**{"sit.min_s": 100.0})
    play(pipe, stream(), T0, 30.0, so.SIT)
    play_empty(pipe, stream(), T0 + 30.0, 1.0)                      # 1 s of empties
    snap = pipe.snapshot()
    room = snap["rooms"]["room1"]
    assert room["occupancy"] == "hold" and room["state"] == "present"
    p = person(snap)
    assert p["held"] is True and p["posture"] == "sitting" and p["location"] == "other"
    assert p["sit_s"] >= 30.0                                        # the clock did not stop
    play(pipe, stream(), T0 + 31.0, 2.0, so.SIT)
    snap = pipe.snapshot()
    p = person(snap)
    assert p["held"] is False and p["sit_s"] >= 32.0                 # the same sit goes on
    assert snap["usage"]["sit_s"] == pytest.approx(32.7, abs=0.1)   # the 1 s hold counted as sitting


def test_empty_records_for_person_lost_s_mean_nobody_and_clear_the_clock():
    pipe = make(**{"sit.min_s": 100.0})
    play(pipe, stream(), T0, 30.0, so.SIT)
    play_empty(pipe, stream(), T0 + 30.0, 5.1)                      # 5.1 s: over person.lost_s (5.0)
    snap = pipe.snapshot()
    room = snap["rooms"]["room1"]
    assert room["occupancy"] == "empty" and room["state"] == "empty" and room["persons"] == []
    # the hold was booked while it lasted and is given back when the person is gone for good
    # (2026-12-23): the usage is what it was at the last sighting
    assert snap["usage"]["sit_s"] == pytest.approx(29.7, abs=0.15)
    assert snap["usage"]["dwell_s"] == {"room1": pytest.approx(30.0, abs=0.15)}
    play(pipe, stream(), T0 + 35.1, 3.0, so.SIT)                     # back: a new sit from zero
    p = person(pipe.snapshot())
    assert p["sit_s"] < 3.0 and p["sit_alert"] is None


def test_a_keepalive_cadence_of_empties_reads_as_nobody_after_five():
    """design 3.2's known limitation, counted in fives since person.lost_s went from 2 s to
    5 s (2026-12-23): at one record a second, five empty records are person.lost_s of not
    seeing anyone."""
    pipe = make()
    play(pipe, stream(), T0, 3.0, so.STAND)
    for t in (4.0, 5.0, 6.0, 7.0):
        so.feed(pipe, stream().record(T0 + t, []))
        assert pipe.snapshot()["rooms"]["room1"]["occupancy"] == "hold"
    so.feed(pipe, stream().record(T0 + 8.0, []))
    assert pipe.snapshot()["rooms"]["room1"]["occupancy"] == "empty"


# ----------------------------------------------------------------- unknown

def test_a_silent_room_is_unknown_not_empty_and_pauses_the_clock():
    """design 3.2, 5.3: no record for offline_s is "no signal", never "nobody";
    the time counts for nothing and nothing is judged; only unknown_reset_s
    clears it."""
    pipe = make(**{"sit.min_s": 100.0})
    play(pipe, stream(), T0, 30.0, so.SIT)
    sat = person(pipe.snapshot())["sit_s"]
    last = so.rx_of(T0 + 30.0)
    snap = pipe.snapshot(now=last + 2.9, wall=T0 + 30.0 + 2.9)
    assert snap["rooms"]["room1"]["state"] == "present"              # 2.9 s of silence: still the last verdict
    snap = pipe.snapshot(now=last + 3.1, wall=T0 + 30.0 + 3.1)
    room = snap["rooms"]["room1"]
    assert room["state"] == "unknown" and room["occupancy"] == "unknown" and room["unknown_for_s"] == pytest.approx(3.1)
    assert len(room["persons"]) == 1 and room["since_record_s"] == pytest.approx(3.1)
    assert room["persons"][0]["sit_s"] == pytest.approx(sat)          # frozen, not cleared
    assert room["persons"][0]["sit_alert"] is None
    assert snap["sit_alerts"] == [] and snap["usage"]["sit_s"] == pytest.approx(29.7, abs=0.2)
    play(pipe, stream(), T0 + 35.0, 5.0, so.SIT)                      # back after 5 s, sitting 5 more
    p = person(pipe.snapshot())
    assert p["sit_s"] == pytest.approx(sat + 5.0, abs=0.1)             # the 5 s of silence counted for nothing
    assert p["id"] == 1
    # unknown for longer than unknown_reset_s (60 s): everything is cleared
    snap = pipe.snapshot(now=so.rx_of(T0 + 40.0) + 61.0, wall=T0 + 40.0 + 61.0)
    assert snap["rooms"]["room1"]["persons"] == [] and snap["rooms"]["room1"]["state"] == "unknown"
    play(pipe, stream(), T0 + 141.0, 2.0, so.SIT)
    assert person(pipe.snapshot())["sit_s"] < 2.0                     # a new person, a new clock


def test_unknown_is_judged_on_the_receive_clock_only():
    """design 6: the watchdog reads the PC's monotonic clock; a B clock that
    jumps while records keep coming is no outage."""
    pipe = make()
    play(pipe, stream(), T0, 3.0, so.STAND)
    so.feed(pipe, stream().record(T0 + 73.0, [so.STAND]), rx=so.rx_of(T0 + 3.0) + 0.1)
    room = pipe.snapshot()["rooms"]["room1"]
    assert room["state"] == "present" and room["persons"][0]["id"] == 1


# ----------------------------------------------------------- session change

def test_a_new_b_session_clears_everything_and_opens_a_new_history_row():
    """design 6: tracking, loss statistics, previous t_cap and every timer go."""
    with tempfile.TemporaryDirectory() as d:
        db = HistoryStore(str(Path(d) / "h.db"))
        try:
            pipe = with_history(db, **{"sit.min_s": 100.0, "history.flush_s": 0.0})
            st = stream()
            play(pipe, st, T0, 30.0, so.SIT, lost=lambda i: i % 10 == 9)
            before = pipe.snapshot()
            assert before["session"] == so.SESSION and before["usage"]["sit_s"] == pytest.approx(29.7, abs=0.2)
            st2 = so.Stream("room1", session=so.SESSION_2, a_seq0=1)   # B restarted: seq starts over
            so.feed(pipe, st2.record(T0 + 31.0, [so.SIT]))
            snap = pipe.snapshot()
            assert snap["session"] == so.SESSION_2
            assert snap["session_started_at"] == pytest.approx(T0 + 31.04)
            room = snap["rooms"]["room1"]
            (p,) = room["persons"]
            assert p["posture"] == "unknown" and p["sit_s"] == 0.0 and p["sit_alert"] is None   # a new track
            assert snap["usage"] == {"sit_s": 0.0, "stand_s": 0.0, "other_s": 0.0, "unknown_s": 0.0,
                                     "person_s": 0.0, "dwell_s": {}}
            assert snap["sit_alerts"] == [] and snap["events"] == []
            link = snap["link"]["rooms"]["room1"]
            assert link["dropped"] == 0 and link["records"] == 1 and link["seq"] == 1   # loss statistics too
            # the previous session is in the history, ended when the new one began
            rows = db.sessions()
            assert len(rows) == 1 and rows[0]["session_b"] == so.SESSION
            assert rows[0]["ended_at"] == pytest.approx(T0 + 30.04) and rows[0]["started_at"] == pytest.approx(T0 + 0.04)
            postures = [s["posture"] for s in db.segments(rows[0]["id"])]
            collapsed = [a for i, a in enumerate(postures) if i == 0 or postures[i - 1] != a]
            assert collapsed == ["unknown", "sitting"]                 # warm-up, then the sit (split on motion)
            pipe.close()
            rows = db.sessions()                                          # newest first
            assert len(rows) == 2 and rows[0]["session_b"] == so.SESSION_2 and rows[0]["ended_at"] is not None
        finally:
            db.close()


def test_each_session_keeps_only_its_own_segments_in_the_history():
    """Review 2026-12-23: a new B session used to leave the earlier sessions' closed
    segments in the timeline, and the flush wrote them all into the new session's
    rows again (sitting time, standing time and dwell growing from session to
    session: 3, 6, 9 rows for sit / stand / sit)."""
    with tempfile.TemporaryDirectory() as d:
        db = HistoryStore(str(Path(d) / "h.db"))
        try:
            pipe = with_history(db, **{"history.flush_s": 0.0})
            plan = [(so.SESSION, so.SIT), ("1c2b3a4d", so.STAND), ("bbbb2222", so.SIT)]
            t = T0
            for i, (session, pose) in enumerate(plan):
                st = so.Stream("room1", session=session, a_seq0=1 if i else 100)
                play(pipe, st, t, 10.0, pose)                              # B restarts: seq starts over
                t += 11.0
            pipe.close()
            rows = db.sessions()                                           # newest first
            assert [r["session_b"] for r in rows] == [s for s, _ in plan[::-1]]
            counts = {r["session_b"]: len(db.segments(r["id"])) for r in rows}
            assert len(set(counts.values())) == 1 and 1 <= counts[so.SESSION] <= 4, counts   # the same work each
            first, standing, last = (db.usage(r["id"]) for r in rows[::-1])
            assert first["sit_s"] == pytest.approx(9.0, abs=1.5) and first["stand_s"] == 0.0
            assert standing["sit_s"] == 0.0 and standing["stand_s"] == pytest.approx(9.0, abs=1.5)   # was sit_s 9.0
            assert last["sit_s"] == pytest.approx(9.0, abs=1.5) and last["stand_s"] == 0.0
            assert all(u["dwell_s"] == {"room1": pytest.approx(9.0, abs=1.5)} for u in (first, standing, last))
        finally:
            db.close()


def test_prolonged_sit_is_judged_and_shown_only_in_sit_rooms():
    """design.md 0: ``sit.rooms`` (default room1) names the rooms where prolonged sitting
    is judged; elsewhere the posture is still classified but no sit time, no alert and
    no event (review 2026-12-23: room2 raised prolonged_sit like room1)."""
    assert PIPELINE_KEYS["sit.rooms"] == ("room1",)
    pipe = make(**{"sit.min_s": 10.0})
    play(pipe, stream("room2"), T0, 15.0, so.SIT)
    snap = pipe.snapshot()
    assert snap["events"] == [] and snap["sit_alerts"] == []
    (p,) = snap["rooms"]["room2"]["persons"]
    assert p["posture"] == "sitting" and p["sit_s"] == 0.0 and p["sit_alert"] is None
    assert snap["config"]["sit.rooms"] == ("room1",)
    play(pipe, stream("room1"), T0, 15.0, so.SIT)                     # the same, in room1: judged
    snap = pipe.snapshot()
    assert [e["room"] for e in sit_events(snap)] == ["room1"] and [a["room"] for a in snap["sit_alerts"]] == ["room1"]
    assert snap["rooms"]["room1"]["persons"][0]["sit_s"] > 0.0
    pipe.set_config({"sit.rooms": "room1,room2"})                      # while running: from the page
    play(pipe, stream("room2"), T0 + 15.0, 12.0, so.SIT)
    snap = pipe.snapshot()
    assert [a["room"] for a in snap["sit_alerts"]] == ["room1", "room2"]
    assert snap["rooms"]["room2"]["persons"][0]["sit_s"] >= 10.0 and snap["config"]["sit.rooms"] == ("room1", "room2")
    pipe.set_config({"sit.rooms": []})                                 # nobody judges: open alerts end
    play(pipe, stream("room2"), T0 + 27.0, 1.0, so.SIT)
    snap = pipe.snapshot()
    assert snap["sit_alerts"] == [] and all(p["sit_s"] == 0.0 for r in snap["rooms"].values() for p in r["persons"])


# ------------------------------------------------------------------ t_cap

def test_a_null_t_cap_runs_the_room_on_the_receive_clock_and_says_so():
    """design 6: room1 without off_ab; the PC uses the receive time and marks
    the room "not synchronised"; the end-to-end delay cannot be measured."""
    pipe = make()
    st1, st2 = stream("room1"), stream("room2")
    for i in range(31):
        t = T0 + i / FPS
        so.feed(pipe, st1.record(None, [so.STAND], t_base=t))
        so.feed(pipe, st2.record(t, [so.SIT]))
    snap = pipe.snapshot()
    r1, r2 = snap["rooms"]["room1"], snap["rooms"]["room2"]
    assert r1["unclocked"] is True and r2["unclocked"] is False
    assert r1["t"] == pytest.approx(T0 + 2.0 + 0.04) and r2["t"] == pytest.approx(T0 + 2.0)
    assert snap["link"]["rooms"]["room1"]["e2e_p50_s"] is None
    assert snap["link"]["rooms"]["room2"]["e2e_p50_s"] == pytest.approx(0.04)
    assert r1["state"] == "present" and person(snap)["posture"] == "standing"   # the labels are unaffected
    assert snap["usage"]["stand_s"] == pytest.approx(1.7, abs=0.15) and snap["usage"]["sit_s"] == pytest.approx(1.7, abs=0.15)


def test_without_a_measured_offset_nothing_is_synchronised_and_nothing_is_zero():
    pipe = Pipeline({"sit.min_s": 60.0})                            # no offset given, none measured
    so.feed(pipe, stream().record(T0, [so.STAND]), wall=T0 + 7.5)   # received 7.5 s "late" on the wall clock
    snap = pipe.snapshot()
    assert snap["clock"]["off_bp"] is None and snap["rooms"]["room1"]["unclocked"] is True
    assert snap["rooms"]["room1"]["t"] == T0 + 7.5                  # the receive time, not t_cap - 0
    pipe.set_clock_offset(0.5)                                       # a measurement arrives
    so.feed(pipe, stream().record(T0 + 1.0, [so.STAND]), wall=T0 + 8.04)
    assert pipe.snapshot()["rooms"]["room1"]["unclocked"] is False
    assert pipe.snapshot()["rooms"]["room1"]["t"] == pytest.approx(T0 + 0.5)


# ------------------------------------------------------- what is not judged

def test_only_prolonged_sit_is_judged_in_this_batch():
    """A fall scenario (standing, then lying on the floor of a room with a bed
    zone) raises no event: the detector's fall is filtered out (design 0)."""
    from pc.activity.location import Zone
    pipe = make(**{"fall.hold_s": 0.0, "fall.guard_s": 0.0})
    pipe.set_zones("room1", [Zone("bed", [0.0, 0.0, 200.0, 150.0])])
    play(pipe, stream(), T0, 3.0, so.STAND)
    play(pipe, stream(), T0 + 3.0, 6.0, so.LYING)
    snap = pipe.snapshot()
    assert snap["events"] == [] and snap["sit_alerts"] == []
    assert person(snap)["posture"] == "lying"
    # ... and the filter is the only reason: the detector itself sees the fall
    det = pipe._detectors["room1"]
    assert det.cfg.fall_hold_s == 0.0 and pipe._enabled == ("prolonged_sit",)


def test_a_gpu_frame_record_is_dropped_and_counted():
    pipe = make()
    st = stream()
    so.feed(pipe, st.record(T0, [so.STAND], producer="gpu_frame"))
    so.feed(pipe, st.record(T0 + 1.0, [so.STAND]))
    snap = pipe.snapshot()
    link = snap["link"]
    assert link["gpu_frame_dropped"] == 1 and link["obs"] == 1
    assert link["rooms"]["room1"]["records"] == 1 and link["rooms"]["room1"]["refused"] == 1
    assert link["rooms"]["room1"]["dropped"] == 0                 # its seq still counts: no false loss
    assert person(snap)["posture"] == "unknown"


def test_a_gpu_record_passes_with_invisible_keypoints_and_no_verdict():
    pipe = make()
    so.feed(pipe, stream().record(T0, [None], producer="gpu"))
    snap = pipe.snapshot()
    p = person(snap)
    assert p["posture"] == "unknown" and p["motion"] == "unknown" and p["location"] == "other"
    assert p["kps"] == [[-1.0, -1.0, 0.0]] * 17 and p["sit_s"] == 0.0
    assert snap["rooms"]["room1"]["state"] == "present" and snap["link"]["rooms"]["room1"]["no_kps"] == 1


# ------------------------------------------------------------- bad messages

def test_bad_messages_are_counted_and_never_stop_the_pipeline():
    pipe = make()
    good_obj = json.loads(so.encode_obs_message(so.make_obs("room1", 1, T0, [so.STAND], a_seq=1))[1])
    future = json.dumps({**good_obj, "v": 2}, separators=(",", ":")).encode()   # complete, another version
    good = so.encode_obs_message(so.make_obs("room1", 1, T0, [so.STAND], a_seq=1))
    pipe.feed_parts([b"obs", b"{not json"])
    pipe.feed_parts([b"obs", future])
    pipe.feed_parts([b"obs", b'{"v":1,"session":"9f2c1a7e","room":"room1"}'])          # missing keys
    pipe.feed_parts([b"obs"])
    pipe.feed_parts([b"frame", b"{}", b"\x00"])
    pipe.feed_parts(b"obs")
    pipe.feed_parts([b"thumb", b"{}", b"not a jpeg"])
    assert pipe.feed_record({"not": "an ObsRecord"}) is None        # counted, not raised
    pipe.feed_parts(good, rx=so.rx_of(T0), wall=T0 + 0.04)
    link = pipe.snapshot()["link"]
    assert (link["decode_errors"], link["unknown_version"], link["unknown_topic"]) == (4, 1, 2)
    assert link["processing_errors"] == 1 and link["obs"] == 1 and link["last_error"]
    assert pipe.snapshot()["rooms"]["room1"]["state"] == "present"


def test_a_record_of_another_version_with_other_keys_counts_as_a_decode_error():
    """common.protocol checks ``v`` after the required keys on obs (it checks it
    first on requests), so a future record with other keys is reported as a
    decode error.  Either way it is dropped and counted (design 3)."""
    pipe = make()
    pipe.feed_parts([b"obs", b'{"v":2,"session":"9f2c1a7e"}'], rx=1.0, wall=1.0)
    link = pipe.snapshot()["link"]
    assert link["obs"] == 0 and link["decode_errors"] + link["unknown_version"] == 1


def test_thumbs_and_crops_are_kept_per_room():
    import cv2
    ok, buf = cv2.imencode(".jpg", np.zeros((18, 32, 3), np.uint8))
    jpeg = buf.tobytes()
    pipe = make()
    hdr = ThumbHeader(session=so.SESSION, room="room2", seq=3, t_cap=T0, w=32, h=18)
    pipe.feed_parts(encode_thumb(hdr, jpeg), rx=1.0, wall=T0)
    crop = CropHeader(session=so.SESSION, room="room2", seq=3, t_cap=T0, id=1, crop=(0.0, 0.0, 32.0, 18.0),
                      w=32, h=18, jpeg_q=80)
    pipe.feed_parts(encode_crop(crop, jpeg), rx=1.0, wall=T0)
    assert pipe.latest_thumb("room2") == (hdr.to_json(), jpeg)
    assert pipe.latest_crop("room2") == (crop.to_json(), jpeg)
    assert pipe.latest_thumb("room1") is None
    link = pipe.snapshot()["link"]
    assert link["thumbs"] == 1 and link["crops"] == 1 and link["decode_errors"] == 0


# ----------------------------------------------------------------- config

def test_config_changes_apply_while_running():
    pipe = make(**{"sit.min_s": 100.0})
    play(pipe, stream(), T0, 8.0, so.SIT)
    assert sit_events(pipe.snapshot()) == []
    cfg = pipe.set_config({"sit.min_s": 5.0, "sit.break_s": 3.0})
    assert cfg["sit.min_s"] == 5.0 and pipe.snapshot()["config"]["sit.break_s"] == 3.0
    play(pipe, stream(), T0 + 8.0, 1.0, so.SIT)
    (ev,) = sit_events(pipe.snapshot())                # already past the new 5 s: the next record alerts
    assert ev["t"] == pytest.approx(T0 + 8.0) and ev["data"]["sit_s"] == pytest.approx(7.7, abs=0.1)
    with pytest.raises(ValueError):
        pipe.set_config({"sit.min": 5})                               # a misspelled key
    with pytest.raises(ValueError):
        pipe.set_config({"sit.min_s": -5})                            # EventConfig refuses it ...
    assert pipe.snapshot()["config"]["sit.min_s"] == 5.0              # ... and nothing changed


def test_merge_config_and_key_values():
    assert merge_config(None, {"sit.min_s": 5})["sit.min_s"] == 5
    assert merge_config()["clock.probe_every_s"] == 60.0
    with pytest.raises(ValueError):
        merge_config({"posture.hld_s": 1})
    assert parse_key_values(["sit.min_s=60", "clock.probe_every_s=2.5", "objects=true", "note=hi"]) == \
        {"sit.min_s": 60, "clock.probe_every_s": 2.5, "objects": True, "note": "hi"}
    with pytest.raises(ValueError):
        parse_key_values(["sit.min_s"])


def test_pipeline_keys_cover_the_modules_and_a_bad_value_is_refused():
    for key in ("posture.hold_s", "motion.window_s", "person.lost_s", "offline_s", "unknown_reset_s",
                "clock.max_dt_s", "sit.min_s", "fall.hold_s", "room.transfer_s", "clock.probe_every_s",
                "link.window_s", "history.flush_s"):
        assert key in PIPELINE_KEYS, key
    with pytest.raises(ValueError):
        Pipeline({"offline_s": 0})
    with pytest.raises(ValueError):
        Pipeline({"enabled": "nope"})
    with pytest.raises(ValueError):
        Pipeline(enabled_events=("snoring",))


# ---------------------------------------------------------------- history

def test_history_is_written_when_the_session_ends():
    with tempfile.TemporaryDirectory() as d:
        db = HistoryStore(str(Path(d) / "h.db"))
        try:
            pipe = with_history(db)
            play(pipe, stream(), T0, 70.0, so.SIT)
            play(pipe, stream(), T0 + 70.0, 25.0, so.STAND)
            play(pipe, stream(), T0 + 95.0, 10.0, so.SIT)            # a second, shorter sit
            pipe.close()
            pipe.close()                                              # idempotent
            (s,) = db.sessions()
            assert s["session_b"] == so.SESSION and s["started_at"] == pytest.approx(T0 + 0.04)
            assert s["ended_at"] == pytest.approx(T0 + 105.04)
            (ev,) = db.events(s["id"])
            assert ev["type"] == "prolonged_sit" and ev["room"] == "room1"
            assert ev["t_start"] == pytest.approx(T0 + 0.3, abs=0.15) and ev["t_end"] == pytest.approx(T0 + 71.0, abs=0.3)
            segs = db.segments(s["id"])
            postures = [x["posture"] for x in segs]
            assert postures[0] == "unknown"                              # the first second: posture unknown
            collapsed = [a for i, a in enumerate(postures) if i == 0 or postures[i - 1] != a]
            assert collapsed == ["unknown", "sitting", "standing", "sitting"]   # labels split on motion too
            assert all(a["t_end"] == pytest.approx(b["t_start"]) for a, b in zip(segs, segs[1:]))
            assert segs[-1]["t_end"] == pytest.approx(T0 + 105.0)          # the last record
            u = db.usage(s["id"])
            # the first label confirms after 0.3 s and lags the body by its hold afterwards:
            # sitting 0.3-71.0 and 96.0-105.0, standing in between
            assert u["sit_s"] == pytest.approx(79.7, abs=0.5) and u["stand_s"] == pytest.approx(25.0, abs=0.5)
            assert u["dwell_s"] == {"room1": 105.0}
            live = pipe.snapshot()["usage"]
            assert live["sit_s"] == pytest.approx(u["sit_s"], abs=1e-6)  # the stored figure equals the live one
        finally:
            db.close()


def test_history_flush_before_the_end_writes_what_is_closed_and_ends_events_later():
    with tempfile.TemporaryDirectory() as d:
        db = HistoryStore(str(Path(d) / "h.db"))
        try:
            pipe = with_history(db)
            play(pipe, stream(), T0, 62.0, so.SIT)
            with pipe._lock:
                pipe._flush_history(final=False)
            (s,) = db.sessions()
            assert s["ended_at"] is None                              # going on
            (ev,) = db.events(s["id"])
            assert ev["t_end"] is None                                # the sit is still going on
            n = len(db.segments(s["id"]))
            play(pipe, stream(), T0 + 62.0, 25.0, so.STAND)
            with pipe._lock:
                pipe._flush_history(final=False)
            assert db.events(s["id"])[0]["t_end"] == pytest.approx(T0 + 63.0, abs=0.3)
            assert len(db.segments(s["id"])) > n and len(db.events(s["id"])) == 1   # no duplicates
            pipe.close()
            assert len(db.segments(s["id"])) == len(pipe._timeline.segments)
        finally:
            db.close()


def test_without_a_history_store_nothing_is_written_and_a_failing_record_is_survived(monkeypatch):
    pipe = make()
    with pytest.raises(ValueError):
        pipe.feed_record(so.make_obs("room1", 1, T0, [so.STAND], a_seq=1), rx=1.0)   # one clock only
    boom = RuntimeError("converter exploded")

    def broken(*a, **k):
        raise boom

    monkeypatch.setattr(pipe._converter, "convert", broken)
    so.feed(pipe, stream().record(T0, [so.STAND]))
    snap = pipe.snapshot()
    assert snap["link"]["processing_errors"] == 1 and "converter exploded" in snap["link"]["last_error"]
    assert snap["rooms"]["room1"]["state"] == "unknown"                # nothing half-applied
    monkeypatch.undo()
    so.feed(pipe, stream().record(T0 + 0.1, [so.STAND]))
    assert pipe.snapshot()["rooms"]["room1"]["state"] == "present"     # and it went on
    pipe.close()                                                       # no store: nothing to write, no error


# --------------------------------------------------------- over real ZMQ

def test_snapshot_is_json_and_reads_safely_while_a_socket_feeds_records():
    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    pipe = Pipeline({"sit.min_s": 60.0})                             # no offset given: live, it is measured
    pipe.start(f"tcp://127.0.0.1:{port}")
    try:
        time.sleep(0.4)                                              # let the subscriber connect
        st, n = stream(), 400
        sender_errors = []

        def sender():
            try:
                for i in range(n):
                    t = T0 + i / FPS
                    pub.send_multipart(so.encode_obs_message(st.record(t, [so.SIT])))
                    time.sleep(0.004)
            except Exception as e:                                    # must show in the test, not hang it
                sender_errors.append(e)

        th = threading.Thread(target=sender)
        th.start()
        seen, errors, reads, deadline = 0, [], 0, time.time() + 15.0
        while time.time() < deadline:                                 # bounded, whatever happens
            try:
                snap = pipe.snapshot()
                json.dumps(snap)
                reads += 1
                seen = snap["link"]["obs"]
            except Exception as e:                                   # a torn read would show here
                errors.append(e)
                break
            if seen >= n and not th.is_alive():
                break
            time.sleep(0.002)
        th.join()
        assert sender_errors == [] and errors == []
        snap = pipe.snapshot()
        assert seen == n and reads > 50
        assert snap["link"]["obs"] == n and snap["running"] is True and snap["live"] is True
        assert snap["link"]["decode_errors"] == 0 and snap["rooms"]["room1"]["unclocked"] is True  # no offset live
        assert snap["rooms"]["room1"]["state"] in ("present", "unknown")
        assert summarize(snap) and pipe.error is None
    finally:
        pipe.stop()
        assert pipe.running is False
        pub.close(linger=0)


def test_control_client_over_a_loopback_rep():
    fake = so.FakeB(off=0.25)
    try:
        client = ControlClient(fake.endpoint, timeout_s=2.0)
        t0, t3, t_reply = client.ping()
        assert t_reply - (t0 + t3) / 2.0 == pytest.approx(0.25, abs=0.02)
        st = client.status()
        assert st.cpu_pct == 78.5 and st.a_reachable is True and st.rooms["room1"].a_last_frame_age_s == 0.03
        assert list(st.bpu.core_ratio) == [0.31, 0.28] and st.off_ab == -0.0123
        assert fake.requests == {"ping": 1, "status": 1}
        fake.silent = True
        start = time.perf_counter()
        with pytest.raises(TimeoutError):
            client.ping(timeout_s=0.3)
        assert time.perf_counter() - start < 2.0 and client.timeouts == 1
        fake.silent = False
        t0, t3, t_reply = client.ping()                               # the next request is not wedged
        assert t_reply - (t0 + t3) / 2.0 == pytest.approx(0.25, abs=0.02)
        fake.status_reply = {"ok": False, "error": "busy"}
        with pytest.raises(ControlError):
            client.status()
    finally:
        fake.close()


def test_control_client_on_a_dead_port_times_out():
    sock = zmq.Context.instance().socket(zmq.REP)
    port = sock.bind_to_random_port("tcp://127.0.0.1")
    sock.close(linger=0)                                              # the port is free again: nobody listens
    client = ControlClient(f"tcp://127.0.0.1:{port}", timeout_s=0.3)
    with pytest.raises(TimeoutError):
        client.ping()


def _unused_port() -> int:
    s = zmq.Context.instance().socket(zmq.PUB)
    port = s.bind_to_random_port("tcp://127.0.0.1")
    s.close(linger=0)
    return port


def _wait_until(cond, timeout=6.0):
    end = time.time() + timeout
    while time.time() < end:
        if cond():
            return True
        time.sleep(0.02)
    return cond()


def test_the_control_thread_measures_the_clock_and_polls_the_status():
    """design 3.4, 6: the pipeline itself pings B (10 pings, the fastest) and
    reads its status -- A link, CPU, BPU -- over b_control."""
    fake = so.FakeB(off=0.25)
    pipe = Pipeline({"link.status_every_s": 0.2})
    try:
        pipe.start(f"tcp://127.0.0.1:{_unused_port()}", control=fake.endpoint)
        assert _wait_until(lambda: pipe.snapshot()["clock"]["off_bp"] is not None), "no offset measured"
        assert _wait_until(lambda: (pipe.snapshot()["b"] or {"age_s": None})["age_s"] is not None
                           and fake.requests.get("status", 0) >= 3), "no status polled"
        snap = pipe.snapshot()
        c = snap["clock"]
        assert c["off_bp"] == pytest.approx(0.25, abs=0.02) and c["probes"] == 1 and c["failures"] == 0
        assert c["rtt_s"] < 0.05 and c["age_s"] < 5.0
        b = snap["b"]
        assert b["age_s"] < 1.0 and b["errors"] == 0                      # polled every 0.2 s
        assert b["cpu_pct"] == 78.5 and b["a_reachable"] is True and b["a_mode"] == "cascade"
        assert b["rooms"]["room1"]["a_last_frame_age_s"] == 0.03 and b["off_ab"] == -0.0123
        assert b["bpu"] == {"core_ratio": [0.31, 0.28], "restarts": 0}
        assert b["session"] == "9f2c1a7e" and b["rooms"]["room2"]["fps"] == 15.0
        assert fake.requests["ping"] == 10 and fake.requests["status"] >= 3   # 10 pings per probe (design 6)
        assert snap["link"]["b_status_errors"] == 0 and snap["link"]["control_errors"] == 0
        # the offset is in force: the next record lands on the PC's clock
        so.feed(pipe, so.make_obs("room2", 1, 2000.0, [so.STAND]), rx=9000.0, wall=2000.0 - 0.25 + 0.04)
        room = pipe.snapshot(now=9000.0, wall=2000.0)["rooms"]["room2"]
        assert room["unclocked"] is False and room["t"] == pytest.approx(2000.0 - c["off_bp"])
    finally:
        pipe.stop()
        fake.close()


def test_with_b_silent_there_is_no_offset_and_no_status_but_no_crash():
    fake = so.FakeB(off=0.25)
    fake.silent = True
    pipe = Pipeline({"clock.timeout_s": 0.2, "clock.pings": 3, "clock.retry_s": 0.3, "link.status_every_s": 0.2})
    try:
        pipe.start(f"tcp://127.0.0.1:{_unused_port()}", control=fake.endpoint)
        assert _wait_until(lambda: pipe.snapshot()["clock"]["probes"] >= 3), "it did not keep probing"
        snap = pipe.snapshot()
        c = snap["clock"]
        assert c["off_bp"] is None and c["failures"] == c["probes"] >= 3     # never 0, every probe a failure
        assert snap["b"] is None and snap["link"]["b_status_errors"] >= 2    # status polled and timed out too
        assert snap["link"]["rooms"]["room1"]["e2e_p50_s"] is None
        assert snap["link"]["control_errors"] == 0
        assert snap["running"] is True and pipe.error is None
    finally:
        pipe.stop()
        fake.close()


def test_zones_can_be_set_live():
    from pc.activity.location import Zone
    pipe = make()
    x1, y1, x2, y2 = sp.box_of(so.LYING)
    play(pipe, stream(), T0, 1.0, so.LYING)
    assert person(pipe.snapshot())["location"] == "other"
    pipe.set_zones("room1", [Zone("bed", [x1, y1, x2, y2])])
    snap = pipe.snapshot()
    assert person(snap)["location"] == "bed" and snap["rooms"]["room1"]["has_rest_zone"] is True
    with pytest.raises(ValueError):
        pipe.set_zones("room9", [])
