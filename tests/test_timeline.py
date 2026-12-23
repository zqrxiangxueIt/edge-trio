"""Timeline: segments of constant labels and the time usage, counted on the
room's clamped dt (design 5.1, 5.3, 5.5, 6), on RoomState snapshots.

The labels warm up (the posture's first label needs posture.first_s, 0.3 s,
since 2026-12-23 -- it was the 1 s hold --, then the motion window), so the
first 0.3 s of a new person is posture unknown, and standing/still settles
about 1.6 s in.  The tests take that as given.
"""

import pytest

import synth_pose as sp
from pc.activity.room import RoomConfig, RoomState
from pc.timeline import Timeline, bucket_of

H = 540.0
FPS = 10.0
STAND = sp.standing_front()
SIT = sp.sitting_side()
LYING = sp.lying_side()


def rec(pid, kps, box=None):
    return sp.person_rec(pid, kps, box)


def make(offline_s=3.0, room="room1"):
    st = RoomState(room, cfg=RoomConfig(offline_s=offline_s), frame_h=H)
    return st, Timeline(offline_s)


def drive(st, tl, t0, seconds, fn, fps=FPS):
    """Feed t0..t0+seconds; returns the last snapshot."""
    snap = None
    for t in sp.times(t0, seconds, fps):
        snap = st.update(t, fn(t), rx=t + 100.0)
        tl.update(snap)
    return snap


def still_standings(tl):
    return [s for s in tl.segments if s.labels == ("standing", "still", "other")]


def test_one_person_segments_follow_the_warm_up_and_the_settled_labels():
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    labels = [s.labels for s in tl.segments]
    assert labels == [("unknown", "unknown", "other"), ("standing", "unknown", "other")]
    (open_,) = tl.open_segments()
    assert (open_.room, open_.person_id, open_.labels) == ("room1", 1, ("standing", "still", "other"))
    # segments touch: each one ends where the next begins, at the record of the change
    chain = list(tl.segments) + [open_]
    assert all(a.t_end == pytest.approx(b.t_start) for a, b in zip(chain, chain[1:]))
    assert chain[0].t_start == 0.0 and open_.t_end == pytest.approx(2.0)
    s = tl.stats()
    assert s["unknown_s"] == pytest.approx(0.3, abs=0.08) and s["stand_s"] == pytest.approx(1.7, abs=0.08)
    assert sum(s[k] for k in ("sit_s", "stand_s", "other_s", "unknown_s")) == pytest.approx(2.0)
    assert s["dwell_s"] == {"room1": pytest.approx(2.0)}


def test_a_label_change_closes_the_old_segment_at_the_record_and_opens_the_new():
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    snap = drive(st, tl, 2.0, 2.0, lambda t: [rec(1, SIT)])
    (old,) = still_standings(tl)
    (open_,) = tl.open_segments()
    assert open_.posture == "sitting" and open_.t_end == pytest.approx(snap.t)
    # between the two settled labels the move itself shows (walking / unknown motion)
    chain = list(tl.segments) + [open_]
    assert all(a.t_end == pytest.approx(b.t_start) for a, b in zip(chain, chain[1:]))
    assert old.t_end >= 2.0 and open_.t_start > old.t_end
    s = tl.stats()
    assert s["stand_s"] == pytest.approx(2.8, abs=0.1) and s["sit_s"] == pytest.approx(0.9, abs=0.1)   # 0.3 s unknown,
    # 1.0 s of sitting before the label follows (its hold)
    assert sum(s[k] for k in ("sit_s", "stand_s", "other_s", "unknown_s")) == pytest.approx(4.0)


def test_a_missed_detection_hold_carries_the_segment_on():
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    before = tl.open_segments()[0]
    duration, labels = before.duration, before.labels
    snap = st.update(2.1, [], rx=102.1)
    assert snap.occupancy == "hold"
    tl.update(snap)
    (open_,) = tl.open_segments()
    assert open_ is before and open_.labels == labels
    assert open_.duration == pytest.approx(duration + 0.1) and open_.t_end == pytest.approx(2.1)


def test_an_unknown_gap_ends_the_segment_where_it_stood_and_a_new_one_starts():
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    counted = tl.stats()["person_s"]
    snap = st.update(12.0, [rec(1, STAND)], rx=112.0)            # 10 s of silence
    assert snap.dt == 0.0
    tl.update(snap)
    (old,) = still_standings(tl)
    assert old.t_end == pytest.approx(2.0)                        # not stretched over the gap
    (open_,) = tl.open_segments()
    assert open_.t_start == pytest.approx(12.0) and open_.duration == 0.0
    assert tl.stats()["person_s"] == pytest.approx(counted)       # the gap counts for nothing


def test_close_room_ends_the_open_segments_where_they_are():
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    closed = tl.close_room("room1")
    assert len(closed) == 1 and closed[0].t_end == pytest.approx(2.0) and tl.open_segments() == ()
    assert tl.close_room("room1") == [] and tl.close_room("room2") == []
    assert tl.segments[-1] is closed[0] and sum(s is closed[0] for s in tl.segments) == 1   # filed once


def test_reset_ends_every_segment_and_zeroes_the_usage():
    """A new B session: the open segment is ended and handed back to be filed, and
    nothing of the old session stays -- not its closed segments either (review
    2026-12-23: they stayed and were filed again under every later session)."""
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    drive(st, tl, 2.0, 4.0, lambda t: [rec(1, SIT)])                # closes the standing segment
    n = len(tl.segments)
    assert n >= 2                                                    # warm-up, standing, ... all filed before
    closed = tl.reset()
    assert len(closed) == 1 and tl.open_segments() == () and closed[0].posture == "sitting"
    assert tl.stats()["stand_s"] == 0.0 and tl.stats()["sit_s"] == 0.0 and tl.stats()["dwell_s"] == {}
    assert tl.segments == ()                                         # the caller files `closed` itself; nothing is kept
    st2 = RoomState("room1", cfg=RoomConfig(), frame_h=H)            # the new session: a new track, as in the pipeline
    drive(st2, tl, 4.0, 2.0, lambda t: [rec(1, STAND)])
    assert tl.segments and all(s.t_start >= 4.0 for s in tl.segments)   # nothing from before the reset
    assert 0.0 < tl.stats()["stand_s"] <= 2.0


def test_dwell_counts_a_room_once_however_many_people_are_in_it():
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND), rec(2, SIT)])
    s = tl.stats()
    assert s["dwell_s"] == {"room1": pytest.approx(2.0)}
    assert s["person_s"] == pytest.approx(4.0)                   # two people, two seconds each
    assert len(tl.open_segments()) == 2


def test_rooms_are_counted_apart():
    st1, tl = make()
    st2 = RoomState("room2", cfg=RoomConfig(), frame_h=H)
    drive(st1, tl, 0.0, 1.0, lambda t: [rec(1, STAND)])
    drive(st2, tl, 0.0, 2.0, lambda t: [rec(1, SIT)])
    assert tl.stats()["dwell_s"] == {"room1": pytest.approx(1.0), "room2": pytest.approx(2.0)}
    assert len(tl.close_room("room1")) == 1 and len(tl.open_segments()) == 1
    assert tl.open_segments()[0].room == "room2"


@pytest.mark.parametrize("label,bucket", [(SIT, "sit_s"), (LYING, "other_s")])
def test_usage_buckets(label, bucket):
    st, tl = make()
    drive(st, tl, 0.0, 4.0, lambda t: [rec(1, label)])
    s = tl.stats()
    assert s[bucket] > 2.5 and s[bucket] != 0.0
    assert sum(s[k] for k in ("sit_s", "stand_s", "other_s", "unknown_s")) == pytest.approx(4.0)


def test_unknown_posture_time_is_reported_apart():
    st, tl = make()
    drive(st, tl, 0.0, 1.0, lambda t: [rec(1, sp.blank(), [200.0, 100.0, 260.0, 400.0])])
    s = tl.stats()
    assert s["unknown_s"] == pytest.approx(1.0) and s["sit_s"] == s["stand_s"] == s["other_s"] == 0.0
    assert s["dwell_s"] == {"room1": 1.0}                       # the room still had somebody


def test_duration_is_the_clamped_dt_not_the_wall_span():
    st, tl = make(offline_s=30.0)
    tl.update(st.update(0.0, [rec(1, STAND)], rx=100.0))
    snap = st.update(5.0, [rec(1, STAND)], rx=105.0)            # 5 s between records, under offline_s
    assert snap.dt == 2.0                                      # RoomState clamps to clock.max_dt_s
    closed = tl.update(snap)
    (seg,) = closed                                             # unknown -> standing at the second record
    assert seg.t_end - seg.t_start == pytest.approx(5.0) and seg.duration == pytest.approx(2.0)
    assert tl.stats()["person_s"] == pytest.approx(2.0)


def test_a_clock_step_backwards_ends_the_segment():
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    snap = st.update(1.0, [rec(1, STAND)], rx=102.1)            # B's clock was stepped back
    assert snap.dt == 0.0
    tl.update(snap)
    (old,) = still_standings(tl)
    assert old.t_end == pytest.approx(2.0)
    assert tl.open_segments()[0].t_start == pytest.approx(1.0)  # a new one, nothing counted


def test_a_person_that_is_gone_ends_at_their_last_sighting_and_the_hold_is_given_back():
    """The hold is booked as it comes (design 3.2: the timers must not notice a missed
    detection); when the room decides "nobody" the person was never seen again in that
    segment: it ends at the last sighting and the held seconds come out of the segment,
    the usage and the dwell (2026-12-23; they used to stay in: about person.lost_s per
    departure, shown as a person who was not there)."""
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    seen = tl.stats()["stand_s"]                                 # all of the person's standing time so far
    seg = tl.open_segments()[0]                                  # ... the standing/still segment is the last piece of it
    own = seg.duration
    for t in sp.times(2.0, 1.0, FPS)[1:]:                        # 1 s of empties: held, booked as standing
        tl.update(st.update(t, [], rx=t + 100.0))
    assert st.snapshot().occupancy == "hold" and tl.open_segments() == (seg,)
    assert seg.duration == pytest.approx(own + 1.0) and tl.stats()["stand_s"] == pytest.approx(seen + 1.0)
    for t in sp.times(3.0, 4.5, FPS)[1:]:                        # on past person.lost_s (5 s): dropped
        tl.update(st.update(t, [], rx=t + 100.0))
    assert st.snapshot().occupancy == "empty" and tl.open_segments() == ()
    (seg,) = still_standings(tl)
    assert seg.t_end == pytest.approx(2.0)                       # the last sighting, not the record that dropped them
    assert seg.duration == pytest.approx(own) and seg.duration <= seg.t_end - seg.t_start + 1e-9
    s = tl.stats()
    assert s["stand_s"] == pytest.approx(seen, abs=1e-6)              # exactly what it was at the last sighting
    assert s["dwell_s"] == {"room1": pytest.approx(2.0)}
    assert seg.row()["t_end"] == pytest.approx(2.0)              # what the history stores


def test_a_hold_that_ends_with_a_sighting_stays_in_the_usage():
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    seen = tl.stats()["stand_s"]
    for t in sp.times(2.0, 4.0, FPS)[1:]:
        tl.update(st.update(t, [], rx=t + 100.0))
    drive(st, tl, 6.0, 1.0, lambda t: [rec(1, STAND)])           # seen again before person_lost_s
    s = tl.stats()
    assert s["stand_s"] == pytest.approx(seen + 5.0, abs=0.1) and s["dwell_s"] == {"room1": pytest.approx(7.0)}


def test_the_trailing_hold_is_given_back_when_the_room_goes_unknown_or_the_session_ends():
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    seen = tl.stats()["stand_s"]
    own = tl.open_segments()[0].duration                         # the standing/still segment before the hold
    for t in sp.times(2.0, 1.0, FPS)[1:]:
        tl.update(st.update(t, [], rx=t + 100.0))
    closed = tl.close_room("room1")                              # the room fell silent while they were held
    (seg,) = closed
    assert seg.t_end == pytest.approx(2.0) and seg.duration == pytest.approx(own)
    assert tl.stats()["stand_s"] == pytest.approx(seen, abs=1e-6)
    assert tl.stats()["dwell_s"] == {"room1": pytest.approx(2.0)}
    st2, tl2 = make()
    drive(st2, tl2, 0.0, 2.0, lambda t: [rec(1, STAND)])
    before = tl2.stats()
    for t in sp.times(2.0, 1.0, FPS)[1:]:
        tl2.update(st2.update(t, [], rx=t + 100.0))
    (seg,) = tl2.close_all()                                     # the session ends while they are held
    after = tl2.stats()
    assert seg.t_end == pytest.approx(2.0) and after["person_s"] == pytest.approx(before["person_s"], abs=1e-6)
    assert after["dwell_s"] == {"room1": pytest.approx(2.0)}


def test_a_held_person_starting_a_segment_after_a_gap_claims_nothing_before_it():
    """The room was unknown while the person was already missing; when records resume the
    held person gets a segment from that record on, and being dropped later files a
    zero-length segment at its start instead of reaching back before the gap."""
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    before = tl.stats()
    snap = st.update(12.0, [], rx=112.0)                         # 10 s of silence: the room was unknown
    assert snap.occupancy == "hold" and snap.dt == 0.0
    tl.update(snap)
    (open_,) = tl.open_segments()
    assert open_.t_start == pytest.approx(12.0)
    for t in sp.times(12.0, 5.2, FPS)[1:]:
        tl.update(st.update(t, [], rx=t + 100.0))
    assert st.snapshot().occupancy == "empty"
    last = tl.segments[-1]
    assert last.t_start == pytest.approx(12.0) and last.t_end == pytest.approx(12.0) and last.duration == 0.0
    assert tl.stats()["person_s"] == pytest.approx(before["person_s"], abs=1e-6)   # nothing before the gap is claimed


def test_the_generation_change_after_a_long_unknown_closes_the_segments():
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    n = len(tl.segments)
    st.snapshot(now=102.0 + 61.0)                                # unknown for longer than unknown_reset_s
    snap = st.update(100.0, [rec(1, STAND)], rx=200.0)
    tl.update(snap)
    assert len(still_standings(tl)) == 1                         # filed once, not twice
    assert len(tl.segments) == n + 1
    assert tl.open_segments()[0].t_start == pytest.approx(100.0) and tl.open_segments()[0].person_id == 1


def test_rows_have_the_designs_columns_only():
    """The segments table of design 5.5: no duration column, so the stored
    span is t_end - t_start and the counted time lives in the timeline."""
    st, tl = make()
    drive(st, tl, 0.0, 2.0, lambda t: [rec(1, STAND)])
    row = tl.open_segments()[0].row()
    assert list(row) == ["room", "person_id", "t_start", "t_end", "posture", "motion", "location"]
    assert "duration" not in row


def test_bucket_of():
    assert bucket_of("sitting") == "sit_s" and bucket_of("standing") == "stand_s"
    assert bucket_of("unknown") == "unknown_s"
    assert bucket_of("lying") == bucket_of("squat_or_bend") == "other_s"


def test_bad_offline_s_raises():
    with pytest.raises(ValueError):
        Timeline(offline_s=0.0)
