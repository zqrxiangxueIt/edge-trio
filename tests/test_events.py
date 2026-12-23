"""EventDetector and RoomChangeDetector on synthetic records (docs/design.md 5.3),
including the reviewer's scenarios: sparse cadences above 1.0 s, an outage before
a lie, a seated forward lean, a return to the room just left, flickering keypoints."""

import numpy as np
import pytest

import synth_pose as sp
from pc.activity.events import (FALL, INACTIVITY, PROLONGED_SIT, ROOM_CHANGE,
                                EventConfig, EventDetector, RoomChangeDetector,
                                event_from_keys, event_keys)
from pc.activity.location import Zone
from pc.activity.room import EMPTY, PRESENT, UNKNOWN, RoomConfig, RoomState

STAND = sp.standing_front()                            # foot point ~ (300, 413)
SIT = sp.sitting_side()                                # foot point on the floor
LYING = sp.lying_side()                                # foot point ~ (337, 461)
BEND = sp.bend_side()
FAR_BED = [Zone("bed", [0.0, 0.0, 200.0, 150.0])]      # calibrated, but the person is not on it
ON_BED = [Zone("bed", [200.0, 350.0, 500.0, 500.0])]   # the lying / standing foot point is inside
ON_SOFA = [Zone("sofa", [200.0, 350.0, 500.0, 500.0])]
ON_CHAIR = [Zone("bed", [0.0, 0.0, 200.0, 150.0]), Zone("chair", [200.0, 350.0, 500.0, 500.0])]
CHAIR_ONLY = [Zone("chair", [200.0, 350.0, 500.0, 500.0])]
FPS = 10.0                                             # short scenarios: dt = 0.1 s
SLOW = 1.0                                             # long scenarios: one record per second


def rec(pid, kps, box=None):
    return sp.person_rec(pid, kps, box)


H = 540.0                                    # every synthetic pose sits well above the frame edge


def make(zones=FAR_BED, ecfg=None, room="room1", rcfg=None):
    """A room and its detector sharing one RoomConfig (the pause timeout is the
    room's unknown_reset_s)."""
    room_ = RoomState(room, zones=zones, cfg=rcfg, frame_h=H)
    return room_, EventDetector(ecfg, room_cfg=room_.cfg)


def drive(room, det, t0, seconds, fn, fps=FPS):
    """fn(t) -> list of person records ([] = empty record). Returns (t_end, events)."""
    events = []
    t = t0
    for t in sp.times(t0, seconds, fps):
        events.extend(det.update(room.update(t, fn(t))))
    return t, events


def types(events):
    return [e.type for e in events]


# ---------------------------------------------------------------------- fall

def test_fall_after_standing():
    room, det = make()
    t1, ev = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    assert ev == []
    _, ev = drive(room, det, t1, 3.5, lambda t: [rec(1, LYING)])
    assert types(ev) == [FALL]
    e = ev[0]
    assert e.room == "room1" and e.person_id == 1
    assert e.t == pytest.approx(t1 + 3.0, abs=0.35)       # posture hold (+1 record) + 2 s fall hold
    # when the lying label began: one hold after the pose jumped.  Since room.kps_beta went
    # from 0.05 to 0 (2026-12-23) the lighter keypoint smoothing follows a pose that jumps
    # within one record one record later (4.2 s here, 4.1 before), hence the extra tenth.
    assert e.t_start == pytest.approx(t1 + 1.0, abs=0.25)
    assert e.data["location"] == "floor" and 0.0 < e.confidence <= 1.0


@pytest.mark.parametrize("zones", [ON_BED, ON_SOFA, ON_CHAIR, [], CHAIR_ONLY])
def test_no_fall_on_bed_sofa_chair_or_without_a_rest_zone(zones):
    room, det = make(zones)
    t1, ev = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    _, ev2 = drive(room, det, t1, 4.0, lambda t: [rec(1, LYING)])
    assert ev == [] and ev2 == []


def test_no_fall_when_already_lying_at_startup():
    """Design 5.3: lying on the floor with no upright posture before it is a warning, not a fall."""
    room, det = make()
    _, ev = drive(room, det, 0.0, 8.0, lambda t: [rec(1, LYING)])
    assert ev == []
    assert room.persons[1].posture == "lying" and room.persons[1].location == "floor"


def test_no_fall_when_the_upright_state_is_older_than_the_window():
    room, det = make()
    t1, _ = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    t2, _ = drive(room, det, t1, 8.0, lambda t: [rec(1, SIT)])
    _, ev = drive(room, det, t2, 4.0, lambda t: [rec(1, LYING)])
    assert ev == []


def test_fall_when_upright_within_the_window():
    room, det = make()
    t1, _ = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    t2, _ = drive(room, det, t1, 3.0, lambda t: [rec(1, SIT)])
    _, ev = drive(room, det, t2, 4.0, lambda t: [rec(1, LYING)])
    assert types(ev) == [FALL]


def test_fall_window_is_configurable():
    room, det = make(ecfg=EventConfig(fall_window_s=1.0))
    t1, _ = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    t2, _ = drive(room, det, t1, 3.0, lambda t: [rec(1, SIT)])     # standing was 2 s before the lie
    _, ev = drive(room, det, t2, 4.0, lambda t: [rec(1, LYING)])
    assert ev == []


def test_fall_after_a_bend():
    room, det = make()
    t1, _ = drive(room, det, 0.0, 2.0, lambda t: [rec(1, BEND)])
    _, ev = drive(room, det, t1, 4.0, lambda t: [rec(1, LYING)])
    assert types(ev) == [FALL]


def test_fall_after_walking():
    """Armed by motion alone: the posture was never upright in the window, but the hips were moving."""
    room, det = make()
    speed = 150.0                                       # px/s: 2.5 torso lengths per second

    def walking(t):
        k = sp.shifted(STAND, dx=speed * t)
        return [rec(1, k)]

    t1, _ = drive(room, det, 0.0, 3.0, walking)
    assert room.persons[1].motion == "walking"
    _, ev = drive(room, det, t1, 4.0, lambda t: [rec(1, sp.shifted(LYING, dx=speed * t1))])
    assert types(ev) == [FALL]


def test_fall_with_missed_detections_in_between():
    """Design 5.3: a hold in the middle neither clears the history nor stops the timer."""
    room, det = make()
    t1, ev = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)] if int(t * FPS) % 2 == 0 else [])
    assert ev == []
    _, ev = drive(room, det, t1, 3.5, lambda t: [rec(1, LYING)] if int(t * FPS) % 2 == 0 else [])
    assert types(ev) == [FALL]


def test_fall_fires_during_a_hold():
    """Lying, then 1.5 s unseen: the 2 s hold runs on through the hold."""
    room, det = make()
    t1, _ = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    t2, _ = drive(room, det, t1, 2.0, lambda t: [rec(1, LYING)])      # lying label for 1.0 s
    t, ev = drive(room, det, t2, 1.5, lambda t: [])
    assert types(ev) == [FALL]
    assert ev[0].t == pytest.approx(t1 + 3.0, abs=0.35)
    assert t - ev[0].t < 1.0


def test_fall_needs_the_full_hold():
    """The posture label lags by its 1 s hold, so 1.8 s on the ground is a 1.8 s lying label."""
    room, det = make()
    t1, _ = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    _, ev = drive(room, det, t1, 1.8, lambda t: [rec(1, LYING)])
    _, ev2 = drive(room, det, t1 + 1.8, 2.0, lambda t: [rec(1, STAND)])
    assert ev == [] and ev2 == []


def test_fall_hold_is_configurable():
    room, det = make(ecfg=EventConfig(fall_hold_s=0.5))
    t1, _ = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    _, ev = drive(room, det, t1, 3.0, lambda t: [rec(1, LYING)])
    assert types(ev) == [FALL] and ev[0].t == pytest.approx(t1 + 1.5, abs=0.35)


def test_fall_cooldown_re_alerts_after_60_s():
    room, det = make()
    t1, _ = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    _, ev = drive(room, det, t1, 70.0, lambda t: [rec(1, LYING)])
    assert types(ev) == [FALL, FALL]
    assert ev[0].t == pytest.approx(t1 + 3.0, abs=0.3)
    assert ev[1].t == pytest.approx(t1 + 63.0, abs=0.3)   # re-alerted one cooldown later


def test_cooldown_survives_getting_up_and_falling_again():
    room, det = make()
    t1, _ = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    t2, ev = drive(room, det, t1, 4.0, lambda t: [rec(1, LYING)])
    t3, _ = drive(room, det, t2, 20.0, lambda t: [rec(1, STAND)])      # up again, 20 s later
    _, ev2 = drive(room, det, t3, 4.0, lambda t: [rec(1, LYING)])      # within 60 s of the first
    assert types(ev) == [FALL] and ev2 == []
    t4, _ = drive(room, det, t3 + 4.0, 40.0, lambda t: [rec(1, STAND)])  # cooldown over
    _, ev3 = drive(room, det, t4, 4.0, lambda t: [rec(1, LYING)])
    assert types(ev3) == [FALL]


def test_a_debounced_nobody_clears_the_cooldown_and_the_history():
    room, det = make()
    t1, ev = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    _, ev2 = drive(room, det, t1, 4.0, lambda t: [rec(1, LYING)])
    assert types(ev + ev2) == [FALL]
    t2, _ = drive(room, det, t1 + 4.0, 5.5, lambda t: [])               # gone for good: over person.lost_s (5 s)
    assert room.snapshot().occupancy == EMPTY
    _, ev3 = drive(room, det, t2, 4.0, lambda t: [rec(1, LYING)])      # back, lying, no history
    assert ev3 == []


def test_session_reset_clears_the_detector():
    room, det = make()
    t1, ev = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    _, ev2 = drive(room, det, t1, 4.0, lambda t: [rec(1, LYING)])
    assert types(ev + ev2) == [FALL]
    room.reset()                                                       # B restarted: same ids, new people
    t3, ev3 = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    _, ev4 = drive(room, det, t3, 4.0, lambda t: [rec(1, LYING)])
    assert types(ev3 + ev4) == [FALL]


# -------------------------------------------------------------- prolonged sit

def test_prolonged_sit_once_per_sit():
    room, det = make(zones=[])
    t, ev = drive(room, det, 0.0, 1802.0, lambda t: [rec(1, SIT)], fps=SLOW)
    assert types(ev) == [PROLONGED_SIT]
    assert ev[0].t == pytest.approx(1801.0, abs=1.5)     # 1 s posture hold, then 1800 s
    assert ev[0].t_start == pytest.approx(1.0, abs=1.5)
    assert ev[0].data["location"] == "other"
    _, ev2 = drive(room, det, t, 1800.0, lambda t: [rec(1, SIT)], fps=SLOW)
    assert ev2 == []


def test_prolonged_sit_counts_on_any_location():
    """Design 5.3: sitting, any location -- on the bed it still counts (and is not inactivity)."""
    x1, _, x2, y2 = sp.box_of(SIT)
    room, det = make(zones=[Zone("bed", [x1, y2 - 100.0, x2, y2 + 10.0])])
    assert room.update(0.0, [rec(1, SIT)]).persons[0].location == "bed"
    _, ev = drive(room, det, 0.0, 1802.0, lambda t: [rec(1, SIT)], fps=SLOW)
    assert types(ev) == [PROLONGED_SIT]


def test_short_break_does_not_interrupt_a_sit():
    """A break under sit.break_s neither counts nor clears: the timer stops where it
    was and goes on from there, so the alert comes once the person has SAT
    sit.min_s in all (2026-12-23; it used to run on through the break)."""
    room, det = make(zones=[])
    drive(room, det, 0.0, 1790.0, lambda t: [rec(1, SIT)], fps=SLOW)
    before = det.sit_progress("room1", 1).sit_s
    _, ev = drive(room, det, 1790.0, 10.0, lambda t: [rec(1, STAND)], fps=SLOW)    # 10 s < sit_break_s
    assert ev == []
    prog = det.sit_progress("room1", 1)
    assert prog.active and prog.break_s is not None
    # at one record a second the standing label confirms at the second standing record, so the
    # interval up to it was still sat time; from there on the timer does not move
    assert prog.sit_s == pytest.approx(before + 1.0) and prog.break_s == pytest.approx(9.0)
    _, ev2 = drive(room, det, 1800.0, 13.0, lambda t: [rec(1, SIT)], fps=SLOW)     # 1790 + 11 more sat
    assert types(ev2) == [PROLONGED_SIT]
    assert ev2[0].t_start == pytest.approx(1.0, abs=3.0)                         # the original sit
    assert ev2[0].t == pytest.approx(1800.0 + 11.0, abs=1.5)                     # the 10 s up are not sat time
    assert ev2[0].data["sit_s"] == pytest.approx(1800.0, abs=1.5)


def test_the_sit_timer_does_not_move_while_the_person_is_up():
    """Sit 30 s, stand: the timer stays where it was for the whole break (it used to run
    on, 20 s of grace on top), and says so through sit_progress."""
    room, det = make(zones=[], ecfg=EventConfig(sit_min_s=100.0))
    drive(room, det, 0.0, 30.0, lambda t: [rec(1, SIT)])
    sat = det.sit_progress("room1", 1).sit_s
    assert sat == pytest.approx(30.0 - 0.3, abs=0.15)       # the first label confirmed after 0.3 s (posture.first_s)
    t, _ = drive(room, det, 30.0, 2.0, lambda t: [rec(1, STAND)])       # the label flips about a second in
    stopped = det.sit_progress("room1", 1)
    assert stopped.active and stopped.break_s is not None and stopped.sit_s == pytest.approx(sat + 1.0, abs=0.2)
    t, _ = drive(room, det, t, 13.0, lambda t: [rec(1, STAND)])
    prog = det.sit_progress("room1", 1)
    assert prog.active and prog.sit_s == pytest.approx(stopped.sit_s)   # not a tenth more in 13 s
    assert prog.break_s == pytest.approx(stopped.break_s + 13.0, abs=0.05)
    # the last sitting interval, into the first "standing" record, is sat time; nothing after it
    assert room.persons[1].posture == "standing" and t == pytest.approx(45.0)


def test_a_break_of_sit_break_s_ends_the_sit_and_the_timer_is_gone():
    room, det = make(zones=[], ecfg=EventConfig(sit_min_s=100.0, sit_break_s=5.0))
    drive(room, det, 0.0, 30.0, lambda t: [rec(1, SIT)])
    drive(room, det, 30.0, 7.0, lambda t: [rec(1, STAND)])         # longer than sit_break_s
    prog = det.sit_progress("room1", 1)
    assert prog.active is False and prog.sit_s == 0.0 and prog.break_s is None
    drive(room, det, 37.0, 3.0, lambda t: [rec(1, SIT)])           # a new sit from zero
    prog = det.sit_progress("room1", 1)
    assert prog.active and prog.serial == 2 and 0.0 < prog.sit_s < 3.0


def test_long_break_starts_a_new_sit():
    room, det = make(zones=[])
    drive(room, det, 0.0, 1790.0, lambda t: [rec(1, SIT)], fps=SLOW)
    drive(room, det, 1790.0, 25.0, lambda t: [rec(1, STAND)], fps=SLOW)      # 25 s > sit_break_s
    t, ev = drive(room, det, 1815.0, 1795.0, lambda t: [rec(1, SIT)], fps=SLOW)
    assert ev == []                                                          # 1795 s is not enough
    _, ev2 = drive(room, det, t, 6.0, lambda t: [rec(1, SIT)], fps=SLOW)
    assert types(ev2) == [PROLONGED_SIT]
    assert ev2[0].t_start == pytest.approx(1816.0, abs=3.0)                   # the second sit


def test_break_threshold_is_configurable():
    room, det = make(ecfg=EventConfig(sit_min_s=10.0, sit_break_s=3.0), zones=[])
    drive(room, det, 0.0, 8.0, lambda t: [rec(1, SIT)], fps=SLOW)
    drive(room, det, 8.0, 5.0, lambda t: [rec(1, STAND)], fps=SLOW)          # 5 s > 3 s
    _, ev = drive(room, det, 13.0, 9.0, lambda t: [rec(1, SIT)], fps=SLOW)
    assert ev == []
    _, ev2 = drive(room, det, 22.0, 2.0, lambda t: [rec(1, SIT)], fps=SLOW)
    assert types(ev2) == [PROLONGED_SIT]


# ----------------------------------------------------------------- inactivity

def test_inactivity_once_per_still_segment():
    room, det = make()
    t, ev = drive(room, det, 0.0, 1802.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert types(ev) == [INACTIVITY]
    assert ev[0].t == pytest.approx(1801.0, abs=1.5)
    assert ev[0].data == {"posture": "standing", "location": "floor"}
    _, ev2 = drive(room, det, t, 1800.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert ev2 == []


@pytest.mark.parametrize("zones, kps", [(ON_BED, STAND), (ON_SOFA, STAND), (FAR_BED, LYING)])
def test_no_inactivity_on_bed_sofa_or_lying(zones, kps):
    room, det = make(zones)
    _, ev = drive(room, det, 0.0, 1802.0, lambda t: [rec(1, kps)], fps=SLOW)
    assert ev == []


@pytest.mark.parametrize("zones", [[], CHAIR_ONLY])
def test_no_inactivity_without_a_rest_zone(zones):
    room, det = make(zones)
    _, ev = drive(room, det, 0.0, 1802.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert ev == []


def test_inactivity_segment_ends_when_the_person_moves():
    room, det = make()
    drive(room, det, 0.0, 1790.0, lambda t: [rec(1, STAND)], fps=SLOW)

    def walking(t):
        return [rec(1, sp.shifted(STAND, dx=150.0 * (t - 1790.0)))]

    t, ev = drive(room, det, 1790.0, 3.0, walking, fps=SLOW)
    assert room.persons[1].motion == "walking" and ev == []
    _, ev2 = drive(room, det, t, 1750.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert ev2 == []                                          # the clock started again after the walk
    _, ev3 = drive(room, det, t + 1750.0, 60.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert types(ev3) == [INACTIVITY]


def test_inactivity_threshold_is_configurable():
    room, det = make(ecfg=EventConfig(inactive_min_s=10.0))
    _, ev = drive(room, det, 0.0, 12.0, lambda t: [rec(1, SIT)], fps=SLOW)
    assert types(ev) == [INACTIVITY] and ev[0].data["posture"] == "sitting"


# ---------------------------------------------------- pauses: unknown, multi

def test_unknown_pauses_the_clock_and_keeps_the_state():
    room, det = make()
    drive(room, det, 0.0, 1000.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert room.snapshot(now=1005.0).occupancy == UNKNOWN            # 5 s of silence
    t, ev = drive(room, det, 1005.0, 802.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert types(ev) == [INACTIVITY]
    assert ev[0].t == pytest.approx(1005.0 + 801.0, abs=2.0)         # 1000 + 800 counted seconds


def test_unknown_for_longer_than_reset_s_clears_the_clock():
    room, det = make()
    drive(room, det, 0.0, 1000.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert room.snapshot(now=1062.0).occupancy == UNKNOWN            # 62 s: more than unknown_reset_s
    _, ev = drive(room, det, 1062.0, 1790.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert ev == []
    _, ev2 = drive(room, det, 1062.0 + 1790.0, 12.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert types(ev2) == [INACTIVITY]


def test_a_debounced_nobody_clears_the_clock():
    room, det = make()
    drive(room, det, 0.0, 1000.0, lambda t: [rec(1, STAND)], fps=SLOW)
    drive(room, det, 1000.0, 5.0, lambda t: [], fps=SLOW)              # empty five times at 1/s: person.lost_s
    assert room.snapshot().occupancy == EMPTY
    _, ev = drive(room, det, 1005.0, 1790.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert ev == []
    _, ev2 = drive(room, det, 1005.0 + 1790.0, 12.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert types(ev2) == [INACTIVITY]


def test_unknown_posture_pauses_and_then_resets():
    room, det = make(rcfg=RoomConfig(unknown_reset_s=30.0))
    drive(room, det, 0.0, 1000.0, lambda t: [rec(1, STAND)], fps=SLOW)
    blank = sp.blank()

    def hidden(t):                                                   # hips and shoulders gone: posture unknown
        return [rec(1, blank, sp.box_of(STAND))]

    drive(room, det, 1000.0, 20.0, hidden, fps=SLOW)                 # 20 s < 30 s: paused
    t, ev = drive(room, det, 1020.0, 810.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert types(ev) == [INACTIVITY]                                 # the 1000 s were kept
    assert 1820.0 <= ev[0].t <= 1826.0                               # ~1020 + 2 (holds) + 800

    # now a long unknown stretch
    room, det = make(rcfg=RoomConfig(unknown_reset_s=30.0))
    drive(room, det, 0.0, 1000.0, lambda t: [rec(1, STAND)], fps=SLOW)
    drive(room, det, 1000.0, 40.0, hidden, fps=SLOW)                 # 40 s > 30 s: reset
    _, ev2 = drive(room, det, 1040.0, 1790.0, lambda t: [rec(1, STAND)], fps=SLOW)
    assert ev2 == []


def test_multi_person_mode_reports_no_events():
    room, det = make()
    _, ev = drive(room, det, 0.0, 1900.0,
                  lambda t: [rec(1, STAND), rec(2, sp.shifted(SIT, dx=200.0))], fps=SLOW)
    assert room.snapshot().multi_person is True
    assert ev == []


# --------------------------------------------------------------- room change

def two_rooms(zones=()):
    r1, r2 = RoomState("room1", zones=zones, frame_h=H), RoomState("room2", zones=zones, frame_h=H)
    return r1, r2, RoomChangeDetector()


def seen_then_emptied(det, r1, n=5, t_seen=5.0, first=None):
    """One person in r1, last seen at ``t_seen``, then ``n`` empty records at 1/s from
    ``first`` on.  Returns the events of the empty records.  Five empties are
    person.lost_s (5 s since 2026-12-23): only then is the room debounced empty."""
    det.update(r1.update(t_seen, [rec(1, STAND)]))
    ev = []
    for t in (first if first is not None else range(int(t_seen) + 1, int(t_seen) + 1 + n)):
        ev += det.update(r1.update(float(t), []))
    return ev


def test_room_change_after_a_debounced_leave():
    r1, r2, det = two_rooms()
    ev = []
    for t in range(0, 6):
        ev += det.update(r1.update(float(t), [rec(1, STAND)]))
    assert r1.snapshot().occupancy == PRESENT
    snap = None
    for t in (6, 7, 8, 9, 10):                                      # five empties at 1/s: person.lost_s (5 s)
        snap = r1.update(float(t), [])
        ev += det.update(snap)
    assert snap.occupancy == EMPTY and det.pending == ("room1", 5.0)
    snap = r2.update(12.0, [rec(1, STAND)])                           # first sighting, 7 s later
    ev += det.update(snap)
    assert types(ev) == [ROOM_CHANGE]
    assert ev[0].data == {"from": "room1", "to": "room2"} and ev[0].t == 12.0
    assert ev[0].room == "room2" and ev[0].person_id is None
    assert det.pending is None


def test_room_change_when_the_other_room_saw_them_first():
    """room1's 'empty' lags its last sighting by up to person_lost_s; room2 may already have them."""
    r1, r2, det = two_rooms()
    ev = det.update(r1.update(5.0, [rec(1, STAND)]))
    ev += det.update(r2.update(6.5, [rec(1, STAND)]))                 # room2 sees someone first
    assert ev == []
    ev += seen_then_emptied(det, r1)                                # room1 debounced empty: empties 6.0 ... 10.0
    assert types(ev) == [ROOM_CHANGE] and ev[0].t == 6.5 and ev[0].t_start == 5.0


def test_no_room_change_if_too_late():
    r1, r2, det = two_rooms()
    ev = seen_then_emptied(det, r1)
    assert det.pending == ("room1", 5.0) and ev == []
    ev = det.update(r2.update(16.0, [rec(1, STAND)]))                 # 11 s after leaving
    assert ev == [] and det.pending is None


def test_pending_leave_expires_without_an_arrival():
    """Two rooms without anybody for longer than room.transfer_s is 'left the area', no event."""
    r1, r2, det = two_rooms()
    seen_then_emptied(det, r1, n=4)                                  # held for 4 s: not "nobody" yet
    assert det.pending is None
    ev = det.update(r1.update(10.0, []))                             # the fifth empty: debounced
    assert det.pending == ("room1", 5.0) and ev == []
    det.update(r2.update(11.0, []))                                  # room2 is known to be empty
    assert det.pending == ("room1", 5.0)
    det.update(r2.update(16.0, []))
    assert det.pending is None


def test_no_room_change_when_a_room_is_unknown():
    r1, r2, det = two_rooms()
    seen_then_emptied(det, r1)
    assert det.pending == ("room1", 5.0)
    ev = det.update(r1.snapshot(now=20.0))                            # room1 goes offline while pending
    assert ev == [] and det.pending is None
    ev = det.update(r2.update(21.0, [rec(1, STAND)]))
    assert ev == []


def test_no_room_change_back_into_the_same_room():
    r1, r2, det = two_rooms()
    ev = seen_then_emptied(det, r1)
    assert det.pending == ("room1", 5.0)
    ev += det.update(r1.update(11.0, [rec(1, STAND)]))                 # came back
    assert det.pending is None and ev == []


def test_no_room_change_in_multi_person_mode():
    r1, r2, det = two_rooms()
    seen_then_emptied(det, r1)
    ev = []
    for t in (10.5, 11.0, 12.0, 13.0):
        ev += det.update(r2.update(t, [rec(1, STAND), rec(2, sp.shifted(STAND, dx=300.0))]))
    assert r2.snapshot().multi_person is True and ev == []


def test_room_change_threshold_is_configurable():
    r1, r2 = RoomState("room1", frame_h=H, cfg=RoomConfig(person_lost_s=1.0)), RoomState("room2", frame_h=H)
    det = RoomChangeDetector(EventConfig(room_transfer_s=3.0))
    # person_lost_s 1 s on purpose: a leave is debounced two records after the last sighting, inside
    # the 3 s window.  With the default 5 s the debounced leave itself would be 5 s old, past it.
    det.update(r1.update(5.0, [rec(1, STAND)]))
    det.update(r1.update(6.0, []))
    ev = det.update(r1.update(7.0, []))
    assert det.pending == ("room1", 5.0) and ev == []
    assert det.update(r2.update(9.0, [rec(1, STAND)])) == []           # 4 s after the leave: over 3 s
    r1, r2 = RoomState("room1", frame_h=H, cfg=RoomConfig(person_lost_s=1.0)), RoomState("room2", frame_h=H)
    det = RoomChangeDetector(EventConfig(room_transfer_s=3.0))
    det.update(r1.update(5.0, [rec(1, STAND)]))
    det.update(r1.update(6.0, []))
    det.update(r1.update(7.0, []))
    assert types(det.update(r2.update(8.0, [rec(1, STAND)]))) == [ROOM_CHANGE]   # 3 s after: inside


def test_back_in_the_room_cancels_the_pending_leave():
    """Reviewer: coming back did not cancel the pending leave, so a later sighting
    in another room reported a room change that never happened."""
    r1, r2, det = two_rooms()
    ev = seen_then_emptied(det, r1)
    assert det.pending == ("room1", 5.0) and ev == []
    ev += det.update(r1.update(11.0, [rec(1, STAND)]))                 # back, same person
    assert det.pending is None and ev == []
    ev += det.update(r1.update(12.0, [rec(1, STAND)]))
    ev += det.update(r2.update(14.0, [rec(1, STAND)]))                 # somebody else, or a false sighting
    assert ev == [] and det.pending is None


def test_a_pending_leave_is_dropped_once_the_left_room_has_someone_again():
    """Belt and braces: even with the cancellation skipped, a left room that is
    no longer empty cannot be the `from` of a room change."""
    r1, r2, det = two_rooms()
    seen_then_emptied(det, r1)
    assert det.pending == ("room1", 5.0)
    det._rooms["room1"]["occupancy"] = PRESENT                        # as if the cancel had not run
    assert det.update(r2.update(10.5, [rec(1, STAND)])) == []


# --------------------------------------------------- reviewer's fall scenarios

@pytest.mark.parametrize("gap, fall", [(None, True), (1.0, True), (2.0, True), (3.5, True),
                                       (5.0, False), (10.0, False), (30.0, False), (59.0, False)])
def test_an_outage_before_the_lie_ages_the_fall_history(gap, fall):
    """Reviewer: standing, up to 59 s without records, then lying reported a fall
    ("standing within 5 s").  Design 5.3: lying with no upright posture in the
    preceding period is not a fall.  A dropped second or two still is one, and
    so is a 3.5 s outage: that last standing sighting is still within fall.window_s
    of the lying; from 5 s on it is not."""
    room, det = make()
    t, ev = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    if gap is not None:
        t += gap                                                   # no records at all
    _, ev2 = drive(room, det, t, 5.0, lambda t: [rec(1, LYING)])
    assert (types(ev + ev2) == [FALL]) is fall


def test_snapshot_during_the_outage_do_not_change_that():
    room, det = make()
    t, _ = drive(room, det, 0.0, 3.0, lambda t: [rec(1, STAND)])
    ev = det.update(room.snapshot(now=100.0))                      # the pipeline notices "no signal"
    _, ev2 = drive(room, det, t + 10.0, 5.0, lambda t: [rec(1, LYING)])
    assert ev == [] and ev2 == []


@pytest.mark.parametrize("deg", [55, 65])
def test_a_seated_forward_lean_is_not_a_fall(deg):
    """Reviewer: stand, sit down, lean forward -> labelled lying on the floor, fall
    reported 5 s after sitting down (only a bed zone calibrated, i.e. M3)."""
    lean = sp.side_view(hip=(300.0, 250.0), tilt=deg, hip_deg=90.0 - deg, knee_deg=90.0)
    room, det = make()
    labels = []
    ev = []
    t = 0.0
    for kps, seconds in ((STAND, 3.0), (SIT, 2.0), (lean, 4.0)):
        t, more = drive(room, det, t, seconds, lambda tt, k=kps: [rec(1, k)])
        p = room.persons[1]
        if not labels or labels[-1] != p.posture:
            labels.append(p.posture)
        ev += more
    assert "lying" not in labels and ev == []
    assert labels[-1] == "squat_or_bend"


def test_a_slow_lie_down_from_a_chair_is_not_armed_by_its_own_motion():
    room, det = make()
    t, _ = drive(room, det, 0.0, 8.0, lambda t: [rec(1, SIT)])
    t, _ = drive(room, det, t, 1.0, lambda t: [rec(1, BEND)])      # getting down: 1 s of bending
    _, ev = drive(room, det, t, 5.0, lambda t: [rec(1, LYING)])
    assert ev == []


# ------------------------------------------------- sparse cadences and events

def drive_steps(room, det, steps, fn):
    """Records at the given times `steps`; fn(t) -> persons. Returns the events."""
    ev = []
    for t in steps:
        ev += det.update(room.update(t, fn(t)))
    return ev


@pytest.mark.parametrize("step", [1.0, 1.001, 1.02, 1.1, 1.5])
def test_prolonged_sit_at_a_sparse_cadence(step):
    """Reviewer: 25 still, seated records 1.001 / 1.02 / 1.1 s apart gave no event:
    motion stayed unknown and every timer was paused for good."""
    room, det = make(zones=[], ecfg=EventConfig(sit_min_s=10.0))
    ev = drive_steps(room, det, [i * step for i in range(25)], lambda t: [rec(1, SIT)])
    p = room.persons[1]
    assert types(ev) == [PROLONGED_SIT]
    assert p.motion == "still" and p.posture == "sitting"
    assert ev[0].t == pytest.approx(12.0, abs=1.5)


def test_inactivity_at_an_irregular_sparse_cadence():
    rng = np.random.default_rng(8)
    room, det = make(ecfg=EventConfig(inactive_min_s=10.0))
    steps = np.cumsum(rng.uniform(1.0, 1.3, 25))
    ev = drive_steps(room, det, steps, lambda t: [rec(1, STAND)])
    assert types(ev) == [INACTIVITY]


def test_fall_at_a_sparse_cadence():
    room, det = make(ecfg=EventConfig(fall_hold_s=0.5))
    steps = [i * 1.2 for i in range(12)] + [12 * 1.2 + i * 1.2 for i in range(12)]
    ev = drive_steps(room, det, steps, lambda t: [rec(1, STAND if t < 14.0 else LYING)])
    assert types(ev) == [FALL]


def test_flickering_leg_keypoints_do_not_stop_the_events():
    """Reviewer's stool: knee and ankle keypoints invisible at random 50 %; no event
    in 120 s with sit_min_s=10.  The label is no longer pinned on unknown, so the
    sit clock runs (no break lasts longer than a few seconds)."""
    rng = np.random.default_rng(2)
    base = sp.front_view(hip=(300.0, 300.0), knee_dy=40.0, ankle_dy=44.0, leg_w=90.0)
    sp.put(base, sp.L_ANKLE, 292.0, 384.0)
    sp.put(base, sp.R_ANKLE, 308.0, 384.0)

    def flicker(t):
        k = base.copy()
        for j in (sp.L_KNEE, sp.R_KNEE, sp.L_ANKLE, sp.R_ANKLE):
            if rng.random() < 0.5:
                sp.hide(k, (j,))
        return [rec(1, k)]

    room, det = make(ecfg=EventConfig(sit_min_s=10.0))
    _, ev = drive(room, det, 0.0, 120.0, flicker, fps=15.0)
    assert types(ev) == [PROLONGED_SIT]


# ----------------------------------------------------------- receive clock

@pytest.mark.parametrize("jitter", [0.0, 0.02, 0.05])
def test_receive_jitter_does_not_move_an_event(jitter):
    """Reviewer: inactivity (inactive_min_s=100) was reported at t=101.5 / 92.7 / 81.4 s
    for +-0 / 20 / 50 ms of receive jitter.  Counted time is the timeline's."""
    rng = np.random.default_rng(1)
    room, det = make(ecfg=EventConfig(inactive_min_s=100.0))
    ev = []
    for i in range(110 * 15):
        t = i / 15.0
        ev += det.update(room.update(t, [rec(1, STAND)], rx=t + rng.uniform(-jitter, jitter)))
    assert types(ev) == [INACTIVITY]
    assert ev[0].t == pytest.approx(101.5, abs=1.0)


# ----------------------------------------------------------- config keys

def test_event_config_keys_round_trip():
    keys = event_keys()
    assert keys["fall.hold_s"] == 2.0 and keys["sit.min_s"] == 1800.0
    assert keys["room.transfer_s"] == 10.0 and keys["inactive.min_s"] == 1800.0
    assert keys["fall.cooldown_s"] == 60.0 and keys["fall.window_s"] == 5.0
    cfg = event_from_keys({"fall.hold_s": 3.0, "sit.min_s": 600.0, "posture.hold_s": 2.0})
    assert cfg == EventConfig(fall_hold_s=3.0, sit_min_s=600.0)


def test_the_pause_timeout_is_the_room_s():
    """Reviewer: unknown_reset_s lived in EventConfig and RoomConfig, unlinked."""
    assert not hasattr(EventConfig(), "unknown_reset_s")
    assert EventDetector(room_cfg=RoomConfig(unknown_reset_s=30.0)).unknown_reset_s == 30.0
    assert EventDetector().unknown_reset_s == RoomConfig().unknown_reset_s


def test_sit_rooms_key_names_the_rooms_that_judge_prolonged_sitting():
    """design.md 0: ``sit.rooms`` (default room1) names the rooms where prolonged sitting
    is judged; a name, a comma-separated string or a list all go in (review 2026-12-23:
    the key did not exist and room2 raised prolonged_sit like room1)."""
    assert event_keys()["sit.rooms"] == ("room1",) and EventConfig().sit_rooms == ("room1",)
    assert event_from_keys({"sit.min_s": 60}).sit_rooms == ("room1",)              # not given: the default
    assert event_from_keys({"sit.rooms": "room1,room2"}).sit_rooms == ("room1", "room2")
    assert event_from_keys({"sit.rooms": ["room2"]}).sit_rooms == ("room2",)
    assert event_from_keys({"sit.rooms": "room2,room2,"}).sit_rooms == ("room2",)
    assert event_from_keys({"sit.rooms": ""}).sit_rooms == () and event_from_keys({"sit.rooms": []}).sit_rooms == ()
    for bad in (["room3"], "kitchen", 3, [1], {"room1": True}):
        with pytest.raises(ValueError):
            event_from_keys({"sit.rooms": bad})


def test_prolonged_sit_is_judged_only_in_sit_rooms():
    room2, det = make(room="room2", ecfg=EventConfig(sit_min_s=10.0))
    assert det.judges_sit("room1") and not det.judges_sit("room2")
    _, ev = drive(room2, det, 0.0, 15.0, lambda t: [rec(1, SIT)])
    assert ev == [] and det.sit_progress("room2", 1) is None           # sitting in room2: no timer, no event
    room1, det = make(ecfg=EventConfig(sit_min_s=10.0))
    _, ev = drive(room1, det, 0.0, 15.0, lambda t: [rec(1, SIT)])
    assert types(ev) == [PROLONGED_SIT] and det.sit_progress("room1", 1).active
    room2, det = make(room="room2", ecfg=EventConfig(sit_min_s=10.0, sit_rooms=("room1", "room2")))
    _, ev = drive(room2, det, 0.0, 15.0, lambda t: [rec(1, SIT)])
    assert types(ev) == [PROLONGED_SIT] and det.sit_progress("room2", 1).sit_s >= 10.0   # configured: judged
    room1, det = make(ecfg=EventConfig(sit_min_s=10.0, sit_rooms=()))
    _, ev = drive(room1, det, 0.0, 15.0, lambda t: [rec(1, SIT)])
    assert ev == [] and det.sit_progress("room1", 1) is None           # fall and inactivity still run there
    assert all(e.type != PROLONGED_SIT for e in ev)


# ------------------------------------------- sit progress for the dashboard
# The posture label lags the body by its 1 s hold, so a break shows in the
# progress about a second after the person stood up; the tests allow for it.

def test_sit_progress_is_the_alerts_own_clock():
    """EventDetector.sit_progress (read by pc.pipeline): None before the person
    exists; the clock runs through a short break; a long break ends the sit and
    the next one is a new serial; the alert's time and duration are the event's."""
    room, det = make(ecfg=EventConfig(sit_min_s=5.0, sit_break_s=2.0))
    assert det.sit_progress("room1", 1) is None                       # never seen
    t1, ev = drive(room, det, 0.0, 3.0, lambda t: [rec(1, SIT)])
    assert ev == []
    prog = det.sit_progress("room1", 1)
    assert prog.active and prog.break_s is None and prog.fired_t is None and prog.serial == 1
    assert 2.0 <= prog.sit_s <= 2.75                                  # since the posture confirmed (0.3 s in)
    before = prog.sit_s

    t2, _ = drive(room, det, t1, 1.3, lambda t: [rec(1, STAND)])     # up: a break, shorter than sit_break_s
    prog = det.sit_progress("room1", 1)
    assert prog.active and prog.serial == 1 and prog.break_s is not None
    assert prog.break_s <= 0.3 + 1e-6 and prog.sit_s > before        # the label lagged the stand-up by its hold ...
    t2b, _ = drive(room, det, t2, 0.5, lambda t: [rec(1, STAND)])
    stopped = det.sit_progress("room1", 1)
    assert stopped.sit_s == pytest.approx(prog.sit_s)                # ... and the timer stopped there (2026-12-23;
    assert stopped.break_s == pytest.approx(prog.break_s + 0.5, abs=0.05)   # it used to run on through the break)
    t3, _ = drive(room, det, t2b, 1.3, lambda t: [rec(1, SIT)])      # back: the same sit
    prog = det.sit_progress("room1", 1)
    assert prog.active and prog.serial == 1 and prog.sit_s > stopped.sit_s   # goes on from where it stopped
    assert prog.break_s is None                                       # once the sitting label is back

    t4, _ = drive(room, det, t3, 3.5, lambda t: [rec(1, STAND)])     # longer than sit_break_s
    prog = det.sit_progress("room1", 1)
    assert prog.active is False and prog.sit_s == 0.0 and prog.break_s is None

    t5, ev = drive(room, det, t4, 7.0, lambda t: [rec(1, SIT)])      # a new sit, long enough to alert
    prog = det.sit_progress("room1", 1)
    assert prog.serial == 2 and prog.active and types(ev) == [PROLONGED_SIT]
    (e,) = ev
    assert prog.fired_t == pytest.approx(e.t) and prog.fired_sit_s == pytest.approx(e.data["sit_s"])
    assert prog.fired_sit_s == pytest.approx(5.0) and prog.sit_s >= prog.fired_sit_s


def test_sit_progress_freezes_while_paused_and_goes_with_the_person():
    room, det = make(ecfg=EventConfig(sit_min_s=100.0))
    drive(room, det, 0.0, 3.0, lambda t: [rec(1, SIT)])
    blank = lambda t: [rec(1, sp.blank(), sp.box_of(SIT))]
    drive(room, det, 3.0, 1.5, blank)                                # the sitting label outlives ...
    frozen = det.sit_progress("room1", 1)
    assert frozen.active                                             # ... the keypoints by its hold, then pauses
    drive(room, det, 4.5, 1.0, blank)
    assert det.sit_progress("room1", 1) == frozen                    # nothing moved, nothing lost
    drive(room, det, 5.5, 5.2, lambda t: [])                         # debounced nobody: over person.lost_s (5 s)
    assert room.snapshot().occupancy == EMPTY and det.sit_progress("room1", 1) is None
    drive(room, det, 10.8, 3.0, lambda t: [rec(1, SIT)])
    assert det.sit_progress("room1", 1).sit_s < 3.0                  # a new person: the clock starts over
    det.reset("room1")
    assert det.sit_progress("room1", 1) is None
