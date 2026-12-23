"""RoomState: present / hold / empty / unknown, per-track state, and the debounce
of "nobody" (docs/design.md 3.2), on synthetic records."""

from pathlib import Path

import numpy as np
import pytest
from types import SimpleNamespace

import synth_pose as sp
from common.protocol import decode_obs_message
from common.tracker import iou
from pc.activity.location import Zone
from pc.activity.posture import PostureConfig, classify_frame
from pc.records import Recording
from pc.activity.room import EMPTY, HOLD, PRESENT, UNKNOWN, RoomConfig, RoomState

STAND = sp.standing_front()
SIT = sp.hide(sp.sitting_front(), sp.LOWER)            # behind a desk, legs hidden
SIT_BOX = sp.box_of(SIT, bottom=254.0)
LYING = sp.lying_side()
FAR_BED = [Zone("bed", [0.0, 0.0, 200.0, 150.0])]      # calibrated, away from the person
FPS = 10.0                                            # dt = 0.1 s


def rec(pid, kps, box=None):
    return sp.person_rec(pid, kps, box)


def feed(room, t0, seconds, fn, fps=FPS):
    """fn(t) -> list of person records ([] = empty record). Returns the last snapshot."""
    snap = None
    for t in sp.times(t0, seconds, fps):
        snap = room.update(t, fn(t))
    return snap


H = 540.0                                            # every synthetic pose sits well above the frame edge


def make(zones=FAR_BED, cfg=None, **kw):
    kw.setdefault("frame_h", H)
    return RoomState("room1", zones=zones, cfg=cfg, **kw)


# ----------------------------------------------------------------- presence

def test_first_record_has_dt_zero_and_unknown_before_it():
    room = make()
    assert room.snapshot().occupancy == UNKNOWN and room.snapshot().t is None
    snap = room.update(5.0, [])
    assert snap.dt == 0.0 and snap.occupancy == EMPTY and snap.t == 5.0


def test_present_with_labels_after_the_hold():
    room = make()
    snap = feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    assert snap.occupancy == PRESENT and snap.has_rest_zone
    (p,) = snap.persons
    assert p.id == 1 and p.posture == "standing" and p.motion == "still" and p.location == "floor"
    assert p.posture_conf == pytest.approx(0.9) and p.held is False
    assert p.first_seen_t == 0.0 and p.last_seen_t == pytest.approx(2.0)
    assert p.kps.shape == (17, 3)


def test_location_is_other_without_zones():
    snap = feed(make(zones=[]), 0.0, 2.0, lambda t: [rec(1, STAND)])
    assert snap.persons[0].location == "other" and snap.has_rest_zone is False


def test_hold_keeps_everything_for_a_missed_detection():
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    before = room.persons[1]
    snap = room.update(2.1, [])                       # one empty record 0.1 s later
    assert snap.occupancy == HOLD
    (p,) = snap.persons
    assert p.held is True and p.posture == "standing" and p.motion == "still" and p.location == "floor"
    assert p.last_seen_t == before.last_seen_t and p.first_seen_t == before.first_seen_t
    assert np.array_equal(p.kps, before.kps) and p.box == before.box


def test_seen_again_during_the_hold_is_the_same_track():
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    feed(room, 2.0, 1.0, lambda t: [], fps=FPS)       # 1 s of empties: still held
    assert room.snapshot().occupancy == HOLD
    snap = room.update(3.1, [rec(1, STAND)])
    assert snap.occupancy == PRESENT
    (p,) = snap.persons
    assert p.id == 1 and p.first_seen_t == 0.0 and p.held is False


def test_nobody_only_after_person_lost_s():
    room = make()
    feed(room, 0.0, 1.0, lambda t: [rec(1, STAND)])
    snap = feed(room, 1.0, 4.9, lambda t: [])          # 49 empty records: 4.9 s
    assert snap.occupancy == HOLD and len(snap.persons) == 1
    snap = room.update(6.0, [])                       # the 50th: lost_s = 5.0
    assert snap.occupancy == EMPTY and snap.persons == ()
    assert snap.last_person_t == pytest.approx(1.0)   # when the person was last seen


def test_keepalive_cadence_five_empties_mean_nobody():
    """Design 3.2's known limitation, counted in fives since person.lost_s went from 2 s
    to 5 s (2026-12-23): at one record per second, five empty records in a row are
    5.0 s of not seeing anyone, which is person_lost_s."""
    room = make()
    room.update(0.0, [rec(1, STAND)])
    for t in (1.0, 2.0, 3.0, 4.0):
        assert room.update(t, []).occupancy == HOLD
    assert room.update(5.0, []).occupancy == EMPTY


def test_occupancy_s_counts_seconds_in_the_state():
    room = make()
    snap = feed(room, 0.0, 3.0, lambda t: [rec(1, STAND)])
    assert snap.occupancy_s == pytest.approx(3.0)
    snap = feed(room, 3.0, 0.5, lambda t: [])
    assert snap.occupancy == HOLD and snap.occupancy_s == pytest.approx(0.5)


# ------------------------------------------------------------------ unknown

def test_unknown_after_offline_s_without_a_record():
    room = make()
    room.update(0.0, [rec(1, STAND)])
    room.update(1.0, [rec(1, STAND)])
    assert room.snapshot(now=3.9).occupancy == PRESENT
    snap = room.snapshot(now=4.1)                     # 3.1 s since the last record
    assert snap.occupancy == UNKNOWN and snap.unknown_for_s == pytest.approx(3.1)
    assert len(snap.persons) == 1                     # and the person is not "nobody"
    assert room.snapshot(now=4.1).occupancy == UNKNOWN
    assert room.snapshot().occupancy == PRESENT       # without `now`: the last record's verdict


def test_an_unknown_gap_counts_nothing_and_keeps_the_person():
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    snap = room.update(10.0, [rec(1, STAND)])         # 8 s of silence, then the same person
    assert snap.dt == 0.0                             # that time counts for nothing
    (p,) = snap.persons
    assert p.id == 1 and p.first_seen_t == 0.0
    snap = room.update(10.1, [])
    assert snap.occupancy == HOLD                     # the lost timer did not run during the gap
    room2 = make()
    feed(room2, 0.0, 2.0, lambda t: [rec(1, STAND)])
    assert room2.update(10.0, []).occupancy == HOLD   # same for a person that is now missing


def test_unknown_longer_than_reset_s_clears_everything():
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    gen = room.snapshot().generation
    snap = room.snapshot(now=2.0 + 59.0)
    assert snap.occupancy == UNKNOWN and len(snap.persons) == 1
    snap = room.snapshot(now=2.0 + 61.0)
    assert snap.occupancy == UNKNOWN and snap.persons == ()
    assert snap.generation == gen + 1 and snap.last_person_t is None
    assert room.snapshot(now=100.0).generation == gen + 1      # cleared once, not again
    snap = room.update(100.0, [rec(1, STAND)])
    assert snap.dt == 0.0 and snap.persons[0].first_seen_t == 100.0


def test_unknown_timeout_also_applies_on_the_timeline():
    """Without rx/now the gap between records is judged on t itself."""
    room = make()
    feed(room, 0.0, 1.0, lambda t: [rec(1, STAND)])
    snap = room.update(100.0, [rec(1, STAND)])
    assert snap.persons[0].first_seen_t == 100.0      # a new track: the old one was forgotten


def test_reset_clears_everything_and_bumps_the_generation():
    room = make()
    feed(room, 0.0, 1.0, lambda t: [rec(1, STAND)])
    gen = room.snapshot().generation
    room.reset()
    snap = room.snapshot()
    assert snap.persons == () and snap.occupancy == UNKNOWN and snap.t is None
    assert snap.generation == gen + 1 and snap.last_person_t is None
    assert room.update(1.0, [rec(1, STAND)]).dt == 0.0


def test_dt_is_clamped_to_max_dt_s():
    """A gap shorter than offline_s is real time, but at most clock.max_dt_s of it."""
    room = make(cfg=RoomConfig(offline_s=30.0))
    room.update(0.0, [])
    assert room.update(10.0, []).dt == 2.0
    assert room.update(10.5, []).dt == pytest.approx(0.5)
    assert room.update(9.0, []).dt == 0.0             # clock went backwards


# ------------------------------------------------------------ several people

def test_multi_person_flag_needs_two_seconds():
    room = make()
    feed(room, 0.0, 0.5, lambda t: [rec(1, STAND), rec(2, SIT, SIT_BOX)])
    assert room.snapshot().multi_person is False
    feed(room, 0.5, 1.6, lambda t: [rec(1, STAND), rec(2, SIT, SIT_BOX)])
    assert room.snapshot().multi_person is True
    feed(room, 2.1, 5.5, lambda t: [rec(1, STAND)])   # person 2 gone for good (person_lost_s 5 s)
    assert room.snapshot().multi_person is False
    assert [p.id for p in room.snapshot().persons] == [1]


def test_tracks_are_independent():
    room = make()
    snap = feed(room, 0.0, 2.0, lambda t: [rec(1, STAND), rec(2, SIT, SIT_BOX)])
    a, b = snap.persons
    assert (a.id, a.posture, a.location) == (1, "standing", "floor")
    assert (b.id, b.posture, b.location) == (2, "sitting", "floor")
    assert a.first_seen_t == b.first_seen_t == 0.0


def test_person_ids_are_per_room():
    r1, r2 = make(), RoomState("room2", zones=FAR_BED, frame_h=H)
    snap1 = feed(r1, 0.0, 1.5, lambda t: [rec(1, STAND)])
    snap2 = feed(r2, 0.0, 1.5, lambda t: [rec(1, SIT, SIT_BOX)])
    assert snap1.persons[0].posture == "standing" and snap2.persons[0].posture == "sitting"


def test_a_held_person_counts_for_multi_person():
    room = make()
    feed(room, 0.0, 3.0, lambda t: [rec(1, STAND), rec(2, SIT, SIT_BOX)])
    feed(room, 3.0, 0.5, lambda t: [rec(1, STAND)])   # 2 is held, not gone
    assert room.snapshot().multi_person is True


# ------------------------------------------------------- keypoints and boxes

def test_keypoints_are_smoothed():
    room = make()
    k0 = STAND.copy()
    room.update(0.0, [rec(1, k0)])
    k1 = k0.copy()
    k1[sp.L_WRIST, 0] += 20.0                          # a 20 px jump on one frame
    before = room.persons[1].kps[sp.L_WRIST, 0]
    snap = room.update(0.1, [rec(1, k1)])
    after = snap.persons[0].kps[sp.L_WRIST, 0]
    assert before < after < before + 20.0              # moved, but less than the raw jump
    vis = snap.persons[0].kps[:, 2] > 0
    assert np.isfinite(snap.persons[0].kps[vis]).all()


def test_the_box_is_low_passed():
    room = make()
    room.update(0.0, [rec(1, STAND)])
    b0 = room.persons[1].box
    k = sp.shifted(STAND, dx=30.0)
    b1 = room.update(0.1, [rec(1, k)]).persons[0].box
    assert all(abs(b1[i] - b0[i]) < 30.0 for i in (0, 2))   # not the full 30 px at once
    snap = feed(room, 0.2, 2.0, lambda t: [rec(1, k)])
    assert all(abs(snap.persons[0].box[i] - b0[i] - 30.0) < 1.0 for i in (0, 2))


def test_zero_confidence_keypoints_give_unknown_labels_but_a_location():
    """Design 5.2: the hips invisible means unknown posture, but the location still exists."""
    snap = feed(make(), 0.0, 1.5, lambda t: [rec(1, sp.blank(), [200.0, 100.0, 260.0, 400.0])])
    (p,) = snap.persons
    assert p.posture == "unknown" and p.posture_conf == 0.0
    assert p.motion == "unknown" and p.motion_conf == 0.0
    assert p.location == "floor" and p.box == (200.0, 100.0, 260.0, 400.0)


def test_lower_body_hidden_is_sitting_from_shoulders_and_hips():
    snap = feed(make(), 0.0, 1.5, lambda t: [rec(1, SIT, SIT_BOX)])
    assert snap.persons[0].posture == "sitting"
    k = sp.hide(sp.standing_front(), sp.LOWER)
    box = sp.box_of(k, bottom=254.0)                  # hips at the bottom of the box
    snap = feed(make(), 0.0, 1.5, lambda t: [rec(1, k, box)])
    assert snap.persons[0].posture == "sitting"       # legs gone: judged on shoulders and hips


def test_mirror_gives_the_same_labels():
    m = sp.mirror(SIT)
    snap = feed(make(), 0.0, 1.5, lambda t: [rec(1, m)])
    assert snap.persons[0].posture == "sitting"


def test_out_of_range_confidence_is_clipped_and_bad_rows_are_invisible():
    k = STAND.copy()
    k[:, 2] = 1.5
    k[sp.L_KNEE] = (np.inf, 5.0, 0.9)
    snap = feed(make(), 0.0, 1.5, lambda t: [rec(1, k, sp.box_of(STAND))])
    p = snap.persons[0]
    assert p.posture == "standing" and p.kps[:, 2].max() <= 1.0
    assert np.isfinite(p.kps).all() and tuple(p.kps[sp.L_KNEE]) == (-1.0, -1.0, 0.0)


def test_snapshot_kps_are_copies():
    room = make()
    room.update(0.0, [rec(1, STAND)])
    snap = room.snapshot()
    snap.persons[0].kps[:, :] = 0.0
    assert not np.all(room.snapshot().persons[0].kps == 0.0)


# -------------------------------------------------------------------- input

def test_dataclass_input_and_missing_kps():
    p = SimpleNamespace(id=7, box=[200.0, 100.0, 260.0, 400.0], kps=None)
    snap = RoomState("room1", frame_h=H).update(0.0, [p])
    (q,) = snap.persons
    assert q.id == 7 and q.posture == "unknown" and q.location == "other"
    p2 = SimpleNamespace(id=8, box=sp.box_of(STAND), kps=STAND)
    snap = RoomState("room1", frame_h=H).update(0.0, [p2])
    assert snap.persons[0].posture == "unknown" and snap.persons[0].posture_raw == "standing"


@pytest.mark.parametrize("bad", [None, 5, [[]]])
def test_bad_persons_raise(bad):
    with pytest.raises(ValueError):
        RoomState("room1", frame_h=H).update(0.0, bad)


@pytest.mark.parametrize("rec_", [
    {"id": "1", "box": [0, 0, 1, 1]}, {"id": True, "box": [0, 0, 1, 1]},
    {"id": 1, "box": [10, 0, 0, 10]}, {"id": 1, "box": [0, 0, 1, 1], "kps": np.zeros((16, 3))},
    {"id": 1.5, "box": [0, 0, 1, 1]},
])
def test_bad_person_entries_raise(rec_):
    with pytest.raises(ValueError):
        RoomState("room1", frame_h=H).update(0.0, [rec_])


def test_duplicate_id_in_one_record_raises():
    with pytest.raises(ValueError):
        RoomState("room1", frame_h=H).update(0.0, [rec(1, STAND), rec(1, STAND)])


@pytest.mark.parametrize("t", [float("nan"), float("inf"), "now", None])
def test_bad_time_raises(t):
    with pytest.raises(ValueError):
        RoomState("room1", frame_h=H).update(t, [])


def test_set_zones_relabels_without_a_new_record():
    room = make(zones=[])
    feed(room, 0.0, 1.0, lambda t: [rec(1, LYING)])
    assert room.persons[1].location == "other"
    x1, y1, x2, y2 = sp.box_of(LYING)
    room.set_zones([Zone("sofa", [x1, y1, x2, y2])])
    assert room.persons[1].location == "sofa" and room.snapshot().has_rest_zone is True


def test_frame_h_reaches_the_posture_classifier():
    """obs h enables the feet-out-of-frame rule (design 3.2 gives w/h with every record)."""
    k = sp.hide(sp.standing_front(hip=(300.0, 480.0)), (sp.L_ANKLE, sp.R_ANKLE))
    box = sp.box_of(k, bottom=526.0)                      # box ends 14 px above the frame edge
    room = make(frame_h=None)
    snap = feed(room, 0.0, 1.5, lambda t: [rec(1, k, box)])
    assert snap.persons[0].posture == "sitting"         # rule off on purpose: the old verdict
    room.set_frame_h(H)
    snap = feed(room, 1.5, 1.5, lambda t: [rec(1, k, box)])
    assert snap.persons[0].posture == "unknown"
    room2 = make(frame_h=None)
    snap = feed(room2, 0.0, 1.5, lambda t: [rec(1, k, box)])
    snap = room2.update(1.5, [rec(1, k, box)], frame_h=H)
    assert snap.persons[0].posture_raw == "unknown"
    with pytest.raises(ValueError):
        room2.update(2.0, [], frame_h=0.0)


def test_frame_h_is_required_unless_given_or_turned_off():
    """Reviewer: the rule was off by default and nobody passed frame_h; a standing
    person at the frame edge read as sitting.  Now a record with a person and no
    frame height anywhere is an error; None on purpose turns the rule off."""
    room = RoomState("room1")
    assert room.update(0.0, []).occupancy == EMPTY                # nobody: no height needed
    with pytest.raises(ValueError, match="frame_h"):
        room.update(1.0, [rec(1, STAND)])
    room.update(2.0, [rec(1, STAND)], frame_h=H)                 # given with a record: remembered
    assert room.update(3.0, [rec(1, STAND)]).persons[0].posture_raw == "standing"
    off = RoomState("room1", frame_h=None)
    assert off.update(0.0, [rec(1, STAND)]).persons[0].posture_raw == "standing"


# ------------------------------------------------------- two clocks, two jobs

@pytest.mark.parametrize("jitter", [0.0, 0.02, 0.05])
def test_receive_jitter_never_inflates_counted_time(jitter):
    """Reviewer: dt was the larger of the receive gap and the timeline gap, so +-50 ms
    of jitter added 25 % to 300 s of timers.  Design 3.2: person.lost_s counts on
    t_cap; the receive clock only feeds the watchdog."""
    rng = np.random.default_rng(1)
    room = make()
    total = 0.0
    for i in range(300 * 15):
        t = i / 15.0
        total += room.update(t, [rec(1, STAND)], rx=t + rng.uniform(-jitter, jitter)).dt
    assert total == pytest.approx(299.9, abs=0.5)


def test_the_watchdog_runs_on_the_receive_clock():
    """No record received for offline_s: unknown, whatever the timeline says."""
    room = make()
    room.update(0.0, [rec(1, STAND)], rx=100.0)
    assert room.snapshot(now=102.9).occupancy == PRESENT
    assert room.snapshot(now=103.1).occupancy == UNKNOWN      # 3.1 s since the last receive
    snap = room.update(1.0, [rec(1, STAND)], rx=110.0)        # the record was captured long ago
    assert snap.dt == 0.0                                     # the room was unknown: counts for nothing
    assert snap.persons[0].id == 1


def test_a_timeline_step_does_not_clear_the_room_when_records_kept_coming():
    """B's clock jumped 70 s between two records that arrived 0.1 s apart: no outage."""
    room = make()
    feed(room, 0.0, 1.0, lambda t: [rec(1, STAND)])
    snap = room.update(71.0, [rec(1, STAND)], rx=1.1)
    assert snap.persons[0].id == 1 and snap.persons[0].first_seen_t == 0.0
    assert snap.dt == 2.0                                     # clamped to clock.max_dt_s


def test_a_real_outage_clears_the_room():
    room = make()
    room.update(0.0, [rec(1, STAND)], rx=1000.0)
    snap = room.update(0.5, [rec(1, STAND)], rx=1061.0)       # 61 s of silence on the receive clock
    assert snap.persons[0].first_seen_t == 0.5                # a new track: the old one was forgotten


# ------------------------------------------------ no label stuck on unknown

def stool():
    """A high stool with the feet on a rung: hips 1.4 torso above the ankles, so the
    posture is sitting only while the knee keypoints are seen (legs bent)."""
    k = sp.front_view(hip=(300.0, 300.0), knee_dy=40.0, ankle_dy=44.0, leg_w=90.0)
    sp.put(k, sp.L_ANKLE, 292.0, 384.0)
    sp.put(k, sp.R_ANKLE, 308.0, 384.0)
    return k


def test_flickering_leg_keypoints_do_not_pin_the_label_on_unknown():
    """Reviewer: knee and ankle keypoints invisible at random 50 % (confidence
    hovering at kps_conf_min): raw sitting 862 / standing 938, confirmed unknown
    1800/1800, motion unknown, no event ever.  The majority window settles."""
    rng = np.random.default_rng(2)
    base = stool()
    assert classify_frame(base, sp.box_of(base)).label == "sitting"
    no_knees = sp.hide(base.copy(), (sp.L_KNEE, sp.R_KNEE))
    assert classify_frame(no_knees, sp.box_of(no_knees)).label == "standing"   # the flicker exists

    room = make()
    raw, early, later, motions = {}, set(), set(), set()
    for i in range(1800):
        k = base.copy()
        for j in (sp.L_KNEE, sp.R_KNEE, sp.L_ANKLE, sp.R_ANKLE):
            if rng.random() < 0.5:
                sp.hide(k, (j,))
        p = room.update(i / 15.0, [rec(1, k)]).persons[0]
        raw[p.posture_raw] = raw.get(p.posture_raw, 0) + 1
        # start-up under a 50 % flicker: up to the posture's 2 s window, then the
        # motion hold; measured 2.33 s until both are known
        (early if i < 45 else later).add(p.posture)
        if i >= 45:
            motions.add(p.motion)
    assert raw["sitting"] > 0 and raw["standing"] > 0            # the raw label did flicker
    assert UNKNOWN not in later                                 # never unknown after the start-up
    assert UNKNOWN not in motions and "still" in motions
    assert "sitting" in later and "standing" not in early


def test_a_clean_sequence_of_the_same_stool_is_sitting():
    room = make()
    snap = feed(room, 0.0, 2.0, lambda t: [rec(1, stool())])
    assert snap.persons[0].posture == "sitting" and snap.persons[0].motion == "still"


# ------------------------------------------------------------ reconfigure

def test_reconfigure_applies_new_thresholds_to_the_live_tracks():
    """RoomState.reconfigure (the dashboard changed a key): every track takes
    the new values at once and nobody is forgotten."""
    room = make()
    feed(room, 0.0, 1.0, lambda t: [rec(1, STAND)])
    seen = room.persons[1].first_seen_t
    from pc.activity.motion import MotionConfig
    room.reconfigure(RoomConfig(person_lost_s=5.0, box_tau_s=0.0),
                     PostureConfig(hold_s=0.0), MotionConfig(hold_s=0.0))
    assert room.cfg.person_lost_s == 5.0 and room.max_dt_s == 2.0
    tr = room._tracks[1]
    assert tr._tau == 0.0 and tr._posture.cfg.hold_s == 0.0 and tr._motion.cfg.hold_s == 0.0
    assert room.persons[1].id == 1 and room.persons[1].first_seen_t == seen
    snap = feed(room, 1.0, 3.0, lambda t: [])                        # 3 s of empties: under the new 5 s
    assert snap.occupancy == HOLD and len(snap.persons) == 1        # the old 2 s would have dropped them
    room.reconfigure()                                              # nothing given: nothing changes
    assert room.cfg.person_lost_s == 5.0


def test_reconfigure_applies_the_hysteresis_hold_to_the_people_already_tracked():
    """Review 2026-12-23: posture.hold_s / motion.hold_s were read only when a person
    first appeared, so a track kept its old hold after /api/config changed the key."""
    from pc.activity.motion import MotionConfig
    # first_s 0: the first label waits for the hold too, as before 2026-12-23 (the default 0.3
    # would confirm it after 0.3 s and take this test's first assertion with it)
    room = make(posture_cfg=PostureConfig(hold_s=5.0, first_s=0.0), motion_cfg=MotionConfig(hold_s=4.0))
    snap = feed(room, 0.0, 1.0, lambda t: [rec(1, STAND)])            # one second of standing: under the 5 s hold
    assert snap.persons[0].posture == UNKNOWN and snap.persons[0].motion == UNKNOWN
    tr = room._tracks[1]
    assert tr._posture._hy.hold_s == 5.0 and tr._posture._hy.first_s == 0.0 and tr._motion._hy.hold_s == 4.0
    room.reconfigure(posture_cfg=PostureConfig(hold_s=0.0), motion_cfg=MotionConfig(hold_s=0.0))
    assert tr._posture._hy.hold_s == 0.0 and tr._posture._hy.first_s == 0.3 and tr._motion._hy.hold_s == 0.0
    snap = feed(room, 1.0, 0.5, lambda t: [rec(1, STAND)])            # the next records are judged with the new hold
    assert snap.persons[0].posture == "standing" and snap.persons[0].motion == "still"
    room.reconfigure(posture_cfg=PostureConfig(hold_s=100.0))        # and a longer hold holds the label again
    snap = feed(room, 1.5, 1.0, lambda t: [rec(1, SIT, SIT_BOX)])
    assert snap.persons[0].posture == "standing" and snap.persons[0].motion == "still"
    room.reconfigure(posture_cfg=PostureConfig(hold_s=0.0))
    snap = feed(room, 2.5, 0.3, lambda t: [rec(1, SIT, SIT_BOX)])
    assert snap.persons[0].posture == "sitting"


# ------------------------------------------- second boxes and re-numbered ids

BOX = sp.box_of(STAND)
INNER = [BOX[0] + 8, BOX[1] + 4, BOX[2] - 8, BOX[1] + 98]      # the person's upper half: a second box on them
FAR = sp.shifted(STAND, dx=300.0)                              # somebody 300 px away


def test_a_second_box_on_a_person_of_the_same_record_is_not_a_new_track():
    """B's tracker gave one person two ids in 3 records of the desk_walk replay (IoU
    0.33-0.37 with the person's own box) and each second id lived on as a held ghost.
    A new id whose box overlaps a person kept in the same record by IoU >= room.dup_iou
    is dropped; persons the room already tracks are kept whatever overlaps them."""
    assert 0.3 <= iou(BOX, INNER) < 0.5
    room = make()
    feed(room, 0.0, 1.0, lambda t: [rec(1, STAND)])
    snap = room.update(1.1, [rec(1, STAND), rec(2, STAND, INNER)])
    assert [p.id for p in snap.persons] == [1] and room.duplicates == 1 and snap.multi_person is False
    snap = room.update(1.2, [rec(2, STAND, INNER), rec(1, STAND)])      # whatever the order
    assert [p.id for p in snap.persons] == [1] and room.duplicates == 2
    snap = room.update(1.3, [rec(1, STAND), rec(3, FAR)])               # somebody else, away from the first
    assert [p.id for p in snap.persons] == [1, 3] and room.duplicates == 2
    snap = feed(room, 1.4, 1.0, lambda t: [rec(1, STAND), rec(3, STAND, BOX)])   # two TRACKED people overlapping
    assert [p.id for p in snap.persons] == [1, 3] and room.duplicates == 2    # are two people
    room = make()
    snap = room.update(0.0, [rec(7, STAND), rec(9, STAND, INNER)])      # the room's first record: both new
    assert [p.id for p in snap.persons] == [7] and room.duplicates == 1


def test_a_person_back_under_a_new_id_continues_the_track():
    """B's tracker keeps an id for 2 s, person.lost_s is 5: after a missed detection of
    2-5 s the same person comes back under an id the room does not know.  Its box
    overlaps the held track, so it goes on as that track -- no new person, no second
    "unknown" second, the sit timer and history intact."""
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    feed(room, 2.0, 1.5, lambda t: [])
    assert room.snapshot().occupancy == HOLD
    snap = room.update(3.6, [rec(2, STAND)])
    (p,) = snap.persons
    assert p.id == 1 and p.first_seen_t == 0.0 and p.held is False and p.posture == "standing"
    assert p.posture_raw == "standing" and room.adopted == 1 and snap.multi_person is False
    snap = room.update(3.7, [rec(2, STAND)])                            # the records after need no test
    assert [q.id for q in snap.persons] == [1] and room.adopted == 1
    snap = room.update(3.8, [rec(1, STAND)])                            # B's old id again (never happens): the same track
    assert [q.id for q in snap.persons] == [1]


def test_after_an_outage_the_new_id_continues_the_track_that_was_there():
    """No records for 10 s (the link down): the time counts for nothing, and the person
    back under a new id is the one that was there."""
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    snap = room.update(12.0, [rec(2, STAND)])
    assert snap.dt == 0.0
    assert [p.id for p in snap.persons] == [1] and snap.persons[0].first_seen_t == 0.0
    snap = room.update(12.1, [rec(2, STAND)])
    assert snap.dt == pytest.approx(0.1) and [p.id for p in snap.persons] == [1]


def test_a_new_id_that_overlaps_nobody_absent_is_a_new_person():
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    feed(room, 2.0, 1.5, lambda t: [])
    snap = room.update(3.6, [rec(2, FAR)])                              # 300 px away from the held track
    assert sorted(p.id for p in snap.persons) == [1, 2] and room.adopted == 0
    assert snap.persons[1].first_seen_t == 3.6


def test_the_continuation_needs_room_adopt_iou():
    moved = sp.shifted(STAND, dx=40.0)                                  # IoU 0.47 with the last box
    assert 0.3 <= iou(BOX, sp.box_of(moved)) < 0.6
    for thr, same in ((0.3, True), (0.6, False)):
        room = make(cfg=RoomConfig(adopt_iou=thr))
        feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
        feed(room, 2.0, 1.5, lambda t: [])
        snap = room.update(3.6, [rec(2, moved)])
        # adopted: the one track.  Not adopted: the new id is a second person and the old track is
        # still held (for person_lost_s), as before the continuation existed
        assert [p.id for p in snap.persons] == ([1] if same else [1, 2]) and room.adopted == int(same)
        assert snap.persons[0].held is (not same)            # track 1: observed again, or still held


def test_the_continuation_ends_with_the_track():
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    feed(room, 2.0, 1.5, lambda t: [])
    room.update(3.6, [rec(2, STAND)])
    assert room.adopted == 1 and room._alias == {2: 1}
    feed(room, 3.6, 5.2, lambda t: [])                                  # gone for good: over person_lost_s
    assert room.snapshot().occupancy == EMPTY and room._alias == {}
    snap = room.update(8.9, [rec(2, STAND)])                            # back: a new person, the clock starts over
    assert [p.id for p in snap.persons] == [2] and snap.persons[0].first_seen_t == 8.9
    assert snap.persons[0].posture == UNKNOWN and room.adopted == 1    # its first record: not confirmed yet
    # a session change forgets the alias too
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    feed(room, 2.0, 1.5, lambda t: [])
    room.update(3.6, [rec(2, STAND)])
    assert room._alias == {2: 1}
    room.reset()
    assert room._alias == {}


def test_one_track_takes_one_new_id_and_the_boxes_decide_which():
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
    feed(room, 2.0, 1.5, lambda t: [])
    snap = room.update(3.6, [rec(2, STAND), rec(3, STAND, INNER)])      # two new ids on one person
    assert [p.id for p in snap.persons] == [1] and room.adopted == 1 and room.duplicates == 1
    room = make()
    feed(room, 0.0, 2.0, lambda t: [rec(1, STAND), rec(2, FAR)])
    feed(room, 2.0, 1.5, lambda t: [])
    snap = room.update(3.6, [rec(3, FAR), rec(4, STAND)])               # both back, ids crossed
    assert sorted(p.id for p in snap.persons) == [1, 2] and room.adopted == 2
    assert [(p.id, p.first_seen_t) for p in snap.persons] == [(1, 0.0), (2, 0.0)]


def test_default_thresholds_of_the_room_and_the_motion_smoothing():
    """room.kps_beta 0.05 -> 0 and the motion classifier's own smoothing (2026-12-23,
    measured on the desk_walk replay: see RoomConfig and MotionConfig)."""
    from pc.activity.motion import MotionConfig
    cfg = RoomConfig()
    assert cfg.person_lost_s == 5.0 and cfg.kps_min_cutoff == 1.5 and cfg.kps_beta == 0.0
    assert cfg.dup_iou == 0.3 and cfg.adopt_iou == 0.3
    m = MotionConfig()
    assert m.kps_min_cutoff == 0.5 and m.kps_beta == 0.0 and m.active_speed == 0.3
    room = make()
    feed(room, 0.0, 0.5, lambda t: [rec(1, STAND)])
    tr = room._tracks[1]
    assert tr._smoother._fx[0].min_cutoff == 1.5 and tr._smoother._fx[0].beta == 0.0
    assert tr._m_smoother._fx[0].min_cutoff == 0.5 and tr._m_smoother._fx[0].beta == 0.0
    room.reconfigure(motion_cfg=MotionConfig(kps_min_cutoff=0.9, kps_beta=0.1))
    assert tr._m_smoother._fx[0].min_cutoff == 0.9 and tr._m_smoother._fx[0].beta == 0.1
    for bad in ({"dup_iou": 0.0}, {"dup_iou": 1.5}, {"adopt_iou": 0.0}, {"adopt_iou": 1.01}):
        with pytest.raises(ValueError):
            RoomConfig(**bad)
    with pytest.raises(ValueError):
        MotionConfig(kps_min_cutoff=0.0)


def test_the_duplicate_boxes_of_the_replay_leave_no_ghost():
    """The three records of the desk_walk replay in which B's tracker gave one person two ids
    (tests/fixtures/desk_walk_duplicate_boxes.jsonl: each is preceded by the record before it,
    so the person's own track exists; IoU 0.35, 0.37, 0.33 with the person's own box).  Each
    second id used to live on as a held "ghost" with a posture of its own."""
    path = Path(__file__).resolve().parent / "fixtures" / "desk_walk_duplicate_boxes.jsonl"
    recording = Recording(path)                                     # its comment lines are skipped as bad ones
    assert recording.bad_lines == sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.startswith("#"))
    assert len(recording) == 7
    recs = [decode_obs_message(parts) for parts, _ in recording.messages]
    assert [(r.seq, [p.id for p in r.persons]) for r in recs] == [
        (85, [1]), (86, [1, 2]), (87, [1]), (1062, [3]), (1063, [3, 4]), (1064, [3, 4]), (1065, [3])]
    room = make(zones=[])
    for r in recs[:3]:
        snap = room.update(r.t_cap, r.persons, frame_h=r.h)
    assert [p.id for p in snap.persons] == [1] and room.duplicates == 1
    for r in recs[3:]:
        snap = room.update(r.t_cap, r.persons, frame_h=r.h)
    assert [p.id for p in snap.persons] == [3] and room.duplicates == 3


def test_records_lost_in_transit_make_the_interval_nobody_s_for_the_labels():
    """``lost`` (the pipeline passes it when records B sent never arrived, a gap in seq): the
    time still counts (design 6), but the interval is not the previous frame's -- one frame of
    another label before the gap plus the first frame after it must not confirm that label."""
    sit = sp.sitting_side()
    for lost, label in ((False, "sitting"), (True, "standing")):
        room = make()
        feed(room, 0.0, 2.0, lambda t: [rec(1, STAND)])
        room.update(2.1, [rec(1, sit)])                               # one frame of sitting
        snap = room.update(4.1, [rec(1, sit)], lost=lost)             # 2 s later (records missing in between)
        assert snap.persons[0].posture == label and snap.dt == pytest.approx(2.0)   # clamped time, counted
