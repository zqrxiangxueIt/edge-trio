"""PostureClassifier: geometric labels on synthetic skeletons, second-based hysteresis
(majority window: noise-tolerant), zero-confidence points, left/right, dropped-frame
gaps, keypoint jitter, varied boxes."""

import numpy as np
import pytest

import synth_pose as sp
from pc.activity.config import DEFAULT_MAX_DT_S
from pc.activity.events import EventConfig, EventDetector
from pc.activity.motion import MotionConfig
from pc.activity.posture import (LYING, SITTING, SQUAT_OR_BEND, STANDING, UNKNOWN,
                                 PostureClassifier, PostureConfig, classify_frame, leg_is_seated,
                                 leg_shapes, posture_from_keys, posture_keys)
from pc.activity.room import RoomConfig, RoomState

FPS = 15.0
HOLD = 1.0                                   # default hold_s


def desk_sit():
    """Sitting behind a desk: knees and ankles hidden, box bottom at the hips."""
    k = sp.hide(sp.sitting_front(), sp.LOWER)
    return k, sp.box_of(k, bottom=254.0)


# name -> (kps, box, label)
POSES = {
    "standing_front": (sp.standing_front(), None, STANDING),
    "standing_side": (sp.side_view(), None, STANDING),
    "sitting_side": (sp.sitting_side(), None, SITTING),
    "sitting_front": (sp.sitting_front(), None, SITTING),
    "desk_sit": (*desk_sit(), SITTING),
    "lying_side": (sp.lying_side(), None, LYING),
    "squat_side": (sp.squat_side(), None, SQUAT_OR_BEND),
    "squat_front": (sp.front_view(torso_short=0.6, hip=(300, 360), knee_dy=18, ankle_dy=30),
                    None, SQUAT_OR_BEND),
    "bend_side": (sp.bend_side(), None, SQUAT_OR_BEND),
    "bend_front": (sp.front_view(torso_short=0.6), None, SQUAT_OR_BEND),
    "recline_sofa": (sp.recline_sofa(), None, SITTING),
}


def box_of(kps, box=None):
    return sp.box_of(kps) if box is None else box


def pose(name):
    """(kps, box) of a named pose."""
    kps, box, _ = POSES[name]
    return kps, box_of(kps, box)


def feed(cls, kps_fn, t0, seconds, fps=FPS):
    """Feed frames at `fps`; kps_fn(t) -> (kps, box or None). Returns every PostureResult."""
    out = []
    for t in sp.times(t0, seconds, fps):
        kps, box = kps_fn(t)
        out.append(cls.update(kps, box_of(kps, box), t))
    return out


# ------------------------------------------------------------------ geometry

@pytest.mark.parametrize("name", sorted(POSES))
def test_geometric_label(name):
    kps, box = pose(name)
    res = classify_frame(kps, box)
    assert res.label == POSES[name][2]
    assert res.raw == res.label and res.confidence == pytest.approx(0.9)
    assert res.features is not None


@pytest.mark.parametrize("name", sorted(POSES))
def test_confidence_never_outside_unit_interval(name):
    kps, box = pose(name)
    assert 0.0 <= classify_frame(kps, box).confidence <= 1.0


def test_unknown_when_fewer_than_three_torso_points():
    k = sp.standing_front()
    both_hips = sp.hide(k, (sp.L_HIP, sp.R_HIP))
    diagonal = sp.hide(k, (sp.L_SHOULDER, sp.R_HIP))
    for arr in (both_hips, diagonal, sp.blank()):
        res = classify_frame(arr, sp.box_of(k))
        assert res.label == UNKNOWN and res.confidence == 0.0 and res.features is None


def test_three_torso_points_are_enough():
    """Design 5.2: fewer than 3 means unknown, so exactly 3 must still classify."""
    k = sp.hide(sp.sitting_side(), (sp.R_HIP,))
    assert sum(k[i, 2] > 0 for i in sp.TORSO) == 3
    assert classify_frame(k, sp.box_of(k)).label == SITTING


def test_degenerate_torso_is_unknown():
    k = sp.standing_front()
    k[sp.TORSO, 1] = 100.0                     # shoulders and hips on one row: zero-length torso
    assert classify_frame(k, sp.box_of(k)).label == UNKNOWN


@pytest.mark.parametrize("name", sorted(POSES))
def test_mirrored_skeleton_gives_the_same_label(name):
    kps, box = pose(name)
    m = sp.mirror(kps)
    assert classify_frame(m, sp.box_of(m)).label == POSES[name][2]


def one_leg(side):
    """Side-view sitting with a complete torso and only one leg's keypoints."""
    k = sp.side_view(hip_deg=90, knee_deg=90, hip=(300, 250))
    return sp.hide(k, (sp.R_KNEE, sp.R_ANKLE) if side == "left" else (sp.L_KNEE, sp.L_ANKLE))


def test_left_only_and_right_only_legs_agree():
    a = classify_frame(one_leg("left"), sp.box_of(one_leg("left")))
    b = classify_frame(one_leg("right"), sp.box_of(one_leg("right")))
    assert a.label == b.label == SITTING
    assert a.features.hip_frac == pytest.approx(b.features.hip_frac)
    assert len(a.features.knee_deg) == len(b.features.knee_deg) == 1
    assert a.features.knee_deg[0] == pytest.approx(90.0, abs=0.5)
    assert b.features.knee_deg[0] == pytest.approx(90.0, abs=0.5)


def test_one_sided_torso_points_use_the_visible_side_only():
    """Three of four torso points: the missing one must not drag the centre to (-1, -1)."""
    k = sp.hide(sp.standing_front(), (sp.R_HIP,))
    res = classify_frame(k, sp.box_of(k))
    assert res.label == STANDING
    assert res.features.hip_frac > 1.2


def test_zero_confidence_points_are_ignored_whatever_their_coordinates():
    k = sp.standing_front()
    k[sp.LOWER, 2] = 0.0                       # legs "visible" at valid coordinates but c = 0
    box = sp.box_of(k, bottom=420.0)           # the box still reaches the floor
    assert classify_frame(k, box).label == STANDING

    wire = sp.blank()
    for i in sp.TORSO:
        sp.put(wire, i, *sp.standing_front()[i, :2])
    wire[sp.L_WRIST] = (-1.0, -1.0, 0.0)       # the wire's invisible point
    assert classify_frame(wire, [250, 170, 350, 420]).label == STANDING


def test_nan_coordinates_count_as_invisible():
    clean = sp.standing_front()
    box = sp.box_of(clean)
    k = clean.copy()
    k[sp.L_KNEE, 0] = np.nan
    assert classify_frame(k, box).label == STANDING
    k[sp.R_HIP, 1] = np.nan
    k[sp.L_HIP, 2] = 0.0
    assert classify_frame(k, box).label == UNKNOWN


def test_confidence_is_the_weakest_structural_point():
    k = sp.standing_front()
    k[sp.R_ANKLE, 2] = 0.4
    assert classify_frame(k, sp.box_of(k)).confidence == pytest.approx(0.4)
    k[sp.R_ANKLE, 2] = 0.0                    # invisible: no longer an input
    assert classify_frame(k, sp.box_of(k)).confidence == pytest.approx(0.9)


def test_lying_needs_low_hips_or_a_wide_box():
    """Bending over with a horizontal torso but high hips is a bend, not a lie."""
    k = sp.side_view(tilt=80.0, hip_deg=100.0)          # flat back, legs straight
    assert classify_frame(k, sp.box_of(k)).label == SQUAT_OR_BEND
    k = sp.lying_side()
    assert classify_frame(k, sp.box_of(k, bottom=500.0)).label == LYING   # loose box: still wide


# ------------------------------------------------------- feet out of frame

def out_of_frame(hip_y=480.0, gap=14.0):
    """A standing person whose ankles are below the bottom of a 540 px frame;
    the detector box stops `gap` px short of the edge, as YOLO's does."""
    k = sp.hide(sp.standing_front(hip=(300.0, hip_y)), (sp.L_ANKLE, sp.R_ANKLE))
    return k, sp.box_of(k, bottom=540.0 - gap)         # 14 px short at 1080 p: measured on curl_a


def test_feet_out_of_frame_is_unknown_not_sitting():
    """Measured on the real clips: a standing person whose feet leave the frame has
    the hips at the bottom of the box and, without the rule, reads as sitting."""
    k, box = out_of_frame()
    assert classify_frame(k, box).label == SITTING       # no frame_h: the old verdict
    res = classify_frame(k, box, frame_h=540.0)
    assert res.label == UNKNOWN and res.confidence == 0.0
    assert res.features.foot_at_edge is True


def test_feet_out_of_frame_still_reads_tilt_and_bend():
    lying = sp.hide(sp.lying_side(hip=(300.0, 500.0)), (sp.L_ANKLE, sp.R_ANKLE))
    assert classify_frame(lying, sp.box_of(lying, bottom=530.0), frame_h=540.0).label == LYING
    bent = sp.hide(sp.front_view(torso_short=0.6, hip=(300.0, 520.0)), (sp.L_ANKLE, sp.R_ANKLE))
    assert classify_frame(bent, sp.box_of(bent, bottom=530.0), frame_h=540.0).label == SQUAT_OR_BEND


def test_visible_ankles_turn_the_rule_off():
    """Ankles at the frame bottom are a foot point; the hips are measured against them."""
    k = sp.standing_front(hip=(300.0, 425.0))           # ankles at ~530, box to 540
    box = sp.box_of(k, bottom=540.0)
    assert classify_frame(k, box, frame_h=540.0).label == STANDING


def test_box_well_above_the_edge_is_not_the_edge():
    """More than edge_margin_frac (4 % = 22 px at 540 p) above the bottom: an ordinary foot point."""
    k, box = out_of_frame(hip_y=300.0, gap=30.0)
    assert classify_frame(k, box, frame_h=540.0).label == STANDING


def test_desk_occlusion_is_not_the_frame_edge():
    kps, box = pose("desk_sit")
    assert classify_frame(kps, box, frame_h=540.0).label == SITTING


@pytest.mark.parametrize("bad", [0.0, -5.0, float("nan"), "abc"])
def test_bad_frame_h_raises(bad):
    with pytest.raises(ValueError):
        classify_frame(sp.standing_front(), [0, 0, 1, 1], frame_h=bad)


@pytest.mark.parametrize("bad", [np.zeros((16, 3)), np.zeros((17, 2)), np.zeros(17), [[1, 2], [3]]])
def test_bad_keypoints_raise(bad):
    with pytest.raises(ValueError):
        classify_frame(bad, [0, 0, 1, 1])


@pytest.mark.parametrize("bad", [[0, 0, 0, 10], [10, 0, 0, 10], [0, 0, 10], [0, 0, 1, np.nan], "box", None])
def test_bad_box_raises(bad):
    with pytest.raises(ValueError):
        classify_frame(sp.standing_front(), bad)


def test_bad_timestamp_raises():
    with pytest.raises(ValueError):
        PostureClassifier().update(sp.standing_front(), [0, 0, 1, 1], float("nan"))


# ---------------------------------------------------------------- hysteresis

def test_starts_unknown_and_the_first_label_needs_only_first_s():
    """The first label of a track is confirmed after posture.first_s (0.3 s) of it, not
    after the full hold: every appearance used to begin with hold_s of "unknown", 0.95 s
    per person on the desk_walk replay (2026-12-23).  A CHANGE of label still needs the hold."""
    cls = PostureClassifier()
    res = feed(cls, lambda t: (sp.standing_front(), None), 0.0, 0.4)
    assert all(r.label == UNKNOWN and r.raw == STANDING for r in res[:5])   # 0.27 s: not yet
    assert res[5].label == STANDING and res[-1].label == STANDING          # 0.33 s in
    assert all(r.label == STANDING for r in feed(cls, lambda t: (sp.lying_side(), None), 0.4, 0.9))
    assert feed(cls, lambda t: (sp.lying_side(), None), 1.3, 0.3)[-1].label == LYING
    # first_s off: the first label waits for the hold, as before
    cls = PostureClassifier(PostureConfig(first_s=0.0))
    res = feed(cls, lambda t: (sp.standing_front(), None), 0.0, 0.9)
    assert all(r.label == UNKNOWN for r in res)
    assert feed(cls, lambda t: (sp.standing_front(), None), 0.9, 0.2)[-1].label == STANDING


def test_the_interval_after_a_hold_counts_for_the_confirmed_label():
    """``held`` (RoomState passes it at the first sighting after a missed detection): the
    interval is the confirmed label's, and one frame of another label before the hold is
    no sighting of it (filters.LabelHysteresis)."""
    def after_hold(held):
        cls = PostureClassifier()
        feed(cls, lambda t: (sp.standing_front(), None), 0.0, 1.5)
        assert feed(cls, lambda t: (sp.lying_side(), None), 1.5, 0.1)[-1].label == STANDING   # one lying frame
        return cls.update(sp.lying_side(), sp.box_of(sp.lying_side()), 3.1, dt=1.5, held=held).label
    assert after_hold(held=False) == LYING          # a sparse cadence: two sightings a second and a half apart
    assert after_hold(held=True) == STANDING        # a hold: that interval was standing, as shown
    cls = PostureClassifier()
    feed(cls, lambda t: (sp.standing_front(), None), 0.0, 1.5)
    feed(cls, lambda t: (sp.lying_side(), None), 1.5, 0.1)
    cls.update(sp.lying_side(), sp.box_of(sp.lying_side()), 3.1, dt=1.5, held=True)
    res = feed(cls, lambda t: (sp.lying_side(), None), 3.1, 2.0)
    assert res[0].label == STANDING and res[-1].label == LYING   # a real lie-down is confirmed after its hold


def test_hysteresis_holds_for_hold_s_by_time_not_frames():
    cls = PostureClassifier()
    feed(cls, lambda t: (sp.standing_front(), None), 0.0, 1.5)
    res = feed(cls, lambda t: (sp.lying_side(), None), 1.5, 0.9)
    assert all(r.label == STANDING and r.raw == LYING for r in res)
    assert all(r.confidence == pytest.approx(0.9) for r in res)      # confidence of the confirmed label
    res = feed(cls, lambda t: (sp.lying_side(), None), 2.4, 0.2)
    assert res[-1].label == LYING and res[-1].confidence == pytest.approx(0.9)


def test_hysteresis_survives_a_dropped_frame_gap():
    """7 frames of lying spread over 1.2 s (a 0.8 s gap in the middle) confirm the label."""
    cls = PostureClassifier()
    t = 0.0
    for t in sp.times(0.0, 1.5, FPS):
        cls.update(sp.standing_front(), sp.box_of(sp.standing_front()), t)
    lying = sp.lying_side()
    box = sp.box_of(lying)
    for t in sp.times(t, 0.4, FPS):
        assert cls.update(lying, box, t).label == STANDING
    t += 0.8                                   # frames dropped
    assert cls.update(lying, box, t).label == LYING


def test_a_long_gap_counts_at_most_max_dt_s():
    """100 s of silence add 2.0 s (clock.max_dt_s) to the hysteresis, not 100."""
    cls = PostureClassifier(PostureConfig(hold_s=5.0))
    stand, lying = sp.standing_front(), sp.lying_side()
    sbox, lbox = sp.box_of(stand), sp.box_of(lying)
    feed(cls, lambda t: (stand, sbox), 0.0, 5.2)             # standing confirmed after 5 s
    assert cls.label == STANDING
    assert cls.update(lying, lbox, 5.3).label == STANDING    # candidate: 0 s
    assert cls.update(lying, lbox, 105.3).label == STANDING  # +2.0 s at most, not +100
    assert cls.update(lying, lbox, 106.3).label == STANDING  # 3.0 s
    assert cls.update(lying, lbox, 107.3).label == STANDING  # 4.0 s
    assert cls.update(lying, lbox, 108.3).label == STANDING  # 5.0 s, but standing still has 5.2 in the window
    assert cls.update(lying, lbox, 109.3).label == LYING     # 6.0 s: more than standing had


def test_per_frame_alternation_settles_on_one_label_and_stays():
    """A pathological exact 50/50 flicker: the window never has a majority for long;
    the label settles on one of the two and stops moving."""
    cls = PostureClassifier()
    for t in sp.times(0.0, 2.0, FPS):
        cls.update(sp.standing_front(), sp.box_of(sp.standing_front()), t)
    out = []
    for i, t in enumerate(sp.times(2.0, 4.0, FPS)):
        k = sp.lying_side() if i % 2 else sp.standing_front()
        out.append(cls.update(k, sp.box_of(k), t).label)
    assert set(out) <= {STANDING, LYING}
    assert len(set(out[-15:])) == 1                      # stable for the last second


def test_explicit_dt_is_used_instead_of_the_clock():
    """RoomState shares one time base: the clock does not advance, dt does."""
    cls = PostureClassifier()
    stand, lying = sp.standing_front(), sp.lying_side()
    sbox, lbox = sp.box_of(stand), sp.box_of(lying)
    cls.update(stand, sbox, 0.0, dt=1.0)
    assert cls.update(stand, sbox, 0.0, dt=1.0).label == STANDING
    assert cls.update(lying, lbox, 0.0, dt=0.0).label == STANDING
    assert cls.update(lying, lbox, 0.0, dt=1.0).label == LYING


def test_reset_forgets_everything():
    cls = PostureClassifier(PostureConfig(hold_s=0.0))
    stand = sp.standing_front()
    sbox = sp.box_of(stand)
    assert cls.update(stand, sbox, 0.0).label == STANDING
    cls.reset()
    assert cls.label == UNKNOWN and cls.confidence == 0.0 and cls.features is None
    assert cls.update(stand, sbox, 100.0).label == STANDING       # and the clock restarted


def test_mirrored_sequence_confirms_the_same_way():
    """Left/right: a mirrored walking-in pose gives the same confirmed label sequence."""
    a, b = PostureClassifier(), PostureClassifier()
    m = sp.mirror(sp.sitting_front())
    for t in sp.times(0.0, 1.5, FPS):
        ra = a.update(sp.sitting_front(), sp.box_of(sp.sitting_front()), t)
        rb = b.update(m, sp.box_of(m), t)
        assert ra.label == rb.label
    assert a.label == b.label == SITTING


# ------------------------------------------------- seated lean is never lying

def seated_lean(deg, knee_deg=90.0):
    """On a chair, thighs horizontal, torso `deg` forward (design's confusion item:
    a tilted torso with hips as low as any seated person)."""
    return sp.side_view(hip=(300.0, 250.0), tilt=deg, hip_deg=90.0 - deg, knee_deg=knee_deg)


@pytest.mark.parametrize("deg", [40, 50, 55, 60, 70])
def test_seated_forward_lean_is_bending_not_lying(deg):
    """Reviewer: lean >= 50 deg used to read lying, and a fall 5 s after sitting down."""
    k = seated_lean(deg)
    res = classify_frame(k, sp.box_of(k))
    assert res.label == SQUAT_OR_BEND
    assert res.features.hip_frac == pytest.approx(0.83, abs=0.05)   # ankles 50 px under the hips


@pytest.mark.parametrize("deg", [50, 55, 60])
def test_seated_forward_lean_with_legs_hidden_is_unknown(deg):
    """Behind a desk: a horizontal-ish torso with no legs seen is lying or
    bending over the desk, and the label says so instead of guessing lying."""
    k = sp.hide(seated_lean(deg).copy(), sp.LOWER)
    assert classify_frame(k, sp.box_of(k, bottom=258.0)).label == UNKNOWN


def test_a_nearly_horizontal_seated_torso_is_lying():
    k = seated_lean(85.0)
    assert classify_frame(k, sp.box_of(k)).label == LYING


def test_sitting_on_the_floor_tying_shoes_is_bending():
    """Hips on the ground, knees up, leaning forward: not a lie either."""
    k = sp.side_view(hip=(300.0, 380.0), tilt=60, hip_deg=30, knee_deg=50)
    assert classify_frame(k, sp.box_of(k)).label == SQUAT_OR_BEND


# ------------------------------------- sitting is decided by the legs, not the hips
# Measured 2026-12-22 on the models' keypoints (posture.py docstring): hip_frac
# is 1.15-1.95 standing and 0.29-1.29 on a chair, so "hips low" alone is no
# evidence of sitting; a standing person whose hips came out low (16 of 53 on
# the BPU model) used to be labelled sitting.

def test_straight_legs_with_low_hips_are_standing():
    k = sp.front_view(knee_dy=40, ankle_dy=20)          # hip_frac 1.0, thigh vertical and long
    res = classify_frame(k, sp.box_of(k))
    assert res.label == STANDING
    assert res.features.hip_frac == pytest.approx(1.0, abs=0.05)
    assert res.features.thigh_horiz == (pytest.approx(0.12, abs=0.02),) * 2
    assert res.features.thigh_over_shin == (pytest.approx(2.0, abs=0.05),) * 2


def test_standing_with_one_bent_knee_is_standing():
    """Walking, or a serve: one leg bent, the other straight and the hips high."""
    k = sp.side_view()
    sp.put(k, sp.R_KNEE, 340.0, 330.0)                  # right knee forward, shin down
    sp.put(k, sp.R_ANKLE, 310.0, 400.0)
    res = classify_frame(k, sp.box_of(k))
    assert res.label == STANDING
    assert res.features.knee_deg[0] < 135 < res.features.knee_deg[1]    # one bent, one straight


def test_a_bent_knee_with_low_hips_is_sitting():
    """The same bent knee with the hips low (a chair, seen from the side)."""
    k = sp.side_view(hip=(300.0, 250.0), hip_deg=90, knee_deg=120)
    assert classify_frame(k, sp.box_of(k)).label == SITTING


def test_frontal_sit_is_sitting_with_high_hips():
    """On a chair facing the camera: the thigh points at the camera (short), the
    knee projects straight, and the hips may sit high."""
    k = sp.front_view(knee_dy=12, ankle_dy=70)          # hip_frac 1.37, thigh/shin 0.19
    res = classify_frame(k, sp.box_of(k))
    assert res.label == SITTING
    assert res.features.hip_frac > 1.2 and res.features.thigh_over_shin[0] < 0.5


def test_horizontal_thigh_is_seated_even_with_a_straight_knee():
    """On a wall or a stool with the legs hanging: the thigh points at the camera
    or sideways, the knee can project 140-150 deg (measured, coco_281414)."""
    k = sp.side_view(hip_deg=90, knee_deg=160)          # both legs carry the projection
    shapes = leg_shapes(k)                              # one per complete leg
    assert len(shapes) == 2
    for shape in shapes:
        assert shape[0] > 135 and shape[1] > 0.9 and shape[2] > 0.5
        assert leg_is_seated(shape, PostureConfig())
    assert not leg_is_seated((175.0, 0.1, 1.1), PostureConfig())       # a standing leg
    assert leg_is_seated((157.0, 0.38, 0.31), PostureConfig())         # the frontal sit above


def test_leg_shapes_follow_the_knee_order():
    res = classify_frame(sp.sitting_front(), sp.box_of(sp.sitting_front()))
    f = res.features
    assert len(f.knee_deg) == len(f.thigh_horiz) == len(f.thigh_over_shin) == 2
    assert f.thigh_over_shin[0] == pytest.approx(13 / 42, abs=0.02)
    assert f.thigh_horiz[0] == pytest.approx(5 / 13, abs=0.02)
    assert f.knee_deg[0] == pytest.approx(f.knee_deg[1], abs=1.0)
    # no complete leg (a desk hides the lower body): no shapes at all
    hidden = sp.hide(sp.sitting_front(), sp.LOWER)
    assert classify_frame(hidden, sp.box_of(hidden, bottom=254.0)).features.knee_deg == ()


# Real keypoints of the self-test stills (b_edge/selftest_data), points at or
# below kps_conf_min already blanked as on the wire.
BPU_STANDING_LOW_HIPS = ([                                     # curl_b_08, the BPU model: hip_frac 0.97
    [73.8, 437.2, 0.99], [95.0, 428.2, 0.99], [63.3, 422.0, 1.00], [122.8, 427.8, 0.99],
    [49.9, 426.1, 0.99], [171.5, 508.1, 0.90], [20.3, 510.9, 0.97], [199.4, 572.9, 0.67],
    [15.1, 585.7, 0.81], [172.8, 617.6, 0.86], [23.0, 713.3, 0.85], [143.9, 712.1, 0.96],
    [60.7, 713.1, 0.95], [110.2, 879.8, 0.62], [57.2, 855.5, 0.77], [101.9, 921.4, 0.56],
    [44.9, 898.3, 0.77]], [1.4, 362.3, 221.4, 938.5], 1706)
GPU_STANDING_FRONT = ([                                     # coco_042102: a man standing, facing the camera
    [124.6, 60.3, 1.00], [138.6, 46.7, 0.99], [112.3, 47.4, 0.97], [161.2, 52.9, 0.93],
    [97.3, 54.4, 0.61], [184.1, 129.0, 1.00], [73.6, 130.6, 1.00], [200.2, 227.2, 0.99],
    [45.5, 230.5, 0.99], [220.8, 319.0, 0.99], [34.1, 323.8, 0.98], [164.8, 311.5, 1.00],
    [91.4, 314.1, 1.00], [177.6, 448.5, 1.00], [92.0, 456.3, 1.00], [193.4, 561.6, 0.97],
    [112.8, 575.6, 0.97]], [17.5, 2.9, 245.5, 626.1], 640)
GPU_SITTING_CHAIR = ([                                     # coco_122046: a woman on a chair, knees bent
    [100.3, 248.6, 0.99], [107.6, 235.8, 0.99], [93.8, 239.1, 0.86], [134.7, 232.2, 0.96],
    [-1.0, -1.0, 0.00], [189.5, 276.9, 1.00], [107.5, 284.9, 0.98], [218.7, 336.2, 0.99],
    [110.5, 377.9, 0.89], [199.5, 291.8, 0.99], [126.5, 434.4, 0.91], [200.6, 399.8, 1.00],
    [149.8, 404.9, 0.99], [255.3, 430.1, 1.00], [218.5, 430.1, 0.99], [226.4, 550.7, 0.98],
    [232.1, 564.9, 0.98]], [83.2, 190.6, 276.2, 615.2], 640)
GPU_SITTING_WALL = ([                                      # coco_281414: sitting on a wall, legs hanging
    [202.7, 196.0, 1.00], [212.6, 183.2, 0.95], [193.3, 177.3, 1.00], [-1.0, -1.0, 0.00],
    [164.3, 161.4, 0.98], [225.9, 216.3, 0.99], [112.3, 203.3, 1.00], [246.9, 317.3, 0.96],
    [111.5, 305.2, 1.00], [230.3, 287.2, 0.97], [180.3, 277.5, 0.99], [219.7, 340.4, 0.99],
    [146.4, 342.7, 1.00], [255.9, 370.7, 0.99], [195.3, 371.4, 0.99], [287.8, 524.2, 0.90],
    [279.9, 519.4, 0.92]], [63.7, 111.5, 321.8, 579.1], 640)


@pytest.mark.parametrize("name, kps, box, frame_h, want", [
    ("BPU standing, hips low", *BPU_STANDING_LOW_HIPS, STANDING),
    ("GPU standing, front", *GPU_STANDING_FRONT, STANDING),
    ("GPU sitting, chair", *GPU_SITTING_CHAIR, SITTING),
    ("GPU sitting, wall", *GPU_SITTING_WALL, SITTING),
])
def test_real_keypoints_get_the_right_label(name, kps, box, frame_h, want):
    res = classify_frame(np.asarray(kps), box, frame_h=frame_h)
    assert res.label == want, (name, res.features)
    assert res.raw == want


# ------------------------------------------- the desk set: sitting is not a squat
# Real keypoints of the desk set (data/room_scale/pi_desk_20261222, not in the
# repo): 6 stills 2 s apart, a person seated at a desk ~3 m away, in profile,
# backlit.  BPU: the board's body model (bpu_out/bpu_results.jsonl) after
# kps19_to_coco17(kps19, 0.25), as on the wire.  GPU: the PC's pose model on the
# same frames (frames/gpu_ref.jsonl), points at or below 0.25 blanked the same
# way; the two frames whose knees came out at 73.7-73.9 deg.  960x540 frames.
# Reviewer, 2026-12-22: 4 of the 6 BPU frames and these 2 GPU frames read
# squat_or_bend under "knees folded (<= 75 deg) with the hips low" -- a chair
# sit in profile has knees at 46-86 deg -- so the prolonged-sit reminder could
# not fire on someone sitting at a desk.
DESK_SIT = [
    ("BPU desk_00", [
        [465.4, 269.9, 1.00], [468.4, 269.0, 0.98], [465.5, 267.3, 0.99], [475.2, 267.8, 0.98], [471.2, 266.8, 0.92],
        [480.2, 283.8, 0.93], [487.7, 280.6, 0.90], [455.4, 306.8, 0.92], [453.0, 300.7, 0.72], [433.3, 304.9, 0.96],
        [437.5, 302.5, 0.65], [489.0, 341.4, 0.92], [483.8, 336.3, 0.55], [440.0, 350.7, 0.55], [439.2, 348.6, 0.48],
        [456.4, 390.5, 0.79], [481.0, 373.0, 0.52]], [415.3, 250.6, 510.8, 408.5]),
    ("BPU desk_01", [
        [464.4, 268.1, 0.99], [467.4, 266.8, 0.98], [464.8, 265.9, 1.00], [473.9, 266.3, 0.98], [471.0, 265.6, 0.88],
        [479.9, 282.7, 0.91], [486.6, 279.5, 0.91], [458.1, 307.6, 0.91], [455.1, 302.8, 0.67], [434.2, 304.8, 0.97],
        [435.4, 301.3, 0.66], [489.1, 341.1, 0.88], [483.1, 335.4, 0.71], [440.0, 351.9, 0.62], [436.2, 346.6, 0.52],
        [457.2, 392.3, 0.81], [453.8, 388.0, 0.41]], [418.3, 250.0, 509.1, 405.4]),
    ("BPU desk_02", [
        [464.2, 268.1, 0.99], [466.6, 267.3, 0.99], [464.5, 266.3, 0.99], [473.6, 267.8, 0.99], [472.6, 268.3, 0.91],
        [478.5, 284.4, 0.92], [486.9, 280.1, 0.93], [452.8, 305.5, 0.95], [451.8, 301.5, 0.56], [434.3, 304.3, 0.98],
        [435.2, 303.9, 0.46], [487.6, 340.7, 0.89], [502.4, 337.6, 0.62], [439.2, 350.9, 0.63], [439.3, 347.5, 0.37],
        [457.9, 391.7, 0.76], [470.7, 384.3, 0.38]], [415.2, 251.6, 516.5, 409.4]),
    ("BPU desk_03", [
        [465.3, 268.6, 0.99], [468.4, 266.7, 0.99], [465.2, 265.4, 0.99], [475.4, 268.0, 0.99], [473.2, 265.8, 0.80],
        [479.5, 284.3, 0.92], [489.3, 279.6, 0.89], [454.5, 306.5, 0.96], [452.9, 300.1, 0.56], [431.9, 305.0, 0.97],
        [436.2, 301.4, 0.68], [489.8, 340.5, 0.90], [486.2, 334.3, 0.60], [437.9, 347.5, 0.56], [437.6, 341.5, 0.39],
        [458.3, 390.5, 0.81], [470.5, 384.7, 0.31]], [418.4, 248.4, 513.6, 410.6]),
    ("BPU desk_04", [
        [465.4, 269.1, 0.99], [468.8, 267.9, 0.99], [465.9, 267.2, 0.99], [475.2, 267.1, 0.99], [472.1, 266.9, 0.89],
        [479.4, 284.2, 0.94], [488.2, 280.3, 0.88], [452.3, 305.8, 0.87], [450.8, 300.6, 0.85], [432.5, 304.4, 0.98],
        [435.5, 303.9, 0.63], [489.8, 340.9, 0.90], [484.7, 334.3, 0.63], [441.7, 350.6, 0.42], [437.5, 347.2, 0.36],
        [458.3, 391.4, 0.66], [455.3, 389.0, 0.40]], [419.8, 249.0, 511.3, 410.2]),
    ("BPU desk_05", [
        [463.2, 269.5, 0.99], [465.8, 267.1, 0.98], [463.9, 265.6, 0.98], [473.1, 266.1, 0.98], [468.4, 265.5, 0.84],
        [477.9, 281.9, 0.93], [487.8, 279.3, 0.89], [456.3, 304.8, 0.95], [455.3, 299.6, 0.62], [435.9, 304.4, 0.98],
        [437.2, 301.1, 0.57], [489.3, 340.5, 0.87], [501.2, 336.2, 0.57], [446.4, 347.0, 0.47], [439.3, 346.4, 0.46],
        [461.3, 389.9, 0.74], [472.0, 380.9, 0.37]], [419.2, 249.2, 513.5, 405.6]),
    ("GPU desk_01", [
        [465.0, 270.6, 0.79], [467.7, 266.7, 0.86], [-1.0, -1.0, 0.00], [476.1, 268.2, 0.93], [-1.0, -1.0, 0.00],
        [480.4, 286.7, 0.99], [485.9, 283.4, 0.95], [456.2, 307.3, 0.97], [459.7, 300.7, 0.55], [430.0, 305.4, 0.93],
        [429.4, 303.5, 0.58], [489.6, 340.2, 0.98], [493.6, 336.8, 0.95], [442.1, 342.3, 0.97], [447.6, 338.9, 0.91],
        [458.4, 390.4, 0.94], [463.4, 385.4, 0.86]], [415.6, 250.5, 507.6, 409.4]),
    ("GPU desk_03", [
        [464.5, 269.7, 0.79], [467.3, 265.7, 0.86], [-1.0, -1.0, 0.00], [476.3, 267.2, 0.93], [-1.0, -1.0, 0.00],
        [481.0, 285.7, 0.99], [484.5, 282.8, 0.94], [457.4, 305.0, 0.97], [459.3, 299.4, 0.55], [431.4, 302.9, 0.94],
        [432.1, 302.1, 0.59], [489.9, 339.8, 0.98], [492.4, 336.7, 0.96], [443.4, 342.2, 0.98], [446.5, 339.0, 0.92],
        [459.9, 389.8, 0.95], [462.3, 385.1, 0.87]], [417.2, 249.9, 508.3, 408.2]),
]


@pytest.mark.parametrize("name, kps, box", DESK_SIT, ids=[d[0] for d in DESK_SIT])
def test_desk_sit_is_sitting_on_real_keypoints(name, kps, box):
    res = classify_frame(np.asarray(kps), box, frame_h=540)
    assert res.label == SITTING, (name, res.features)
    assert res.raw == SITTING and res.confidence > 0.0


def test_the_desk_knees_are_as_folded_as_a_squat_and_it_does_not_matter():
    """The measured figures the rule change rests on (posture.py docstring)."""
    feats = {name: classify_frame(np.asarray(k), b, frame_h=540).features for name, k, b in DESK_SIT}
    knees = {name: f.knee_deg for name, f in feats.items()}
    assert min(knees["BPU desk_00"]) == pytest.approx(45.8, abs=0.2)      # the ankle read on the chair base
    assert min(knees["BPU desk_05"]) == pytest.approx(55.8, abs=0.2)
    assert all(45 < a < 87 for vals in knees.values() for a in vals)      # every leg: 46-86 deg
    for name in ("GPU desk_01", "GPU desk_03"):
        assert all(73 < a < 74.5 for a in knees[name])                    # under the former 75 deg limit
    assert all(0.95 <= h <= 1.0 for f in feats.values() for h in f.thigh_horiz)   # thighs level
    assert all(0.75 < f.hip_frac < 1.0 for f in feats.values())           # hips at seat height
    assert not hasattr(PostureConfig(), "squat_knee_deg")                # no knee-angle rule is left


def test_desk_sit_survives_keypoint_jitter():
    rng = np.random.default_rng(5)
    for name, kps, box in DESK_SIT:
        hits = sum(classify_frame(sp.jitter(np.asarray(kps), rng, 1.5), box, frame_h=540).label == SITTING
                   for _ in range(300))
        assert hits == 300, (name, hits)


@pytest.mark.parametrize("fps", [0.5, 1.0, 2.0])
def test_desk_sit_is_confirmed_by_the_hysteresis_at_every_cadence(fps):
    """The reviewer's check: the 6 BPU stills in turn, after standing, so the
    label has to switch at 0.5, 1 and 2 frames per second."""
    cls = PostureClassifier()
    stand = sp.standing_front()
    for t in sp.times(0.0, 2.0, FPS):
        cls.update(stand, sp.box_of(stand), t)
    assert cls.label == STANDING
    frames = [(np.asarray(k), b) for name, k, b in DESK_SIT if name.startswith("BPU")]
    out = [cls.update(*frames[i % len(frames)], 2.0 + i / fps).label for i in range(int(6 * fps) + 1)]
    assert out[-1] == SITTING
    assert all(label == SITTING for label in out[-max(1, int(fps)):]), out   # stable for the last second


def test_desk_sit_reaches_the_prolonged_sit_reminder():
    """End to end through the room state and the event detector (the reviewer's
    symptom: the reminder could not fire on someone at a desk): 70 s of the 6
    BPU stills in turn at 1 fps, sit.min_s shortened to 60 s for the test."""
    room = RoomState("room1", frame_h=540)
    det = EventDetector(EventConfig(sit_min_s=60.0, sit_break_s=20.0), room_cfg=room.cfg)
    frames = [{"id": 1, "box": b, "kps": np.asarray(k).tolist()} for name, k, b in DESK_SIT if name.startswith("BPU")]
    events = []
    for i in range(71):
        events += det.update(room.update(float(i), [frames[i % len(frames)]], frame_h=540))
    assert [e.type for e in events] == ["prolonged_sit"]
    assert events[0].t_start == pytest.approx(1.0)                 # when sitting was confirmed


def test_a_chair_sit_with_an_ankle_read_on_the_chair_base_is_sitting():
    """desk_00's right leg: thigh forward and level, shin down and back to a
    point under the hips (the model put the ankle on the chair base), a knee
    as folded as a squat's -- at seat height."""
    k = sp.sitting_side()
    sp.put(k, sp.R_ANKLE, 302.8, 286.7)
    (folded, _) = sorted(leg_shapes(k))
    assert folded[0] == pytest.approx(35.0, abs=1.0) and folded[0] < 75
    res = classify_frame(k, sp.box_of(k))
    assert res.label == SITTING
    assert PostureConfig().squat_hip_frac < res.features.hip_frac < PostureConfig().sit_hip_frac


def test_a_squat_is_still_recognised_by_its_hips_with_an_upright_torso():
    """Nothing bent above the hips: only the hip height says squat."""
    k = sp.side_view(hip=(300.0, 380.0), tilt=0.0, hip_deg=40.0, knee_deg=40.0)
    res = classify_frame(k, sp.box_of(k))
    assert res.label == SQUAT_OR_BEND
    assert res.features.hip_frac < PostureConfig().squat_hip_frac and res.features.tilt_deg < 40


# ------------------------------------------------------------ lying variants

@pytest.mark.parametrize("name, kps", [
    ("curled up on the side", sp.side_view(hip=(300, 400), tilt=88, hip_deg=120, knee_deg=50)),
    ("side-lying, knees up", sp.side_view(hip=(300, 400), tilt=90, hip_deg=110, knee_deg=90)),
    ("flat on the back", sp.lying_side()),
])
def test_lying_variants_are_lying(name, kps):
    assert classify_frame(kps, sp.box_of(kps)).label == LYING


@pytest.mark.parametrize("name, kps, want", [
    ("sofa recline 45", sp.side_view(hip=(300, 250), tilt=-45, hip_deg=135, knee_deg=100), SITTING),
    ("sofa sprawl 80", sp.side_view(hip=(300, 250), tilt=-80, hip_deg=160, knee_deg=120), LYING),
])
def test_reclining(name, kps, want):
    assert classify_frame(kps, sp.box_of(kps)).label == want


@pytest.mark.parametrize("name, bottom, want", [
    ("tight box", None, LYING),          # the detector hugs the body: clearly horizontal
    ("loose box, 80 px below", 480.0, UNKNOWN),   # a blanket hanging off the bed: no longer clearly horizontal
])
def test_lying_under_a_blanket_needs_a_clearly_horizontal_body(name, bottom, want):
    k = sp.hide(sp.lying_side().copy(), sp.LOWER)
    assert classify_frame(k, sp.box_of(k, bottom=bottom)).label == want


# ------------------------------------------------------------- boxes vary

@pytest.mark.parametrize("pad", [0.0, 8.0, 30.0])
@pytest.mark.parametrize("name", sorted(POSES))
def test_label_does_not_depend_on_the_box_padding(name, pad):
    kps, _ = pose(name)
    box = POSES[name][1]
    if box is not None:                       # the desk pose has its own bottom
        return
    assert classify_frame(kps, sp.box_of(kps, pad=pad)).label == POSES[name][2]


def test_a_loose_box_below_the_feet_does_not_change_sitting_or_standing():
    sit = sp.sitting_side()
    assert classify_frame(sit, sp.box_of(sit, bottom=420.0)).label == SITTING    # the chair legs included
    stand = sp.standing_front()
    assert classify_frame(stand, sp.box_of(stand, bottom=520.0)).label == STANDING


def test_a_box_that_stops_at_the_hips_does_not_matter_when_the_ankles_are_seen():
    """The ankles, not the box, are the foot reference whenever they are visible."""
    stand = sp.standing_front(hip=(300.0, 300.0))
    assert classify_frame(stand, sp.box_of(stand, bottom=310.0)).label == STANDING


# ----------------------------------------------------------------- noise

def scaled(kps, s):
    out = kps.copy()
    vis = out[:, 2] > 0
    out[vis, :2] *= s
    return out


@pytest.mark.parametrize("name", sorted(POSES))
@pytest.mark.parametrize("scale, sigma, min_share", [(2.0, 1.0, 1.0), (2.0, 3.0, 0.98), (1.0, 1.0, 1.0),
                                                    (1.0, 3.0, 0.9)])
def test_raw_label_survives_keypoint_jitter(name, scale, sigma, min_share):
    """Reviewer: no pose test had noise.  Torso 120 px (72 for the two short-torso
    frontal poses): 98 % or better at sigma 3 px, exact at sigma 1 px; torso
    60 px: exact at sigma 1 px, >= 90 % at sigma 3 px.  In the design's range
    (2-4 m) a torso is 100 px or more."""
    kps, _ = pose(name)
    if POSES[name][1] is not None:            # the desk pose carries its own box
        box = POSES[name][1]
    else:
        box = None
    k = scaled(kps, scale)
    box = sp.box_of(k) if box is None else [v * scale for v in box]
    rng = np.random.default_rng(3)
    want = POSES[name][2]
    if name == "squat_front":                 # the frontal squat sits on the foreshortening ratio
        min_share -= 0.1                      # (0.9) and is the least stable pose: 10 % less
    hits = sum(classify_frame(sp.jitter(k, rng, sigma), box).label == want for _ in range(300))
    assert hits >= min_share * 300


@pytest.mark.parametrize("name", sorted(POSES))
def test_confirmed_label_is_right_under_jitter(name, scale=2.0, sigma=3.0):
    kps, box = pose(name)
    k = scaled(kps, scale)
    box = sp.box_of(k) if box is None else [v * scale for v in box]
    rng = np.random.default_rng(4)
    res = feed(PostureClassifier(), lambda t: (sp.jitter(k, rng, sigma), box), 0.0, 3.0)
    assert res[-1].label == POSES[name][2] and res[-1].confidence > 0.0


def test_noisy_lying_after_standing_is_confirmed_and_stays():
    """Reviewer's measurement: with 20 % flipped frames the label never left unknown
    in 56 % of trials.  Standing 3 s, then lying with 20 % of the frames wrong."""
    rng = np.random.default_rng(9)
    stand, lying = sp.standing_front(), sp.lying_side()
    sbox, lbox = sp.box_of(stand), sp.box_of(lying)
    confirmed_at = []
    for _ in range(20):
        cls = PostureClassifier()
        got = None
        for t in sp.times(0.0, 9.0, FPS):
            if t < 3.0:
                k, box = stand, sbox
            else:
                k, box = (lying, lbox) if rng.random() >= 0.2 else (stand, sbox)
            if t >= 3.0 and got is None and cls.update(k, box, t).label == LYING:
                got = t - 3.0
        confirmed_at.append(got)
    assert all(x is not None for x in confirmed_at)
    assert np.median(confirmed_at) < 2.0


def test_startup_from_unknown_with_noisy_frames():
    rng = np.random.default_rng(12)
    cls = PostureClassifier()
    sit = sp.sitting_side()
    box = sp.box_of(sit)
    for t in sp.times(0.0, 4.0, FPS):
        if rng.random() < 0.2:
            sp.hide(sit, (sp.L_HIP, sp.R_HIP))        # two torso points gone: an unknown frame
        else:
            sp.put(sit, sp.L_HIP, 300.0, 250.0)
            sp.put(sit, sp.R_HIP, 300.0, 250.0)
        cls.update(sit, box, t)
    assert cls.label == SITTING


@pytest.mark.parametrize("fps", [30.0, 15.0, 5.0, 2.0])
def test_hysteresis_is_frame_rate_independent(fps):
    cls = PostureClassifier()
    feed(cls, lambda t: (sp.standing_front(), None), 0.0, 2.0, fps)
    res = feed(cls, lambda t: (sp.lying_side(), None), 2.0, 3.0, fps)
    switched = [r for r in res if r.label == LYING]
    assert switched, "lying never confirmed"
    first = res.index(switched[0])
    assert first / fps == pytest.approx(HOLD, abs=2.0 / fps)


# ------------------------------------------------------------ config keys

def test_posture_config_keys_round_trip():
    keys = posture_keys()
    assert keys["posture.hold_s"] == 1.0 and keys["posture.lie_hip_frac"] == 0.6
    assert all(k.startswith("posture.") for k in keys)
    cfg = posture_from_keys({"posture.hold_s": 0.5, "posture.sit_hip_frac": 1.0, "motion.x": 3})
    assert cfg == PostureConfig(hold_s=0.5, sit_hip_frac=1.0)


def test_max_dt_s_has_one_definition():
    """Reviewer: clock.max_dt_s was defined three times.  The classifiers take it
    from the room (or config.DEFAULT_MAX_DT_S), they do not carry a copy."""
    assert not hasattr(PostureConfig(), "max_dt_s")
    assert PostureClassifier().max_dt_s == DEFAULT_MAX_DT_S
    assert RoomConfig().max_dt_s == DEFAULT_MAX_DT_S and MotionConfig().max_gap_s == DEFAULT_MAX_DT_S
