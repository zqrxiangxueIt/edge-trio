"""MotionClassifier on synthetic keypoint sequences: still / walking / vigorous /
unknown; seconds not frames; dropped-frame gaps; zero-confidence and left/right
keypoints; scale and frame-rate independence."""

import numpy as np
import pytest

import synth_pose as sp
from pc.activity.motion import (STILL, UNKNOWN, VIGOROUS, WALKING, MotionClassifier,
                                MotionConfig)

FPS = 15.0
BASE = sp.standing_front()                 # torso 60 px


def run(cls, fn, seconds, fps=FPS, t0=0.0):
    """Feed `fn(t) -> kps` at `fps`; returns the list of MotionResult."""
    return [cls.update(fn(t), t) for t in sp.times(t0, seconds, fps)]


def walker(base=BASE, speed=120.0):        # 120 px/s = 2 torso lengths / s
    return lambda t: sp.shifted(base, dx=speed * t)


def pacer(base=BASE, amp=120.0, period=2.0):   # +/- 120 px: 120 px of travel in any second
    return lambda t: sp.shifted(base, dx=amp * np.sin(2 * np.pi * t / period))


def arm_wave(base=BASE, amp=40.0, hz=1.5, wrists=(sp.L_WRIST, sp.R_WRIST)):
    def fn(t):
        k = base.copy()
        for i in wrists:
            k[i, 0] += amp * np.sin(2 * np.pi * hz * t)
        return k
    return fn


def scaled(kps, s):
    out = kps.copy()
    vis = out[:, 2] > 0
    out[vis, :2] *= s
    return out


def first_label(results, label):
    """Time at which `label` was first confirmed, or None."""
    for r in results:
        if r.label == label:
            return r
    return None


# ------------------------------------------------------------------- labels

def test_still_with_jitter_is_still():
    rng = np.random.default_rng(1)
    res = run(MotionClassifier(), lambda t: sp.jitter(BASE, rng, 0.5), 3.0)
    assert first_label(res, STILL) is not None and res[-1].label == STILL
    assert res[-1].hip_speed < 0.1 and res[-1].limb_speed < 0.15
    assert all(r.label != VIGOROUS for r in res)


def test_walking_is_walking():
    res = run(MotionClassifier(), walker(), 3.0)
    got = first_label(res, WALKING)
    assert got is not None and res[-1].label == WALKING
    assert res[-1].hip_speed == pytest.approx(2.0, abs=0.1)   # 2 torso lengths per second


def test_pacing_is_walking_not_still():
    """Back and forth: no net displacement, but the hips travel 2 torso lengths per second."""
    res = run(MotionClassifier(), pacer(), 3.0)
    assert res[-1].label == WALKING
    assert res[-1].hip_speed > 1.8                        # ~2 torso lengths of travel per second


def test_in_place_arm_motion_is_vigorous():
    res = run(MotionClassifier(), arm_wave(), 3.0)
    got = first_label(res, VIGOROUS)
    assert got is not None and res[-1].label == VIGOROUS
    assert res[-1].hip_speed == pytest.approx(0.0, abs=0.05)   # the hips never moved


def test_running_is_vigorous():
    res = run(MotionClassifier(), walker(speed=250.0), 3.0)
    assert first_label(res, VIGOROUS) is not None and res[-1].label == VIGOROUS


def test_slow_drift_is_still():
    """Below walk_speed (1 torso length per second) the hips read as still: the threshold
    is an assumption a slow shuffle may fall under (see module docstring)."""
    res = run(MotionClassifier(), walker(speed=40.0), 3.0)    # 0.67 torso / s
    assert res[-1].label == STILL


def test_typing_motion_stays_still():
    """Small wrist motion (+/- 6 px = 0.1 torso) is below active_speed."""
    res = run(MotionClassifier(), arm_wave(amp=6.0, hz=3.0), 3.0)
    assert res[-1].label == STILL


# ------------------------------------------------------- invariance checks

def test_scale_invariant():
    big = scaled(BASE, 2.0)
    res = run(MotionClassifier(), walker(big, speed=240.0), 2.0)
    assert res[-1].label == WALKING and res[-1].hip_speed == pytest.approx(2.0, abs=0.1)
    res = run(MotionClassifier(), arm_wave(big, amp=80.0), 2.0)
    assert res[-1].label == VIGOROUS


@pytest.mark.parametrize("fps", [15.0, 5.0])
def test_frame_rate_independent(fps):
    assert run(MotionClassifier(), walker(), 4.0, fps)[-1].label == WALKING
    assert run(MotionClassifier(), arm_wave(), 4.0, fps)[-1].label == VIGOROUS
    assert run(MotionClassifier(), lambda t: BASE, 4.0, fps)[-1].label == STILL


def test_same_label_at_15_and_5_fps_switch_after_the_same_seconds():
    a = run(MotionClassifier(), walker(), 3.0, 15.0)
    b = run(MotionClassifier(), walker(), 3.0, 5.0)
    ta = next(i / 15.0 for i, r in enumerate(a) if r.label == WALKING)
    tb = next(i / 5.0 for i, r in enumerate(b) if r.label == WALKING)
    assert ta == pytest.approx(tb, abs=0.3)


def test_left_and_right_limbs_agree():
    left = run(MotionClassifier(), arm_wave(wrists=(sp.L_WRIST,)), 3.0)[-1]
    right = run(MotionClassifier(), arm_wave(wrists=(sp.R_WRIST,)), 3.0)[-1]
    assert left.label == right.label == VIGOROUS
    assert left.limb_speed == pytest.approx(right.limb_speed)


def test_mirrored_sequence_gives_the_same_label():
    m = sp.mirror(BASE, axis=300.0)                   # fixed axis: the body stays put
    res = run(MotionClassifier(), lambda t: sp.mirror(arm_wave()(t), axis=300.0), 3.0)
    assert res[-1].label == VIGOROUS
    assert np.allclose(np.where(m[:, 2] > 0, m[:, 2], 0.0), np.where(BASE[:, 2] > 0, BASE[:, 2], 0.0))


# ------------------------------------------------------------------ unknown

def test_unknown_without_a_posture():
    res = run(MotionClassifier(), lambda t: sp.blank(), 2.0)
    assert all(r.label == UNKNOWN and r.confidence == 0.0 for r in res)
    no_hips = sp.hide(BASE.copy(), (sp.L_HIP, sp.R_HIP))
    assert run(MotionClassifier(), walker(no_hips), 2.0)[-1].label == UNKNOWN


def test_unknown_when_the_posture_argument_says_so():
    """Design 5.2: motion is unknown whenever the posture is, whatever the hips do."""
    cls = MotionClassifier()
    res = [cls.update(walker()(t), t, posture="unknown") for t in sp.times(0.0, 2.0)]
    assert all(r.label == UNKNOWN and r.raw == UNKNOWN for r in res)


def test_warm_up_is_unknown_until_min_span():
    res = run(MotionClassifier(), walker(), 2.0)
    assert res[0].raw == UNKNOWN and res[1].raw == UNKNOWN          # < 0.25 s of history
    assert res[-1].raw != UNKNOWN


# --------------------------------------------------- invisible and weird kps

def test_zero_confidence_limbs_do_not_count():
    def fn(t):
        k = arm_wave()(t)
        k[(sp.L_WRIST, sp.R_WRIST), 2] = 0.0           # oscillating, but c = 0
        return k
    res = run(MotionClassifier(), fn, 3.0)
    assert res[-1].label == STILL


def test_nan_coordinates_are_invisible_and_leave_no_poison():
    def fn(t):
        k = arm_wave(wrists=(sp.L_WRIST,))(t)
        if 1.0 <= t < 1.3:
            k[sp.L_WRIST, 0] = np.nan                  # garbage for a few frames
        return k
    res = run(MotionClassifier(), fn, 3.0)
    assert all(np.isfinite(r.limb_speed) for r in res if r.limb_speed is not None)
    assert res[-1].label == VIGOROUS                     # and the arm is picked up again


def test_reacquired_limbs_restart_their_range():
    """A wrist that drops out and comes back 100 px away is not a teleport."""
    def fn(t):
        k = BASE.copy()
        if t < 1.0:
            sp.put(k, sp.L_WRIST, 200.0, 100.0)
        elif t < 1.3:
            sp.hide(k, (sp.L_WRIST,))                   # invisible for a moment
        else:
            sp.put(k, sp.L_WRIST, 300.0, 100.0)         # back, far from where it was, and it stays
        return k
    res = run(MotionClassifier(), fn, 2.5)
    assert first_label(res, VIGOROUS) is None
    assert res[-1].label == STILL and res[-1].limb_speed == pytest.approx(0.0)


def test_a_visible_keypoint_that_jumps_counts_as_motion():
    """Nothing can tell a visible jump from a real one: it reads as motion for about a window."""
    def fn(t):
        k = BASE.copy()
        sp.put(k, sp.L_WRIST, 200.0 if t < 1.5 else 320.0, 100.0)
        return k
    res = run(MotionClassifier(), fn, 3.5)
    assert any(r.raw == VIGOROUS for r in res)
    assert any(r.label == VIGOROUS for r in res)
    assert res[-1].label == STILL                       # and forgotten once the window has passed


# --------------------------------------------------------------------- gaps

def test_short_gap_keeps_the_window():
    """A 0.8 s gap inside the window: the travel is read over the whole second."""
    cls = MotionClassifier()
    res = run(cls, walker(), 1.5)
    after = cls.update(walker()(2.3), 2.3)                 # last frame was at 1.5
    assert after.label == WALKING
    assert after.hip_speed == pytest.approx(2.0, abs=0.2)


def test_long_gap_restarts_the_window():
    cls = MotionClassifier()
    run(cls, walker(), 1.5)
    first = cls.update(walker()(4.5), 4.5)                 # 3 s of silence
    assert first.raw == UNKNOWN                            # nothing is known yet
    assert first.hip_speed is None
    res = run(cls, walker(), 1.5, t0=4.5)
    assert res[-1].label == WALKING


def test_a_jump_after_a_long_gap_is_not_vigorous():
    """Standing still, 3 s of silence, seen 200 px away: no teleport alert."""
    cls = MotionClassifier()
    run(cls, lambda t: BASE, 1.5)
    assert cls.update(sp.shifted(BASE, dx=200.0), 4.5).raw == UNKNOWN
    res = run(cls, lambda t: sp.shifted(BASE, dx=200.0), 1.5, t0=4.5)
    assert res[-1].label == STILL


def sparse(fn, step, n=12, cls=None):
    """`n` records at a fixed interval `step` (seconds)."""
    cls = cls or MotionClassifier()
    return cls, [cls.update(fn(i * step), i * step).label for i in range(n)]


@pytest.mark.parametrize("step", [1.0, 1.001, 1.01, 1.05, 1.1, 1.5, 2.0])
def test_sparse_records_above_one_second_still_classify(step):
    """Reviewer's finding: the window used to hold a single sample once the
    interval passed 1.0 s, and the label stuck on unknown -- at exactly the
    1/s keepalive cadence of a gate-missed person (design 3.2)."""
    _, labels = sparse(walker(), step)
    assert labels[:2] == [UNKNOWN, UNKNOWN]          # warm-up only
    assert set(labels[2:]) == {WALKING}
    _, labels = sparse(lambda t: BASE, step)
    assert set(labels[2:]) == {STILL}
    _, labels = sparse(arm_wave(hz=0.2), step)        # slow wave, fast ones alias at 1/s: seen
    assert VIGOROUS in labels[2:] and UNKNOWN not in labels[2:]


@pytest.mark.parametrize("lo, hi", [(1.0, 1.08), (1.0, 2.0), (0.9, 1.3), (1.5, 1.9)])
def test_irregular_sparse_cadence(lo, hi):
    """Intervals jittered like a real keepalive clock."""
    rng = np.random.default_rng(5)
    for fn, want in ((walker(), WALKING), (lambda t: BASE, STILL), (arm_wave(hz=0.2), VIGOROUS)):
        cls = MotionClassifier()
        t, labels = 0.0, []
        for _ in range(60):
            t += rng.uniform(lo, hi)
            labels.append(cls.update(fn(t), t).label)
        assert want in labels[2:] and UNKNOWN not in labels[2:]
        if want != VIGOROUS:                          # the wave slows down at its extremes
            assert set(labels[2:]) == {want}


def test_speed_is_per_second_whatever_the_span():
    """A 1.5 s interval spans 1.5 s of travel: the speed is the same 2 torso/s."""
    cls, _ = sparse(walker(), 1.5, n=4)
    assert cls.hip_speed == pytest.approx(2.0, abs=0.05)
    cls, _ = sparse(walker(), 2.0, n=4)
    assert cls.hip_speed == pytest.approx(2.0, abs=0.05)


def test_slow_walk_at_a_sparse_cadence_is_not_inflated():
    """0.6 torso/s, sampled every 1.8 s: 1.08 torso of travel per record, but
    divided by the real span it stays below walk_speed."""
    _, labels = sparse(walker(speed=36.0), 1.8)
    assert set(labels[2:]) == {STILL}


@pytest.mark.parametrize("fps", [30.0, 15.0, 5.0, 2.0])
def test_same_labels_from_30_to_2_fps(fps):
    assert run(MotionClassifier(), walker(), 4.0, fps)[-1].label == WALKING
    assert run(MotionClassifier(), arm_wave(), 4.0, fps)[-1].label == VIGOROUS
    assert run(MotionClassifier(), lambda t: BASE, 4.0, fps)[-1].label == STILL


def test_a_tiny_torso_is_unknown():
    small = scaled(BASE, 0.25)                      # torso 15 px: jitter dominates the rules
    assert run(MotionClassifier(), walker(small, speed=30.0), 3.0)[-1].label == UNKNOWN


# --------------------------------------------------------------- hysteresis

def test_hysteresis_damps_a_short_blip():
    """With a short window the excursion is forgotten quickly; the hold then keeps
    the label on still although the raw label did flip to walking."""
    cfg = MotionConfig(window_s=0.2, min_span_s=0.1)
    def fn(t):
        return walker(speed=400.0)(t - 1.0) if 1.0 <= t < 1.3 else BASE
    res = run(MotionClassifier(cfg), fn, 2.5)
    assert any(r.raw == WALKING for r in res)              # seen, but ...
    assert not any(r.label in (WALKING, VIGOROUS) for r in res)   # ... never confirmed
    assert res[-1].label == STILL


def test_a_one_second_window_remembers_an_excursion():
    """Default window: a 0.27 s dash keeps the hips 'walking' for about a second,
    long enough to be confirmed; then the label settles back on still."""
    def fn(t):
        return walker(speed=400.0)(t - 1.0) if 1.0 <= t < 1.3 else BASE
    res = run(MotionClassifier(), fn, 3.0)
    assert any(r.label == WALKING for r in res)
    assert res[-1].label == STILL


def test_explicit_dt_drives_the_hysteresis():
    """RoomState shares one time base: the clock may run, the label waits for dt."""
    cls = MotionClassifier()
    res = [cls.update(BASE, t, dt=0.0) for t in sp.times(0.0, 2.0)]
    assert res[-1].raw == STILL and all(r.label == UNKNOWN for r in res)
    assert cls.update(BASE, 2.1, dt=0.5).label == STILL   # half a second of hysteresis at once


def test_reset_forgets_everything():
    cls = MotionClassifier()
    run(cls, walker(), 2.0)
    cls.reset()
    assert cls.label == UNKNOWN and cls.hip_speed is None
    assert cls.update(walker()(0.0), 10.0).raw == UNKNOWN


# ----------------------------------------------------------------- errors

def test_bad_input_raises():
    with pytest.raises(ValueError):
        MotionClassifier().update(np.zeros((16, 3)), 0.0)
    with pytest.raises(ValueError):
        MotionClassifier().update(BASE, float("inf"))


def test_confidence_is_the_weakest_torso_point():
    k = BASE.copy()
    k[sp.R_HIP, 2] = 0.5
    res = run(MotionClassifier(), lambda t: k, 1.0)
    assert res[-1].confidence == pytest.approx(0.5)


def test_config_is_honoured():
    cfg = MotionConfig(walk_speed=5.0)                  # a much higher bar
    assert run(MotionClassifier(cfg), walker(), 3.0)[-1].label == STILL
