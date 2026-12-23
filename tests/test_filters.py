"""One-Euro filter and KeypointSmoother behaviour tests."""

import numpy as np
import pytest

from pc.activity.filters import KeypointSmoother, OneEuroFilter


def test_first_sample_passes_through():
    f = OneEuroFilter(freq=30.0)
    assert f(42.0) == 42.0


def test_jitter_is_damped():
    rng = np.random.default_rng(7)
    raw = 100.0 + rng.normal(0, 3.0, 200)      # static point + jitter
    f = OneEuroFilter(freq=30.0)               # calibrated defaults
    out = np.array([f(x) for x in raw])
    assert out[20:].std() < raw[20:].std() * 0.5


def test_fast_motion_is_followed():
    f = OneEuroFilter(freq=30.0)
    for _ in range(10):
        f(0.0)
    out = [f(30.0) for _ in range(5)]          # big step: must converge fast
    assert abs(out[-1] - 30.0) < 1.0


def test_reset_clears_velocity_state():
    f = OneEuroFilter(freq=30.0)
    for x in np.linspace(0, 50, 30):           # build up large dx
        f(x)
    assert f._dx_prev > 10.0                   # precondition: state exists
    f.reset()
    assert f(50.0) == 50.0                     # passthrough again
    assert f._dx_prev == 0.0                   # no stale velocity
    # next samples stay near the new position (no kick from old derivative)
    assert abs(f(50.5) - 50.5) < 0.5


def test_invalid_freq_rejected():
    import pytest
    with pytest.raises(ValueError):
        OneEuroFilter(freq=0)


def test_smoother_resets_lost_keypoints():
    sm = KeypointSmoother()
    kps = np.zeros((17, 3), np.float32)
    kps[9] = [10.0, 20.0, 0.9]
    out = sm.update(kps)
    assert out[9, 0] == 10.0
    kps[9] = [10.0, 20.0, 0.0]                 # lost
    sm.update(kps)
    assert sm._fx[9]._x_prev is None and sm._fx[9]._dx_prev == 0.0
    kps[9] = [200.0, 300.0, 0.9]               # re-acquired far away
    out = sm.update(kps)
    assert out[9, 0] == 200.0                  # instant, no smoothing lag


# ------------------------------------------------------- LabelHysteresis rules
# The two rules added 2026-12-23 (optimization-plan items 4 and 6).  The hysteresis
# itself is exercised through PostureClassifier and MotionClassifier in their own files.

from pc.activity.filters import LabelHysteresis  # noqa: E402


def feed_labels(hy, labels, dt=0.1, held=False):
    return [hy.update(lab, dt, held=held) for lab in labels]


def test_the_first_label_needs_only_first_s():
    """Every appearance used to begin with hold_s of "unknown" (a second per person on the
    desk_walk replay); with ``first_s`` the first label of a track is confirmed after that."""
    hy = LabelHysteresis(1.0, "unknown", first_s=0.3)
    assert feed_labels(hy, ["a"] * 3) == ["unknown"] * 3            # 0.2 s of a
    assert feed_labels(hy, ["a"] * 1) == ["a"]                      # 0.3 s in
    assert feed_labels(hy, ["b"] * 9) == ["a"] * 9                 # a CHANGE still needs the full hold
    got = feed_labels(hy, ["b"] * 3)
    assert got[0] == "a" and got[-1] == "b"
    hy.reset()
    assert feed_labels(hy, ["c"] * 3) == ["unknown"] * 3           # after a reset: the rule applies again
    assert feed_labels(hy, ["c"]) == ["c"]
    for off in (None, 0.0):
        assert feed_labels(LabelHysteresis(1.0, "unknown", first_s=off), ["a"] * 9) == ["unknown"] * 9


def test_a_hold_counts_for_the_confirmed_label_and_is_no_two_sightings():
    """A one-frame flip just before a missed-detection hold used to own the hold (up to
    clock.max_dt_s) and win the window after it; across a hold the sparse rule must not
    take that frame and the first one after it as two sightings of a new label."""
    def after_the_hold(held, raw_after, dt=1.5):
        hy = LabelHysteresis(1.0, "unknown")
        feed_labels(hy, ["a"] * 12)                               # a confirmed
        assert feed_labels(hy, ["b"]) == ["a"]                     # one frame of b
        return feed_labels(hy, [raw_after] * 4, dt=dt, held=held)[0]

    assert after_the_hold(held=False, raw_after="a") == "a"       # seen again as a: fine either way
    assert after_the_hold(held=False, raw_after="b") == "b"       # the sparse rule at a sparse cadence: as before
    assert after_the_hold(held=True, raw_after="b") == "a"        # after a hold: the frame before it is no sighting
    assert after_the_hold(held=True, raw_after="a") == "a"
    hy = LabelHysteresis(1.0, "unknown")
    feed_labels(hy, ["a"] * 12)
    feed_labels(hy, ["b"])
    feed_labels(hy, ["b"], dt=1.5, held=True)                     # the hold was the confirmed label's time ...
    assert feed_labels(hy, ["b"] * 9) == ["a"] * 9                # ... so b starts from nothing after it
    got = feed_labels(hy, ["b"] * 12)                             # and is confirmed only once it has
    assert got[-1] == "b" and "a" in got                          # pushed the held second and a half out


def test_a_short_hold_counts_as_it_always_did():
    """A dropped frame or two (a hold under gap_s) is not a missed detection: the interval
    is the previous raw label's, as before, and the sparse rule is not suspended -- with
    every hold credited to the confirmed label, a record missing every other frame would
    halve the evidence for a new label (tests/test_events.py: a lie-down took twice as long)."""
    def alternating(gap_s):
        hy = LabelHysteresis(1.0, "unknown", gap_s=gap_s)
        feed_labels(hy, ["a"] * 12)
        out = []
        for _ in range(14):
            out += feed_labels(hy, ["b"], dt=0.1, held=True)      # seen, missing, seen, missing ...: 0.1 s holds
        return out
    out = alternating(0.3)
    assert out[:11] == ["a"] * 11 and set(out[11:]) == {"b"}     # b confirmed after its full hold of sightings
    assert set(alternating(0.0)[1:]) == {"a"}                     # every hold credited: b never gets its hold
    with pytest.raises(ValueError):
        LabelHysteresis(1.0, gap_s=-1.0)
