"""clamp_dt and LabelHysteresis: the seconds-based time base of pc/activity.

The hysteresis is a majority over a 2 x hold_s window: a clean label confirms
after hold_s, a label seen in 80 % of the frames still confirms, a 50/50
flicker never does, and a single flip does not reset anything.
"""

import numpy as np
import pytest

from pc.activity.filters import LabelHysteresis, clamp_dt


def test_clamp_dt_first_record_is_zero():
    assert clamp_dt(5.0, None) == 0.0


def test_clamp_dt_normal_interval():
    assert clamp_dt(10.5, 10.0) == pytest.approx(0.5)


def test_clamp_dt_long_gap_counts_at_most_max():
    assert clamp_dt(100.0, 10.0, 2.0) == 2.0


def test_clamp_dt_backwards_clock_is_zero():
    assert clamp_dt(9.0, 10.0) == 0.0
    assert clamp_dt(10.0, 10.0) == 0.0


def test_clamp_dt_nan_is_zero():
    assert clamp_dt(float("nan"), 10.0) == 0.0


def test_clamp_dt_rejects_bad_max():
    with pytest.raises(ValueError):
        clamp_dt(1.0, 0.0, 0.0)


# ------------------------------------------------------------------ window

def test_counts_seconds_not_frames():
    h = LabelHysteresis(1.0, "standing")
    for _ in range(600):                       # 600 frames but only 0.6 s
        assert h.update("sitting", 0.001) == "standing"
    assert h.pending == "sitting" and 0.59 < h.pending_s < 0.61


def test_clean_label_confirms_after_hold_s():
    h = LabelHysteresis(1.0, "standing")
    for _ in range(99):
        assert h.update("sitting", 0.01) == "standing"     # 0.98 s
    assert h.update("sitting", 0.01) == "standing"         # 0.99 s
    h.update("sitting", 0.01)                              # 1.00 s: float rounding decides
    assert h.update("sitting", 0.01) == "sitting"          # 1.01 s
    assert h.pending is None and h.pending_s == 0.0


def test_at_15_fps_a_clean_label_takes_15_to_16_frames():
    for fps in (15.0, 30.0, 10.0):
        h = LabelHysteresis(1.0, "standing")
        n = next(i for i in range(100) if h.update("lying", 1.0 / fps) == "lying")
        assert (n - 1) / fps == pytest.approx(1.0, abs=1.5 / fps)


def test_two_sparse_observations_confirm():
    """1/s keepalive cadence: two sightings a second apart are all the evidence there is."""
    h = LabelHysteresis(1.0, "standing")
    assert h.update("sitting", 0.0) == "standing"     # first sighting accumulates nothing
    assert h.update("sitting", 1.0) == "sitting"
    h = LabelHysteresis(1.0, "standing")              # 0.9 s apart: under hold_s, so the window decides
    assert h.update("sitting", 0.0) == "standing"
    assert h.update("sitting", 0.9) == "standing"     # 0.9 s of sitting seen so far
    assert h.update("sitting", 0.9) == "sitting"      # 1.8 s


def test_a_single_flip_does_not_reset_the_candidate():
    """The point of the window: one frame of another label costs only its own duration
    (the uninterruptible hold started the count again)."""
    h = LabelHysteresis(1.0, "a")
    assert h.update("b", 0.0) == "a"
    assert h.update("b", 0.6) == "a"                  # b: 0.6
    assert h.update("a", 0.1) == "a"                  # b: 0.7, one a frame
    assert h.pending == "b" and h.pending_s == pytest.approx(0.7)
    assert h.update("b", 0.1) == "a"                  # a: 0.1, b: 0.7
    assert h.update("b", 0.5) == "b"                  # b: 1.2 > a 0.1: the 0.1 s flip cost 0.1 s


def test_a_long_interruption_keeps_the_label():
    h = LabelHysteresis(1.0, "a")
    h.update("b", 0.0)
    h.update("a", 0.2)                                # b: 0.2
    h.update("b", 0.6)                                # a: 0.6
    h.update("b", 0.2)                                # b: 0.4 so far
    assert h.label == "a" and h.pending == "b"        # b never had hold_s
    assert h.update("b", 0.8) == "b"                  # b: 1.2 > a 0.6


def test_50_50_flicker_never_switches_either_way():
    h = LabelHysteresis(1.0, "a")
    for i in range(100):
        assert h.update("b" if i % 2 else "a", 0.5) == "a"
    h = LabelHysteresis(1.0, "a")
    for i in range(1000):
        h.update("b" if i % 2 else "a", 1.0 / 15.0)
    assert h.label == "a"


def test_60_40_goes_to_the_majority_and_stays():
    h = LabelHysteresis(1.0, "a")
    out = [h.update("b" if i % 10 < 6 else "a", 0.1) for i in range(300)]
    assert out[-1] == "b" and "b" in out
    assert out.count("a") == out.index("b")          # never back


def test_two_challengers_splitting_the_window_settle_and_stay():
    """b and c alternating: a is unseated once one of them leads, then the label stays."""
    h = LabelHysteresis(1.0, "a")
    out = [h.update(x, 0.5) for x in ("b", "c") * 10]
    assert out[-1] in ("b", "c") and len(set(out[4:])) == 1


def test_a_tie_between_challenger_and_label_does_not_switch():
    h = LabelHysteresis(1.0, "a")
    h.update("a", 0.0)
    h.update("a", 0.5)                                # a confirmed and present
    h.update("b", 0.5)
    h.update("a", 0.5)
    h.update("b", 0.5)
    assert h.update("a", 0.5) == "a"                  # window [a .5 b .5 a .5 b .5]: 1.0 each, a stays
    assert h.pending == "b" and h.pending_s == pytest.approx(1.0)


@pytest.mark.parametrize("p", [0.1, 0.2, 0.3, 0.4])
def test_noisy_label_confirms_with_up_to_40_percent_flips(p):
    """Design 4.7 accepts 20 % inconsistent lying frames; the uninterruptible hold
    managed 44/200 trials at p=0.2, the window does all of them."""
    rng = np.random.default_rng(7)
    latencies = []
    for _ in range(40):
        h = LabelHysteresis(1.0, "standing")
        got = None
        for i in range(300):
            t = i / 15.0
            raw = "standing" if t < 3.0 else (
                "lying" if rng.random() >= p else str(rng.choice(["standing", "sitting"])))
            if t >= 3.0 and h.update(raw, 1.0 / 15.0) == "lying":
                got = t - 3.0
                break
        latencies.append(got)
    assert all(x is not None for x in latencies)
    assert np.median(latencies) < 2.0


def test_startup_from_unknown_with_noisy_labels():
    rng = np.random.default_rng(11)
    for _ in range(50):
        h = LabelHysteresis(1.0)
        got = None
        for i in range(300):
            raw = "sitting" if rng.random() >= 0.2 else str(rng.choice(["standing", "lying"]))
            if h.update(raw, 1.0 / 15.0) == "sitting":
                got = i / 15.0
                break
        assert got is not None and got < 2.5


def test_sparse_noisy_cadence():
    """1/s with a flip in the middle: the sparse rule needs two sightings in a row."""
    h = LabelHysteresis(1.0, "standing")
    out = [h.update(x, dt) for x, dt in (("sitting", 0.0), ("sitting", 1.0), ("standing", 1.0),
                                         ("sitting", 1.0), ("sitting", 1.0), ("sitting", 1.0))]
    assert out == ["standing", "sitting", "sitting", "sitting", "sitting", "sitting"]


def test_zero_hold_switches_at_once():
    h = LabelHysteresis(0.0, "a")
    assert h.update("b", 0.0) == "b"


def test_ignores_negative_and_zero_dt():
    h = LabelHysteresis(0.5, "a")
    assert h.update("b", -10.0) == "a"
    assert h.update("b", 0.0) == "a" and h.pending_s == 0.0


def test_reset():
    h = LabelHysteresis(0.5, "a")
    h.update("b", 0.0)
    h.update("b", 0.6)
    assert h.label == "b"
    h.reset()
    assert h.label == "a" and h.pending is None
    h.update("c", 0.6)
    h.reset("c")
    assert h.label == "c"


def test_rejects_negative_hold():
    with pytest.raises(ValueError):
        LabelHysteresis(-1.0)
