"""One-Euro filter for keypoint smoothing, plus the time base shared by the
activity modules (docs/design.md, section 6).

The One-Euro filter (Casiez et al., CHI 2012) is the de-facto standard for
pointer/pose filtering: a low-pass filter whose cutoff rises with speed, so
slow jitter is damped hard while fast, deliberate motion stays responsive.

The derivative estimate uses the difference of *raw* input values, matching
the paper's reference implementation (OneEuroFilter.h), so heavy low-pass
damping on the position cannot suppress the speed estimate.

Time base: every duration and hysteresis in `pc/activity` is counted in
SECONDS, accumulated with `clamp_dt` from the record timestamps -- never in
frames.  A room's records arrive at 15/s while someone is visible and at
1/s when nobody is (keepalive), so a frame count means nothing.
"""

from __future__ import annotations

from collections import deque
from typing import Optional

import numpy as np


class OneEuroFilter:
    def __init__(self, freq: float = 30.0, min_cutoff: float = 1.5,
                 beta: float = 0.05, d_cutoff: float = 1.0) -> None:
        """Defaults calibrated for pixel-scale keypoints at ~30 FPS:
        beta=0.05 damps static jitter ~50% while a fast wrist snap
        converges within a few frames (see tests/test_filters.py)."""
        if freq <= 0:
            raise ValueError("freq must be > 0")
        self.freq = freq
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.d_cutoff = d_cutoff
        self._x_prev: Optional[float] = None
        self._x_raw_prev: Optional[float] = None
        self._dx_prev = 0.0

    def _alpha(self, cutoff: float) -> float:
        tau = 1.0 / (2.0 * np.pi * cutoff)
        te = 1.0 / self.freq
        return 1.0 / (1.0 + tau / te)

    def reset(self) -> None:
        """Clear all state: next sample passes through unfiltered."""
        self._x_prev = None
        self._x_raw_prev = None
        self._dx_prev = 0.0

    def __call__(self, x: float) -> float:
        if self._x_prev is None:
            self._x_prev, self._x_raw_prev = x, x
            return x
        dx = (x - self._x_raw_prev) * self.freq
        a_d = self._alpha(self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        cutoff = self.min_cutoff + self.beta * abs(dx_hat)
        a_c = self._alpha(cutoff)
        x_hat = a_c * x + (1.0 - a_c) * self._x_prev
        self._x_prev, self._x_raw_prev, self._dx_prev = x_hat, x, dx_hat
        return x_hat


class KeypointSmoother:
    """Per-coordinate One-Euro smoothing over a (17, 3) keypoint array.

    Keypoints with conf == 0 fully reset their filter (both position and
    derivative state): re-acquisition is instantaneous and unbiased.
    """

    def __init__(self, n_kps: int = 17, **filter_kwargs) -> None:
        self._fx = [OneEuroFilter(**filter_kwargs) for _ in range(n_kps)]
        self._fy = [OneEuroFilter(**filter_kwargs) for _ in range(n_kps)]

    def update(self, kps: np.ndarray, dt: float | None = None) -> np.ndarray:
        """dt: real inter-frame interval when known (from A-side capture
        timestamps). The filter's 30fps assumption breaks under throttled /
        narrowband delivery where the effective rate is far lower."""
        if dt is not None and dt > 1e-3:
            freq = 1.0 / dt
            for f in self._fx + self._fy:
                f.freq = freq
        out = kps.copy()
        for i in range(kps.shape[0]):
            if kps[i, 2] <= 0.0:
                # Lost keypoint: reset so re-acquisition is instantaneous.
                self._fx[i].reset()
                self._fy[i].reset()
                continue
            out[i, 0] = self._fx[i](float(kps[i, 0]))
            out[i, 1] = self._fy[i](float(kps[i, 1]))
        return out


# -------------------------------------------------------------------- time --

def clamp_dt(t: float, t_prev: Optional[float], max_dt_s: float = 2.0) -> float:
    """Clamped interval between two records, the project's one time step.

    dt = clamp(t - t_prev, 0, max_dt_s) (design.md section 6).  The first
    record (t_prev None) gives 0; so does a timestamp that went backwards
    (a clock-offset update) or is not finite.  Durations and hysteresis
    accumulate this value, so a long silence (suspend, offline) can add at
    most `max_dt_s` seconds to any timer.
    """
    if max_dt_s <= 0:
        raise ValueError("max_dt_s must be > 0")
    if t_prev is None:
        return 0.0
    dt = t - t_prev
    if not (dt > 0.0):            # negative, zero or NaN
        return 0.0
    return dt if dt < max_dt_s else float(max_dt_s)


class LabelHysteresis:
    """Second-based hysteresis for a discrete label, tolerant of single-frame flips.

    Each observation is taken to hold until the next one, so its duration is
    the interval to the next record.  A label replaces the confirmed one once
    it has been observed for at least `hold_s` within the last `2 * hold_s`
    seconds AND for longer than the confirmed label was in that window.
    `hold_s = 0` switches immediately.

    Why a window and not "hold_s without interruption": keypoint noise flips
    a frame now and then (design 4.7 accepts 20 % inconsistent lying frames),
    and an uninterruptible hold is pinned by a single flip -- at 20 % flips
    the confirmed label never left `unknown` in 56 % of trials.  With the
    window a flip costs only its own duration, so a label seen in 80 % of the
    frames confirms after about 1.25 x hold_s; a 50/50 flicker never confirms
    either way, which is the hysteresis band.

    Sparse records (1/s keepalive): two consecutive observations at least
    `hold_s` apart carrying the same new label confirm it at once -- at that
    cadence two sightings a second apart are all the evidence there is, and
    waiting for a full window would cost a third record per label change.

    Two rules added 2026-12-23:

    * A missed-detection hold (``held=True`` from the caller, design 3.2: the
      person was not seen for a record or more and the confirmed label was
      shown) of at least ``gap_s``: what was shown during the interval was the
      CONFIRMED label, so it is credited to the confirmed label, even when the
      previous raw frame carried another one.  Without this, a one-frame flip
      just before a hold owned the whole hold (clamped to clock.max_dt_s, 2 s)
      and won the window after it: on the desk_walk replay with an injected 1-2 s
      miss, "sitting" came back "squat_or_bend" for 1.6-1.9 s (research-PC端
      建议 1; measured again here before the rule, on a 2 s outage: 1.9 s).  Two limits,
      both needed (measured on this repo's own tests): the caller says whether
      the person was seen -- a time threshold alone cannot tell a hold from a
      sparse cadence at which the person WAS seen (1/s keepalive), and crediting
      every long interval to the confirmed label stops the label from ever
      changing at 1/s; and a hold shorter than ``gap_s`` is a dropped frame or
      two (0.15-0.24 s on desk_walk), counted as it always was -- with every
      hold credited, a record missing every other frame halves the evidence for
      a new label and a lie-down took twice as long to confirm.  Across such a
      hold the sparse rule above does not fire either: that interval was not
      time seen with the new label, and one frame of it before the hold plus
      one after must not confirm it (measured on the replay before this limit
      existed: a one-frame "squat_or_bend" before a 2 s outage came back
      confirmed for 1.9 s, and the alert 2.1 s late).  A short hold leaves the
      sparse rule as it was.
    * ``first_s`` (None or <= 0: off): while the confirmed label is still the
      initial one, a label observed for ``first_s`` in the window is confirmed
      at once -- the full hold cost about ``hold_s`` of "unknown" at every
      appearance (0.95 s of it per person on desk_walk).  Once a label is
      confirmed the full hold applies to every change, as before.
    """

    def __init__(self, hold_s: float, initial: str = "unknown", first_s: float | None = None,
                 gap_s: float = 0.3) -> None:
        if hold_s < 0:
            raise ValueError("hold_s must be >= 0")
        if gap_s < 0:
            raise ValueError("gap_s must be >= 0")
        self.hold_s = float(hold_s)
        self._initial = initial
        self.first_s = None if first_s is None else float(first_s)
        self.gap_s = float(gap_s)       # a hold from this long on counts for the confirmed label (0: every hold)
        self.label = initial
        self._segs: deque = deque()      # (label, duration_s) of superseded observations, oldest first
        self._cur: Optional[str] = None  # the latest observation; its duration accrues with the next call

    def reset(self, label: Optional[str] = None) -> None:
        """Back to `label` (default: the initial one) with an empty window."""
        self.label = self._initial if label is None else label
        self._segs.clear()
        self._cur = None

    def _tally(self) -> dict:
        out: dict = {}
        for lab, d in self._segs:
            out[lab] = out.get(lab, 0.0) + d
        return out

    @property
    def pending(self) -> Optional[str]:
        """The non-confirmed label with the most time in the window, if any."""
        best, best_t = None, 0.0
        for lab, d in self._tally().items():
            if lab != self.label and d > best_t:
                best, best_t = lab, d
        return best

    @property
    def pending_s(self) -> float:
        """How long that label has been observed inside the window."""
        return self._tally().get(self.pending, 0.0) if self.pending is not None else 0.0

    def _trim(self) -> None:
        window = 2.0 * self.hold_s
        total = sum(d for _, d in self._segs)
        while len(self._segs) > 1 and total - self._segs[0][1] >= window:
            total -= self._segs[0][1]
            self._segs.popleft()

    def _first_label(self, raw: str) -> bool:
        """The fast first label (``first_s``, see the class docstring)."""
        if self.first_s is None or self.first_s <= 0.0 or self.label != self._initial or raw == self._initial:
            return False
        return self._tally().get(raw, 0.0) >= self.first_s - 1e-9

    def update(self, raw: str, dt: float, held: bool = False) -> str:
        """Feed the label observed at the end of the interval `dt` (seconds);
        returns the confirmed label.  ``held`` True: the interval since the
        previous observation was a missed-detection hold (see the class
        docstring); it counts for the confirmed label."""
        dt = max(0.0, dt)
        prev = self._cur
        hold = held and dt >= self.gap_s          # a real hold, not a dropped frame or two
        if prev is not None and dt > 0.0:
            credited = prev if (prev == self.label or not hold) else self.label
            self._segs.append((credited, dt))
            self._trim()
        self._cur = raw

        if self.hold_s <= 0.0:
            self.label = raw
            return self.label
        if prev is not None and prev == raw and raw != self.label and dt >= self.hold_s and not hold:
            self.label = raw                 # sparse rule: two sightings, same label, >= hold_s apart.  Not
            return self.label                # across a hold: that interval was not time SEEN with the label
        if self._first_label(raw):
            self.label = raw
            return self.label

        tally = self._tally()
        cur_t = tally.get(self.label, 0.0)
        # The challenger must beat every other label in the window, the
        # confirmed one included.  When the latest observation carries the
        # confirmed label it is not in the window yet, and the previous
        # observation's label -- the challenger in an exact 50/50 alternation
        # -- always shows one interval ahead: a rounding artefact, which the
        # challenger must clear by one interval on such a call.  On any other
        # call there is no such lead to clear (a one-off long gap must not
        # block a real change).
        margin = dt if raw == self.label else 0.0
        best, best_t, second_t = None, 0.0, 0.0
        for lab, d in tally.items():
            if lab == self.label:
                continue
            if d > best_t:
                best, best_t, second_t = lab, d, max(second_t, best_t)
            else:
                second_t = max(second_t, d)
        if best is not None and best_t >= self.hold_s - 1e-9 \
                and best_t > max(cur_t, second_t) + margin:
            self.label = best
        return self.label
