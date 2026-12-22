"""Motion label from keypoint travel: still / walking / vigorous / unknown.

Labels (docs/design.md 5.2): ``still``, ``walking``, ``vigorous``,
``unknown``.  Motion is ``unknown`` whenever the posture is unknown (too few
torso points to measure anything against).

Features
--------
Over a window of ``window_s`` seconds, in torso lengths per second (shoulder
centre to hip centre), from the hip centre and from the limbs (elbows,
wrists, knees, ankles):

* ``hip_speed``   diagonal of the box the hip centre moved in, divided by the
                  window's span
* ``limb_speed``  mean of the two largest per-limb speeds (the single one when
                  only one limb is visible), each limb measured relative to the
                  hip centre so that walking -- everything translates -- is not
                  also "in-place limb motion"

A bounding-box range rather than a per-frame speed, because keypoint jitter
accumulates in a path sum but not in a range, and pacing back and forth
cancels in a displacement but not in a range.

The window keeps every sample inside it AND the one sample just before it
(the anchor).  The span is the real time from that anchor to the current
sample, never shorter than ``window_s``, and the travel is divided by it.
Without the anchor a cadence above 1.0 s left a single sample in the window,
the label stuck on ``unknown`` and every event timer of that person paused
for good -- and a gate-missed person arrives exactly at the 1/s keepalive
cadence (design 3.2, 6).

A limb that drops out (``c == 0``) restarts its window when it comes back, so
a re-acquired keypoint cannot look like a teleport.

Assumptions -- not validated on real keypoints; M2 tunes them
----------------------------------------------------------------
* A walking adult moves the hips at least one torso length per second
  (~0.45 m/s with a 0.45 m torso); someone standing still moves them far less.
  Measured once (PC pose model, ``videos/curl_a.mp4``, a standing man): hip
  travel at rest had median 0.10 and p90 0.15 torso lengths per second.
* In-place activity (cooking, washing up, exercising) moves some limb at least
  0.3 torso lengths per second; typing and reading stay below it and so count
  as still.  Not measured: that clip has no still person (limb travel 0.34 vs
  0.39 torso/s in its still- and vigorous-labelled stretches).
* Running means at least 3.5 torso lengths of hip travel per second (~1.6 m/s).
* The window needs ``min_span_s`` of samples before anything is said; a
  silence longer than ``max_gap_s`` (= ``clock.max_dt_s``) says nothing about
  motion and restarts it.
* Below ``min_torso_px`` the normalisation is dominated by keypoint jitter:
  unknown.  In the design's range (2-4 m, design 7) a torso is 100 px or more.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_MAX_DT_S, from_keys, to_keys
from .filters import LabelHysteresis, clamp_dt
from .geometry import L_ELBOW, R_ELBOW, L_WRIST, R_WRIST
from .posture import (L_ANKLE, L_KNEE, R_ANKLE, R_KNEE, TORSO_POINTS, UNKNOWN,
                      as_keypoints, torso_axis, visible)

STILL = "still"
WALKING = "walking"
VIGOROUS = "vigorous"
MOTION_LABELS = (STILL, WALKING, VIGOROUS, UNKNOWN)

LIMBS = (L_ELBOW, R_ELBOW, L_WRIST, R_WRIST, L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)

CONFIG_PREFIX = "motion"                 # config keys: motion.<field>


@dataclass(frozen=True)
class MotionConfig:
    """Thresholds, config key ``motion.<name>``.  Speeds in torso lengths per
    second; every value is an ASSUMPTION until M2 tunes it on the GPU reference
    records (basis in the module docstring)."""

    window_s: float = 1.0        # travel is measured over this many seconds
    min_span_s: float = 0.25     # a quarter of a window before anything is said
    walk_speed: float = 1.0      # hip travel from here on: walking
    run_speed: float = 3.5       # hip travel from here on: vigorous
    active_speed: float = 0.3    # limb travel from here on: vigorous (in-place activity)
    n_top: int = 2               # limbs whose speeds are averaged (one limb alone may teleport)
    hold_s: float = 0.5          # hysteresis window on the label (half the posture's)
    max_gap_s: float = DEFAULT_MAX_DT_S   # a silence longer than this restarts the window
    min_torso_px: float = 20.0   # below this the normalisation is jitter: unknown

    def __post_init__(self) -> None:
        if self.window_s <= 0 or self.min_span_s <= 0 or self.n_top < 1:
            raise ValueError("window_s, min_span_s and n_top must be > 0")


def motion_keys(cfg: MotionConfig | None = None, prefix: str = CONFIG_PREFIX) -> dict:
    """{motion.<name>: value} of `cfg` (default: the defaults)."""
    return {f"{prefix}.{k}": v for k, v in to_keys(cfg or MotionConfig()).items()}


def motion_from_keys(mapping, prefix: str = CONFIG_PREFIX) -> MotionConfig:
    """MotionConfig from a flat {motion.<name>: value} mapping."""
    return from_keys(MotionConfig, {k[len(prefix) + 1:]: v for k, v in mapping.items()
                                    if k.startswith(prefix + ".")})


@dataclass(frozen=True)
class MotionResult:
    label: str                   # confirmed label
    confidence: float            # 0..1; 0 for unknown
    raw: str                     # this frame's label before hysteresis
    hip_speed: float | None      # torso lengths per second over the window
    limb_speed: float | None     # torso lengths per second over the window


def _travel(points: deque) -> tuple[float, float]:
    """(span_s, diagonal) of a (t, x, y) sample list: the real time from the
    oldest sample to the newest, and the diagonal of the box they span."""
    if len(points) < 2:
        return 0.0, 0.0
    a = np.asarray(points, dtype=np.float64)
    ext = a[:, 1:].max(axis=0) - a[:, 1:].min(axis=0)
    return float(a[-1, 0] - a[0, 0]), float(np.hypot(*ext))


def _trim(points: deque, t0: float) -> None:
    """Drop the samples older than `t0`, keeping the newest of them as the anchor."""
    while len(points) > 1 and points[1][0] < t0:
        points.popleft()


def _speed(points: deque, t0: float, window_s: float, min_span_s: float, torso: float
           ) -> float | None:
    """Travel of `points` over the window in torso lengths per second, or None
    when there is less than `min_span_s` of them."""
    _trim(points, t0)
    span, diag = _travel(points)
    if span < min_span_s:
        return None
    return diag / torso / max(span, window_s)


class MotionClassifier:
    """Per-person motion with second-based hysteresis; see the module docstring.

    ``update(kps, t)`` takes keypoints in pixels and t in seconds on any
    consistent clock, smoothed or raw (RoomState passes the smoothed ones).
    Pass the person's posture label to force ``unknown`` whenever it is
    unknown (design 5.2); without it the same torso rule is applied here.
    """

    def __init__(self, cfg: MotionConfig | None = None,
                 max_dt_s: float | None = None) -> None:
        self.cfg = cfg or MotionConfig()
        self.max_dt_s = DEFAULT_MAX_DT_S if max_dt_s is None else float(max_dt_s)
        self._hy = LabelHysteresis(self.cfg.hold_s, UNKNOWN)
        self._t_prev: float | None = None
        self._hip: deque = deque()
        self._limbs: list[deque | None] = [None] * len(LIMBS)
        self.label = UNKNOWN
        self.confidence = 0.0
        self.raw = UNKNOWN
        self.hip_speed: float | None = None
        self.limb_speed: float | None = None

    def reset(self) -> None:
        """Forget everything: next frame starts from `unknown`."""
        self._hy.reset()
        self._t_prev = None
        self._forget()
        self.label, self.confidence, self.raw = UNKNOWN, 0.0, UNKNOWN
        self.hip_speed = self.limb_speed = None

    def reconfigure(self, cfg: MotionConfig) -> None:
        """New thresholds for a person already tracked: ``cfg`` from now on, and the
        hysteresis takes ``cfg.hold_s`` at once (the confirmed label stays)."""
        self.cfg = cfg
        self._hy.hold_s = float(cfg.hold_s)

    def _forget(self) -> None:
        self._hip.clear()
        self._limbs = [None] * len(LIMBS)       # None = limb not visible: its window restarts on return

    def update(self, kps, t: float, dt: float | None = None,
               posture: str | None = None) -> MotionResult:
        """Feed the frame observed at time `t`; returns the confirmed label."""
        arr = as_keypoints(kps)
        t = float(t)
        if not np.isfinite(t):
            raise ValueError(f"t must be finite, got {t!r}")
        t_prev = self._t_prev
        gap = None if t_prev is None else t - t_prev
        self._t_prev = t
        if dt is None:
            dt = clamp_dt(t, t_prev, self.max_dt_s)
        else:
            dt = max(0.0, float(dt))
        if gap is not None and gap > self.cfg.max_gap_s:
            self._forget()              # a long silence says nothing about motion

        c = self.cfg
        ax = torso_axis(arr, c.min_torso_px)
        if ax is None:
            self._forget()
            raw, conf, hip_speed, limb_speed = UNKNOWN, 0.0, None, None
        else:
            _, h, torso = ax
            t0 = t - c.window_s
            self._hip.append((t, float(h[0]), float(h[1])))
            hip_speed = _speed(self._hip, t0, c.window_s, c.min_span_s, torso)

            limb_speeds = []
            for j, i in enumerate(LIMBS):
                if visible(arr, i):
                    if self._limbs[j] is None:
                        self._limbs[j] = deque()
                    self._limbs[j].append((t, float(arr[i, 0] - h[0]), float(arr[i, 1] - h[1])))
                    s = _speed(self._limbs[j], t0, c.window_s, c.min_span_s, torso)
                    if s is not None:
                        limb_speeds.append(s)
                else:
                    self._limbs[j] = None       # dropped out: restart when back
            top = sorted(limb_speeds, reverse=True)[:c.n_top]
            limb_speed = float(np.mean(top)) if top else 0.0

            if hip_speed is None:
                raw = UNKNOWN
            elif hip_speed >= c.run_speed:
                raw = VIGOROUS
            elif hip_speed >= c.walk_speed:
                raw = WALKING
            elif limb_speed >= c.active_speed:
                raw = VIGOROUS
            else:
                raw = STILL
            used = [i for i in TORSO_POINTS if visible(arr, i)]
            conf = min(1.0, float(arr[used, 2].min())) if used else 0.0

        if posture == UNKNOWN:          # design 5.2: no posture, no motion
            raw, conf = UNKNOWN, 0.0

        self.raw = raw
        self.hip_speed, self.limb_speed = hip_speed, limb_speed
        self.label = self._hy.update(raw, dt)
        if raw == self.label:
            self.confidence = conf
        return MotionResult(self.label, self.confidence, self.raw, hip_speed, limb_speed)
