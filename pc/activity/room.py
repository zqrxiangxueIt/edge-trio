"""One room's state: who is in it, what they are doing, and whether "nobody" is real.

docs/design.md 3.2 and 5.1.  Occupancy:

    present   at least one person in the latest record
    hold      the latest record is empty, but somebody was seen less than
              person_lost_s ago (a missed detection): postures, motion,
              locations, timers and history all stay as they were
    empty     nobody seen for person_lost_s or more: the only real "nobody"
    unknown   no record for more than offline_s: "no signal", never "nobody"

A person track lives for person_lost_s after its last sighting, so B's
tracker (same max_age_s) hands back the same id during a hold.  Per person
the room keeps smoothed keypoints (KeypointSmoother), a low-passed box,
posture, motion and location, keyed by tracker id.

Two clocks, two jobs (design 3.2, 6)
------------------------------------
``t`` is the record's time on the PC's timeline (t_cap minus the offset, or
the receive time when t_cap is null) and is the ONLY clock that counts:
``dt = clamp(t - previous t, 0, max_dt_s)``, and 0 for an interval during
which the room was unknown, because that time counts for nothing (5.3).
``rx`` is the receive time on the PC's monotonic clock and only feeds the
"how long since the last record" watchdog: unknown after offline_s, and
everything cleared after unknown_reset_s.  Receive jitter therefore never
inflates a timer -- taking the larger of the two gaps did: +-50 ms of jitter
added 25 % to 300 s of counted time.  Pass ``rx`` and call ``snapshot(now)``
with the same clock; without ``rx`` the timeline is used for both.

An unknown period longer than unknown_reset_s clears everything, as does
``reset()`` (session changed); ``generation`` in the snapshot tells consumers
to drop their own state for the room.

The image height
----------------
Every ``obs`` record carries ``h`` (design 3.2).  The room needs it: the
posture classifier tells "feet out of frame" from "sitting behind a desk"
with it (posture.py).  Give it with each record (``update(..., frame_h=)``)
or once (``frame_h=`` / ``set_frame_h``); a record without any is a
ValueError rather than a silent ``sitting``.  ``set_frame_h(None)`` turns the
rule off on purpose.

Not thread-safe: the pipeline takes a snapshot under its own lock (design 5.1).
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, fields

import numpy as np

from .config import DEFAULT_MAX_DT_S, from_keys, to_keys
from .filters import KeypointSmoother, clamp_dt
from .location import locate, rest_zone_present
from .motion import MotionClassifier, MotionConfig
from .posture import UNKNOWN, PostureClassifier, PostureConfig, as_box, as_keypoints

PRESENT, HOLD, EMPTY, UNKNOWN = "present", "hold", "empty", "unknown"
OCCUPANCY_LABELS = (PRESENT, HOLD, EMPTY, UNKNOWN)

CONFIG_PREFIX = "room"                        # config keys: room.<name>, except the design's own
CONFIG_KEYS = {                               # field -> config key the design names
    "person_lost_s": "person.lost_s",         # design 3.2, provisional 2.0
    "offline_s": "offline_s",                 # design 3.2, provisional 3.0
    "unknown_reset_s": "unknown_reset_s",     # design 5.3, provisional 60
    "max_dt_s": "clock.max_dt_s",             # design 6, provisional 2.0
}


@dataclass(frozen=True)
class RoomConfig:
    """Room-level time constants in seconds.  The design's four are its
    provisional values; the rest are ASSUMPTIONS (basis noted)."""

    person_lost_s: float = 2.0        # person.lost_s: missed detections shorter than this are held
    offline_s: float = 3.0            # offline_s: no record for this long = unknown
    unknown_reset_s: float = 60.0     # unknown_reset_s: unknown for this long clears everything
    max_dt_s: float = DEFAULT_MAX_DT_S   # clock.max_dt_s: clamp on one record interval
    multi_person_s: float = 2.0       # design 5.3: more than one person for this long = multi-person
    box_tau_s: float = 0.2            # low-pass on the person box: a fifth of the posture hold, so a
                                      # real move shows within the posture's own latency
    kps_min_cutoff: float = 1.5       # KeypointSmoother defaults, calibrated for pixel keypoints in
    kps_beta: float = 0.05            # the previous project (filters.py); untested on these cameras

    def __post_init__(self) -> None:
        for name in ("person_lost_s", "offline_s", "unknown_reset_s", "max_dt_s", "multi_person_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.box_tau_s < 0:
            raise ValueError("box_tau_s must be >= 0")


def room_keys(cfg: RoomConfig | None = None) -> dict:
    """{config_key: value} of `cfg` (default: the defaults), design keys included."""
    return {CONFIG_KEYS.get(k, f"{CONFIG_PREFIX}.{k}"): v for k, v in to_keys(cfg or RoomConfig()).items()}


def room_from_keys(mapping) -> RoomConfig:
    """RoomConfig from a flat mapping holding the design's keys and/or room.<name>."""
    by_key = {CONFIG_KEYS.get(f.name, f.name): f.name for f in fields(RoomConfig)}
    kw = {}
    for key, v in mapping.items():
        name = by_key.get(key)
        if name is None and key.startswith(CONFIG_PREFIX + "."):
            name = by_key.get(key[len(CONFIG_PREFIX) + 1:])
        if name is not None:
            kw[name] = v
    return RoomConfig(**kw)


@dataclass(frozen=True)
class PersonSnapshot:
    """What the room knows about one person right now."""

    id: int
    box: tuple[float, float, float, float]     # smoothed
    kps: np.ndarray                            # smoothed (17, 3)
    posture: str
    posture_conf: float
    posture_raw: str
    motion: str
    motion_conf: float
    location: str
    first_seen_t: float                        # timeline t of the first sighting
    last_seen_t: float                         # timeline t of the latest sighting
    held: bool                                 # in a missed-detection hold right now


@dataclass(frozen=True)
class RoomSnapshot:
    """Immutable view of the room, after a record (``update``) or on demand
    (``snapshot``).  EventDetector and the dashboard read this."""

    room: str
    t: float | None                    # timeline t of the latest record
    dt: float                          # clamped interval of the latest record
    occupancy: str                     # present | hold | empty | unknown
    occupancy_s: float                 # counted seconds in the current occupancy
    persons: tuple[PersonSnapshot, ...]          # sorted by id; held persons included
    multi_person: bool
    has_rest_zone: bool                # a bed or sofa zone is calibrated
    last_person_t: float | None        # t of the latest record that showed a person
    unknown_for_s: float | None        # seconds since the latest record (needs `now`)
    generation: int                    # changes whenever the room forgot everything


def _field(p, name):
    """`p[name]` for mappings and dataclass attributes alike; None when absent."""
    if isinstance(p, Mapping):
        return p.get(name)
    try:
        return p[name]
    except (TypeError, KeyError, IndexError):
        return getattr(p, name, None)


def _check_t(value, name: str) -> float:
    try:
        v = float(value)
    except (TypeError, ValueError) as e:
        raise ValueError(f"{name} must be finite seconds, got {value!r}") from e
    if not math.isfinite(v):
        raise ValueError(f"{name} must be finite seconds, got {value!r}")
    return v


def _clean_kps(arr: np.ndarray) -> np.ndarray:
    """Non-finite rows become invisible; confidences are clipped to [0, 1].
    Without this a NaN coordinate would poison the One-Euro state for good."""
    arr = np.array(arr, dtype=np.float64, copy=True)
    bad = ~np.isfinite(arr).all(axis=1)
    arr[bad] = (-1.0, -1.0, 0.0)
    arr[:, 2] = np.clip(arr[:, 2], 0.0, 1.0)
    return arr


class _Track:
    """One person: filters, classifiers and bookkeeping."""

    def __init__(self, pid: int, t: float, cfg: RoomConfig, posture_cfg, motion_cfg,
                 max_dt_s: float, frame_h: float | None = None) -> None:
        self.id = pid
        self.first_seen_t = t
        self.last_seen_t = t
        self._t_obs: float | None = None       # time of the latest observation
        self.lost_s = 0.0
        self.held = False
        self._smoother = KeypointSmoother(min_cutoff=cfg.kps_min_cutoff, beta=cfg.kps_beta)
        self._posture = PostureClassifier(posture_cfg, max_dt_s)
        self._motion = MotionClassifier(motion_cfg, max_dt_s)
        self._max_dt_s = max_dt_s
        self._tau = cfg.box_tau_s
        self.box: tuple[float, float, float, float] | None = None
        self.kps = np.full((17, 3), -1.0)
        self.set_frame_h(frame_h)

    def set_frame_h(self, frame_h: float | None) -> None:
        self._posture.frame_h = frame_h

    def observe(self, t: float, dt_room: float, box, kps: np.ndarray, zones) -> None:
        """One sighting at timeline time t; dt_room is the room's counted interval."""
        real = None if self._t_obs is None else max(t - self._t_obs, 1e-3)   # for the filters
        # hysteresis time: since this person was last seen, clamped, unless the room was unknown
        dt_p = 0.0 if (self._t_obs is None or dt_room <= 0.0) else clamp_dt(t, self._t_obs, self._max_dt_s)
        self._t_obs = t
        self.last_seen_t = t
        self.lost_s = 0.0
        self.held = False

        self.kps = self._smoother.update(kps, real)
        if self.box is None or self._tau <= 0.0:
            self.box = box
        else:
            a = 1.0 - math.exp(-real / self._tau)
            self.box = tuple(b + a * (n - b) for b, n in zip(self.box, box))
        posture = self._posture.update(self.kps, self.box, t, dt=dt_p)
        motion = self._motion.update(self.kps, t, dt=dt_p, posture=posture.label)
        self.posture, self.posture_conf, self.posture_raw = posture.label, posture.confidence, posture.raw
        self.motion, self.motion_conf = motion.label, motion.confidence
        self.location = locate(self.box, zones)

    def snapshot(self) -> PersonSnapshot:
        return PersonSnapshot(
            id=self.id, box=self.box, kps=self.kps.copy(),
            posture=self.posture, posture_conf=self.posture_conf, posture_raw=self.posture_raw,
            motion=self.motion, motion_conf=self.motion_conf, location=self.location,
            first_seen_t=self.first_seen_t, last_seen_t=self.last_seen_t, held=self.held)


_UNSET = object()


class RoomState:
    """Per-room state machine; feed it one decoded ``obs`` record at a time.

    ``update(t, persons, frame_h=, rx=)`` with ``persons`` a sequence of
    mappings or dataclass-like objects carrying ``id``, ``box`` and ``kps``
    (a missing ``kps`` counts as 17 invisible points).  Returns the snapshot
    after the record.  ``frame_h`` is the record's image height (``obs`` ``h``):
    required unless given once before.  ``snapshot(now=None)`` reports the
    room on demand; with ``now`` (PC monotonic seconds, same clock as ``rx``)
    it also turns ``unknown`` once no record arrived for ``offline_s``.
    """

    def __init__(self, room: str, zones=(), cfg: RoomConfig | None = None,
                 posture_cfg: PostureConfig | None = None,
                 motion_cfg: MotionConfig | None = None,
                 max_dt_s: float | None = None,
                 frame_h: float | None | object = _UNSET) -> None:
        self.room = str(room)
        self.cfg = cfg or RoomConfig()
        self.max_dt_s = self.cfg.max_dt_s if max_dt_s is None else float(max_dt_s)
        if self.max_dt_s <= 0:
            raise ValueError("max_dt_s must be > 0")
        self._posture_cfg = posture_cfg
        self._motion_cfg = motion_cfg
        self._frame_h: float | None = _UNSET      # obs image height: feet-out-of-frame rule
        self._zones: tuple = ()
        self._has_rest = False
        self._tracks: dict[int, _Track] = {}
        self.set_zones(zones)
        if frame_h is not _UNSET:
            self.set_frame_h(frame_h)
        self.generation = 0
        self._last_t: float | None = None
        self._last_rx: float | None = None
        self._dt = 0.0                        # counted interval of the latest record
        self._occupancy = UNKNOWN
        self._occ_s = 0.0
        self._last_person_t: float | None = None
        self._multi_s = 0.0
        self._n_prev = 0

    # ------------------------------------------------------------- config --

    def set_zones(self, zones) -> None:
        """(Re)load the room's calibrated zones (design 5.4)."""
        self._zones = tuple(zones)
        self._has_rest = rest_zone_present(self._zones)
        for tr in self._tracks.values():      # the label depends only on the box: recompute now
            tr.location = locate(tr.box, self._zones)

    def set_frame_h(self, frame_h: float | None) -> None:
        """Image height the boxes refer to (the `obs` w/h); None turns the
        feet-out-of-frame rule off on purpose."""
        if frame_h is not None:
            frame_h = _check_t(frame_h, "frame_h")
            if frame_h <= 0:
                raise ValueError("frame_h must be > 0")
        self._frame_h = frame_h
        for tr in self._tracks.values():
            tr.set_frame_h(frame_h)

    def reconfigure(self, cfg: RoomConfig | None = None, posture_cfg: PostureConfig | None = None,
                    motion_cfg: MotionConfig | None = None) -> None:
        """New thresholds without forgetting anybody (a config key was changed
        while running): they apply to every track at once, filters included --
        ``posture.hold_s`` and ``motion.hold_s`` reach the hysteresis of the people
        already tracked too (review 2026-12-23: it used to keep the hold they were
        created with)."""
        if cfg is not None:
            self.cfg = cfg
            self.max_dt_s = cfg.max_dt_s
        if posture_cfg is not None:
            self._posture_cfg = posture_cfg
        if motion_cfg is not None:
            self._motion_cfg = motion_cfg
        for tr in self._tracks.values():
            tr._posture.reconfigure(self._posture_cfg or PostureConfig())
            tr._motion.reconfigure(self._motion_cfg or MotionConfig())
            tr._max_dt_s = self.max_dt_s
            tr._tau = self.cfg.box_tau_s

    def reset(self) -> None:
        """Forget everything: B's session changed (design 6)."""
        if not self._clear():
            self.generation += 1
        self._last_t = self._last_rx = None
        self._dt = 0.0

    def _clear(self) -> bool:
        """Drop every person and every room timer; True if there was anything."""
        had = bool(self._tracks) or self._occupancy != UNKNOWN or self._last_person_t is not None
        self._tracks = {}
        self._multi_s = 0.0
        self._n_prev = 0
        self._last_person_t = None
        self._occupancy, self._occ_s = UNKNOWN, 0.0
        if had:
            self.generation += 1
        return had

    # -------------------------------------------------------------- input --

    @staticmethod
    def _read(persons) -> list[tuple[int, tuple, np.ndarray]]:
        if persons is None or isinstance(persons, (str, bytes, Mapping)):
            raise ValueError("persons must be a sequence (an empty list means: nobody seen)")
        try:
            items = list(persons)
        except TypeError as e:
            raise ValueError(f"persons must be a sequence, got {type(persons).__name__}") from e
        out, seen = [], set()
        for p in items:
            pid = _field(p, "id")
            if isinstance(pid, bool) or not isinstance(pid, (int, np.integer)):
                raise ValueError(f"person id must be an integer, got {pid!r}")
            pid = int(pid)
            if pid in seen:
                raise ValueError(f"person id {pid} appears twice in one record")
            seen.add(pid)
            box = as_box(_field(p, "box"))
            kps = _field(p, "kps")
            arr = np.full((17, 3), -1.0) if kps is None else as_keypoints(kps)
            out.append((pid, box, _clean_kps(arr)))
        return out

    def _expire(self, now: float) -> None:
        """No record for longer than unknown_reset_s: timers and history go (design 5.3)."""
        if self._last_rx is not None and now - self._last_rx > self.cfg.unknown_reset_s:
            self._clear()

    def update(self, t: float, persons, *, rx: float | None = None,
               frame_h: float | None = None) -> RoomSnapshot:
        """Feed one ``obs`` record: its timeline time and its persons.  `frame_h`
        is the record's image height (the ``obs`` ``h``); `rx` its receive time
        on the PC's monotonic clock (only the watchdog reads it)."""
        t = _check_t(t, "t")
        rx = t if rx is None else _check_t(rx, "rx")
        entries = self._read(persons)
        if entries and frame_h is None and self._frame_h is _UNSET:
            raise ValueError("frame_h is required: the obs image height (obs h) -- without it a "
                             "standing person whose feet are out of frame reads as sitting.  Pass "
                             "frame_h= (or set_frame_h(None) to turn that rule off on purpose).")
        if frame_h is not None and frame_h != self._frame_h:
            self.set_frame_h(frame_h)
        self._expire(rx)

        # The watchdog alone decides whether the room was unknown: receive clock.
        was_unknown = self._last_rx is not None and rx - self._last_rx > self.cfg.offline_s
        # The timeline alone counts (design 3.2: person.lost_s accumulates on t_cap).
        if self._last_t is None or was_unknown or t <= self._last_t:
            dt = 0.0                # first record, unknown interval, or a clock step backwards
        else:
            dt = clamp_dt(t, self._last_t, self.cfg.max_dt_s)

        seen = set()
        for pid, box, kps in entries:
            tr = self._tracks.get(pid)
            if tr is None:
                tr = _Track(pid, t, self.cfg, self._posture_cfg, self._motion_cfg, self.max_dt_s,
                            self._frame_h)
                self._tracks[pid] = tr
            tr.observe(t, dt, box, kps, self._zones)
            seen.add(pid)
        for pid in [p for p in self._tracks if p not in seen]:
            tr = self._tracks[pid]
            tr.lost_s += dt
            tr.held = True
            if tr.lost_s >= self.cfg.person_lost_s:
                del self._tracks[pid]

        if seen:
            occ, self._last_person_t = PRESENT, t
        elif self._tracks:
            occ = HOLD
        else:
            occ = EMPTY
        if occ == self._occupancy:
            self._occ_s += dt
        else:
            self._occupancy, self._occ_s = occ, 0.0     # a new state starts with this record

        n = len(self._tracks)
        if n > 1 and self._n_prev > 1:                  # two or more for the whole interval
            self._multi_s += dt
        elif n <= 1:
            self._multi_s = 0.0
        self._n_prev = n

        self._last_t, self._last_rx, self._dt = t, rx, dt
        return self.snapshot()

    # ------------------------------------------------------------- output --

    @property
    def multi_person(self) -> bool:
        """More than one person for multi_person_s (design 5.3)."""
        return len(self._tracks) > 1 and self._multi_s >= self.cfg.multi_person_s

    @property
    def persons(self) -> dict[int, PersonSnapshot]:
        """Current persons by id (held persons included, with their last labels)."""
        return {pid: tr.snapshot() for pid, tr in sorted(self._tracks.items())}

    def snapshot(self, now: float | None = None) -> RoomSnapshot:
        """The room as it stands; `now` (same clock as `rx`) also watches for silence."""
        unknown_for = None
        occ = self._occupancy
        if now is not None:
            now = _check_t(now, "now")
            self._expire(now)
            if self._last_rx is not None:
                unknown_for = max(0.0, now - self._last_rx)
                if unknown_for > self.cfg.offline_s:
                    occ = UNKNOWN
            else:
                occ = UNKNOWN
        return RoomSnapshot(
            room=self.room, t=self._last_t, dt=self._dt, occupancy=occ,
            occupancy_s=self._occ_s,
            persons=tuple(tr.snapshot() for _, tr in sorted(self._tracks.items())),
            multi_person=self.multi_person, has_rest_zone=self._has_rest,
            last_person_t=self._last_person_t, unknown_for_s=unknown_for,
            generation=self.generation)
