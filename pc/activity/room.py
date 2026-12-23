"""One room's state: who is in it, what they are doing, and whether "nobody" is real.

docs/design.md 3.2 and 5.1.  Occupancy:

    present   at least one person in the latest record
    hold      the latest record is empty, but somebody was seen less than
              person_lost_s ago (a missed detection): postures, motion,
              locations, timers and history all stay as they were
    empty     nobody seen for person_lost_s or more: the only real "nobody"
    unknown   no record for more than offline_s: "no signal", never "nobody"

A person track lives for person_lost_s after its last sighting.  B's tracker
keeps a person's id for ITS ``max_age_s`` (2 s, common/tracker.py) after the
last detection; person_lost_s is longer (5 s since 2026-12-23, see
RoomConfig), so a person missed for 2-5 s, or seen again after an outage,
comes back under a NEW id.  The room continues them onto the track they left
when the box overlaps it (``_continue_ids``, IoU >= ``room.adopt_iou``): the
filters, labels, sit timer and history go on as if the id had not changed.
The interval since the last sighting belongs, for the labels, to what was shown
during it -- the confirmed label -- whenever the person was not seen in it: a
hold (``held``), or records lost on the way (``lost``, a gap in ``seq``).
Per person the room keeps smoothed keypoints (KeypointSmoother), a low-passed
box, posture, motion and location, keyed by tracker id.  A second box on a
person of the same record does not start a track (``_drop_duplicates``).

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

from common.tracker import iou

from .config import DEFAULT_MAX_DT_S, from_keys, to_keys
from .filters import KeypointSmoother, clamp_dt
from .location import locate, rest_zone_present
from .motion import MotionClassifier, MotionConfig
from .posture import UNKNOWN, PostureClassifier, PostureConfig, as_box, as_keypoints

PRESENT, HOLD, EMPTY, UNKNOWN = "present", "hold", "empty", "unknown"
OCCUPANCY_LABELS = (PRESENT, HOLD, EMPTY, UNKNOWN)

CONFIG_PREFIX = "room"                        # config keys: room.<name>, except the design's own
CONFIG_KEYS = {                               # field -> config key the design names
    "person_lost_s": "person.lost_s",         # design 3.2, provisional 2.0; 5.0 since 2026-12-23
    "offline_s": "offline_s",                 # design 3.2, provisional 3.0
    "unknown_reset_s": "unknown_reset_s",     # design 5.3, provisional 60
    "max_dt_s": "clock.max_dt_s",             # design 6, provisional 2.0
}


@dataclass(frozen=True)
class RoomConfig:
    """Room-level time constants in seconds.  The design's four are its
    provisional values, except person_lost_s (basis noted); the rest are
    ASSUMPTIONS (basis noted)."""

    person_lost_s: float = 5.0        # person.lost_s: missed detections shorter than this are held.  Was the
                                      # design's provisional 2.0, the same as B's tracker max_age_s.  Raised
                                      # on 2026-12-23 (optimization-plan item 6): with 2 s, a missed
                                      # detection of 2.5 s or more, or any outage of 2 s or more (the X3
                                      # used to be dropped by the router every 10.4 min for 10.7 s), let
                                      # the track go and the prolonged-sit timer with it -- on the
                                      # desk_walk replay a 70 s sit lost its timer at 10.3 s.  With 5 s
                                      # and the id continuation a 3 s and a 5 s miss and a 10.7 s outage
                                      # keep it (scripts/inject_gaps.py).  Cost, measured on the same
                                      # replay: a real departure is "nobody" after 5.24-5.36 s instead of
                                      # 2.13-2.17 s (the timeline gives the held time back), and at the
                                      # 1/s keepalive cadence five empty records, not two, mean
                                      # "nobody" (design 3.2's known limitation, counted in fives now)
    offline_s: float = 3.0            # offline_s: no record for this long = unknown
    unknown_reset_s: float = 60.0     # unknown_reset_s: unknown for this long clears everything
    max_dt_s: float = DEFAULT_MAX_DT_S   # clock.max_dt_s: clamp on one record interval
    multi_person_s: float = 2.0       # design 5.3: more than one person for this long = multi-person
    box_tau_s: float = 0.2            # low-pass on the person box: a fifth of the posture hold, so a
                                      # real move shows within the posture's own latency
    kps_min_cutoff: float = 1.5       # KeypointSmoother defaults, calibrated for pixel keypoints in
    kps_beta: float = 0.0             # the previous project (filters.py).  beta 0.05 -> 0 on 2026-12-23:
                                      # measured on the desk_walk replay (BPU keypoints, still sit
                                      # 160.5-228 s, 919 pairs of sightings < 0.2 s apart), the joints'
                                      # frame-to-frame displacement relative to the torso centre went
                                      # from p50/p90/p99 0.90/3.34/25.4 px to 0.74/2.40/12.1 px, with no
                                      # lag added at the sit-down and the stand-up (research-PC端 建议 7)
    dup_iou: float = 0.3              # a new id whose box overlaps a kept person of the same record by this
                                      # IoU is a second box on that person, not a new track (B's tracker
                                      # gave one person two ids in 3 records of the desk_walk replay,
                                      # IoU 0.33-0.37; each left a 2 s "ghost"); the tracker's own IOU_THR
    adopt_iou: float = 0.3            # a new id whose box overlaps an absent track's last box by this IoU
                                      # continues that track (_continue_ids); the tracker's IOU_THR.  A
                                      # person who moved a third of their box between the last sighting
                                      # and the first one after a gap is somebody else to this rule

    def __post_init__(self) -> None:
        for name in ("person_lost_s", "offline_s", "unknown_reset_s", "max_dt_s", "multi_person_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        if self.box_tau_s < 0:
            raise ValueError("box_tau_s must be >= 0")
        for name in ("dup_iou", "adopt_iou"):
            if not 0.0 < getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in (0, 1]")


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
        mcfg = motion_cfg or MotionConfig()
        self._posture = PostureClassifier(posture_cfg, max_dt_s)
        self._motion = MotionClassifier(mcfg, max_dt_s)
        self._m_smoother = KeypointSmoother(min_cutoff=mcfg.kps_min_cutoff, beta=mcfg.kps_beta)
        self._max_dt_s = max_dt_s
        self._tau = cfg.box_tau_s
        self.box: tuple[float, float, float, float] | None = None
        self.kps = np.full((17, 3), -1.0)
        self.set_frame_h(frame_h)

    def set_frame_h(self, frame_h: float | None) -> None:
        self._posture.frame_h = frame_h

    def set_motion_cfg(self, motion_cfg) -> None:
        """The motion classifier reads its own smoothing of the raw keypoints
        (``motion.kps_min_cutoff`` / ``motion.kps_beta``, see MotionConfig)."""
        self._m_smoother = KeypointSmoother(min_cutoff=motion_cfg.kps_min_cutoff, beta=motion_cfg.kps_beta)

    def observe(self, t: float, dt_room: float, box, kps: np.ndarray, zones, lost: bool = False) -> None:
        """One sighting at timeline time t; dt_room is the room's counted interval.
        ``lost``: records B sent never arrived since the previous one, so nobody looked at
        the frames in between -- for the labels the interval is like a hold."""
        real = None if self._t_obs is None else max(t - self._t_obs, 1e-3)   # for the filters
        # hysteresis time: since this person was last seen, clamped, unless the room was unknown
        dt_p = 0.0 if (self._t_obs is None or dt_room <= 0.0) else clamp_dt(t, self._t_obs, self._max_dt_s)
        unseen = self.held or lost                # the first sighting after a hold, or after lost records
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
        posture = self._posture.update(self.kps, self.box, t, dt=dt_p, held=unseen)
        motion = self._motion.update(self._m_smoother.update(kps, real), t, dt=dt_p, posture=posture.label,
                                     held=unseen)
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
        self._alias: dict[int, int] = {}   # B's newer id -> the track it continues (_continue_ids)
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
        self.duplicates = 0                # second boxes dropped so far (see _drop_duplicates)
        self.adopted = 0                   # new ids continued onto an absent track so far (_continue_ids)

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
            tr.set_motion_cfg(self._motion_cfg or MotionConfig())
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
        self._alias = {}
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

    def _drop_duplicates(self, entries: list) -> list:
        """A second box on a person of the same record is not a new track.

        B's tracker matches one-to-one; a person detected twice in one frame gets a
        second id for the box that lost the draw (measured on the desk_walk replay,
        2026-12-23: three records, IoU 0.33-0.37 with the person's own box), and that
        id then lived on as a held "ghost" for person_lost_s with a posture of its own.
        A new id whose box overlaps a person kept in this record by IoU >=
        ``room.dup_iou`` is dropped.  Persons the room already tracks are kept whatever
        overlaps them (two tracked people may stand close); new ids are judged in B's
        order (by score), each against everybody kept before it."""
        if len(entries) < 2:
            return entries
        tracked = {pid for pid, _, _ in entries if pid in self._tracks}
        boxes = [box for pid, box, _ in entries if pid in tracked]
        out = []
        for pid, box, kps in entries:
            if pid not in tracked and any(iou(box, b) >= self.cfg.dup_iou for b in boxes):
                self.duplicates += 1
                continue
            out.append((pid, box, kps))
            boxes.append(box)
        return out

    def _continue_ids(self, entries: list) -> list:
        """A person back under a new id goes on as the track they left.

        B's tracker keeps an id for its own ``max_age_s`` (2 s) after the last
        detection, shorter than ``person_lost_s``: after a missed detection of 2-5 s,
        or after an outage (no frames reached B either), the same person comes back
        under an id the room does not know, and without this rule the old track expired
        with its labels, sit timer and history while a stranger started beside it
        (measured on the desk_walk replay: a 3 s miss reset a 10.3 s sit timer to 0).
        An unknown id whose box overlaps the last box of a track ABSENT from this
        record by IoU >= ``room.adopt_iou`` continues that track, under the track's
        own id; the newest id is remembered (``_alias``) so the records that follow
        need no test.  Best pair first, one id per track and one track per id.  An id
        that overlaps nobody absent is somebody new.  Two people arriving within
        person_lost_s of each other at the same place cannot be told apart by a box
        (single-person system, design 1)."""
        out, kept = [], set()
        for pid, box, kps in entries:
            tgt = self._alias.get(pid)
            if tgt is not None and (tgt not in self._tracks or tgt in kept):
                self._alias.pop(pid, None)           # that track is gone, or is here under its own id
                tgt = None
            out.append((tgt if tgt is not None else pid, box, kps))
            kept.add(out[-1][0])
        new = [(i, box) for i, (pid, box, _) in enumerate(out) if pid not in self._tracks]
        present = {pid for pid, _, _ in out}
        absent = [pid for pid, tr in self._tracks.items() if pid not in present and tr.box is not None]
        if not new or not absent:
            return out
        pairs = sorted(((iou(box, self._tracks[pid].box), i, pid) for i, box in new for pid in absent),
                       key=lambda p: (-p[0], p[1], p[2]))      # best pair first; a tie goes to the earlier
        used = set()                                          # entry and to the lower track id
        for overlap, i, pid in pairs:
            if overlap < self.cfg.adopt_iou:
                break
            if i in used or pid in used:
                continue
            used.update((i, pid))
            self._alias[out[i][0]] = pid
            out[i] = (pid, out[i][1], out[i][2])
            self.adopted += 1
        return out

    def _forget(self, pid: int) -> None:
        """A track is gone (debounced nobody, or the room forgot everything): the newer
        ids that continued it are only ids again."""
        del self._tracks[pid]
        for new in [k for k, v in self._alias.items() if v == pid]:
            del self._alias[new]

    def _expire(self, now: float) -> None:
        """No record for longer than unknown_reset_s: timers and history go (design 5.3)."""
        if self._last_rx is not None and now - self._last_rx > self.cfg.unknown_reset_s:
            self._clear()

    def update(self, t: float, persons, *, rx: float | None = None,
               frame_h: float | None = None, lost: bool = False) -> RoomSnapshot:
        """Feed one ``obs`` record: its timeline time and its persons.  `frame_h`
        is the record's image height (the ``obs`` ``h``); `rx` its receive time
        on the PC's monotonic clock (only the watchdog reads it); `lost` True when
        records B sent never arrived since the previous one (a gap in ``seq``: the
        pipeline knows) -- the time still counts (design 6), but for the labels the
        interval is like a hold, not the previous frame's."""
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
        entries = self._drop_duplicates(self._continue_ids(entries))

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
            tr.observe(t, dt, box, kps, self._zones, lost=lost)
            seen.add(pid)
        for pid in [p for p in self._tracks if p not in seen]:
            tr = self._tracks[pid]
            tr.lost_s += dt
            tr.held = True
            if tr.lost_s >= self.cfg.person_lost_s:
                self._forget(pid)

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
