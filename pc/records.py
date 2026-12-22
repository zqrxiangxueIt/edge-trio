"""Obs records on the PC's clock, and how that clock is measured (docs/design.md 5.1, 6).

B's ``obs`` records carry ``t_cap`` on B's clock.  ``RecordConverter`` turns a
decoded ``ObsRecord`` into a ``Record`` whose ``t`` is on the PC's clock:

* ``t = t_cap - off_bp`` when the offset is known and ``t_cap`` is a number;
* otherwise the PC's receive time (wall clock), and ``Record.unclocked`` is
  True: that room's timeline is "not synchronised" and the dashboard says so.

An offset that was never measured is ``None``, never 0 (design 6: the Pi and
the PC differ by about 0.8 s, measured).  ``ClockProbe.to_pc`` returns None
for it and the converter falls back to the receive time.

``dt`` is the design's clamp, ``clamp(t - previous t of the room, 0,
clock.max_dt_s)``, and 0 for the first record of a session.  (``RoomState``
computes its own ``dt`` on top of this: 0 across an interval in which the
room was unknown, design 5.3.  The timeline and the events use that one.)

A session change (B restarted, ``session`` differs from the previous record)
clears the previous ``t`` of every room, so the next record of each room
starts at ``dt = 0``; ``Record.new_session`` tells the pipeline to clear the
rest (design 6).

Recorded messages (design 3.6)
------------------------------
``scripts/record_obs.py`` writes what port 5557 carried, one JSON per line:
topic, receive time, the parts in base64.  ``encode_recording_line`` writes
that, ``Recording`` reads it, for ``scripts/replay_obs.py`` and for the
pipeline's ``--file`` input.  The canonical line is

    {"topic":"obs","rx":1797864003.5412,"parts":["<base64 of the json part>"]}

with ``parts`` holding every ZMQ part after the topic.  The reader also takes
the parts with the topic included, a JSON array instead of an object, and
other spellings of the two keys, because the exact key names of a recording
made by someone else are not fixed by the design.
"""

from __future__ import annotations

import base64
import binascii
import json
import math
from dataclasses import dataclass
from pathlib import Path

from common.protocol import N_KPS, DetObject, ObsRecord, Person, decode_obs_message
from pc.activity.config import DEFAULT_MAX_DT_S, from_keys, to_keys
from pc.activity.filters import clamp_dt

ROOMS = ("room1", "room2")
KPS_UNSEEN = (-1.0, -1.0, 0.0)       # an invisible keypoint, as on the wire (design 3.2)

# ---------------------------------------------------------------- clock keys --

CLOCK_PREFIX = "clock"


@dataclass(frozen=True)
class ClockConfig:
    """``clock.*`` keys (design 6).  The four the design names keep its
    provisional values; the rest are this implementation's, basis noted."""

    probe_every_s: float = 60.0            # clock.probe_every_s: re-measure the offset this often
    rtt_max_s: float = 0.05                # clock.rtt_max_s: samples with a slower round trip are dropped
    update_step_s: float = 0.020           # clock.update_step_s: a new value within this of the old one
                                           # does not replace it, so t_cap does not jump between records
    max_dt_s: float = DEFAULT_MAX_DT_S     # clock.max_dt_s: clamp on one record interval (RoomConfig
                                           # reads the same key)
    pings: int = 10                        # clock.pings: "send 10 pings, keep the fastest" (design 6)
    timeout_s: float = 1.0                 # clock.timeout_s (ours): one request gives up after this
    retry_s: float = 5.0                   # clock.retry_s (ours): probe again this soon while there is
                                           # no offset (B not up yet); a measured offset waits probe_every_s


    def __post_init__(self) -> None:
        if not isinstance(self.pings, int) or self.pings < 1:
            raise ValueError(f"clock.pings must be an int >= 1, got {self.pings!r}")
        for name in ("probe_every_s", "rtt_max_s", "update_step_s", "max_dt_s", "timeout_s", "retry_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"clock.{name} must be > 0")


def clock_keys(cfg: ClockConfig | None = None) -> dict:
    """{clock.<name>: value} of `cfg` (default: the defaults)."""
    return {f"{CLOCK_PREFIX}.{k}": v for k, v in to_keys(cfg or ClockConfig()).items()}


def clock_from_keys(mapping) -> ClockConfig:
    """ClockConfig from a flat mapping holding clock.<name> keys."""
    return from_keys(ClockConfig, {k[len(CLOCK_PREFIX) + 1:]: v for k, v in mapping.items()
                                   if k.startswith(CLOCK_PREFIX + ".")})


# ------------------------------------------------------------ offset estimate --

@dataclass(frozen=True)
class PingSample:
    """One answered ping (design 3.4, 6)."""

    t0: float              # PC wall clock when the request left
    t3: float              # PC wall clock when the reply arrived
    t_reply: float         # B's wall clock when it answered


@dataclass(frozen=True)
class OffsetEstimate:
    """What one probe measured: off_bp = t_B - t_PC in seconds."""

    off_bp: float
    rtt_s: float           # round trip of the chosen sample
    n_used: int            # samples within rtt_max_s
    n_sent: int            # samples answered


def estimate_offset(samples, rtt_max_s: float) -> OffsetEstimate | None:
    """NTP's rule (design 6): drop every sample whose round trip exceeds
    `rtt_max_s`, keep the fastest of the rest and take its
    ``t_reply - (t0 + t3) / 2``.  None when no sample is left."""
    samples = list(samples)
    best, n_used = None, 0
    for s in samples:
        rtt = s.t3 - s.t0
        if not math.isfinite(rtt) or rtt < 0.0 or rtt > rtt_max_s:
            continue
        n_used += 1
        off = s.t_reply - (s.t0 + s.t3) / 2.0
        if best is None or rtt < best[1]:
            best = (off, rtt)
    return None if best is None else OffsetEstimate(best[0], best[1], n_used, len(samples))


class ClockProbe:
    """The B-to-PC offset in force, and when to measure it again.

    ``apply(estimate, now)`` folds one probe's result in: the first estimate
    is adopted; a later one replaces the offset only when it differs from it by
    at least ``clock.update_step_s`` (design 6).  A failed probe (None) keeps
    the old offset and schedules a retry after ``clock.retry_s``; a successful
    one after ``clock.probe_every_s``.  ``now`` is any monotonic clock.
    """

    def __init__(self, cfg: ClockConfig | None = None, offset: float | None = None) -> None:
        self.cfg = cfg or ClockConfig()
        if offset is not None and not math.isfinite(float(offset)):
            raise ValueError(f"offset must be finite seconds, got {offset!r}")
        self.off_bp: float | None = None if offset is None else float(offset)
        self.rtt_s: float | None = None            # round trip of the probe that set off_bp
        self.measured_at: float | None = None      # monotonic time of the latest successful probe
        self.next_at: float = 0.0                  # monotonic time the next probe is due
        self.probes = 0                            # probes made
        self.failures = 0                          # probes that produced no estimate

    def due(self, now: float) -> bool:
        """True when a probe should run now.  ``next_at`` starts at 0 (probe at
        once) and every probe moves it: a failure to now + retry_s, a success
        to now + probe_every_s."""
        return now >= self.next_at

    def apply(self, est: OffsetEstimate | None, now: float) -> bool:
        """Fold one probe's result in; True when the offset in force changed."""
        self.probes += 1
        if est is None:
            self.failures += 1
            self.next_at = now + self.cfg.retry_s
            return False
        if self.off_bp is None or abs(est.off_bp - self.off_bp) >= self.cfg.update_step_s:
            self.off_bp, self.rtt_s = est.off_bp, est.rtt_s
            changed = True
        else:
            changed = False
        self.measured_at = now
        self.next_at = now + self.cfg.probe_every_s
        return changed

    def to_pc(self, t_b: float | None) -> float | None:
        """A B-clock time on the PC's clock: ``t_pc = t_b - off_bp``.  None when
        the offset was never measured or `t_b` is None -- never a guess."""
        if self.off_bp is None or t_b is None:
            return None
        return float(t_b) - self.off_bp

    def age_s(self, now: float) -> float | None:
        """Seconds since the offset was last confirmed (None: never measured)."""
        return None if self.measured_at is None else max(0.0, now - self.measured_at)

    def snapshot(self, now: float) -> dict:
        return {"off_bp": self.off_bp, "rtt_s": self.rtt_s, "age_s": self.age_s(now),
                "probes": self.probes, "failures": self.failures}


# ------------------------------------------------------------------- records --

@dataclass(frozen=True)
class PersonObs:
    """One person of a record, ready for the activity modules: ``kps`` is
    always 17 (x, y, c) points.  A person that came without keypoints (the
    ``gpu`` routes, design 4.6) gets 17 invisible ones, so that a consumer
    which bypasses gpu_producer does not crash; ``had_kps`` tells the two
    apart."""

    id: int
    box: tuple
    score: float
    kps: tuple
    had_kps: bool


@dataclass(frozen=True)
class Record:
    """An ``obs`` record on the PC's clocks.

    ``t``: the record's time for the timeline, PC wall clock (Unix seconds).
    ``rx``: when the PC received it, monotonic clock -- only the watchdogs
    read it.  ``rx_wall``: the same instant on the wall clock, for the
    end-to-end delay and for ``t`` when the record is unclocked.
    """

    session: str
    room: str
    seq: int
    t: float
    t_cap: float | None          # as on the wire (B's clock)
    t_proc: float                # as on the wire
    unclocked: bool              # t is the receive time, not t_cap - off_bp
    rx: float
    rx_wall: float
    dt: float                    # clamp(t - previous t of the room, 0, clock.max_dt_s)
    new_session: bool            # the first record of a session (also the very first)
    previous_session: str | None
    w: int
    h: int
    producer: str
    persons: tuple               # of PersonObs, in the record's order
    objects: tuple[DetObject, ...] | None   # None: SSD did not run on this frame
    b_ms: dict
    a_seq: int | None
    a_mode: str | None
    a_gate: bool | None
    obs: ObsRecord = None        # the decoded record itself


def person_obs(p: Person) -> PersonObs:
    kps = p.kps
    had = kps is not None
    if not had:
        kps = (KPS_UNSEEN,) * N_KPS
    return PersonObs(id=int(p.id), box=tuple(float(v) for v in p.box), score=float(p.score),
                     kps=tuple((float(x), float(y), float(c)) for x, y, c in kps), had_kps=had)


class RecordConverter:
    """``ObsRecord`` -> ``Record``, one B session at a time.

    ``convert(obs, rx, wall)`` takes the receive time on both PC clocks.  The
    offset is read from `clock` (a ClockProbe) on every call, so a measurement
    that arrives mid-stream applies from the next record on.
    """

    def __init__(self, clock: ClockProbe | None = None, max_dt_s: float | None = None) -> None:
        self.clock = clock if clock is not None else ClockProbe()
        self.max_dt_s = float(self.clock.cfg.max_dt_s if max_dt_s is None else max_dt_s)
        if self.max_dt_s <= 0:
            raise ValueError("max_dt_s must be > 0")
        self.session: str | None = None
        self._last_t: dict[str, float] = {}

    def reset(self) -> None:
        """Forget the session and every room's previous t."""
        self.session = None
        self._last_t = {}

    def convert(self, obs: ObsRecord, rx: float, wall: float) -> Record:
        if not isinstance(obs, ObsRecord):
            raise ValueError(f"expected an ObsRecord, got {type(obs).__name__}")
        rx, wall = float(rx), float(wall)
        if not (math.isfinite(rx) and math.isfinite(wall)):
            raise ValueError(f"receive times must be finite, got rx={rx!r} wall={wall!r}")
        new = obs.session != self.session
        before = self.session
        if new:
            self.session = obs.session
            self._last_t = {}                 # design 6: the previous t_cap goes with the old session
        prev_t = self._last_t.get(obs.room)
        t = self.clock.to_pc(obs.t_cap)
        unclocked = t is None
        if unclocked:
            t = wall                      # design 6: t_cap null -> the receive time
        dt = 0.0 if prev_t is None else clamp_dt(t, prev_t, self.max_dt_s)
        self._last_t[obs.room] = t
        return Record(
            session=obs.session, room=obs.room, seq=obs.seq, t=t, t_cap=obs.t_cap, t_proc=obs.t_proc,
            unclocked=unclocked, rx=rx, rx_wall=wall, dt=dt, new_session=new, previous_session=before,
            w=obs.w, h=obs.h, producer=obs.producer,
            persons=tuple(person_obs(p) for p in obs.persons), objects=obs.objects, b_ms=dict(obs.b_ms),
            a_seq=obs.a_seq, a_mode=obs.a_mode, a_gate=obs.a_gate, obs=obs)


# ------------------------------------------------------- recorded messages --

_TOPIC_KEYS = ("topic", "name")
_RX_KEYS = ("rx", "t_rx", "t_recv", "rx_t", "recv_t", "received_at", "t_received", "recv", "received", "t", "ts", "time")
_PARTS_KEYS = ("parts", "frames", "messages", "payloads", "segments")
_KNOWN_TOPICS = ("obs", "thumb", "crop", "frame")


def encode_recording_line(topic: str, rx: float, parts) -> str:
    """One line of a recording: `parts` are the ZMQ parts after the topic."""
    return json.dumps({"topic": str(topic), "rx": float(rx),
                       "parts": [base64.b64encode(bytes(p)).decode("ascii") for p in parts]},
                      separators=(",", ":"), allow_nan=False)


def _first(mapping, keys):
    """The value of the first key of `keys` that is present with a value."""
    for k in keys:
        if mapping.get(k) is not None:
            return mapping[k]
    return None


def _is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def decode_recording_line(line: str) -> tuple[bytes, list[bytes], float]:
    """Parse one recording line into ``(topic, parts, rx)`` with ``parts`` the
    whole message, topic part first, as recv_multipart would have given it,
    and ``rx`` the receive time (PC wall clock, seconds).  ValueError on
    anything that is not a recording line."""
    try:
        d = json.loads(line)
    except ValueError as e:
        raise ValueError(f"not JSON ({e})") from e
    raw_parts = None
    topic = None
    rx = None
    if isinstance(d, dict):
        topic = _first(d, _TOPIC_KEYS)
        rx = _first(d, _RX_KEYS)
        raw_parts = _first(d, _PARTS_KEYS)
        if raw_parts is None:
            taken = set(_TOPIC_KEYS) | set(_RX_KEYS) | set(_PARTS_KEYS)
            rest = [v for k, v in d.items() if k not in taken and isinstance(v, list)]
            if len(rest) == 1:
                raw_parts = rest[0]
            elif len(rest) > 1:
                raise ValueError("cannot tell which key holds the parts: "
                                 f"{[k for k, v in d.items() if isinstance(v, list)]}")
    elif isinstance(d, list):
        for v in d:
            if isinstance(v, str) and topic is None and v in _KNOWN_TOPICS:
                topic = v
            elif _is_num(v) and rx is None:
                rx = v
            elif isinstance(v, (list, str, bytes)) and raw_parts is None:
                raw_parts = v
            else:
                raise ValueError(f"unexpected element {v!r} in a recording line array")
    else:
        raise ValueError(f"a recording line is a JSON object or array, got {type(d).__name__}")
    if isinstance(raw_parts, (str, bytes)):
        raw_parts = [raw_parts]
    if not isinstance(raw_parts, list) or not raw_parts:
        raise ValueError("no message parts in the line")
    try:
        parts = [base64.b64decode(p, validate=True) if isinstance(p, str) else bytes(p) for p in raw_parts]
    except (binascii.Error, TypeError, ValueError) as e:
        raise ValueError(f"parts must be base64 ({e})") from e
    topic_b = None if topic is None else str(topic).encode("utf-8")
    if topic_b is not None and parts[0] == topic_b:
        pass                                          # the topic part is included
    elif topic_b is not None:
        parts.insert(0, topic_b)                      # parts after the topic (the canonical form)
    else:
        topic_b = parts[0]                            # no topic key: the first part is the topic
    if not _is_num(rx):
        raise ValueError("no receive time (a number) in the line")
    return topic_b, parts, float(rx)


class Recording:
    """A recorded jsonl file (design 3.6), parsed and sorted by receive time.

    ``messages`` is a list of ``(parts, rx)``.  With ``strict`` a malformed
    line raises; otherwise it is counted in ``bad_lines`` (with its number
    in ``bad_examples``) and skipped, so one bad line does not stop a replay.
    """

    def __init__(self, path, strict: bool = False) -> None:
        self.path = Path(path)
        self.messages: list[tuple[list[bytes], float]] = []
        self.bad_lines = 0
        self.bad_examples: list[str] = []
        self.topics: dict[bytes, int] = {}
        with open(self.path, "r", encoding="utf-8") as f:
            for n, line in enumerate(f, 1):
                line = line.strip()
                if not line:
                    continue
                try:
                    topic, parts, rx = decode_recording_line(line)
                except ValueError as e:
                    if strict:
                        raise ValueError(f"{self.path}:{n}: {e}") from None
                    self.bad_lines += 1
                    if len(self.bad_examples) < 5:
                        self.bad_examples.append(f"line {n}: {e}")
                    continue
                self.messages.append((parts, rx))
                self.topics[topic] = self.topics.get(topic, 0) + 1
        self.messages.sort(key=lambda m: m[1])

    def __len__(self) -> int:
        return len(self.messages)

    @property
    def duration_s(self) -> float:
        """Receive-time span of the recording (0 for less than two messages)."""
        return 0.0 if len(self.messages) < 2 else self.messages[-1][1] - self.messages[0][1]

    def describe(self) -> dict:
        """What the recording holds, for ``replay_obs.py --info``: topics,
        duration, and for ``obs`` the rooms, their record rates, dropped seq
        numbers and how many records have no ``t_cap``."""
        per_room: dict[str, dict] = {}
        sessions: dict[str, int] = {}
        for parts, rx in self.messages:
            if bytes(parts[0]) != b"obs":
                continue
            try:
                rec = decode_obs_message(parts)
            except ValueError:
                continue
            st = per_room.setdefault(rec.room, {"records": 0, "first_rx": rx, "last_rx": rx, "seq_gaps": 0,
                                                "a_seq_gaps": 0, "no_t_cap": 0, "empty": 0, "last_seq": None,
                                                "last_a_seq": None, "persons_max": 0})
            st["records"] += 1
            st["last_rx"] = rx
            if st["last_seq"] is not None and rec.seq > st["last_seq"] + 1:
                st["seq_gaps"] += rec.seq - st["last_seq"] - 1
            st["last_seq"] = rec.seq
            if rec.a_seq is not None:
                if st["last_a_seq"] is not None and rec.a_seq > st["last_a_seq"] + 1:
                    st["a_seq_gaps"] += rec.a_seq - st["last_a_seq"] - 1
                st["last_a_seq"] = rec.a_seq
            st["no_t_cap"] += rec.t_cap is None
            st["empty"] += not rec.persons
            st["persons_max"] = max(st["persons_max"], len(rec.persons))
            sessions[rec.session] = sessions.get(rec.session, 0) + 1
        for room, st in per_room.items():
            span = st["last_rx"] - st["first_rx"]
            st["rate_per_s"] = round(st["records"] / span, 3) if span > 0 else None
        return {"file": str(self.path), "messages": len(self.messages), "bad_lines": self.bad_lines,
                "bad_examples": list(self.bad_examples), "duration_s": self.duration_s,
                "topics": {k.decode("utf-8", "replace"): v for k, v in sorted(self.topics.items())},
                "sessions": sessions, "rooms": per_room}
