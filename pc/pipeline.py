"""The PC's data path (docs/design.md 5.1): B's records in, one snapshot out.

    SUB on b_records  ─┐
    a recording (jsonl)┴─> feed_parts ─> RecordConverter ─> RoomState (one per room)
                               (records.py)      │            └ PostureClassifier, MotionClassifier
                               clock: ClockProbe │               per tracked person (pc/activity)
                               (ping over b_control)            │
                                                 │          EventDetector (one per room; this batch
                                                 │          judges prolonged_sit only)
                                                 ▼               │
                                              Timeline <─────────┘
                                       segments, time usage │
                                                            ▼
                                              HistoryStore (sessions, events, segments)

Input is anything that yields ZMQ messages: a SUB socket on ``b_records``,
or a recording -- ``scripts/replay_obs.py`` republishes one to a local PUB
address and ``run_file`` reads one directly -- so the whole path runs and is
tested without a board.  A control thread pings B for the clock offset and
polls its ``status`` (the A link, CPU and BPU load), both on ``b_control``.

Presence, the debounce of "nobody", unknown (no signal) and the pause of
every timer are ``RoomState``'s (design 3.2, 5.3).  Time is counted on the
clamped ``dt`` only; "how long since the last record" is the only thing read
from the PC's monotonic clock (design 6).

The snapshot (``Pipeline.snapshot()``) is a plain JSON-able dict built under
one lock, safe to read from the UI thread while records flow::

    t, mono                 PC clocks at the snapshot (wall, monotonic)
    running, live           threads started; live is True for a socket, False for a recording
    session                 B's session id, or None before the first record
    session_started_at      PC wall time of the session's first record
    clock                   off_bp (None: never measured, never 0), rtt_s, age_s, probes, failures
    rooms.<room>            occupancy present | hold | empty | unknown; state present | empty |
                            unknown (hold shown as present); unclocked; since_record_s; t;
                            persons[]: id, posture, posture_conf, motion, motion_conf, location,
                            box, kps, held, sit_s, sit_break_s, sit_alert; dwell_s
    sit_alerts[]            the prolonged-sit reminders on now: room, person_id, t_fired,
                            sit_s_at_fire, sit_s, min_s
    usage                   sit_s, stand_s, other_s, unknown_s, person_s, dwell_s{room}
    link                    counts of obs / thumbs / crops, decode_errors, unknown_version,
                            unknown_topic, processing_errors, last_error, gpu_frame_dropped;
                            rooms.<room>: records, fps, dropped, a_dropped, b_ms_p50, e2e_p50_s
    b                       B's latest status reply (design 3.4) with age_s, or None
    events[]                the latest events (prolonged_sit in this batch)
    config                  every config key in force (activity thresholds, clock.*, link.*)

Records of the ``gpu_frame`` route are dropped and counted (``gpu_frame_dropped``):
without ``pc/gpu_producer.py`` (not in this batch) their persons are
placeholders (design 4.6).  ``gpu`` records pass with 17 invisible keypoints
per person, so the posture reads unknown and nothing is judged.

Run ``python -m pc.pipeline --help`` for the command line.
"""

from __future__ import annotations

import argparse
import json
import logging
import statistics
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterator, Mapping

import zmq

from common.config import setting
from common.protocol import (CaptureRequest, ObsRecord, PingRequest, SetAModeRequest, SetConfigRequest,
                             SetRateLimitRequest, StatusRequest, UnsupportedVersion, decode_crop,
                             decode_ctrl_reply, decode_obs_message, decode_thumb, encode_ctrl_request)
from pc.activity import DEFAULT_KEYS
from pc.activity.config import from_keys, to_keys
from pc.activity.events import EVENT_TYPES, PROLONGED_SIT, Event, EventDetector, event_from_keys
from pc.activity.location import load_zones
from pc.activity.motion import motion_from_keys
from pc.activity.posture import posture_from_keys
from pc.activity.room import UNKNOWN as ROOM_UNKNOWN, RoomState, room_from_keys
from pc.history import HistoryStore
from pc.records import (ROOMS, ClockProbe, PingSample, Record, RecordConverter, Recording,
                        clock_from_keys, clock_keys, estimate_offset)
from pc.timeline import Timeline

logger = logging.getLogger(__name__)

# The PC's monotonic clock for receive times, watchdogs and schedules.  perf_counter,
# not time.monotonic: on Windows (Python 3.12) monotonic ticks every 15.6 ms, so records
# 4 ms apart shared one receive time (measured: ZeroDivisionError on the rate estimate);
# perf_counter is the 100 ns counter there and monotonic everywhere.  One clock for the
# whole pipeline: RoomState's rx, ClockProbe's schedule and the status age all read it.
mono = time.perf_counter

ROOT = Path(__file__).resolve().parents[1]
TOPICS = ("obs", "thumb", "crop")
B_MS_STAGES = ("dec", "pipe", "body", "post", "total")
STATE_LABEL = {"present": "present", "hold": "present", "empty": "empty", "unknown": "unknown"}


# ------------------------------------------------------------------ config --

@dataclass(frozen=True)
class PipelineConfig:
    """``link.*`` and ``history.*`` keys of the pipeline itself (the activity,
    event and clock keys are the other modules').  All values are this
    implementation's; the basis is noted."""

    stat_window_s: float = 10.0           # link.window_s: window of the PC's rate and delay statistics
                                           # (= B's stat_window_s, design 3.4)
    status_every_s: float = 2.0           # link.status_every_s: poll B's status this often (0: never)
    tick_s: float = 0.25                  # link.tick_s: how often the subscriber loop looks for a room
                                           # that fell silent; must be well under offline_s (3 s)
    history_flush_s: float = 30.0         # history.flush_s: write closed segments and events this
                                           # often before the end (0: only when the session ends)

    def __post_init__(self) -> None:
        for name in ("stat_window_s", "tick_s"):
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be > 0")
        for name in ("status_every_s", "history_flush_s"):
            if getattr(self, name) < 0:
                raise ValueError(f"{name} must be >= 0")


CONFIG_KEYS = {
    "stat_window_s": "link.window_s",
    "status_every_s": "link.status_every_s",
    "tick_s": "link.tick_s",
    "history_flush_s": "history.flush_s",
}


def pipeline_keys(cfg: PipelineConfig | None = None) -> dict:
    """{link.* / history.*: value} of `cfg` (default: the defaults)."""
    return {CONFIG_KEYS[k]: v for k, v in to_keys(cfg or PipelineConfig()).items()}


def pipeline_from_keys(mapping) -> PipelineConfig:
    return from_keys(PipelineConfig, mapping, CONFIG_KEYS)


PIPELINE_KEYS = {**DEFAULT_KEYS, **clock_keys(), **pipeline_keys()}
"""Every key ``Pipeline`` reads: the activity modules' thresholds (design 5.2,
5.3), ``clock.*`` (design 6) and ``link.*`` / ``history.*``."""


def merge_config(*mappings) -> dict:
    """Defaults overlaid with the given mappings; a key no module reads is a
    ValueError (a misspelled threshold must not be silently ignored)."""
    out = dict(PIPELINE_KEYS)
    for m in mappings:
        for k, v in (m or {}).items():
            if k not in out:
                raise ValueError(f"unknown config key {k!r}; known: {sorted(out)}")
            out[k] = v
    return out


def parse_key_values(pairs) -> dict:
    """["sit.min_s=60", "clock.probe_every_s=20"] -> {"sit.min_s": 60, ...} (numbers
    and true/false are converted, the rest stays text)."""
    out = {}
    for p in pairs or ():
        key, sep, text = p.partition("=")
        if not sep or not key:
            raise ValueError(f"expected KEY=VALUE, got {p!r}")
        text = text.strip()
        if text.lower() in ("true", "false"):
            value = text.lower() == "true"
        else:
            try:
                value = int(text)
            except ValueError:
                try:
                    value = float(text)
                except ValueError:
                    value = text
        out[key.strip()] = value
    return out


# ------------------------------------------------------------- link stats --

def _p50(values) -> float | None:
    vals = [v for v in values if v is not None]
    return statistics.median(vals) if vals else None


class RoomLink:
    """One room's link statistics, over a sliding window on the receive clock:
    record rate, records lost by ``seq`` (design 3.2), B's stage times
    (``b_ms``) and the end-to-end delay.  Not thread-safe: the pipeline locks."""

    def __init__(self, window_s: float, maxlen: int = 4096) -> None:
        self.window_s = float(window_s)
        self._rx: deque = deque(maxlen=maxlen)
        self._b_ms: deque = deque(maxlen=maxlen)
        self._e2e: deque = deque(maxlen=maxlen)
        self.reset()

    def reset(self) -> None:
        """A new B session: the counters and the window start over (design 6)."""
        self._rx.clear()
        self._b_ms.clear()
        self._e2e.clear()
        self.records = 0               # records received in this session
        self.empty = 0                 # ... of which explicit "nobody seen" records
        self.no_kps = 0                # ... persons without keypoints (the gpu routes)
        self.refused = 0               # records refused (gpu_frame), see on_record
        self.dropped = 0               # seq numbers skipped: records B sent that never came
        self.a_dropped = 0             # a_seq numbers skipped (room1): A's frames B made no record
                                       # of -- lost, or left out because B keeps only the latest
                                       # frame (design 4.1).  Not a loss count unless A sends no
                                       # faster than B records (measured on data/obs_smoke: 101
                                       # and 416 in 20 s of real recordings, with no real loss)
        self.seq: int | None = None
        self.a_seq: int | None = None
        self.producer: str | None = None
        self.last_rx: float | None = None

    def on_record(self, rec: Record, counted: bool = True) -> None:
        """``counted`` False: a record the pipeline refuses (gpu_frame until
        gpu_producer exists).  Its seq still counts, or the next accepted one
        would look like a long loss."""
        if counted:
            self.records += 1
            self.empty += not rec.persons
            self.no_kps += sum(not p.had_kps for p in rec.persons)
            self._rx.append(rec.rx)
            self._b_ms.append((rec.rx, rec.b_ms))
            if not rec.unclocked:
                self._e2e.append((rec.rx, rec.rx_wall - rec.t))
        else:
            self.refused += 1
        self.producer = rec.producer
        self.last_rx = rec.rx
        if self.seq is not None and rec.seq > self.seq + 1:
            self.dropped += rec.seq - self.seq - 1
        self.seq = rec.seq
        if rec.a_seq is not None:
            if self.a_seq is not None and rec.a_seq > self.a_seq + 1:
                self.a_dropped += rec.a_seq - self.a_seq - 1
            self.a_seq = rec.a_seq

    def _prune(self, now: float) -> None:
        lo = now - self.window_s
        while self._rx and self._rx[0] < lo:
            self._rx.popleft()
        for dq in (self._b_ms, self._e2e):
            while dq and dq[0][0] < lo:
                dq.popleft()

    def snapshot(self, now: float) -> dict:
        """Statistics as of `now` (same clock as the records' rx)."""
        self._prune(now)
        n = len(self._rx)
        span = self._rx[-1] - self._rx[0] if n >= 2 else 0.0
        if n == 0:
            fps = 0.0                  # nothing inside the window: the room is not sending
        elif span <= 0.0:
            fps = None                 # too few distinct instants: no rate yet
        else:
            fps = (n - 1) / span       # records per second over the span they cover
        e2e = _p50(d for _, d in self._e2e)
        extra = sorted({k for _, ms in self._b_ms for k in ms} - set(B_MS_STAGES))
        return {"records": self.records, "empty": self.empty, "no_kps": self.no_kps,
                "refused": self.refused,
                "dropped": self.dropped, "a_dropped": self.a_dropped, "seq": self.seq,
                "a_seq": self.a_seq, "producer": self.producer,
                "fps": None if fps is None else round(fps, 3), "window_records": n,
                "b_ms_p50": {k: _p50(ms.get(k) for _, ms in self._b_ms)
                             for k in B_MS_STAGES + tuple(extra)},
                "e2e_p50_s": None if e2e is None else round(e2e, 6),
                "since_record_s": None if self.last_rx is None else max(0.0, now - self.last_rx)}


# ---------------------------------------------------------- control channel --

_CMD_OF = {PingRequest: "ping", StatusRequest: "status", SetConfigRequest: "set_config",
           SetAModeRequest: "set_a_mode", SetRateLimitRequest: "set_rate_limit", CaptureRequest: "capture"}


class ControlError(RuntimeError):
    """B answered with an error, or something that is not the expected reply."""


class ControlClient:
    """PC -> B control channel (design 3.4): JSON requests over REQ.

    One REQ socket per request.  A REQ socket that timed out waiting for a
    reply is stuck in its send/receive alternation, so the simplest sound rule
    is to throw it away: a request opens a socket, sends, waits at most
    ``timeout_s`` for the reply, closes.  At a few requests a second that costs
    nothing, and a dead B never wedges the client.

    ``request`` raises TimeoutError when B does not answer in time and
    ControlError when it answers an error; a malformed reply is a ValueError
    (common.protocol.ProtocolError).
    """

    def __init__(self, endpoint: str, timeout_s: float = 1.0, ctx: zmq.Context | None = None) -> None:
        self.endpoint = str(endpoint)
        self.timeout_s = float(timeout_s)
        self._ctx = ctx if ctx is not None else zmq.Context.instance()
        self.sent = 0
        self.timeouts = 0

    def request(self, req, timeout_s: float | None = None):
        cmd = _CMD_OF[type(req)]
        timeout_s = self.timeout_s if timeout_s is None else float(timeout_s)
        if timeout_s <= 0:
            raise ValueError("timeout_s must be > 0")
        ms = max(1, int(round(timeout_s * 1000)))
        s = self._ctx.socket(zmq.REQ)
        s.setsockopt(zmq.LINGER, 0)
        s.setsockopt(zmq.SNDTIMEO, ms)
        s.setsockopt(zmq.RCVTIMEO, ms)
        s.connect(self.endpoint)
        self.sent += 1
        try:
            s.send(encode_ctrl_request(req))
            try:
                raw = s.recv()
            except zmq.ZMQError as e:
                if e.errno == zmq.EAGAIN:
                    self.timeouts += 1
                    raise TimeoutError(f"{self.endpoint}: no reply to {cmd} within {timeout_s} s") from None
                raise
        finally:
            s.close(linger=0)
        return decode_ctrl_reply(raw, cmd)

    def ping(self, timeout_s: float | None = None) -> tuple[float, float, float]:
        """(t0, t3, t_reply): PC wall clock at send and at receive, B's at reply."""
        t0 = time.time()
        rep = self.request(PingRequest(t0=t0), timeout_s)
        t3 = time.time()
        if not hasattr(rep, "t_reply"):
            raise ControlError(f"ping answered with an error: {getattr(rep, 'error', rep)!r}")
        return t0, t3, rep.t_reply

    def status(self, timeout_s: float | None = None):
        rep = self.request(StatusRequest(), timeout_s)
        if not hasattr(rep, "status"):
            raise ControlError(f"status answered with an error: {getattr(rep, 'error', rep)!r}")
        return rep.status


def open_subscription(ctx: zmq.Context, endpoint: str, topics=TOPICS):
    """A SUB socket on `endpoint`, subscribed to `topics`, connecting.  A PUB
    drops what it sends before the subscription reaches it (the slow joiner),
    so the caller opens this ahead of time -- ``Pipeline.start`` does it in the
    calling thread, before it returns."""
    sub = ctx.socket(zmq.SUB)
    sub.setsockopt(zmq.LINGER, 0)
    for t in topics:
        sub.setsockopt_string(zmq.SUBSCRIBE, t)
    sub.connect(endpoint)
    return sub


def poll_messages(sub: zmq.Socket, stop: threading.Event | None = None,
                  poll_s: float = 0.25) -> Iterator[list[bytes] | None]:
    """Yield every message of an open subscription, and None whenever `poll_s`
    passes without one (the caller's chance to tick).  Ends when `stop` is
    set; the socket stays open."""
    poller = zmq.Poller()
    poller.register(sub, zmq.POLLIN)
    while stop is None or not stop.is_set():
        if dict(poller.poll(timeout=poll_s * 1000)):
            yield sub.recv_multipart()
        else:
            yield None


def zmq_messages(ctx: zmq.Context, endpoint: str, topics=TOPICS,
                 stop: threading.Event | None = None, poll_s: float = 0.25) -> Iterator[list[bytes] | None]:
    """open_subscription + poll_messages, closing the socket at the end."""
    sub = open_subscription(ctx, endpoint, topics)
    try:
        yield from poll_messages(sub, stop, poll_s)
    finally:
        sub.close(linger=0)


# ------------------------------------------------------------------ history --

@dataclass
class StoredEvent:
    """An event on its way to the history: when it ended (None while it goes
    on), for a prolonged sit when the person stood up, the sit it belongs to
    and the DB row."""

    event: Event
    serial: int | None = None
    t_end: float | None = None
    break_t: float | None = None
    row: int | None = None
    synced: bool = False          # the row's t_end is up to date


@dataclass
class _SessionLog:
    """What the history will hold for the current B session."""
    session_b: str
    started_at: float
    row: int | None = None
    n_segments: int = 0
    events: list = field(default_factory=list)
    done: bool = False


# ------------------------------------------------------------------ pipeline --

class Pipeline:
    """Feed it records, read ``snapshot()``.  See the module docstring.

    ``config``: a flat {key: value} mapping (``PIPELINE_KEYS``); ``zones``:
    {room: [Zone, ...]} (design 5.4; none calibrated by default);
    ``clock_offset``: an off_bp already known (a recording analysed offline);
    by default it is measured.  ``history``: a HistoryStore to write to.
    ``enabled_events``: the event types judged -- prolonged_sit only.
    """

    def __init__(self, config: Mapping | None = None, *, zones: Mapping | None = None,
                 clock_offset: float | None = None, enabled_events=(PROLONGED_SIT,),
                 history: HistoryStore | None = None) -> None:
        bad = set(enabled_events) - set(EVENT_TYPES)
        if bad:
            raise ValueError(f"unknown event types {sorted(bad)}; known: {EVENT_TYPES}")
        self._cfg = merge_config(config)
        self._cfg["sit.rooms"] = event_from_keys(self._cfg).sit_rooms      # room names, whatever form they came in
        self._pcfg = pipeline_from_keys(self._cfg)
        self._clock = ClockProbe(clock_from_keys(self._cfg), clock_offset)
        self._converter = RecordConverter(self._clock)
        self._zones: dict[str, tuple] = {room: tuple(z or ()) for room, z in (zones or {}).items()}
        self._rooms: dict[str, RoomState] = {}
        self._detectors: dict[str, EventDetector] = {}
        for room in ROOMS:
            st = RoomState(room, zones=self._zones.get(room, ()), cfg=room_from_keys(self._cfg),
                           posture_cfg=posture_from_keys(self._cfg), motion_cfg=motion_from_keys(self._cfg))
            self._rooms[room] = st
            self._detectors[room] = EventDetector(event_from_keys(self._cfg), room_cfg=st.cfg)
        self._timeline = Timeline(offline_s=self._rooms[ROOMS[0]].cfg.offline_s)
        self._link = {room: RoomLink(self._pcfg.stat_window_s) for room in ROOMS}
        self._enabled = tuple(enabled_events)
        self._history = history
        self._log: _SessionLog | None = None
        self._recent: deque = deque(maxlen=100)
        self._open_sit: dict[tuple[str, int], StoredEvent] = {}
        self._gen: dict[str, int] = {room: st.snapshot().generation for room, st in self._rooms.items()}
        self._room_t: dict[str, float] = {}
        self._unclocked: dict[str, bool] = {}
        self._counts: dict[str, int] = {}
        self._last_error: str | None = None
        self._thumbs: dict[str, tuple] = {}
        self._crops: dict[str, tuple] = {}
        self._b_status: tuple | None = None          # (monotonic time, status dict)
        self._lock = threading.RLock()
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []
        self._ctx: zmq.Context | None = None
        self._sub: zmq.Socket | None = None
        self._sub_thread: threading.Thread | None = None
        self._control: ControlClient | None = None
        self._live = False
        self._now: tuple[float, float] | None = None
        self._running = False
        self._last_wall: float | None = None
        self.error: Exception | None = None         # what killed the subscriber thread, if it died

    # ------------------------------------------------------------- time --

    def _stamp(self, rx, wall) -> tuple[float, float]:
        """(monotonic, wall) for this call: given, live now, or -- for a
        recording that is not running live -- the last message's."""
        if rx is None and wall is None:
            if not self._live and self._now is not None:
                return self._now
            return mono(), time.time()
        if rx is None or wall is None:
            raise ValueError("give both clocks (rx monotonic, wall) or neither")
        return float(rx), float(wall)

    def _count(self, key: str, error: str | None = None) -> None:
        """Count a refused input.  Its first occurrence is logged as a warning,
        the rest at debug (a dead B would otherwise log every poll); the count
        and the latest text are in the snapshot."""
        first = key not in self._counts
        self._counts[key] = self._counts.get(key, 0) + 1
        if error is not None:
            self._last_error = error[:300]
            logger.log(logging.WARNING if first else logging.DEBUG, "%s: %s", key, error)

    # ------------------------------------------------------------ input --

    def feed_parts(self, parts, rx=None, wall=None) -> Record | None:
        """One message as recv_multipart gave it: [topic, ...].  Returns the
        record for an obs, None for anything else (counted, see snapshot)."""
        rx, wall = self._stamp(rx, wall)
        try:
            topic = bytes(parts[0]).decode("utf-8", "replace")
        except (TypeError, ValueError, IndexError):
            self._count("unknown_topic", f"message without a topic part: {type(parts).__name__}")
            return None
        if topic == "obs":
            try:
                obs = decode_obs_message(parts)
            except UnsupportedVersion as e:
                self._count("unknown_version", f"obs v={e.version}")
                return None
            except ValueError as e:
                self._count("decode_errors", f"obs: {e}")
                return None
            return self.feed_record(obs, rx, wall)
        if topic == "thumb":
            try:
                hdr, jpeg = decode_thumb(parts)
            except ValueError as e:
                self._count("decode_errors", f"thumb: {e}")
                return None
            with self._lock:
                self._thumbs[hdr.room] = (hdr.to_json(), jpeg)
            self._count("thumbs")
            return None
        if topic == "crop":
            try:
                hdr, jpeg = decode_crop(parts)
            except ValueError as e:
                self._count("decode_errors", f"crop: {e}")
                return None
            with self._lock:
                self._crops[hdr.room] = (hdr.to_json(), jpeg)
            self._count("crops")
            return None
        self._count("unknown_topic", f"topic {topic!r}")
        return None

    def feed_record(self, obs, rx=None, wall=None) -> Record | None:
        """One decoded ObsRecord with its receive time (both PC clocks; none =
        now).  Drives the room, the timeline and the events under the lock.
        Refused input is counted, never raised: one bad record must not stop
        the thread."""
        rx, wall = self._stamp(rx, wall)
        with self._lock:
            self._now = (rx, wall)
            try:
                if not isinstance(obs, ObsRecord):
                    raise ValueError(f"expected an ObsRecord, got {type(obs).__name__}")
                if obs.producer == "gpu_frame":
                    # placeholders until pc/gpu_producer exists (design 4.6): not "nobody" either
                    self._count("gpu_frame_dropped")
                    self._link[obs.room].on_record(self._converter.convert(obs, rx, wall),
                                                   counted=False)
                    return None
                rec = self._converter.convert(obs, rx, wall)
                if rec.new_session:
                    self._open_session(rec)
                room = rec.room
                self._room_t[room] = rec.t
                self._unclocked[room] = rec.unclocked
                self._last_wall = rec.rx_wall
                # records B sent that never came (a gap in seq): nobody looked at the frames between
                lost = self._link[room].seq is not None and rec.seq > self._link[room].seq + 1
                snap = self._rooms[room].update(rec.t, rec.persons, rx=rec.rx, frame_h=rec.h, lost=lost)
                self._after(snap)
                self._link[room].on_record(rec)
                self.tick(rx, wall)              # a silent room is re-judged at this instant
            except Exception as e:              # one bad record must not stop the thread
                self._count("processing_errors", f"{type(e).__name__}: {e}")
                logger.exception("record not processed")
                return None
            return rec

    def _open_session(self, rec: Record) -> None:
        """The first record of a B session: everything of the previous one is
        cleared -- tracking, loss statistics, previous t_cap, every timer
        (design 6) -- and the history gets a new row (design 5.5)."""
        last_t = max(self._room_t.values(), default=None)
        self._flush_history(final=True, ended_at=self._last_wall)
        for room in ROOMS:
            self._rooms[room].reset()
            self._detectors[room].reset()
            self._link[room].reset()
            self._gen[room] = self._rooms[room].snapshot().generation
        self._room_t.clear()
        self._unclocked.clear()
        self._timeline.reset()
        self._recent.clear()
        self._close_sits(None, last_t)
        self._log = _SessionLog(rec.session, rec.rx_wall)
        logger.info("B session %s began (previous %s)", rec.session, rec.previous_session)

    def _after(self, snap) -> None:
        """After RoomState.update: generation, timeline, events, sit bookkeeping."""
        room = snap.room
        if self._gen.get(room) != snap.generation:   # the room forgot everything (unknown too long)
            self._gen[room] = snap.generation
            self._detectors[room].reset()
            self._timeline.close_room(room)
            self._close_sits(room, self._room_t.get(room))
        self._timeline.update(snap)
        det = self._detectors[room]
        for e in det.update(snap):
            if e.type not in self._enabled:
                continue
            se = StoredEvent(e)
            if e.type == PROLONGED_SIT:
                prog = det.sit_progress(room, e.person_id)
                se.serial = None if prog is None else prog.serial
                self._open_sit[(room, e.person_id)] = se
            self._recent.append(se)
            if self._log is not None:
                self._log.events.append(se)
        self._track_sits(snap)

    def _track_sits(self, snap) -> None:
        """End the prolonged-sit events whose sit is over (design 5.3): the
        person stood longer than sit.break_s, or is gone."""
        room, det = snap.room, self._detectors[snap.room]
        for key, se in list(self._open_sit.items()):
            if key[0] != room:
                continue
            prog = det.sit_progress(room, key[1])
            if prog is None or prog.serial != se.serial:
                end = se.break_t
                if end is None:
                    end = snap.last_person_t if snap.last_person_t is not None else snap.t
            elif not prog.active:
                end = se.break_t if se.break_t is not None else snap.t
            else:
                se.break_t = None if prog.break_s is None else (se.break_t if se.break_t is not None else snap.t)
                continue
            self._end_stored(se, end)
            del self._open_sit[key]

    def _end_stored(self, se: StoredEvent, t_end: float | None) -> None:
        """The event is over: remember when, and that the DB row is behind."""
        se.t_end = t_end
        se.synced = False

    def _close_sits(self, room: str | None, t_end: float | None) -> None:
        for key in list(self._open_sit):
            if room is None or key[0] == room:
                se = self._open_sit.pop(key)
                self._end_stored(se, se.break_t if se.break_t is not None else t_end)

    def tick(self, now=None, wall=None) -> None:
        """Watchdog pass: a room silent for offline_s is unknown and its open
        segments end there; silent for unknown_reset_s, it forgets everything."""
        rx, wall = self._stamp(now, wall)
        with self._lock:
            self._now = (rx, wall)
            for room, state in self._rooms.items():
                snap = state.snapshot(now=rx)
                if self._gen.get(room) != snap.generation:
                    self._gen[room] = snap.generation
                    self._detectors[room].reset()
                    self._timeline.close_room(room)
                    self._close_sits(room, self._room_t.get(room))
                elif snap.occupancy == ROOM_UNKNOWN:
                    self._timeline.close_room(room)

    # ------------------------------------------------------------ output --

    def snapshot(self, now=None, wall=None) -> dict:
        """The thread-safe state for the dashboard (layout: module docstring)."""
        rx, wall = self._stamp(now, wall)
        with self._lock:
            self.tick(rx, wall)
            return self._build(rx, wall)

    def _event_dict(self, se: StoredEvent) -> dict:
        e = se.event
        return {"type": e.type, "room": e.room, "person_id": e.person_id, "t": e.t, "t_start": e.t_start,
                "t_end": se.t_end, "confidence": e.confidence, "data": dict(e.data)}

    def _build(self, rx: float, wall: float) -> dict:
        sit_min = self._detectors[ROOMS[0]].cfg.sit_min_s
        rooms, alerts, links = {}, [], {}
        usage = self._timeline.stats()
        for room in ROOMS:
            state, det = self._rooms[room], self._detectors[room]
            snap = state.snapshot(now=rx)
            links[room] = link = self._link[room].snapshot(rx)
            persons = []
            for p in snap.persons:
                prog = det.sit_progress(room, p.id)
                alert = None
                if prog is not None and prog.active and prog.fired_t is not None:
                    alert = {"room": room, "person_id": p.id, "t_fired": prog.fired_t,
                             "sit_s_at_fire": prog.fired_sit_s, "sit_s": prog.sit_s, "min_s": sit_min}
                    alerts.append(alert)
                persons.append({
                    "id": p.id, "posture": p.posture, "posture_conf": p.posture_conf, "posture_raw": p.posture_raw,
                    "motion": p.motion, "motion_conf": p.motion_conf, "location": p.location,
                    "box": list(p.box), "kps": [[float(x), float(y), float(c)] for x, y, c in p.kps],
                    "held": p.held, "first_seen_t": p.first_seen_t, "last_seen_t": p.last_seen_t,
                    "sit_s": 0.0 if prog is None else prog.sit_s,
                    "sit_break_s": None if prog is None else prog.break_s, "sit_alert": alert})
            rooms[room] = {
                "occupancy": snap.occupancy, "state": STATE_LABEL[snap.occupancy],
                "unclocked": self._unclocked.get(room, self._clock.off_bp is None), "t": snap.t,
                "since_record_s": link["since_record_s"],
                "unknown_for_s": snap.unknown_for_s, "multi_person": snap.multi_person,
                "has_rest_zone": snap.has_rest_zone, "persons": persons,
                "dwell_s": usage["dwell_s"].get(room, 0.0)}
        b = None
        if self._b_status is not None:
            b = {**self._b_status[1], "age_s": max(0.0, rx - self._b_status[0]),
                 "errors": self._counts.get("b_status_errors", 0)}
        return {
            "t": wall, "mono": rx, "running": self._running, "live": self._live,
            "session": None if self._log is None else self._log.session_b,
            "session_started_at": None if self._log is None else self._log.started_at,
            "clock": self._clock.snapshot(rx),
            "rooms": rooms, "sit_alerts": alerts, "usage": usage,
            "link": {"obs": sum(l.records for l in self._link.values()),
                     "thumbs": self._counts.get("thumbs", 0), "crops": self._counts.get("crops", 0),
                     "decode_errors": self._counts.get("decode_errors", 0),
                     "unknown_version": self._counts.get("unknown_version", 0),
                     "unknown_topic": self._counts.get("unknown_topic", 0),
                     "processing_errors": self._counts.get("processing_errors", 0),
                     "control_errors": self._counts.get("control_errors", 0),
                     "b_status_errors": self._counts.get("b_status_errors", 0),
                     "clock_probe_failures": self._counts.get("clock_probe_failures", 0),
                     "gpu_frame_dropped": self._counts.get("gpu_frame_dropped", 0),
                     "last_error": self._last_error,
                     "rooms": links},
            "b": b,
            "events": [self._event_dict(se) for se in self._recent],
            "config": dict(self._cfg)}

    def latest_thumb(self, room: str) -> tuple[dict, bytes] | None:
        """The room's latest thumbnail: (header dict, JPEG), or None."""
        with self._lock:
            return self._thumbs.get(room)

    def latest_crop(self, room: str) -> tuple[dict, bytes] | None:
        """The room's latest crop (fallback routes): (header dict, JPEG), or None."""
        with self._lock:
            return self._crops.get(room)

    # ----------------------------------------------------------- config --

    def set_config(self, mapping: Mapping) -> dict:
        """Change thresholds while running (``sit.min_s`` from the dashboard):
        every module picks the new values up at once, nobody is forgotten.
        Returns the keys in force."""
        new = merge_config(self._cfg, mapping)
        pcfg, ccfg = pipeline_from_keys(new), clock_from_keys(new)
        rooms = {room: (room_from_keys(new), posture_from_keys(new), motion_from_keys(new)) for room in ROOMS}
        ecfg = event_from_keys(new)
        new["sit.rooms"] = ecfg.sit_rooms                            # room names, whatever form they came in
        with self._lock:
            self._cfg, self._pcfg = new, pcfg
            self._clock.cfg = ccfg
            self._converter.max_dt_s = ccfg.max_dt_s
            for room, state in self._rooms.items():
                rc, pc, mc = rooms[room]
                state.reconfigure(rc, pc, mc)
                det = self._detectors[room]
                det.cfg, det.unknown_reset_s = ecfg, rc.unknown_reset_s
                self._link[room].window_s = pcfg.stat_window_s
            self._timeline.offline_s = rooms[ROOMS[0]][0].offline_s
        return dict(self._cfg)

    def set_zones(self, room: str, zones) -> None:
        """(Re)load a room's calibrated zones (design 5.4); applies at once."""
        if room not in self._rooms:
            raise ValueError(f"unknown room {room!r}, expected one of {ROOMS}")
        with self._lock:
            self._zones[room] = tuple(zones or ())
            self._rooms[room].set_zones(self._zones[room])

    def set_clock_offset(self, off_bp: float | None) -> None:
        """Adopt an offset measured elsewhere (None: back to "never measured")."""
        with self._lock:
            self._clock.off_bp = None if off_bp is None else float(off_bp)
            self._clock.measured_at = mono() if off_bp is not None else None

    # ----------------------------------------------------------- history --

    def _flush_history(self, final: bool, ended_at: float | None = None) -> None:
        """Write what is not yet in the DB: closed segments, new events, the
        end of events that ended.  ``final`` closes the session row."""
        store, log = self._history, self._log
        if store is None or log is None or log.done:
            return
        if final:
            self._timeline.close_all()
            self._close_sits(None, max(self._room_t.values(), default=None))
        segs = self._timeline.segments
        if log.row is None:
            log.row = store.open_session(log.session_b, log.started_at)
        new = segs[log.n_segments:]
        if new:
            store.add_segments(log.row, [s.row() for s in new])
            log.n_segments = len(segs)
        pending = [se for se in log.events if se.row is None]
        if pending:
            ids = store.add_events(log.row, [self._event_row(se) for se in pending])
            for se, row in zip(pending, ids):
                se.row, se.synced = row, se.t_end is None
        for se in log.events:
            if se.row is not None and not se.synced:
                if se.t_end is not None:
                    t_end = se.t_end
                elif final:
                    t_end = ended_at           # still going on when the session ended
                else:
                    continue
                store.end_event(se.row, t_end)
                se.synced = True
        if final:
            store.end_session(log.row, ended_at)
            log.done = True

    @staticmethod
    def _event_row(se: StoredEvent) -> dict:
        e = se.event
        return {"type": e.type, "room": e.room, "person_id": e.person_id, "t_start": e.t_start,
                "t_end": se.t_end, "confidence": e.confidence, "data": dict(e.data)}

    # ------------------------------------------------------------- running --

    def run_file(self, path, stop: threading.Event | None = None) -> int:
        """A recording (jsonl), as fast as it parses, on its own receive times.
        Returns the number of obs records processed."""
        self._live = False
        rec = Recording(path)
        if not rec.messages:
            return 0
        rx0 = rec.messages[0][1]
        n = 0
        for parts, wall in rec.messages:
            if stop is not None and stop.is_set():
                break
            if self.feed_parts(parts, rx=wall - rx0, wall=wall) is not None:
                n += 1
        return n

    def run_zmq(self, endpoint: str, topics=TOPICS) -> None:
        """Subscribe to `endpoint` until ``stop()``; blocking (run it in a
        thread via ``start``)."""
        self._live = True
        if self._sub is None:
            self._ctx = self._ctx if self._ctx is not None else zmq.Context.instance()
            self._sub = open_subscription(self._ctx, endpoint, topics)
        for parts in poll_messages(self._sub, self._stop, self._pcfg.tick_s):
            if parts is None:
                self.tick()
            else:
                self.feed_parts(parts)

    def _run_subscriber(self, endpoint: str, topics) -> None:
        try:
            self.run_zmq(endpoint, topics)
        except Exception as e:                  # the socket died: say so in the snapshot
            self.error = e
            self._count("processing_errors", f"subscriber: {type(e).__name__}: {e}")
            logger.exception("subscriber thread stopped")

    def start(self, endpoint: str, control: str | None = None, topics=TOPICS) -> None:
        """Subscriber thread on `endpoint` (B's records) and, with `control`
        (B's control channel), the thread that measures the clock and polls
        the status.  The subscription is opened here, before this returns, so
        a publisher that starts right after is not ahead of it."""
        with self._lock:
            if self._running:
                raise RuntimeError("pipeline already running")
            self._stop.clear()
            self.error = None
            self._ctx = zmq.Context.instance()
            self._sub = open_subscription(self._ctx, endpoint, topics)
            self._running = True
            sub = threading.Thread(target=self._run_subscriber, args=(endpoint, topics),
                                   name="obs-subscriber", daemon=True)
            self._threads.append(sub)
            self._sub_thread = sub
            if control:
                self._control = ControlClient(control, self._clock.cfg.timeout_s, self._ctx)
                ctl = threading.Thread(target=self._control_loop, name="b-control", daemon=True)
                self._threads.append(ctl)
            for t in self._threads:
                t.start()

    def stop(self, timeout: float = 5.0) -> None:
        """End the threads (the history is written by ``close``)."""
        self._stop.set()
        for t in self._threads:
            if t.ident is not None:          # started; start() may have failed before starting them all
                t.join(timeout)
        self._threads.clear()
        self._running = False
        alive = self._sub_thread is not None and self._sub_thread.is_alive()
        self._sub_thread = None
        if self._sub is not None and not alive:
            self._sub.close(linger=0)           # only once nobody polls it
            self._sub = None

    def close(self) -> None:
        """Stop if running, then write the history.  Idempotent."""
        self.stop()
        with self._lock:
            self._flush_history(final=True,
                                ended_at=time.time() if self._live else self._last_wall)

    def __enter__(self) -> Pipeline:
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    @property
    def running(self) -> bool:
        return self._running

    # ---------------------------------------------------- control thread --

    def _control_loop(self) -> None:
        client = self._control
        status_at = 0.0 if self._pcfg.status_every_s > 0 else float("inf")
        flush_at = float("inf")
        if self._pcfg.history_flush_s > 0 and self._history is not None:
            flush_at = mono() + self._pcfg.history_flush_s
        while not self._stop.is_set():
            try:
                with self._lock:
                    due = self._clock.due(mono())
                if due:
                    self._probe_clock(client)              # takes up to pings x timeout_s
                # the clock is read again after each step: a probe takes long enough
                # that the time taken at the top of the loop is history
                if self._pcfg.status_every_s > 0 and mono() >= status_at:
                    self._poll_status(client)
                    status_at = mono() + self._pcfg.status_every_s
                if mono() >= flush_at:
                    with self._lock:
                        self._flush_history(final=False)
                    flush_at = mono() + self._pcfg.history_flush_s
            except Exception as e:
                self._count("control_errors", f"{type(e).__name__}: {e}")
                logger.exception("control thread")
            with self._lock:
                next_probe = self._clock.next_at
            wake = min(next_probe, status_at, flush_at) - mono()
            self._stop.wait(max(0.02, min(wake, 1.0)))

    def _probe_clock(self, client: ControlClient) -> bool:
        """One probe (design 6): ``clock.pings`` pings, the fastest within
        ``clock.rtt_max_s`` gives off_bp; the step rule decides whether it
        replaces the offset in force.  True when an estimate came out."""
        cfg = self._clock.cfg
        samples, last = [], None
        for i in range(cfg.pings):
            try:
                samples.append(PingSample(*client.ping(cfg.timeout_s)))
            except (TimeoutError, ControlError, zmq.ZMQError, OSError, ValueError) as e:
                last = e
            if i + 1 < cfg.pings:
                time.sleep(0.01)
        est = estimate_offset(samples, cfg.rtt_max_s)
        with self._lock:
            changed = self._clock.apply(est, mono())
        if est is None:
            self._count("clock_probe_failures", f"no usable ping ({type(last).__name__ if last else 'no samples'})")
        else:
            logger.info("off_bp %+.4f s (rtt %.1f ms, %d/%d pings)%s", est.off_bp, est.rtt_s * 1000,
                        est.n_used, est.n_sent, "" if not changed else " adopted")
        return est is not None

    def _poll_status(self, client: ControlClient) -> None:
        try:
            st = client.status(self._clock.cfg.timeout_s)
        except (TimeoutError, ControlError, zmq.ZMQError, OSError, ValueError) as e:
            self._count("b_status_errors", f"status: {type(e).__name__}: {e}")
            return
        with self._lock:
            self._b_status = (mono(), st.to_json())


# -------------------------------------------------------------------- CLI --

def summarize(snap: dict) -> str:
    """One block of text for the console: a line per room, usage, link."""
    lines = []
    for room, r in snap["rooms"].items():
        who = ", ".join(
            f"#{p['id']} {p['posture']}/{p['motion']}/{p['location']}"
            + (f" sat {p['sit_s']:.0f}s" if p["sit_s"] else "") + ("*" if p["sit_alert"] else "")
            + (" (held)" if p["held"] else "") for p in r["persons"]) or "-"
        lines.append(f"{room}: {r['state']:8s}" + (" (unclocked)" if r["unclocked"] else "")
                     + f" t={r['t'] if r['t'] is None else round(r['t'], 2)}  [{who}]  dwell {r['dwell_s']:.0f}s")
    u = snap["usage"]
    lines.append(f"usage: sit {u['sit_s']:.0f}s stand {u['stand_s']:.0f}s other {u['other_s']:.0f}s "
                 f"unknown {u['unknown_s']:.0f}s")
    for room, l in snap["link"]["rooms"].items():
        p = l["b_ms_p50"]
        lines.append(f"{room} link: {l['records']} records, fps {l['fps']}, dropped {l['dropped']}"
                     + (f", a_dropped {l['a_dropped']}" if room == "room1" else "")
                     + f", b_ms p50 total {p['total']}, e2e p50 "
                       + ("-" if l["e2e_p50_s"] is None else f"{l['e2e_p50_s'] * 1000:.1f} ms"))
    if snap["sit_alerts"]:
        for a in snap["sit_alerts"]:
            lines.append(f"PROLONGED SIT {a['room']} #{a['person_id']}: sat {a['sit_s_at_fire']:.0f}s at "
                         f"{a['t_fired']:.1f}, now {a['sit_s']:.0f}s")
    c = snap["clock"]
    b = snap["b"]
    lines.append(f"clock: off_bp {c['off_bp']} (age {c['age_s']})  decode_errors "
                 f"{snap['link']['decode_errors']}  b status "
                 + ("none" if b is None else f"{b['age_s']:.1f} s old"))
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PC data path: B's records in, a snapshot out (design 5.1)")
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--file", help="read a recording (jsonl) instead of a socket: no board, no control channel")
    src.add_argument("--connect", help="B's records endpoint (default: config.local.json b_records)")
    ap.add_argument("--control",
                    help="B's control endpoint: the clock probe and the status poll. Default: config.local.json "
                         "b_control when --connect is not given; with an explicit --connect nothing is pinged "
                         "unless --control says so (a local replay must not reach the board)")
    ap.add_argument("--no-control", action="store_true", help="no control channel at all (no clock probe, no status)")
    ap.add_argument("--config", help="JSON file with config keys (activity thresholds, clock.*, link.*)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="one config key, e.g. --set sit.min_s=60 (repeatable)")
    ap.add_argument("--db", help="SQLite file for the history (default data/history.db when live; none with --file)")
    ap.add_argument("--zones", default=str(ROOT / "data" / "zones.json"), help="data/zones.json (design 5.4)")
    ap.add_argument("--offset", type=float,
                    help="off_bp already known, in seconds (only with --file, only if you measured it)")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after this many seconds (0: until Ctrl+C)")
    ap.add_argument("--print-every", type=float, default=0.0,
                    help="print the snapshot every N seconds (live) or every N seconds of the recording (--file)")
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")

    config = {}
    if args.config:
        config = json.loads(Path(args.config).read_text(encoding="utf-8"))
    config.update(parse_key_values(args.set))
    zones = {}
    if Path(args.zones).exists():
        try:
            zones = load_zones(args.zones)
        except ValueError as e:
            print(f"zones: {e}", file=sys.stderr)
            return 2
    if args.offset is not None and not args.file:
        print("--offset goes with --file only: live, the offset is measured", file=sys.stderr)
        return 2
    db = None
    if args.file:
        if args.db:
            db = HistoryStore(args.db)
    else:
        db = HistoryStore(args.db or ROOT / "data" / "history.db")
    try:
        pipe = Pipeline(config, zones=zones, clock_offset=args.offset, history=db)
    except ValueError as e:
        print(f"config: {e}", file=sys.stderr)
        if db is not None:
            db.close()
        return 2

    if args.file:
        with pipe:
            n = _run_file_printing(pipe, args.file, args.print_every)
            print(summarize(pipe.snapshot()))
        print(f"{n} obs records from {args.file}")
        return 0

    endpoint = args.connect or setting("b_records")
    if not endpoint:
        print("no --connect and no b_records in config.local.json", file=sys.stderr)
        return 2
    if args.no_control:
        control = None
    elif args.control:
        control = args.control
    elif args.connect is None:
        control = setting("b_control")       # records and control from one config: the real B
    else:
        control = None                       # an explicit endpoint (a replay): no board is pinged unasked
    with pipe:
        pipe.start(endpoint, control)
        start = mono()
        last_print = mono()
        try:
            while not args.duration or mono() - start < args.duration:
                time.sleep(0.2)
                if pipe.error is not None:
                    print(f"subscriber stopped: {pipe.error!r}", file=sys.stderr)
                    break
                if args.print_every > 0 and mono() - last_print >= args.print_every:
                    print(summarize(pipe.snapshot()))
                    last_print = mono()
        except KeyboardInterrupt:
            pass
        print(summarize(pipe.snapshot()))
    return 0 if pipe.error is None else 1


def _run_file_printing(pipe: Pipeline, path: str, every_s: float) -> int:
    """run_file with a print every `every_s` of recording time (0: none)."""
    rec = Recording(path)
    if not rec.messages:
        return 0
    rx0 = rec.messages[0][1]
    n, next_print = 0, rx0 + every_s
    for parts, wall in rec.messages:
        if pipe.feed_parts(parts, rx=wall - rx0, wall=wall) is not None:
            n += 1
        if every_s > 0 and wall >= next_print:
            print(summarize(pipe.snapshot()))
            next_print += every_s
    return n


if __name__ == "__main__":
    sys.exit(main())
