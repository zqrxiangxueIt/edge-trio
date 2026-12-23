"""The bridge on the RDK X3 (design.md 4.1): frames in from device A and from
the local camera, body keypoints out of the BPU, ``obs`` records to the PC.

Process model -- one Python process (design.md 4.1):

    frame receiver   room1: SUB <pi_stream>, topic "frame"  ->  the room1 slot
    camera thread    room2: cv2.VideoCapture, MJPG bytes    ->  the room2 slot
    worker, one per room: decode -> NV12 -> INFER -> map back to the source
                     frame -> 19 -> 17 -> track -> ``obs`` (and ``thumb``)
                     on PUB 5557.  room1 on bpu_server core 0, room2 on core 1
    control thread   REP 5558: ping, status, set_config, set_a_mode,
                     set_rate_limit, capture (design.md 3.4); probes A's clock
    bpu caretaker    bpu.BpuSupervisor: starts and watches the two bpu_server
                     children; the bridge receives nothing before both loaded

Each room has one slot that holds only the newest frame (``LatestSlot``): a
worker takes the latest frame after finishing the one before it, nothing
queues, and a frame that is overwritten before it is taken is counted in
``dropped``.  On top of that a worker throttles itself to ``target_fps`` on the
capture time: a frame captured less than ``1 / target_fps`` (minus
``THROTTLE_TOL_S``, 15 ms) after the last one it processed is skipped and not
counted (design.md 4.1).  ``status`` also says how many of the overwritten
frames were due, i.e. were work a worker that kept up would have done
(``dropped_due``, design.md 3.4), and how many frames it processed in the
window and how many of them showed a person.

What a worker measures for ``b_ms`` (design.md 3.2): ``dec`` the JPEG decode,
``pipe`` the NV12 conversion plus the round trip to bpu_server minus the
inference, ``body`` the inference as bpu_server reports it, ``post`` everything
after the inference up to the record (mapping, tracking, assembling); ``total``
covers all four.  The four are disjoint, so they add up to ``total``.  The JSON
encoding and the send come after the record exists and are not in it (about a
millisecond, not measured separately).

Records (design.md 3.2): ``seq`` counts the records a room sends, so a gap is
a real loss; an empty record goes out at most ``empty_fps`` a second, the first
one after a person is seen goes out at once.  room1's ``t_cap`` is A's
``ts_capture`` minus the measured ``off_ab`` (design.md 6) and ``null`` until
the offset has been measured -- never assumed 0.

This batch does not run the SSD: ``objects`` is never in a record, and
``set_config producer`` accepts ``bpu`` only.

    python3 -m b_edge.bridge_main --pi-stream tcp://<pi>:5555 [--camera-node /dev/video8]

Python 3.10 on the board.  The board has no config.local.json: ``pi_stream``
and ``x3_camera.*`` come from the command line, from the PI_STREAM /
X3_CAMERA_* variables, or from the defaults below.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import math
import os
import signal
import sys
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import cv2
import numpy as np
import zmq

try:
    from common import config, protocol as P
    from common.tracker import Tracker
except ImportError:                               # run as b_edge/bridge_main.py
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from common import config, protocol as P
    from common.tracker import Tracker

from b_edge import bpu, decoders, nv12

log = logging.getLogger("bridge")

ROOM1, ROOM2 = P.ROOMS
CORE_OF = {ROOM1: 0, ROOM2: 1}                 # design.md 4.1: room1 on core 0, room2 on core 1

THROTTLE_TOL_S = 0.015          # design.md 4.1: tolerance on 1 / target_fps.  The design first wrote 2 ms;
                                # 2026-12-23: 7 ms, because with A's 32 / 32 / 36 ms capture beat a 2 ms tolerance
                                # takes every third frame of the 30 fps source (10 fps) where 7 ms takes every
                                # second (15.00 fps in both rooms, board-notes.md 1.7 and 1.8).  Later the same
                                # day: 15 ms, the middle of the 36 and 64 ms beats.  A's ts_capture carries the
                                # jitter of handing the frame out (on the replay of desk_walk, the PC as A:
                                # -10.9 to +14.1 ms around the planned time, standard deviation 4.55 ms;
                                # research-传输.md), and with 7 ms that jitter alone took the replay to 13.6 fps
                                # where 15 ms takes it back to 15 (docs/benchmarks.md).  It stops at 15: with
                                # that jitter 20 ms lets the occasional pair one beat apart (32-36 ms) both
                                # through (68 times in 150 s), 25 ms and more one frame in three too many.
EMPTY_FPS = 1.0                 # design.md 3.2, provisional
OFFLINE_S = 3.0                 # design.md 3.2, provisional: no frame for this long = "no frame"
STAT_WINDOW_S = 10.0            # design.md 3.4 stat_window_s, provisional
A_PROBE_EVERY_S = 10.0          # design.md 3.4 a_probe_every_s, provisional
A_PROBE_GRACE_S = 2.0           # a_reachable: a ping succeeded within probe interval + this
CLOCK_PROBE_EVERY_S = 60.0      # design.md 6 clock.probe_every_s, provisional
CLOCK_RTT_MAX_S = 0.05          # design.md 6 clock.rtt_max_s, provisional
CLOCK_UPDATE_STEP_S = 0.020     # design.md 6 clock.update_step_s, provisional
CLOCK_PINGS = 10                # design.md 6: ten pings, the smallest round trip wins
PING_TIMEOUT_S = 0.15           # a ping that takes longer than this is not a sample
CMD_TIMEOUT_S = 1.5             # a forwarded command: A answers between two of its frames
CAPTURE_JPEG_Q = 85             # design.md 3.4
THUMB_JPEG_Q = 75               # design.md 3.3 names no quality; the default JPEG quality
CAMERA_RETRY_S = 2.0            # a camera that does not open is tried again after this
CAMERA_REOPEN_AFTER_S = 3.0     # this long without a frame and the camera is reopened
DEFAULT_CAMERA = {"node": "/dev/video8", "width": 960, "height": 540, "fps": 30}   # design.md 4.4, board-notes.md 1
DEFAULT_OBS_BIND = "tcp://*:5557"
DEFAULT_CTRL_BIND = "tcp://*:5558"
BPU_RATIOS = "/sys/devices/system/bpu/bpu{}/ratio"      # board-notes.md 1.2: a percentage

_MS_STAGE_KEYS = P.B_MS_STAGES + ("total",)
_NULL_STAGES = {k: None for k in _MS_STAGE_KEYS}


class FrameDecodeError(ValueError):
    """cv2.imdecode could not make an image of the payload."""


class CameraError(RuntimeError):
    """The camera did not open."""


def _ms(seconds: float) -> float:
    return max(0.0, round(seconds * 1000.0, 1))


class ThrottledLog:
    """``log(level, key, ...)`` at most once per ``interval_s`` per ``key``:
    a fault on every frame must not flood the log, but it is logged when it
    starts and then every interval."""

    def __init__(self, interval_s: float = 5.0):
        self.interval_s = interval_s
        self._last: dict = {}
        self._lock = threading.Lock()

    def log(self, level: int, key: str, msg: str, *args, exc_info=False) -> bool:
        with self._lock:
            now = time.monotonic()
            last = self._last.get(key)
            if last is not None and now - last < self.interval_s:
                return False
            self._last[key] = now
        log.log(level, msg, *args, exc_info=exc_info)
        return True


# ------------------------------------------------------------------ the slot --

@dataclass
class FrameItem:
    """One frame as it arrives: compressed (room1 always; room2 when the camera
    hands out MJPG bytes) or already decoded."""
    jpeg: Optional[bytes] = None
    bgr: Optional[np.ndarray] = None
    header: Optional[P.FrameHeader] = None    # room1: A's header
    t_src: float = 0.0                        # capture time on the source's own clock: throttling
    t_capture: Optional[float] = None         # capture time on B's clock (room2)
    nbytes: Optional[int] = None              # bytes it arrived as; None when the source decoded it
    t_rx: float = 0.0                         # arrival on B's clock


class LatestSlot:
    """A slot that keeps only the newest item.  ``put`` over an item that was
    never ``take``n counts one drop (design.md 3.4 ``dropped``) and remembers
    the item's ``t_src``: whether that frame was *due* is for the worker to say
    (``RoomWorker.run`` judges it with the throttle), so ``take`` hands the list
    of the capture times overwritten since the previous ``take`` out with the
    item.  At most ``MAX_OVERWRITTEN`` are kept: what piles up while nobody
    takes anything is a worker that is down, and ``dropped`` still counts it."""

    MAX_OVERWRITTEN = 4096

    def __init__(self):
        self._cond = threading.Condition()
        self._item: Optional[FrameItem] = None
        self.dropped = 0
        self._overwritten: deque = deque()     # t_src of the items overwritten since the last take

    def put(self, item: FrameItem) -> None:
        with self._cond:
            if self._item is not None:
                self.dropped += 1
                if len(self._overwritten) < self.MAX_OVERWRITTEN:
                    self._overwritten.append(getattr(self._item, "t_src", None))
            self._item = item
            self._cond.notify()

    def take(self, timeout: Optional[float] = None) -> Optional[tuple]:
        """``(the newest item, [t_src of every item overwritten since the previous
        take])``, or None when none came within ``timeout``."""
        with self._cond:
            if self._item is None:
                if not self._cond.wait(timeout):
                    return None
            item, self._item = self._item, None
            overwritten, self._overwritten = list(self._overwritten), deque()
            return item, overwritten

    @property
    def pending(self) -> bool:
        with self._cond:
            return self._item is not None


def due(last_tc: Optional[float], tc: float, target_fps: float, tol_s: float = THROTTLE_TOL_S) -> bool:
    """Whether a frame captured at ``tc`` is processed after the last due frame
    was captured at ``last_tc``: only when it is at least ``1 / target_fps``
    later, minus ``tol_s`` (design.md 4.1: 15 ms).  The capture clock running
    backwards (A's clock stepped) resets the cadence.

    Measured 2026-12-22 (docs/board-notes.md 1.7): with the 2 ms the design
    first wrote and a source at exactly twice the target rate, the second
    frame lands 64.x ms after the last processed one (A's capture stamps run
    in a 32 / 32 / 36 ms beat) and is skipped, so the worker takes every third
    frame: 10 fps instead of 15.  7 ms takes every second frame (15.00 fps in
    both rooms) and was the default from 2026-12-23 morning; with the jitter
    of A's stamps on top (a replayed clip, sigma about 5 ms) 7 ms falls back to
    13.6 fps and 15 ms, the default since that afternoon, keeps 14.8 or more
    (``tests/test_b_edge_bridge.py`` replays all of these; ``--throttle-tol``
    overrides the default)."""
    if last_tc is None or target_fps <= 0 or tc < last_tc:
        return True
    return (tc - last_tc) >= (1.0 / target_fps - tol_s)


class EmptyThrottle:
    """design.md 3.2: an empty record goes out at most ``fps`` a second; the
    first empty record after one with a person goes out at once."""

    def __init__(self, fps: float = EMPTY_FPS):
        if not (fps > 0):
            raise ValueError(f"empty_fps must be > 0, got {fps!r}")
        self.interval_s = 1.0 / fps
        self._last_empty_t: Optional[float] = None

    def allow(self, empty: bool, now: float) -> bool:
        if not empty:
            self._last_empty_t = None            # the next empty record is the first after a person
            return True
        if self._last_empty_t is None or now - self._last_empty_t >= self.interval_s:
            self._last_empty_t = now
            return True
        return False


# ------------------------------------------------------------- frame to obs --

def decode_jpeg(jpeg: bytes) -> np.ndarray:
    try:
        img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    except cv2.error as e:                             # an empty buffer asserts inside OpenCV
        raise FrameDecodeError(f"cv2.imdecode failed on a {len(jpeg)}-byte JPEG: {e}".splitlines()[0]) from e
    if img is None or img.ndim != 3 or img.shape[2] != 3 or img.size == 0:
        raise FrameDecodeError(f"cv2.imdecode failed on a {len(jpeg)}-byte JPEG")
    return img


def _keypoint(x, y, c) -> tuple:
    """One COCO keypoint for the wire: 0.1 px, c to 0.001; c rounding to 0 is invisible."""
    c = round(float(c), 3)
    if c <= 0.0:
        return P.KPS_UNSEEN
    return (round(float(x), 1), round(float(y), 1), c)


def build_persons(boxes, kps19, scale, pad_x, pad_y, src_size, conf_min: float,
                  max_persons: int, tracker: Tracker, t: float):
    """Model output -> ``(persons, tracked)``: ``boxes`` (N, 5) and ``kps19``
    (N, 19, 3) in model-input pixels (``BpuServer.infer_body``); ``persons`` a
    tuple of ``protocol.Person`` in source pixels, best score first, at most
    ``max_persons``; ``tracked`` the tracker's ``[(id, box)]`` for them.

    This is the one place the body model's output becomes a record: the
    coordinates go back to the source image through ``decoders`` (the only
    module that maps), the 19 points become the 17 COCO ones, and a point
    whose score is not above ``conf_min`` is ``KPS_UNSEEN`` (design.md 3.2).
    """
    w, h = int(src_size[0]), int(src_size[1])
    candidates = []
    for i in range(len(boxes)):
        score = float(boxes[i, 4])
        if not math.isfinite(score):
            continue
        src = decoders.box_to_source(boxes[i, :4], scale, pad_x, pad_y, (w, h))
        box = tuple(round(float(v), 1) for v in src)
        if not (box[0] < box[2] and box[1] < box[3]):        # outside the picture
            continue
        candidates.append((min(max(score, 0.0), 1.0), i, box))
    candidates.sort(key=lambda c: -c[0])
    candidates = candidates[:max(1, int(max_persons))]
    tracked = tracker.update([c[2] for c in candidates], t) if candidates else []
    persons = []
    for (score, i, box), (tid, _) in zip(candidates, tracked):
        points = decoders.to_source(kps19[i], scale, pad_x, pad_y, (w, h))   # (19, 3) on the source image
        kps = decoders.kps19_to_coco17(points, conf_min)                     # (17, 3), low scores -> KPS_UNSEEN
        persons.append(P.Person(id=tid, box=box, score=round(score, 2),
                                kps=tuple(_keypoint(*p) for p in kps)))
    return tuple(persons), tracked


# ----------------------------------------------------------------- statistics --

class RoomStats:
    """What ``status`` says about a room over the last ``window_s``: frames
    the worker processed (and how many of them showed a person), bytes that
    arrived, the p50 / p95 of each stage."""

    def __init__(self, window_s: float = STAT_WINDOW_S):
        self.window_s = window_s
        self._lock = threading.Lock()
        self._rx = deque()            # (t_mono, nbytes) of everything that arrived
        self._frames = deque()        # (t_mono, b_ms, with_person) of the frames the worker processed
        self._start_mono: Optional[float] = None
        self.dropped = 0              # frames taken from the slot but not processed: the BPU was down.
                                      # The slot counts its own overwrites (LatestSlot.dropped);
                                      # status adds the two (design.md 3.4 ``dropped``)
        self.dropped_due = 0          # of those, the ones the throttle had let through (they all are: the
                                      # worker only processes due frames).  status adds the slot's due
                                      # overwrites (RoomWorker.dropped_due): design.md 3.4 ``dropped_due``
        self.bad_frames = 0           # frames from A that did not decode
        self.decode_errors = 0        # JPEGs cv2 could not decode
        self.errors = 0               # anything else that failed a frame
        self.sent = 0                 # records sent

    def start(self) -> None:
        with self._lock:
            if self._start_mono is None:
                self._start_mono = time.monotonic()

    def _tick(self) -> float:
        now = time.monotonic()
        if self._start_mono is None:                  # the room's clock starts with its first byte
            self._start_mono = now
        return now

    def note_rx(self, nbytes: int) -> None:
        with self._lock:
            self._rx.append((self._tick(), nbytes))

    def note_frame(self, b_ms: dict, with_person: bool = False) -> None:
        """One processed frame; ``with_person``: the model found a person on it,
        whatever became of the record (an empty one may have been throttled)."""
        with self._lock:
            self._frames.append((self._tick(), dict(b_ms), bool(with_person)))

    def snapshot(self, now: Optional[float] = None) -> dict:
        """``{"fps", "rx_kb_per_s", "ms_p50", "ms_p95", "frames", "frames_with_person"}`` over
        the window (design.md 3.4: counts divided by the window seconds, or by
        the time since the room started when that is shorter)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            while self._rx and now - self._rx[0][0] > self.window_s:
                self._rx.popleft()
            while self._frames and now - self._frames[0][0] > self.window_s:
                self._frames.popleft()
            rx = list(self._rx)
            frames = list(self._frames)
            start = self._start_mono
        span = max(0.0, min(self.window_s, now - start)) if start is not None else 0.0
        p50, p95 = dict(_NULL_STAGES), dict(_NULL_STAGES)
        for k in _MS_STAGE_KEYS:
            values = [f[1][k] for f in frames if f[1].get(k) is not None]
            if values:
                p50[k] = round(float(np.percentile(values, 50)), 1)
                p95[k] = round(float(np.percentile(values, 95)), 1)
        return {"fps": (len(frames) / span) if span > 0 else 0.0,
                "rx_kb_per_s": (sum(n for _, n in rx) / span / 1024.0) if span > 0 else 0.0,
                "ms_p50": p50, "ms_p95": p95, "frames": len(frames),
                "frames_with_person": sum(1 for f in frames if f[2])}


class CpuMeter:
    """Whole-board CPU busy percentage from /proc/stat (user + nice + system +
    irq + softirq + steal against everything); 0.0 where there is no /proc
    (the PC), as if idle.  ``pct()`` is the average since the call before it."""

    def __init__(self, path: str = "/proc/stat"):
        self.path = path
        self._last: Optional[tuple] = None

    def pct(self) -> float:
        try:
            with open(self.path) as f:
                fields = f.readline().split()[1:9]
        except (OSError, IndexError, ValueError):
            return 0.0
        try:
            values = [int(v) for v in fields]
        except ValueError:
            return 0.0
        idle, total = values[3] + values[4], sum(values)
        last, self._last = self._last, (idle, total)
        if last is None:
            return 0.0
        d_total, d_idle = total - last[1], idle - last[0]
        if d_total <= 0:
            return 0.0
        return min(max(100.0 * (d_total - d_idle) / d_total, 0.0), 100.0)


def read_bpu_ratio(core: int) -> Optional[float]:
    """``[0, 1]`` from ``/sys/devices/system/bpu/bpu<core>/ratio``, a percentage
    (board-notes.md 1.2); None where there is no such file."""
    try:
        with open(BPU_RATIOS.format(core)) as f:
            value = int(f.read().strip())
    except (OSError, ValueError):
        return None
    return min(max(value / 100.0, 0.0), 1.0)


# -------------------------------------------------------------------- sockets --

class Publisher:
    """The PUB socket the records go out on (5557), shared by the two workers
    behind a lock.  PUB never blocks on a slow PC: past SNDHWM it drops.

    A bind that fails (the port is taken) raises ``zmq.ZMQError`` from here, with
    the socket closed first: an open socket would keep the context from
    terminating, and ``Bridge.stop_all`` would hang in it (found in review,
    2026-12-23)."""

    def __init__(self, ctx: zmq.Context, bind: str, sndhwm: int = 200):
        self._lock = threading.Lock()
        self._sock = ctx.socket(zmq.PUB)
        try:
            self._sock.setsockopt(zmq.SNDHWM, sndhwm)
            self._sock.setsockopt(zmq.LINGER, 0)
            self._sock.bind(bind)
        except BaseException:
            self._sock.close(0)
            raise
        self.endpoint = bind

    def send(self, parts) -> None:
        with self._lock:
            self._sock.send_multipart(parts)

    def close(self) -> None:
        with self._lock:
            self._sock.close(0)


# ------------------------------------------------------------- room1: frames --

class FrameReceiver(threading.Thread):
    """room1: SUB to A's stream, topic ``frame`` (design.md 3.1); every frame
    goes into the room1 slot.  A frame whose header does not decode is counted
    and dropped; the stream is never stopped by one."""

    def __init__(self, ctx: zmq.Context, endpoint: str, slot: LatestSlot, stop: threading.Event,
                 stats: RoomStats, rcvhwm: int = 4):
        super().__init__(name="rx-room1", daemon=True)
        self.ctx, self.endpoint, self.slot, self.stop, self.stats = ctx, endpoint, slot, stop, stats
        self.rcvhwm = rcvhwm
        self.last_rx_t: Optional[float] = None       # B's clock: a_last_frame_age_s
        self.last_header: Optional[P.FrameHeader] = None
        self._sock: Optional[zmq.Socket] = None

    def run(self) -> None:
        sock = self.ctx.socket(zmq.SUB)
        sock.setsockopt(zmq.SUBSCRIBE, P.TOPIC_FRAME.encode("utf-8"))
        sock.setsockopt(zmq.RCVHWM, self.rcvhwm)   # latest only: drop rather than queue a backlog
        sock.setsockopt(zmq.LINGER, 0)
        sock.connect(self.endpoint)
        self._sock = sock
        log.info("room1: subscribed to %s (topic %r)", self.endpoint, P.TOPIC_FRAME)
        throttled = ThrottledLog()
        try:
            while not self.stop.is_set():
                if not sock.poll(200):
                    continue
                try:
                    parts = sock.recv_multipart()
                except zmq.ZMQError:
                    break
                t_rx = time.time()
                nbytes = sum(len(p) for p in parts)
                self.stats.note_rx(nbytes)
                try:
                    header, jpeg = P.decode_frame(parts)
                except ValueError as e:
                    self.stats.bad_frames += 1
                    throttled.log(logging.WARNING, "bad", "room1: dropping a frame whose header does not decode: %s", e)
                    continue
                self.last_rx_t, self.last_header = t_rx, header
                self.slot.put(FrameItem(jpeg=bytes(jpeg), header=header, t_src=header.ts_capture,
                                        nbytes=nbytes, t_rx=t_rx))
        finally:
            sock.close(0)
            self._sock = None

    def close(self) -> None:
        sock, self._sock = self._sock, None
        if sock is not None:
            sock.close(0)


# ------------------------------------------------------------ room2: camera --

def fourcc_text(value: int) -> str:
    return "".join(chr((int(value) >> 8 * i) & 0xFF) for i in range(4))


def negotiated(cap) -> dict:
    """What the driver actually gave us."""
    return {"width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            "fourcc": fourcc_text(cap.get(cv2.CAP_PROP_FOURCC)), "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            "convert_rgb": cap.get(cv2.CAP_PROP_CONVERT_RGB)}


def open_camera(node: str, width: int, height: int, fps: int):
    """Open the camera as MJPG ``width x height`` at ``fps`` and read the
    settings back (design.md 4.4).  The frames come out as the camera's MJPEG
    bytes (``CAP_PROP_CONVERT_RGB`` 0): ``rx_kb_per_s`` is then real bytes and
    the worker decodes them exactly like room1's frames.

    ``CAP_PROP_BUFFERSIZE`` is deliberately left at the driver default: with a
    single buffer the camera has nothing to fill between a frame being read
    and the buffer being returned, which halved the frame rate on the X3
    (measured 2026-12-22, scripts/x3_probe/camera_bufsize.py: 18 fps instead
    of 30 raw, 15 instead of 30 converted).  A stale backlog is prevented by
    this thread reading as soon as a frame is there, not by the buffer count.

    Raises ``CameraError`` when the device does not open; a camera that gives
    something else than asked for is logged as an error and used as it is.
    """
    backend = getattr(cv2, "CAP_V4L2", None)
    cap = cv2.VideoCapture(node, backend) if backend is not None else cv2.VideoCapture(node)
    if not cap.isOpened():
        cap.release()
        raise CameraError(f"cannot open camera {node}")
    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)
        if hasattr(cv2, "CAP_PROP_CONVERT_RGB"):
            cap.set(cv2.CAP_PROP_CONVERT_RGB, 0)
        got = negotiated(cap)
    except Exception:
        cap.release()
        raise
    wrong = []
    if got["fourcc"] != "MJPG":
        wrong.append(f"pixel format {got['fourcc']!r} instead of MJPG")
    if (got["width"], got["height"]) != (width, height):
        wrong.append(f"size {got['width']}x{got['height']} instead of {width}x{height}")
    if got["fps"] and abs(got["fps"] - fps) > 1.0:
        wrong.append(f"frame rate {got['fps']:g} instead of {fps}")
    if wrong:
        log.error("room2: camera %s gave %s; using it as it is", node, "; ".join(wrong))
    else:
        log.info("room2: camera %s: %dx%d %s @ %g fps, raw MJPG", node, got["width"], got["height"],
                 got["fourcc"], got["fps"])
    return cap


class CameraThread(threading.Thread):
    """room2: read the camera as fast as it produces and keep only the newest
    frame in the room2 slot (design.md 4.1).  A read that fails is retried;
    after ``reopen_after_s`` without a frame the camera is reopened, and a
    camera that does not open is tried again every ``retry_s`` -- the bridge
    keeps running and the log says why the room has no frames."""

    def __init__(self, node: str, width: int, height: int, fps: int, slot: LatestSlot,
                 stop: threading.Event, stats: RoomStats, retry_s: float = CAMERA_RETRY_S,
                 reopen_after_s: float = CAMERA_REOPEN_AFTER_S):
        super().__init__(name="camera-room2", daemon=True)
        self.node, self.width, self.height, self.fps = node, width, height, fps
        self.slot, self.stop, self.stats = slot, stop, stats
        self.retry_s, self.reopen_after_s = retry_s, reopen_after_s
        self.last_error: Optional[str] = None
        self.opens = 0
        self.reads = 0

    def run(self) -> None:
        throttled = ThrottledLog()
        while not self.stop.is_set():
            try:
                cap = open_camera(self.node, self.width, self.height, self.fps)
            except Exception as e:                   # noqa: BLE001 - anything: logged, retried
                self.last_error = f"{type(e).__name__}: {e}"
                throttled.log(logging.ERROR, "open", "room2: camera: %s; retrying in %.1f s", self.last_error, self.retry_s)
                if self.stop.wait(self.retry_s):
                    return
                continue
            self.opens += 1
            self.last_error = None
            try:
                reason = self._drain(cap, throttled)
            finally:
                cap.release()
            if self.stop.is_set():
                return
            log.warning("room2: camera reopened (%s)", reason)
            self.stop.wait(0.5)

    def _drain(self, cap, throttled: ThrottledLog) -> str:
        """Read until stopped or until ``reopen_after_s`` without a frame;
        returns why it came back."""
        failing_since: Optional[float] = None
        warned_bytes = False
        while not self.stop.is_set():
            ok, frame = cap.read()
            now = time.time()
            if ok and frame is not None and frame.size:
                if failing_since is not None:
                    log.info("room2: camera frames resumed after %.1f s", now - failing_since)
                    failing_since = None
                self.reads += 1
                if frame.ndim == 2 and frame.shape[0] == 1 and frame.dtype == np.uint8:
                    raw = frame.reshape(-1)
                    if raw.size < 4 or raw[0] != 0xFF or raw[1] != 0xD8:
                        self.stats.decode_errors += 1
                        throttled.log(logging.WARNING, "raw", "room2: camera frame is not JPEG (starts %s)", raw[:4].tobytes().hex())
                        continue
                    jpeg = raw.tobytes()
                    self.stats.note_rx(len(jpeg))
                    self.slot.put(FrameItem(jpeg=jpeg, t_src=now, t_capture=now, nbytes=len(jpeg), t_rx=now))
                else:
                    if not warned_bytes:
                        warned_bytes = True
                        log.warning("room2: camera gives decoded frames, not MJPG bytes; rx_kb_per_s will read 0")
                    self.slot.put(FrameItem(bgr=frame, t_src=now, t_capture=now, t_rx=now))
                continue
            if failing_since is None:
                failing_since = now
                log.warning("room2: camera read failed, retrying")
            elif now - failing_since >= self.reopen_after_s:
                return f"no frame for {now - failing_since:.1f} s"
            else:
                throttled.log(logging.WARNING, "read", "room2: camera read still failing")
            if self.stop.wait(0.05):
                break
        return "stopped"


# ------------------------------------------------------------------- workers --

class RoomWorker(threading.Thread):
    """One room's worker thread: the latest frame of the slot -> one ``obs``
    record (design.md 4.1).  Owns the room's tracker and ``seq``."""

    def __init__(self, room: str, session: str, slot: LatestSlot, servers, publisher: Publisher,
                 state: "BridgeState", stop: threading.Event):
        super().__init__(name=f"work-{room}", daemon=True)
        self.room, self.session, self.slot = room, session, slot
        self.servers, self.publisher, self.state, self.stop = servers, publisher, state, stop
        self.core = CORE_OF[room]
        self.tracker = Tracker()
        self.stats = RoomStats(state.stat_window_s)
        self.seq = 0                             # the last record sent (design.md 3.2)
        self.last_frame: Optional[tuple] = None  # (bgr, t_cap, stored at B's clock): capture
        self._empty = EmptyThrottle(state.empty_fps)
        self._last_tc: Optional[float] = None       # capture time of the last frame processed: the throttle's base
        self._counted_tc: Optional[float] = None    # statistics only: the last frame that was due (see _overdue)
        self.dropped_due = 0                     # frames overwritten in the slot that were due: work lost to
                                                 # a busy worker (design.md 3.4 ``dropped_due``)
        self._last_thumb_t: Optional[float] = None

    def _overdue(self, t_src: float, cfg: P.BConfig) -> bool:
        """Statistics only, for ``dropped_due``: whether a frame lost in the slot
        was work, i.e. whether a worker that kept up would have processed it.
        That worker applies the throttle of design.md 4.1 frame by frame since
        the last frame this one really processed, so each frame is judged
        against the last one that was due -- processed or lost while due -- and
        the frames in between were never going to be processed.  ``_counted_tc``
        is that cadence; it is set back to the processed frame whenever one is
        processed.  Nothing here decides what is processed."""
        if due(self._counted_tc, t_src, cfg.target_fps[self.room], self.state.throttle_tol):
            self._counted_tc = t_src
            return True
        return False

    def run(self) -> None:
        self.stats.start()
        throttled = ThrottledLog()
        while not self.stop.is_set():
            taken = self.slot.take(timeout=0.2)
            if taken is None:
                continue
            item, overwritten = taken
            cfg = self.state.config()
            for t_src in overwritten:              # lost while this worker was busy: the due ones count
                if t_src is not None and self._overdue(t_src, cfg):
                    self.dropped_due += 1
            if not due(self._last_tc, item.t_src, cfg.target_fps[self.room], self.state.throttle_tol):
                continue                          # throttled by design: not counted
            self._last_tc = self._counted_tc = item.t_src
            try:
                self._process(item, cfg)
            except bpu.BpuError as e:
                self.stats.dropped += 1
                self.stats.dropped_due += 1      # it was due: work lost to the BPU being down
                throttled.log(logging.WARNING, "bpu", "%s: no bpu_server on core %d, frame dropped: %s", self.room, self.core, e)
            except FrameDecodeError as e:
                self.stats.decode_errors += 1
                throttled.log(logging.WARNING, "dec", "%s: %s", self.room, e)
            except P.ProtocolError as e:         # the record did not validate: it is not sent
                self.stats.errors += 1
                throttled.log(logging.ERROR, "rec", "%s: record rejected by the protocol: %s", self.room, e)
            except Exception:                    # noqa: BLE001 - a frame must never end the thread
                self.stats.errors += 1
                throttled.log(logging.ERROR, "exc", "%s: frame failed", self.room, exc_info=True)

    def _t_cap(self, item: FrameItem) -> Optional[float]:
        """Capture time on B's clock: room2's own; room1's A's ``ts_capture``
        minus the measured ``off_ab``, or None when it has not been measured."""
        if self.room == ROOM2:
            return item.t_capture
        off = self.state.off_ab()
        if off is None or item.header is None:
            return None
        return item.header.ts_capture - off

    @staticmethod
    def _a_fields(item: FrameItem):
        """``(a_seq, a_mode, a_gate)`` of a room1 frame; a_gate is None in raw
        mode, else whether A's gate saw a person (design.md 3.2)."""
        header = item.header
        if header is None:
            return None, None, None
        gate = None if header.mode == "raw" else bool((header.extra or {}).get("persons"))
        return header.seq, header.mode, gate

    def _process(self, item: FrameItem, cfg: P.BConfig) -> None:
        srv = self.servers.server(self.core)            # BpuError while the core is down
        t_begin = time.perf_counter()
        bgr = decode_jpeg(item.jpeg) if item.jpeg is not None else item.bgr
        if bgr is None:
            raise FrameDecodeError("frame without payload")
        h, w = bgr.shape[:2]
        t_dec = time.perf_counter()
        nv, scale, pad_x, pad_y = nv12.to_nv12(bgr, srv.input_w, srv.input_h)
        boxes, kps19 = srv.infer_body(nv)
        t_inf = time.perf_counter()
        stats = srv.last_stats or {}
        body_ms = float(stats["ms"]) if isinstance(stats.get("ms"), (int, float)) else _ms(t_inf - t_dec)
        dec_ms, pipe_ms = _ms(t_dec - t_begin), max(0.0, _ms(t_inf - t_dec) - body_ms)

        t_cap = self._t_cap(item)
        t_rec = t_cap if t_cap is not None else time.time()
        persons, _ = build_persons(boxes, kps19, scale, pad_x, pad_y, (w, h), cfg.kps_conf_min,
                                   cfg.max_persons, self.tracker, t_rec)
        self.last_frame = (bgr, t_cap, time.time())
        send = self._empty.allow(not persons, time.time())
        if send:
            self.seq += 1
        a_seq, a_mode, a_gate = self._a_fields(item)
        post_ms = _ms(time.perf_counter() - t_inf)
        b_ms = {"dec": dec_ms, "pipe": round(pipe_ms, 1), "body": round(body_ms, 1), "post": post_ms,
                "total": 0.0}
        b_ms["total"] = max(_ms(time.perf_counter() - t_begin), round(sum(b_ms.values()), 1))
        if send:
            rec = P.ObsRecord(session=self.session, room=self.room, seq=self.seq, a_seq=a_seq, t_cap=t_cap,
                              t_proc=time.time(), w=w, h=h, producer="bpu", a_mode=a_mode, a_gate=a_gate,
                              b_ms=b_ms, persons=persons)
            msg = P.encode_obs_message(rec)
            self.publisher.send(msg)
            self.stats.sent += 1
            if cfg.thumbs:
                self._thumb(bgr, rec, cfg)
        self.stats.note_frame(b_ms, bool(persons))

    def _thumb(self, bgr: np.ndarray, rec: P.ObsRecord, cfg: P.BConfig) -> None:
        """``thumb`` for a sent record, at most ``thumb_fps`` a second (design.md 3.3)."""
        now = time.time()
        if self._last_thumb_t is not None and now - self._last_thumb_t < 1.0 / cfg.thumb_fps:
            return
        h, w = bgr.shape[:2]
        tw = int(cfg.thumb_w)
        th = max(1, int(round(h * tw / w)))
        small = cv2.resize(bgr, (tw, th), interpolation=nv12.resize_interpolation(w, h, tw, th))
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, THUMB_JPEG_Q])
        if not ok:
            return
        header = P.ThumbHeader(session=rec.session, room=rec.room, seq=rec.seq, t_cap=rec.t_cap, w=tw, h=th)
        self.publisher.send(P.encode_thumb(header, buf.tobytes()))
        self._last_thumb_t = now


# ------------------------------------------------------------------ A's clock --

class AClock:
    """A's clock against B's, through A's control channel (design.md 3.1, 6).

    ``off_ab = t_A - t_B``; each ping gives ``t_reply - (t0 + t3) / 2``.
    ``measure()`` sends ``CLOCK_PINGS`` pings and keeps the sample with the
    smallest round trip, dropping samples over ``rtt_max_s``; a new value
    replaces the old one only when they differ by ``update_step_s`` or more,
    so ``t_cap`` does not jump between measurements.

    Also carries the commands the control thread forwards to A
    (``command()``).  A REQ socket that timed out is closed and reopened
    before the next request, or a late answer would be read as the next one.
    Not thread-safe: the control thread alone talks to it; workers only call
    ``off_ab()``.
    """

    def __init__(self, ctx: zmq.Context, endpoint: str, rtt_max_s: float = CLOCK_RTT_MAX_S,
                 update_step_s: float = CLOCK_UPDATE_STEP_S):
        self.ctx, self.endpoint = ctx, endpoint
        self.rtt_max_s, self.update_step_s = rtt_max_s, update_step_s
        self._sock: Optional[zmq.Socket] = None
        self._lock = threading.Lock()
        self._off_ab: Optional[float] = None
        self._measured_mono: Optional[float] = None
        self.last_ok_mono: Optional[float] = None
        self.last_error: Optional[str] = None

    # --state (thread-safe) ---------------------------------------------------

    def off_ab(self) -> Optional[float]:
        with self._lock:
            return self._off_ab

    def age_s(self) -> Optional[float]:
        with self._lock:
            return None if self._measured_mono is None else max(0.0, time.monotonic() - self._measured_mono)

    def reachable(self, within_s: float) -> bool:
        return self.last_ok_mono is not None and time.monotonic() - self.last_ok_mono <= within_s

    def _store(self, value: float) -> None:
        with self._lock:
            if self._off_ab is None or abs(value - self._off_ab) >= self.update_step_s:
                self._off_ab = value
            self._measured_mono = time.monotonic()

    # --requests --------------------------------------------------------------

    def _call(self, raw: bytes, timeout_s: float) -> Optional[dict]:
        """One request / reply with A; None on a timeout or a reply that is not
        a JSON object (``last_error`` says which)."""
        try:
            if self._sock is None:
                sock = self.ctx.socket(zmq.REQ)
                sock.setsockopt(zmq.LINGER, 0)
                sock.connect(self.endpoint)
                self._sock = sock
            self._sock.send(raw)
            if not self._sock.poll(int(timeout_s * 1000)):
                self._reset(f"A did not answer within {timeout_s:.2f} s")
                return None
            reply = json.loads(self._sock.recv())
            if not isinstance(reply, dict):
                raise ValueError(f"reply is {type(reply).__name__}, not an object")
        except (zmq.ZMQError, ValueError) as e:
            self._reset(f"bad reply from A: {e}")
            return None
        return reply

    def _reset(self, error: str) -> None:
        sock, self._sock = self._sock, None
        self.last_error = error
        if sock is not None:
            sock.close(0)

    def ping(self, timeout_s: float = PING_TIMEOUT_S) -> Optional[tuple]:
        """One ping: ``(rtt_s, off_ab)`` or None."""
        request = P.encode_control(P.ControlMessage("ping"))
        t0 = time.time()
        reply = self._call(request, timeout_s)
        t3 = time.time()
        if reply is None:
            return None
        t_reply = reply.get("t_reply")
        if isinstance(t_reply, bool) or not isinstance(t_reply, (int, float)) or not math.isfinite(t_reply):
            self._reset(f"ping reply without t_reply: {reply!r}"[:200])
            return None
        return t3 - t0, float(t_reply) - (t0 + t3) / 2.0

    def measure(self, n: int = CLOCK_PINGS, timeout_s: float = PING_TIMEOUT_S) -> bool:
        """design.md 6: ``n`` pings, the sample with the smallest round trip
        under ``rtt_max_s``; True when one was found and stored."""
        best: Optional[tuple] = None
        misses = 0
        for _ in range(n):
            sample = self.ping(timeout_s)
            if sample is None:
                misses += 1
                if misses >= 3:
                    break
                continue
            rtt, offset = sample
            if rtt > self.rtt_max_s:
                continue
            if best is None or rtt < best[0]:
                best = (rtt, offset)
        if best is None:
            return False
        self.last_ok_mono = time.monotonic()
        self._store(best[1])
        return True

    def command(self, cmd: str, arg: Optional[dict], timeout_s: float = CMD_TIMEOUT_S) -> Optional[dict]:
        """Forward ``set_mode`` / ``set_rate_limit`` to A in A's own format
        (design.md 3.1) and give its reply back."""
        return self._call(P.encode_control(P.ControlMessage(cmd, arg)), timeout_s)

    def close(self) -> None:
        self._reset("closed")


# ------------------------------------------------------------- shared state --

class BridgeState:
    """What the threads share: the session id, the runtime config (``set_config``
    swaps it whole), the clock probe, the rooms' workers, and ``status``."""

    def __init__(self, session: str, cfg: P.BConfig, empty_fps: float = EMPTY_FPS,
                 stat_window_s: float = STAT_WINDOW_S, throttle_tol_s: float = THROTTLE_TOL_S):
        self.session = session
        self.empty_fps = empty_fps
        self.stat_window_s = stat_window_s
        self.throttle_tol = throttle_tol_s
        self.started_wall, self.started_mono = time.time(), time.monotonic()
        self._cfg = cfg
        self._cfg_lock = threading.Lock()
        self.workers: dict = {}              # room -> RoomWorker (missing: the room is off)
        self.receiver: Optional[FrameReceiver] = None
        self.camera: Optional[CameraThread] = None
        self.servers = None                  # BpuSupervisor (or a stand-in)
        self.aclock: Optional[AClock] = None
        self.cpu = CpuMeter()

    # --config ----------------------------------------------------------------

    def config(self) -> P.BConfig:
        with self._cfg_lock:
            return self._cfg

    def apply_config(self, patch: P.ConfigPatch) -> P.BConfig:
        """Change only the keys the patch gives (design.md 3.4); raises
        ``RequestRejected`` for what this build cannot do and ``ProtocolError``
        for a value out of range.  Workers pick the new config up on their
        next frame."""
        changes = patch.to_json()
        with self._cfg_lock:
            merged = self._cfg.to_json()
            for key, value in changes.items():
                if key in ("producer", "target_fps"):        # per room: a patch may name one room
                    merged[key] = {**merged[key], **value}
                else:
                    merged[key] = value
            cfg = P.BConfig.from_json(merged)
            for room, producer in cfg.producer.items():
                if producer != "bpu":
                    raise P.RequestRejected(f"producer {producer} is not available in this build (bpu only)")
            self._cfg = cfg
            return cfg

    # --A's clock -------------------------------------------------------------

    def off_ab(self) -> Optional[float]:
        return self.aclock.off_ab() if self.aclock is not None else None

    # --status ----------------------------------------------------------------

    def _room_status(self, room: str, now_mono: float, now_wall: float) -> P.RoomStatus:
        cfg = self.config()
        worker = self.workers.get(room)
        if worker is None:
            snap = {"fps": 0.0, "rx_kb_per_s": 0.0, "ms_p50": dict(_NULL_STAGES), "ms_p95": dict(_NULL_STAGES),
                    "frames": 0, "frames_with_person": 0}
            dropped = dropped_due = seq = 0
        else:
            snap = worker.stats.snapshot(now_mono)
            # design.md 3.4: the frames the worker was too busy to take (overwritten
            # in the slot) plus the ones it took but could not process (the BPU was down)
            dropped = worker.stats.dropped + worker.slot.dropped
            # ... and of those the ones the throttle would have let through
            dropped_due = worker.stats.dropped_due + worker.dropped_due
            seq = worker.seq
        age = None
        if room == ROOM1 and self.receiver is not None and self.receiver.last_rx_t is not None:
            age = max(0.0, now_wall - self.receiver.last_rx_t)
        return P.RoomStatus(room=room, producer=cfg.producer[room], fps=snap["fps"], dropped=dropped,
                            seq=seq, rx_kb_per_s=snap["rx_kb_per_s"], ms_p50=snap["ms_p50"],
                            ms_p95=snap["ms_p95"], a_last_frame_age_s=age, dropped_due=dropped_due,
                            frames=snap["frames"], frames_with_person=snap["frames_with_person"])

    def status(self) -> P.StatusReply:
        now_mono, now_wall = time.monotonic(), time.time()
        rooms = {room: self._room_status(room, now_mono, now_wall) for room in P.ROOMS}
        header = self.receiver.last_header if self.receiver is not None else None
        clock = self.aclock
        st = P.BStatus(
            running=True, session=self.session, uptime_s=max(0.0, now_wall - self.started_wall), rooms=rooms,
            cpu_pct=round(self.cpu.pct(), 1),
            bpu=P.BpuStatus(core_ratio=(read_bpu_ratio(0), read_bpu_ratio(1)),
                            restarts=int(getattr(self.servers, "restarts", 0) or 0)),
            a_mode=header.mode if header is not None else None,
            a_reachable=bool(clock and clock.reachable(A_PROBE_EVERY_S + A_PROBE_GRACE_S)),
            off_ab=clock.off_ab() if clock is not None else None,
            off_ab_age_s=clock.age_s() if clock is not None else None,
            config=self.config())
        return P.StatusReply(status=st)


# ------------------------------------------------------------------- control --

class ControlThread(threading.Thread):
    """REP 5558 in its own thread (design.md 3.4): every request is answered,
    whatever it is, so the PC's REQ never waits.  Also pings A every
    ``a_probe_every_s`` for liveness and re-measures ``off_ab`` every
    ``clock_probe_every_s`` (sooner while there is no value yet).

    ``rep``: a REP socket already bound (``Bridge._start_threads`` binds it in
    the calling thread, so a taken port fails ``Bridge.start`` at once).  Given
    none, the thread binds ``bind`` itself and, if that fails, closes the socket
    and records the error in ``self.error`` (found in review: the thread used
    to die on a taken port while the bridge went on without a control channel)."""

    def __init__(self, ctx: zmq.Context, bind: str, state: BridgeState, a_control: Optional[str],
                 stop: threading.Event, probe_every_s: float = A_PROBE_EVERY_S,
                 clock_every_s: float = CLOCK_PROBE_EVERY_S, rep: Optional[zmq.Socket] = None):
        super().__init__(name="control", daemon=True)
        self.ctx, self.bind, self.state, self.a_control, self.stop = ctx, bind, state, a_control, stop
        self.probe_every_s, self.clock_every_s = probe_every_s, clock_every_s
        self.requests = 0
        self.errors = 0
        self.error: Optional[BaseException] = None
        self._throttled = ThrottledLog()
        self._rep: Optional[zmq.Socket] = rep

    def _bind(self) -> zmq.Socket:
        """A REP socket on ``self.bind``; closed again if the bind fails."""
        rep = self.ctx.socket(zmq.REP)
        try:
            rep.setsockopt(zmq.LINGER, 0)
            rep.bind(self.bind)
        except BaseException:
            rep.close(0)
            raise
        return rep

    def run(self) -> None:
        try:
            rep = self._rep if self._rep is not None else self._bind()
            self._rep = rep
        except BaseException as e:                # noqa: BLE001 - reported, the thread ends cleanly
            self.error = e
            self._rep = None
            log.error("control: cannot listen on %s: %s", self.bind, e)
            return
        if self.a_control:
            state = self.state
            state.aclock = AClock(self.ctx, self.a_control, CLOCK_RTT_MAX_S, CLOCK_UPDATE_STEP_S)
            log.info("control: A's control channel at %s", self.a_control)
        log.info("control: listening on %s", self.bind)
        next_probe = time.monotonic() + 0.5
        try:
            while not self.stop.is_set():
                now = time.monotonic()
                if now >= next_probe:
                    try:
                        self._probe()
                    except Exception:              # noqa: BLE001 - probing must not end the thread
                        log.exception("control: probe failed")
                    next_probe = time.monotonic() + self.probe_every_s
                timeout_ms = int(max(0.0, min(0.5, next_probe - time.monotonic())) * 1000)
                if not rep.poll(timeout_ms):
                    continue
                try:
                    raw = rep.recv()
                except zmq.ZMQError:
                    break
                self.requests += 1
                reply = self.handle(raw)
                try:
                    rep.send(P.encode_ctrl_reply(reply))
                except zmq.ZMQError:
                    break
        finally:
            if self.state.aclock is not None:
                self.state.aclock.close()
            rep.close(0)
            self._rep = None

    def _probe(self) -> None:
        clock = self.state.aclock
        if clock is None:
            return
        if clock.ping() is None:
            self._throttled.log(logging.WARNING, "aping", "control: A does not answer pings (%s)", clock.last_error)
            return
        clock.last_ok_mono = time.monotonic()
        age = clock.age_s()
        if clock.off_ab() is None or age is None or age >= self.clock_every_s:
            if clock.measure():
                log.info("control: off_ab = %+.4f s (A minus B)", clock.off_ab())
            else:
                self._throttled.log(logging.WARNING, "off", "control: could not measure off_ab (%s)", clock.last_error)

    # --requests --------------------------------------------------------------

    def handle(self, raw) -> P.CtrlReply:
        """One request (bytes) -> the reply object.  Anything malformed gets the
        ``ErrorReply`` design.md 3 asks for; nothing raises."""
        try:
            request = P.decode_ctrl_request(raw)
        except ValueError as e:
            self.errors += 1
            return P.decode_error_reply(e)
        try:
            if isinstance(request, P.PingRequest):
                return P.PongReply(t_reply=time.time())
            if isinstance(request, P.StatusRequest):
                return self.state.status()
            if isinstance(request, P.SetConfigRequest):
                return P.ConfigReply(config=self.state.apply_config(request.config))
            if isinstance(request, P.SetAModeRequest):
                return self._set_a_mode(request.mode)
            if isinstance(request, P.SetRateLimitRequest):
                return self._set_rate_limit(request.kb_per_s)
            return self._capture(request.room)
        except P.RequestRejected as e:
            return P.error_reply(e.error)
        except P.ProtocolError as e:
            return P.error_reply(f"bad request: {e}")
        except Exception as e:                   # noqa: BLE001 - the REQ on the other end must get an answer
            self.errors += 1
            log.exception("control: request failed")
            return P.error_reply(f"internal error: {type(e).__name__}: {e}")

    def _forward(self, cmd: str, arg: Optional[dict]):
        """A command for A; ``(reply dict, None)`` or ``(None, error text)``."""
        clock = self.state.aclock
        if clock is None:
            return None, "A's control channel is not configured"
        reply = clock.command(cmd, arg)
        if reply is None:
            return None, f"A unreachable: {clock.last_error}"
        return reply, None

    def _set_a_mode(self, mode: str) -> P.CtrlReply:
        reply, error = self._forward("set_mode", {"mode": mode})
        if reply is None:
            return P.error_reply(error)
        result = str(reply.get("result", ""))
        if result.startswith("ok"):
            return P.ModeReply(result=result, mode=str(reply.get("mode") or mode))
        return P.error_reply(f"A refused: {result or reply}")

    def _set_rate_limit(self, kb_per_s: float) -> P.CtrlReply:
        """``kb_per_s`` goes into A's ``kbps`` unchanged (both KB/s, design.md 3.4)."""
        reply, error = self._forward("set_rate_limit", {"kbps": kb_per_s})
        if reply is None:
            return P.error_reply(error)
        result = str(reply.get("result", ""))
        if result.startswith("ok"):
            return P.RateLimitReply(result=result)
        return P.error_reply(f"A refused: {result or reply}")

    def _capture(self, room: str) -> P.CtrlReply:
        """design.md 3.4: the room's latest decoded frame as a JPEG in the reply;
        nothing is written to disk."""
        worker = self.state.workers.get(room)
        last = worker.last_frame if worker is not None else None
        if last is None or time.time() - last[2] > OFFLINE_S:
            return P.error_reply("no frame")
        bgr, t_cap, _ = last
        ok, buf = cv2.imencode(".jpg", bgr, [cv2.IMWRITE_JPEG_QUALITY, CAPTURE_JPEG_Q])
        if not ok:
            return P.error_reply("jpeg encode failed")
        h, w = bgr.shape[:2]
        return P.CaptureReply(room=room, w=w, h=h, t_cap=t_cap,
                              jpeg_b64=base64.b64encode(buf.tobytes()).decode("ascii"))


# -------------------------------------------------------------------- bridge --

class Bridge:
    """Starts and stops everything in the order design.md 4.3 asks for: both
    bpu_server cores load before any frame is received; at exit the threads
    end, the sockets close, the servers are stopped."""

    def __init__(self, cfg: P.BConfig, pi_stream: str, pi_control: Optional[str] = None,
                 camera: Optional[dict] = None, bind_obs: str = DEFAULT_OBS_BIND,
                 bind_ctrl: str = DEFAULT_CTRL_BIND, rooms=(ROOM1, ROOM2),
                 empty_fps: float = EMPTY_FPS, stat_window_s: float = STAT_WINDOW_S,
                 servers=None, throttle_tol_s: float = THROTTLE_TOL_S):
        self.cfg, self.pi_stream, self.pi_control = cfg, pi_stream, pi_control
        self.camera, self.bind_obs, self.bind_ctrl = camera, bind_obs, bind_ctrl
        self.rooms = tuple(rooms)
        self.empty_fps, self.stat_window_s, self.throttle_tol_s = empty_fps, stat_window_s, throttle_tol_s
        self._servers_factory = servers
        self.stop = threading.Event()
        self.ctx: Optional[zmq.Context] = None
        self.publisher: Optional[Publisher] = None
        self.state: Optional[BridgeState] = None
        self.servers = None
        self.slots: dict = {}
        self.threads: list = []

    def start(self) -> None:
        """Raises ``bpu.BpuError`` when the servers do not come up (a stray
        bpu_server, a missing binary) and ``zmq.ZMQError`` when the record port
        (5557) or the control port (5558) is taken; either way the servers it
        started are stopped again and nothing keeps running."""
        cores = tuple(CORE_OF[r] for r in self.rooms) or (0, 1)
        if self._servers_factory is None:
            self.servers = bpu.BpuSupervisor(cores=cores).start()   # both cores load before a frame is received
        else:
            self.servers = self._servers_factory
            self.servers.start()
        try:
            self.ctx = zmq.Context()
            self.publisher = Publisher(self.ctx, self.bind_obs)
            self.state = BridgeState(P.new_session(), self.cfg, self.empty_fps, self.stat_window_s,
                                     self.throttle_tol_s)
            self.state.servers = self.servers
            self._start_threads()
        except BaseException:
            self.stop_all()
            raise
        log.info("bridge %s up: rooms %s, obs on %s, control on %s", self.state.session,
                 ", ".join(self.rooms), self.bind_obs, self.bind_ctrl)

    def _start_threads(self) -> None:
        state, ctx, stop = self.state, self.ctx, self.stop
        # The control socket is bound here, in the calling thread, before any thread
        # runs: a taken port is a start failure the caller sees at once (main() then
        # exits with code 1 and pc/power.py stops what was started).
        rep = ctx.socket(zmq.REP)
        try:
            rep.setsockopt(zmq.LINGER, 0)
            rep.bind(self.bind_ctrl)
        except BaseException:
            rep.close(0)
            raise
        if ROOM1 in self.rooms:
            slot = self.slots[ROOM1] = LatestSlot()
            worker = RoomWorker(ROOM1, state.session, slot, self.servers, self.publisher, state, stop)
            state.workers[ROOM1] = worker
            state.receiver = FrameReceiver(ctx, self.pi_stream, slot, stop, worker.stats)
            state.camera = None
            self.threads += [state.receiver, worker]
        if ROOM2 in self.rooms:
            slot = self.slots[ROOM2] = LatestSlot()
            worker = RoomWorker(ROOM2, state.session, slot, self.servers, self.publisher, state, stop)
            state.workers[ROOM2] = worker
            cam = self.camera or DEFAULT_CAMERA
            state.camera = CameraThread(cam["node"], cam["width"], cam["height"], cam["fps"], slot, stop, worker.stats)
            self.threads += [state.camera, worker]
        control = ControlThread(ctx, self.bind_ctrl, state, self.pi_control, stop, rep=rep)
        self.threads.append(control)
        for thread in self.threads:
            thread.start()

    def run(self, duration_s: float = 0.0) -> None:
        """Until ``stop`` is set (a signal), or ``duration_s`` seconds."""
        if duration_s > 0:
            self.stop.wait(duration_s)
            if not self.stop.is_set():
                log.info("duration of %.0f s over, stopping", duration_s)
        else:
            self.stop.wait()

    def stop_all(self) -> None:
        """Ends the threads, closes the sockets, stops the servers -- and returns
        whatever state the start-up reached (it also runs when ``start`` failed
        halfway).  The servers are stopped before the context goes, and the
        context is destroyed rather than terminated: ``destroy`` closes every
        socket it owns, so a leaked one (a bind that failed halfway, a thread
        that died before it could close its socket) cannot block this forever
        (found in review, 2026-12-23: ``ctx.term()`` waited on a half-built
        PUB socket and the bpu_servers were never stopped)."""
        self.stop.set()
        for thread in self.threads:
            if thread.is_alive():
                thread.join(timeout=5.0)
        self.threads = []
        if self.state is not None and self.state.receiver is not None:
            self.state.receiver.close()
        if self.publisher is not None:
            self.publisher.close()
        if self.servers is not None:              # the children must not outlive the bridge (design 4.3)
            self.servers.stop()
        if self.ctx is not None:
            try:
                self.ctx.destroy(0)
            except zmq.ZMQError:
                pass
            self.ctx = None

    def __enter__(self) -> "Bridge":
        self.start()
        return self

    def __exit__(self, *exc) -> None:
        self.stop_all()


# ----------------------------------------------------------------------- main --

def control_endpoint(stream_endpoint: str) -> Optional[str]:
    """A's control channel is one port up from its stream (design.md 3.1):
    ``tcp://host:5555`` -> ``tcp://host:5556``."""
    try:
        scheme, rest = stream_endpoint.split("://", 1)
        host, port = rest.rsplit(":", 1)
        return f"{scheme}://{host}:{int(port) + 1}"
    except ValueError:
        return None


def camera_settings(args: argparse.Namespace) -> dict:
    """``x3_camera`` from the command line, the X3_CAMERA_* variables or
    config.local.json, else the board's camera (design.md 4.4)."""
    return {"node": args.camera_node or config.subsetting("x3_camera", "node", DEFAULT_CAMERA["node"]),
            "width": int(args.camera_width or config.subsetting("x3_camera", "width", DEFAULT_CAMERA["width"])),
            "height": int(args.camera_height or config.subsetting("x3_camera", "height", DEFAULT_CAMERA["height"])),
            "fps": int(args.camera_fps or config.subsetting("x3_camera", "fps", DEFAULT_CAMERA["fps"]))}


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Bridge on the RDK X3: frames from A and the local camera -> obs on 5557")
    ap.add_argument("--pi-stream", default=config.setting("pi_stream", "tcp://127.0.0.1:5555"),
                    help="where A publishes its frames (config pi_stream)")
    ap.add_argument("--pi-control", default=None,
                    help="A's control channel (default: the stream's port plus one)")
    ap.add_argument("--camera-node", default=None, help="room2 camera device (config x3_camera.node)")
    ap.add_argument("--camera-width", type=int, default=None)
    ap.add_argument("--camera-height", type=int, default=None)
    ap.add_argument("--camera-fps", type=int, default=None)
    ap.add_argument("--bind-obs", default=DEFAULT_OBS_BIND, help="PUB for obs / thumb (design.md 3.5)")
    ap.add_argument("--bind-ctrl", default=DEFAULT_CTRL_BIND, help="REP for the PC's control requests")
    ap.add_argument("--no-room1", action="store_true", help="do not receive A's frames")
    ap.add_argument("--no-room2", action="store_true", help="do not open the camera")
    ap.add_argument("--target-fps", type=float, default=None, help="initial target_fps for both rooms")
    ap.add_argument("--kps-conf-min", type=float, default=None, metavar="CONF",
                    help="BPU keypoints scored not above CONF are sent as invisible (design.md 3.2; default "
                         "%.2f, protocol.KPS_CONF_MIN_DEFAULT: chosen by the posture agreement, design.md 4.7)"
                         % P.KPS_CONF_MIN_DEFAULT)
    ap.add_argument("--max-persons", type=int, default=None)
    ap.add_argument("--thumbs", action="store_true", help="send thumbnails from the start")
    ap.add_argument("--empty-fps", type=float, default=EMPTY_FPS)
    ap.add_argument("--throttle-tol", type=float, default=THROTTLE_TOL_S, metavar="SECONDS",
                    help="tolerance of the target_fps throttle on the capture time in seconds (design.md 4.1: "
                         "%.3f; 0.002, the value until 2026-12-23, took every third frame of a 30 fps source, "
                         "and 0.007, until that afternoon, every second one on a clean beat but 13.6 fps once "
                         "A's stamps jitter)" % THROTTLE_TOL_S)
    ap.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0 = until a signal)")
    ap.add_argument("--log-level", default="INFO")
    return ap


def parse_args(argv=None) -> argparse.Namespace:
    args = build_arg_parser().parse_args(argv)
    if args.pi_control is None:
        args.pi_control = control_endpoint(args.pi_stream)
    return args


def initial_config(args: argparse.Namespace) -> P.BConfig:
    cfg = P.BConfig()
    if args.target_fps is not None:
        cfg.target_fps = {ROOM1: args.target_fps, ROOM2: args.target_fps}
    if args.kps_conf_min is not None:
        cfg.kps_conf_min = args.kps_conf_min
    if args.max_persons is not None:
        cfg.max_persons = args.max_persons
    if args.thumbs:
        cfg.thumbs = True
    cfg.__post_init__()                        # the same checks as set_config
    return cfg


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(threadName)s: %(message)s", datefmt="%H:%M:%S",
                        stream=sys.stderr)
    rooms = tuple(r for r, off in ((ROOM1, args.no_room1), (ROOM2, args.no_room2)) if not off)
    bridge = Bridge(initial_config(args), args.pi_stream, args.pi_control, camera_settings(args),
                    args.bind_obs, args.bind_ctrl, rooms, args.empty_fps, servers=None,
                    throttle_tol_s=args.throttle_tol)

    def on_signal(signum, frame):              # noqa: ARG001 - signal handler signature
        log.info("signal %s received, stopping", signum)
        bridge.stop.set()

    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        handler = getattr(signal, name, None)
        if handler is not None:
            try:
                signal.signal(handler, on_signal)
            except (ValueError, OSError):      # not the main thread / not on this platform
                pass
    try:
        bridge.start()
    except bpu.BpuError as e:
        log.error("cannot start: %s", e)
        return 1
    except zmq.ZMQError as e:
        log.error("cannot start: %s", e)
        return 1
    try:
        bridge.run(args.duration)
    except KeyboardInterrupt:
        log.info("interrupted")
    finally:
        bridge.stop_all()
    log.info("bridge stopped")
    return 0


if __name__ == "__main__":
    sys.exit(main())
