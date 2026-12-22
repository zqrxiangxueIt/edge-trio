"""Synthetic ``obs`` records on the wire, for the pipeline tests: the poses of
synth_pose.py wrapped in ``common.protocol.ObsRecord``, numbered the way B
numbers them, and a stand-in for B's control channel over real ZMQ.

Times: tests feed records with ``t_cap`` as if B's clock were the PC's
(``Pipeline(clock_offset=0.0)``, an offset given on purpose) and a receive
time ``t_cap + latency`` on both PC clocks.
"""

from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np
import zmq

import synth_pose as sp
from common.protocol import ObsRecord, Person, encode_obs_message

SESSION = "9f2c1a7e"
SESSION_2 = "1c2b3a4d"
W, H = 960, 540
B_MS = {"dec": 9.7, "pipe": 18.9, "body": 15.6, "post": 1.3, "total": 35.0}

STAND = sp.standing_front()                                   # foot point ~ (300, 413)
SIT = sp.sitting_side()                                       # on a chair, side view: foot point on the floor
SIT_DESK = sp.hide(sp.sitting_front(), sp.LOWER)              # behind a desk: legs hidden
SIT_DESK_BOX = sp.box_of(SIT_DESK, bottom=254.0)
LYING = sp.lying_side()
WALK = sp.standing_front(hip=(300.0, 300.0))


def wire_kps(kps) -> tuple:
    """(17, 3) array -> 17 (x, y, c) tuples of floats, as decode_obs gives."""
    return tuple(tuple(float(v) for v in p) for p in kps)


def make_person(pid: int, kps, box=None) -> Person:
    if kps is None:
        return Person(id=pid, box=tuple(box), score=0.9)
    return Person(id=pid, box=tuple(sp.box_of(kps) if box is None else box), score=0.9, kps=wire_kps(kps))


def make_obs(room: str, seq: int, t_cap, poses, *, session: str = SESSION, a_seq=None, t_base: float = 0.0,
             **over) -> ObsRecord:
    """One record.  ``poses`` is a list of keypoint arrays (or (kps, box) pairs,
    or None for a person without keypoints); [] is an explicit empty record.
    ``t_proc`` is ``t_cap + 35 ms`` (``t_base`` in place of a null t_cap).
    ``over`` replaces any ObsRecord field."""
    persons = []
    for i, p in enumerate(poses):
        if p is None:
            persons.append(make_person(i + 1, None, [200.0 + 40 * i, 100.0, 260.0 + 40 * i, 400.0]))
        elif isinstance(p, tuple):
            persons.append(make_person(i + 1, p[0], p[1]))
        else:
            persons.append(make_person(i + 1, p))
    kw = dict(session=session, room=room, seq=seq, t_cap=t_cap,
              t_proc=(t_cap if t_cap is not None else t_base) + 0.035,
              w=W, h=H, producer="bpu", b_ms=dict(B_MS), persons=tuple(persons))
    if room == "room1":
        kw.update(a_seq=a_seq, a_mode="raw", a_gate=None)
    kw.update(over)
    return ObsRecord(**kw)


class Stream:
    """One room's records, numbered like B numbers them: ``seq`` per record
    (``skip`` consumes numbers the way lost records do), ``a_seq`` per frame."""

    def __init__(self, room: str, session: str = SESSION, a_seq0: int = 100) -> None:
        self.room, self.session = room, session
        self.seq = 0
        self.a_seq = a_seq0

    def record(self, t_cap, poses, *, skip: int = 0, a_skip: int = 0, session: str | None = None, **over) -> ObsRecord:
        self.seq += 1 + skip
        self.a_seq += 1 + skip + a_skip
        a_seq = over.pop("a_seq", self.a_seq)
        return make_obs(self.room, self.seq, t_cap, poses, session=session or self.session,
                        a_seq=a_seq, **over)

    def lost(self, n: int = 1) -> None:
        """`n` records that B sent and the PC never got: their numbers are consumed."""
        self.seq += n
        self.a_seq += n


def rx_of(t: float, latency: float = 0.04) -> float:
    """The monotonic receive time ``feed`` uses for a record captured at t."""
    return t + latency + 5000.0


def feed(pipe, rec: ObsRecord, latency: float = 0.04, wall=None, rx=None):
    """Feed one record, received ``latency`` after its capture time (t_cap, or
    the t_base a null-t_cap record was built with; both are t_proc - 35 ms).
    wall = capture + latency unless given; rx on a monotonic axis.  Returns
    what the pipeline returns (the converted record, or None when refused)."""
    t = rec.t_proc - 0.035
    wall = t + latency if wall is None else wall
    rx = rx_of(t, latency) if rx is None else rx
    return pipe.feed_record(rec, rx=rx, wall=wall)


def sit_records(t0: float, seconds: float, fps: float = 15.0, kps=SIT):
    """[(t, [kps])] at fps from t0 for `seconds`, inclusive of both ends."""
    n = int(round(seconds * fps))
    return [(t0 + i / fps, [kps]) for i in range(n + 1)]


class FakeB:
    """B's control channel (design 3.4) on a loopback REP socket, for the
    tests of the clock probe and the status poll.

    ``off``: how far B's clock runs ahead of the PC's (seconds), put into
    ``t_reply``.  ``delay_s``: wait before answering (a slow B).  ``silent``:
    read nothing and answer nothing (a wedged B; requests sent meanwhile are
    not counted).  ``status_reply``: the JSON object answered to ``status``.
    ``requests`` counts what came in by cmd.
    """

    def __init__(self, off: float = 0.0, delay_s: float = 0.0, status_reply: dict | None = None,
                 ctx: zmq.Context | None = None) -> None:
        self.off, self.delay_s = float(off), float(delay_s)
        self.silent = False
        self.status_reply = status_reply if status_reply is not None else golden_status()
        self.requests: dict[str, int] = {}
        self._ctx = ctx or zmq.Context.instance()
        self._rep = self._ctx.socket(zmq.REP)
        self._rep.setsockopt(zmq.LINGER, 0)
        self.port = self._rep.bind_to_random_port("tcp://127.0.0.1")
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    @property
    def endpoint(self) -> str:
        return f"tcp://127.0.0.1:{self.port}"

    def _serve(self) -> None:
        poller = zmq.Poller()
        poller.register(self._rep, zmq.POLLIN)
        while not self._stop.is_set():
            if self.silent:
                time.sleep(0.02)          # a wedged B: reads nothing, so it answers nothing
                continue
            try:
                if not dict(poller.poll(timeout=50)):
                    continue
                if self.silent:
                    continue               # went silent during the wait: the request stays unread
                raw = self._rep.recv()
            except zmq.ZMQError:
                break
            try:
                req = json.loads(raw)
                cmd = req.get("cmd", "?")
            except ValueError:
                cmd = "?"
                req = {}
            self.requests[cmd] = self.requests.get(cmd, 0) + 1
            if self.delay_s:
                time.sleep(self.delay_s)
            if cmd == "ping":
                reply = {"ok": True, "t_reply": time.time() + self.off}
            elif cmd == "status":
                reply = self.status_reply
            else:
                reply = {"ok": False, "error": "unknown cmd"}
            try:
                self._rep.send(json.dumps(reply, separators=(",", ":")).encode("utf-8"))
            except zmq.ZMQError:
                break

    def close(self) -> None:
        self._stop.set()
        self._thread.join(2.0)
        self._rep.close(linger=0)


def golden_status() -> dict:
    """The status reply of tests/fixtures/ctrl_replies_golden.jsonl (design 3.4's example)."""
    path = Path(__file__).resolve().parent / "fixtures" / "ctrl_replies_golden.jsonl"
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            d = json.loads(line)
            if d.get("ok") and "rooms" in d:
                return d
    raise RuntimeError("no status reply in the golden file")


def jittered_walk(t: float, kps=WALK, rng: np.random.Generator | None = None) -> np.ndarray:
    """A standing figure moved along x by 100 px/s (1.7 torso lengths per
    second): walking to the motion classifier."""
    return sp.shifted(kps, dx=100.0 * t)
