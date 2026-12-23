"""End-to-end smoke test on the real boards (docs/design.md 0, the acceptance of the
"through" batch): power on from the PC, records of both rooms at the PC, power off,
nothing left on the boards.

    python scripts/smoke_e2e.py                       # 20 s, power through pc/power.py
    python scripts/smoke_e2e.py --duration 30 --web   # power through a dashboard server's button API
    python scripts/smoke_e2e.py --save data/obs_smoke/e2e.jsonl

What it does:

    1. power on -- ``PowerManager.on()`` (what the dashboard's button calls; with
       ``--web`` a ``pc.app`` server is started for the run and asked ``POST
       /api/power/on``, so the button's own path is exercised).  on() only answers "on"
       once B's status says it is running, A is reachable and frames come from A.
    2. subscribe to B's ``obs`` records for ``--duration`` seconds and decode every one
       (``protocol.decode_obs_message``); the pipeline keeps its own count of the same
       stream.
    3. B's ``status`` (A's last frame age, A reachable, CPU, BPU, per-room frame rate)
       and the pipeline's snapshot (what the dashboard shows).
    4. power off, then ask both boards what is still running and listening.
    5. print the numbers and the verdict.

Printed per room: B's processed frame rate (``status``), the record rate split into
records with a person and records without, records lost by ``seq`` (and by ``a_seq``
for room1), the latency ``t_proc - t_cap`` (B's own clock, p50 / p95) and ``t_rx -
t_cap`` on the PC's clock (with the pipeline's measured ``off_bp``), the share of
records that saw a person; then B's status, per room the frames it processed, how
many were dropped and how many of those were due (design.md 3.4, 2026-12-23: only
the due ones are work a worker that kept up would have done), how many of the
processed frames showed a person, and the input rate.  Whether a person is in the
picture is reported, not judged.  One line per board says what the link from the PC
was like during the run (``ping`` 20 times each: loss, p50 / min / avg / max round
trip) -- the boards are on Wi-Fi, and on 2026-12-22 a bad link to the X3 looked
exactly like a bridge that could not reach A.

Exit status 0 iff (docs/design.md 0, "第二批"跑通"的验收", in the default configuration):

    * B's worker processed at least ``--min-fps`` frames a second in each room (the
      ``fps`` of B's ``status``), whatever is in the picture;
    * the records arrive at the cadence of design 3.2: records without a person come at
      the ``empty_fps`` cadence (1.0 a second by default, 0.5 to 1.5 allowed), records
      with a person are not thinned (when B sees a person on consecutive processed
      frames their records come at the processing rate; thinned ones would all lie
      ``1 / empty_fps`` apart), nothing is lost by ``seq``;
    * no record failed to decode (here or in the pipeline) and nothing failed in the
      pipeline;
    * after the power-off no process of the project and none of its ports is left on
      either board (and both boards answered).
Otherwise 1; 2 for a bad command line.

Why the record rate is not the gate: by design (3.2) B sends a record without a person
at most ``empty_fps`` times a second, so a room where nobody stands has about one
record a second however fast the chain runs -- the earlier "at least 5 records a second
in both rooms" could not hold in an empty room (design.md 0, 2026-12-23).  The
processed frame rate is the gate for both rooms; the record rate only for records with
a person.

``--empty-fps N`` (B started with ``--empty-fps N``: a record for every processed
frame), ``--throttle-tol S`` (B's throttle tolerance, design 4.1) and ``--sample-every
N`` (A sends every Nth camera frame) are there for experiments: with ``--empty-fps``
the empty cadence is not judged.  None of them with ``--web``: the button starts the
boards with the design's values.
"""

from __future__ import annotations

import argparse
import base64
import json
import logging
import os
import re
import socket
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import zmq

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import config, protocol as P  # noqa: E402
from b_edge.bridge_main import THROTTLE_TOL_S  # noqa: E402

DEFAULT_DURATION_S = 20.0
DEFAULT_MIN_FPS = 5.0            # design.md 0: frames per second B's worker must process in each room
DEFAULT_EMPTY_FPS = 1.0          # design.md 3.2: records without a person, at most this many a second
EMPTY_RATE_LO, EMPTY_RATE_HI = 0.5, 1.5     # design.md 0: the empty cadence, as a multiple of empty_fps
PERSON_THINNED_MIN = 3           # thinned person records are told from missed detections only with this many
STATUS_ATTEMPTS = 3              # B's status at the end of the window: the link may drop a request
LINK_PINGS = 20                  # per board, during the run
STAGES = P.B_MS_STAGES + ("total",)


# --------------------------------------------------------------- statistics --

def pct(values_ms, q):
    """The q-th percentile in ms, rounded to 0.1; None when there is nothing to take it of."""
    return round(float(np.percentile(values_ms, q)), 1) if values_ms else None


def room_stats(pairs, off_bp: float | None = None, window: tuple | None = None) -> dict:
    """One room's records ``[(ObsRecord, t_rx), ...]`` in arrival order -> the numbers
    printed for it.  ``off_bp`` (t_B - t_PC, the pipeline's clock probe) makes the
    "to the PC" latency; without it only B's own ``t_proc - t_cap`` is known.
    ``window`` = (start, end) of the collection on the PC's clock: the silence before
    the room's first record and after its last one are part of its cadence."""
    recs = [r for r, _ in pairs]
    n = len(recs)
    rx = [t for _, t in pairs]
    span = rx[-1] - rx[0] if n >= 2 else 0.0
    seqs = [r.seq for r in recs]
    with_person = [r for r in recs if r.persons]
    e2e = [(r.t_proc - r.t_cap) * 1000.0 for r in recs if r.t_cap is not None]
    to_pc = [(t - (r.t_cap - off_bp)) * 1000.0 for r, t in pairs if r.t_cap is not None and off_bp is not None]
    visible = [sum(1 for k in p.kps if k[2] > 0) for r in with_person for p in r.persons if p.kps]
    # The cadence of 3.2, on B's clock (t_proc): consecutive records with a person, and
    # consecutive records without a person that no record with a person separates.
    person_gaps = [b.t_proc - a.t_proc for a, b in zip(with_person, with_person[1:])]
    empty_gaps, last_empty = [], None
    for r in recs:
        if r.persons:
            last_empty = None                 # the first empty record after a person goes out at once
        else:
            if last_empty is not None:
                empty_gaps.append(r.t_proc - last_empty)
            last_empty = r.t_proc
    empty = n - len(with_person)
    out = {
        "records": n,
        "fps": round((n - 1) / span, 2) if span > 0 else 0.0,
        "span_s": round(span, 2),
        "seq": [seqs[0], seqs[-1]] if seqs else None,
        "dropped": sum(max(0, b - a - 1) for a, b in zip(seqs, seqs[1:])),      # by seq: B sent it, it did not arrive
        "records_with_person": len(with_person),
        "records_empty": empty,
        "person_rate": round(len(with_person) / span, 2) if span > 0 else 0.0,  # over the window
        "empty_rate": round(empty / span, 2) if span > 0 else 0.0,              # over the window
        "person_min_gap_s": round(min(person_gaps), 3) if person_gaps else None,   # consecutive records with a person
        "person_pair_rate": round(1.0 / min(person_gaps), 1) if person_gaps and min(person_gaps) > 0 else None,
        "empty_gap_min_s": round(min(empty_gaps), 3) if empty_gaps else None,   # consecutive records without a person
        "empty_gap_max_s": round(max(empty_gaps), 3) if empty_gaps else None,
        "empty_stretch_rate": round(len(empty_gaps) / sum(empty_gaps), 2) if empty_gaps and sum(empty_gaps) > 0 else None,
        "person_share": round(len(with_person) / n, 3) if n else None,
        "persons_max": max((len(r.persons) for r in recs), default=0),
        "ids": sorted({p.id for r in recs for p in r.persons}),
        "kps_visible_median": float(np.median(visible)) if visible else None,
        "t_cap_null": sum(1 for r in recs if r.t_cap is None),
        "e2e_ms_p50": pct(e2e, 50), "e2e_ms_p95": pct(e2e, 95),           # B's clock: t_proc - t_cap
        "to_pc_ms_p50": pct(to_pc, 50), "to_pc_ms_p95": pct(to_pc, 95),   # the PC's clock: t_rx - t_cap
        "sessions": sorted({r.session for r in recs}),
        "a_mode": sorted({r.a_mode for r in recs if r.a_mode is not None}),
        "ms_p50": {k: pct([r.b_ms[k] for r in recs if r.b_ms.get(k) is not None], 50) for k in STAGES},
    }
    if recs and recs[0].room == "room1":
        aseqs = [r.a_seq for r in recs if r.a_seq is not None]
        out["a_dropped"] = sum(max(0, b - a - 1) for a, b in zip(aseqs, aseqs[1:]))   # A's frames without a record
    out["lead_s"] = round(rx[0] - window[0], 3) if n and window else None   # window start -> first record
    out["tail_s"] = round(window[1] - rx[-1], 3) if n and window else None   # last record -> window end
    return out


def b_summary(st) -> dict:
    """What is printed of B's status reply (design 3.4)."""
    rooms = {}
    for room in P.ROOMS:
        r = st.rooms[room]
        info = {"fps": round(r.fps, 2), "dropped": r.dropped, "dropped_due": r.dropped_due, "seq": r.seq,
                "rx_kb_per_s": round(r.rx_kb_per_s, 1), "frames": r.frames, "frames_with_person": r.frames_with_person,
                "ms_p50": {k: r.ms_p50.get(k) for k in STAGES}}
        if room == "room1":
            info["a_last_frame_age_s"] = r.a_last_frame_age_s
        rooms[room] = info
    return {"session": st.session, "uptime_s": round(st.uptime_s, 1), "running": st.running,
            "a_reachable": st.a_reachable, "a_mode": st.a_mode, "off_ab": st.off_ab, "off_ab_age_s": st.off_ab_age_s,
            "cpu_pct": st.cpu_pct, "bpu_core_ratio": list(st.bpu.core_ratio), "bpu_restarts": st.bpu.restarts,
            "rooms": rooms}


def dashboard_summary(snap: dict) -> dict:
    """What the pipeline made of the same stream (``Pipeline.snapshot()``): per room the
    state and the persons it tracks; the link counters; the usage."""
    rooms = {}
    for room, r in snap["rooms"].items():
        rooms[room] = {"state": r["state"], "unclocked": r["unclocked"], "dwell_s": round(r["dwell_s"], 1),
                       "persons": [{"id": p["id"], "posture": p["posture"], "motion": p["motion"],
                                    "location": p["location"], "sit_s": round(p["sit_s"], 1), "held": p["held"]}
                                   for p in r["persons"]]}
    link, usage = snap["link"], snap["usage"]
    return {"session": snap["session"], "clock": {k: snap["clock"].get(k) for k in ("off_bp", "rtt_s", "age_s")},
            "rooms": rooms, "sit_alerts": len(snap["sit_alerts"]), "events": len(snap["events"]),
            "obs": link["obs"], "decode_errors": link["decode_errors"], "processing_errors": link["processing_errors"],
            "unknown_version": link["unknown_version"], "control_errors": link["control_errors"],
            "b_status_errors": link["b_status_errors"],
            "usage": {k: round(v, 1) for k, v in usage.items() if k != "dwell_s"},
            "usage_dwell_s": {k: round(v, 1) for k, v in usage["dwell_s"].items()},
            "link_rooms": {room: {"fps": l["fps"], "dropped": l["dropped"], "a_dropped": l["a_dropped"],
                                  "e2e_p50_s": l["e2e_p50_s"]} for room, l in link["rooms"].items()}}


def verdict(rooms: dict, decode_errors: int, processing_errors: int, boards: dict | None, min_fps: float,
            *, b_fps: dict | None = None, empty_fps: float = DEFAULT_EMPTY_FPS, cadence: bool = True,
            expected=P.ROOMS) -> list:
    """Why the run does not pass; [] when it does (the exit status follows this).

    design.md 0: B's processed frame rate (``b_fps``, from B's ``status``) is the gate
    for every room, whatever is in the picture.  The record rate is judged on the
    cadence of 3.2 only: records without a person at ``empty_fps`` a second (0.5 to
    1.5 times that), records with a person never thinned -- thinned ones would all lie
    ``1 / empty_fps`` apart, which is told from missed detections only with
    ``PERSON_THINNED_MIN`` or more of them (fewer: not judged).  ``cadence`` False:
    the empty cadence is not judged (B was started with another ``--empty-fps``)."""
    fails = []
    lo, hi = EMPTY_RATE_LO * empty_fps, EMPTY_RATE_HI * empty_fps        # empty records a second
    for room in expected:
        st = rooms.get(room) or {}
        if not st.get("records"):
            fails.append(f"{room}: 没有收到记录")
            continue
        fps = (b_fps or {}).get(room)
        if fps is None:
            fails.append(f"{room}: 拿不到 B 的 status，处理帧率没法确认")
        elif fps < min_fps:
            fails.append(f"{room}: B 的处理帧率 {fps:.2f} 帧/秒，低于 {min_fps:g}")
        if st["dropped"]:
            fails.append(f"{room}: 按 seq 丢了 {st['dropped']} 条记录")
        if len(st["sessions"]) > 1:
            fails.append(f"{room}: B 的 session 中途变了（{', '.join(st['sessions'])}）")
        seen, gap = st["records_with_person"], st["person_min_gap_s"]
        if seen >= PERSON_THINNED_MIN and (gap is None or gap >= 1.0 / empty_fps):
            fails.append(f"{room}: 有人的记录 {seen} 条，相邻两条最少也隔 {gap:.2f} 秒，像是被节流了")
        if cadence and st["empty_gap_max_s"] is not None:
            if st["empty_gap_max_s"] > 1.0 / lo:
                fails.append(f"{room}: 没人的记录最大间隔 {st['empty_gap_max_s']:.2f} 秒，超过 {1.0 / lo:.1f} 秒（每秒 {lo:g} 条的下限）")
            if st["empty_gap_min_s"] < 1.0 / hi:
                fails.append(f"{room}: 没人的记录最小间隔 {st['empty_gap_min_s']:.2f} 秒，快过每秒 {hi:g} 条的上限")
            rate = st["empty_stretch_rate"]
            if rate is not None and not lo <= rate <= hi:
                fails.append(f"{room}: 没人的记录每秒 {rate:.2f} 条，不在 {lo:g}–{hi:g} 条")
        # the silence before the first record and after the last one is a gap too (the
        # room went silent at the edge of the window: a stall the gaps in between cannot show)
        if cadence and st.get("tail_s") is not None and st["tail_s"] > 1.0 / lo:
            fails.append(f"{room}: 最后一条记录之后 {st['tail_s']:.2f} 秒没有记录（窗口结尾）")
        if cadence and st.get("lead_s") is not None and st["lead_s"] > 1.0 / lo:
            fails.append(f"{room}: 窗口开始后 {st['lead_s']:.2f} 秒才有第一条记录")
    if decode_errors:
        fails.append(f"解码错误 {decode_errors} 条")
    if processing_errors:
        fails.append(f"处理错误 {processing_errors} 条")
    for name, b in (boards or {}).items():         # None: the boards were not asked (yet)
        if not b.get("reachable"):
            fails.append(f"{name}: 关机后连不上，没法确认没有残留进程（{b.get('error')}）")
        elif not b.get("clean"):
            fails.append(f"{name}: 关机后还有残留：进程 {b.get('processes')}，端口 {b.get('ports')}")
    return fails


# -------------------------------------------------------------- collecting --

class Collector(threading.Thread):
    """Every ``obs`` of B's record socket for ``duration_s`` seconds, decoded as it
    arrives: ``pairs`` holds ``[(ObsRecord, t_rx)]``, ``errors`` what did not decode."""

    def __init__(self, endpoint: str, duration_s: float, keep_parts: bool = False) -> None:
        super().__init__(name="smoke-collector", daemon=True)
        self.endpoint, self.duration_s, self.keep_parts = endpoint, duration_s, keep_parts
        self.pairs: list = []
        self.errors: list = []
        self.parts: list = []                      # (parts, t_rx) when keep_parts: a recording
        self.other: dict = {}
        self.started_at: float | None = None
        self.ended_at: float | None = None

    def run(self) -> None:
        ctx = zmq.Context()
        sub = ctx.socket(zmq.SUB)
        sub.setsockopt_string(zmq.SUBSCRIBE, P.TOPIC_OBS)
        sub.setsockopt(zmq.RCVHWM, 100000)           # a measurement must not drop
        sub.setsockopt(zmq.LINGER, 0)
        sub.connect(self.endpoint)
        self.started_at = time.time()
        end_wall = self.started_at + self.duration_s   # what may count
        end_mono = time.monotonic() + self.duration_s  # when to stop waiting
        try:
            while True:
                left = end_mono - time.monotonic()
                if left <= 0:
                    break
                if not sub.poll(int(min(left, 0.5) * 1000)):
                    continue
                parts = sub.recv_multipart()
                t_rx = time.time()
                if t_rx >= end_wall:
                    break                            # arrived after the window
                topic = bytes(parts[0]).decode("utf-8", "replace")
                if topic != P.TOPIC_OBS:
                    self.other[topic] = self.other.get(topic, 0) + 1
                    continue
                if self.keep_parts:
                    self.parts.append((parts, t_rx))
                try:
                    self.pairs.append((P.decode_obs_message(parts), t_rx))
                except ValueError as e:
                    self.errors.append(f"{type(e).__name__}: {e}")
        finally:
            self.ended_at = time.time()
            sub.close(0)
            ctx.term()


def by_room(pairs) -> dict:
    out = {room: [] for room in P.ROOMS}
    for rec, t_rx in pairs:
        if rec.room in out:
            out[rec.room].append((rec, t_rx))
    return out


# -------------------------------------------------------------------- link --

_RE_REPLY_MS = re.compile(r"(?:时间|time)[=<](\d+(?:\.\d+)?)\s*ms")      # one reply: time=4ms / 时间=4ms / time=4.2 ms
_RE_COUNTS_WIN = re.compile(r"(?:已发送|Sent)\D*(\d+)\D+?(?:已接收|Received)\D*(\d+)")          # Sent = 20, Received = 4
_RE_COUNTS_LINUX = re.compile(r"(\d+)\s+packets?\s+transmitted,\s+(\d+)\s+(?:packets?\s+)?received")   # 2 transmitted, 2 received


def parse_ping(text: str) -> dict:
    """What a system ``ping`` printed (Windows in Chinese or English, Linux): the loss
    and the round trips of the replies -- p50 (median), minimum, average, maximum in ms.
    What cannot be found is None."""
    counts = _RE_COUNTS_WIN.search(text) or _RE_COUNTS_LINUX.search(text)
    loss = re.search(r"(\d+)%", text)
    times = [float(t) for t in _RE_REPLY_MS.findall(text)]
    out = {"sent": int(counts.group(1)) if counts else None, "received": int(counts.group(2)) if counts else None,
           "loss_pct": int(loss.group(1)) if loss else None,
           "p50_ms": round(float(np.median(times)), 1) if times else None}
    if times:
        out.update(min_ms=round(min(times), 1), avg_ms=round(sum(times) / len(times), 1), max_ms=round(max(times), 1))
    else:                                                # no reply lines: the summary (Windows order: min, max, avg)
        m = re.search(r"(\d+)ms\D+(\d+)ms\D+(\d+)ms", text)
        if m:
            out.update(min_ms=int(m.group(1)), max_ms=int(m.group(2)), avg_ms=int(m.group(3)))
    for k in ("min_ms", "avg_ms", "max_ms"):
        out.setdefault(k, None)
    return out


def link_probe(host: str, n: int = LINK_PINGS, run=None) -> dict:
    """``ping`` from this PC to `host`, `n` times, while the records flow: the link's
    condition during the run (``parse_ping`` of what it printed, plus the host)."""
    cmd = (["ping", "-n", str(n), "-w", "1000", host] if os.name == "nt" else ["ping", "-c", str(n), "-W", "1", host])
    run = run or (lambda argv: subprocess.run(argv, capture_output=True, timeout=n * 3 + 10))
    try:
        r = run(cmd)
        raw = r.stdout if isinstance(r.stdout, bytes) else str(r.stdout).encode()
        text = raw.decode("oem" if os.name == "nt" else "utf-8", "replace") + "\n" + \
            (r.stderr.decode("oem" if os.name == "nt" else "utf-8", "replace") if isinstance(r.stderr, bytes) else str(r.stderr or ""))
    except (OSError, subprocess.TimeoutExpired) as e:
        return {"host": host, "error": f"{type(e).__name__}: {e}"}
    out = {"host": host}
    out.update(parse_ping(text))
    if out["loss_pct"] is None and not any(out[k] is not None for k in ("p50_ms", "min_ms", "avg_ms")):
        out["error"] = text.strip()[-160:] or f"ping exited with {getattr(r, 'returncode', '?')}"
    return out


def probe_links(hosts: dict, n: int = LINK_PINGS, run=None) -> dict:
    """``link_probe`` of every ``{name: host}`` at once (threads); {} without hosts."""
    if not hosts:
        return {}
    out = {}
    with ThreadPoolExecutor(len(hosts)) as ex:
        futures = {name: ex.submit(link_probe, host, n, run) for name, host in hosts.items()}
        for name, f in futures.items():
            out[name] = f.result()
    return out


def write_recording(path: Path, parts) -> None:
    """What ``scripts/record_obs.py`` would have written (design 3.6), for a replay later."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as f:
        for msg, t_rx in parts:
            f.write(json.dumps({"topic": P.TOPIC_OBS, "t_rx": t_rx,
                                "parts": [base64.b64encode(bytes(p)).decode("ascii") for p in msg]},
                               separators=(",", ":")) + "\n")


# ------------------------------------------------------------------ systems --

def history_summary(store) -> dict:
    """What the run left in the history (design 5.5): one session, ended, its segments."""
    rows = store.sessions(1000)
    last = rows[-1] if rows else None
    return {"sessions": len(rows), "last_session_b": last["session_b"] if last else None,
            "last_ended": bool(last and last["ended_at"] is not None),
            "segments": len(store.segments(last["id"])) if last else 0,
            "events": len(store.events(last["id"])) if last else 0}


class DirectSystem:
    """Power through pc/power.py with the dashboard's own wiring (``default_power``)."""

    kind = "direct"

    def __init__(self, db: Path, b_args=(), a_args=()) -> None:
        from pc.app import default_power
        self._wiring = default_power(db=db, b_args=b_args, a_args=a_args)

    def on(self) -> dict:
        return self._wiring.power.on()

    def off(self) -> dict:
        return self._wiring.power.off()

    def snapshot(self) -> dict | None:
        pipe = self._wiring.power.pipeline()
        return pipe.snapshot() if pipe is not None else None

    def board_state(self) -> dict:
        return self._wiring.power.board_state()

    def history(self) -> dict:
        return history_summary(self._wiring.history)

    def close(self) -> None:
        self._wiring.history.close()


_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))     # never through a proxy


def http(method: str, url: str, timeout: float = 30.0):
    """One request; the answer as JSON (or text when it is not JSON).  ``HTTPError``
    and ``URLError`` propagate."""
    req = urllib.request.Request(url, method=method, headers={"Content-Type": "application/json"})
    with _OPENER.open(req, timeout=timeout) as r:
        raw = r.read().decode("utf-8")
    try:
        return json.loads(raw)
    except ValueError:
        return raw


def free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class WebSystem:
    """Power through a dashboard server started for the run: the button's own path
    (``POST /api/power/on`` / ``off``, ``GET /api/status``)."""

    kind = "web"

    def __init__(self, db: Path, workdir: Path) -> None:
        self.db, self.workdir = db, workdir
        self.port = free_port()
        self.base = f"http://127.0.0.1:{self.port}"
        self.proc: subprocess.Popen | None = None
        self.log = workdir / "dashboard.log"

    def start(self) -> None:
        kwargs = {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}
        with self.log.open("wb") as log:
            self.proc = subprocess.Popen(
                [sys.executable, "-m", "pc.app", "--host", "127.0.0.1", "--port", str(self.port), "--db", str(self.db)],
                cwd=str(ROOT), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, **kwargs)
        deadline = time.monotonic() + 60.0
        while time.monotonic() < deadline:
            if self.proc.poll() is not None:
                raise RuntimeError(f"dashboard exited at once (code {self.proc.returncode}); log: {self.log}")
            try:
                if http("GET", self.base + "/api/health", timeout=2.0) == "ok":
                    return
            except OSError:
                time.sleep(0.3)
        raise RuntimeError(f"dashboard did not answer /api/health within 60 s; log: {self.log}")

    def on(self) -> dict:
        return http("POST", self.base + "/api/power/on", timeout=300.0)

    def off(self) -> dict:
        return http("POST", self.base + "/api/power/off", timeout=300.0)

    def snapshot(self) -> dict | None:
        return http("GET", self.base + "/api/status", timeout=10.0)

    def board_state(self) -> dict:
        from pc.power import PowerManager
        return PowerManager(setting=config.setting).board_state()      # asks the boards; no pipeline, no store

    def history(self) -> dict:
        from pc.history import HistoryStore
        store = HistoryStore(self.db)
        try:
            return history_summary(store)
        finally:
            store.close()

    def close(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(10.0)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(10.0)


# --------------------------------------------------------------------- run --

def run_smoke(system, endpoint: str, duration_s: float, min_fps: float, *, save: Path | None = None,
              b_control: str | None = None, link_hosts: dict | None = None, ping_run=None,
              empty_fps: float = DEFAULT_EMPTY_FPS, cadence: bool = True) -> tuple:
    """The whole run over `system`; returns ``(report, exit status)``.  Whatever happens,
    the system is switched off and both boards are asked before this returns.
    ``link_hosts`` ({name: host}, default x3_host / pi_host of the config) are pinged
    from the PC while the records flow: the link's condition during the run.
    ``empty_fps`` is what B was started with (the design's 1.0 unless ``--empty-fps``
    was given) and ``cadence`` False means the empty cadence is not judged."""
    report: dict = {"mode": system.kind, "duration_s": duration_s, "min_fps": min_fps, "records": endpoint,
                    "b_args": list(getattr(system, "_wiring", None) and system._wiring.power._b_args or ()),
                    "a_args": list(getattr(system, "_wiring", None) and system._wiring.power._a_args or ()),
                    "empty_fps": empty_fps, "cadence_judged": cadence}
    if link_hosts is None:
        link_hosts = {name: config.setting(key) for name, key in (("x3", "x3_host"), ("pi", "pi_host"))
                      if config.setting(key)}
    failures: list = []
    on, boards, collected = None, None, False
    try:
        t0 = time.time()
        on = system.on()
        report["on"], report["power_on_s"] = on, round(time.time() - t0, 1)
        if on.get("power") != "on":
            failures.append(f"开机没有成功：{on.get('detail')}")
        else:
            collected = True
            collector = Collector(endpoint, duration_s, keep_parts=save is not None)
            collector.start()
            link: dict = {}
            probing = threading.Thread(target=lambda: link.update(probe_links(link_hosts, run=ping_run)), daemon=True)
            probing.start()                                # during the run, in parallel
            collector.join(duration_s + 30.0)
            probing.join(LINK_PINGS * 3 + 20.0)
            report["link"] = link
            report["collected_s"] = round(collector.ended_at - collector.started_at, 2) if collector.ended_at else None
            if save is not None:
                write_recording(save, collector.parts)
                report["saved"] = str(save)
            off_bp = None
            try:                                    # the dashboard's view, while everything still runs
                snap = system.snapshot()
                report["dashboard"] = dashboard_summary(snap) if snap else None
                off_bp = (snap or {}).get("clock", {}).get("off_bp")
            except Exception as e:                  # noqa: BLE001 - reported, the run goes on
                report["dashboard_error"] = f"{type(e).__name__}: {e}"
            try:
                from pc.pipeline import ControlClient
                client = ControlClient(b_control or config.setting("b_control"))
                last_error = None
                for attempt in range(STATUS_ATTEMPTS):                 # the link may drop one request (2026-12-23: one 3 s timeout)
                    try:
                        report["b"] = b_summary(client.status(3.0))
                        break
                    except Exception as e:              # noqa: BLE001 - ControlError, TimeoutError, ZMQError, ValueError
                        last_error = e
                        time.sleep(1.0)
                if "b" not in report:
                    raise last_error
            except Exception as e:                      # noqa: BLE001
                report["b_error"] = f"{type(e).__name__}: {e}"
            window = (collector.started_at, collector.started_at + duration_s)
            rooms = {room: room_stats(pairs, off_bp, window) for room, pairs in by_room(collector.pairs).items()}
            report["rooms"], report["other_topics"] = rooms, collector.other
            dash = report.get("dashboard") or {}
            report["decode_errors"] = (len(collector.errors) + int(dash.get("decode_errors") or 0)
                                       + int(dash.get("unknown_version") or 0))
            report["decode_error_samples"] = collector.errors[:5]
            report["processing_errors"] = int(dash.get("processing_errors") or 0)
            b = report.get("b") or {}
            b_fps = {room: b.get("rooms", {}).get(room, {}).get("fps") for room in P.ROOMS}   # None: no status
            report["b_fps"] = b_fps
            failures += verdict(rooms, report["decode_errors"], report["processing_errors"], None, min_fps,
                                b_fps=b_fps, empty_fps=empty_fps, cadence=cadence)
    except KeyboardInterrupt:
        failures.append("interrupted")
    except Exception as e:                          # noqa: BLE001 - the boards must still be stopped
        failures.append(f"{type(e).__name__}: {e}")
    finally:
        try:
            report["off"] = system.off()
        except Exception as e:                      # noqa: BLE001
            report["off_error"] = f"{type(e).__name__}: {e}"
            failures.append(f"关机没有成功：{type(e).__name__}: {e}")
        try:
            boards = report["boards"] = system.board_state()
        except Exception as e:                      # noqa: BLE001
            report["boards_error"] = f"{type(e).__name__}: {e}"
            failures.append(f"关机后没法问板子：{type(e).__name__}: {e}")
        try:
            report["history"] = system.history()
        except Exception as e:                      # noqa: BLE001
            report["history_error"] = f"{type(e).__name__}: {e}"
    if collected and boards is not None:
        failures += verdict({}, 0, 0, boards, min_fps, expected=())    # the boards, once the off() is done
    report["failures"] = failures
    return report, (0 if not failures else 1)


# ------------------------------------------------------------------- print --

def fmt_report(report: dict) -> str:
    extra = "".join(f", {k[0].upper()} args {' '.join(v)}" for k, v in (("b_args", report.get("b_args") or ()),
                                                                      ("a_args", report.get("a_args") or ())) if v)
    lines = [f"smoke_e2e: mode {report['mode']}, duration {report['duration_s']:g} s, "
             f"min {report['min_fps']:g} records/s, records at {report['records']}{extra}"]
    on = report.get("on") or {}
    lines.append(f"power on: {on.get('power')} in {report.get('power_on_s')} s -- {on.get('detail')}")
    for room in P.ROOMS:
        st = (report.get("rooms") or {}).get(room)
        if not st:
            lines.append(f"{room}: no records")
            continue
        b_fps = (report.get("b_fps") or {}).get(room)
        pair = ("no two in a row" if st["person_min_gap_s"] is None
                else f"fastest consecutive pair {st['person_min_gap_s']} s apart = {st['person_pair_rate']}/s")
        gaps = ("no two in a row" if st["empty_gap_max_s"] is None
                else f"consecutive empty records {st['empty_gap_min_s']}–{st['empty_gap_max_s']} s apart")
        edge = ""
        if st.get("tail_s") is not None and max(st["lead_s"], st["tail_s"]) > 1.0:
            edge = f"; first record {st['lead_s']:.2f} s after the window began, last one {st['tail_s']:.2f} s before it ended"
        lines.append(f"{room}: B processed {b_fps if b_fps is not None else '?'} frames/s; "
                     f"records {st['records']} in {st['span_s']} s = {st['fps']} records/s: "
                     f"with a person {st['records_with_person']} ({st['person_rate']}/s over the window; {pair}), "
                     f"without {st['records_empty']} ({st['empty_rate']}/s; {gaps}{edge})")
        lost = f"lost by seq {st['dropped']}"
        if "a_dropped" in st:
            lost += f", by a_seq {st['a_dropped']}"
        share = "n/a" if st["person_share"] is None else f"{st['person_share'] * 100:.1f}%"
        lines.append(f"    {lost}; e2e (t_proc - t_cap) p50 {st['e2e_ms_p50']} ms p95 {st['e2e_ms_p95']} ms; "
                     f"to the PC (t_rx - t_cap) p50 {st['to_pc_ms_p50']} ms p95 {st['to_pc_ms_p95']} ms; "
                     f"records with a person {st['records_with_person']}/{st['records']} ({share}), "
                     f"persons max {st['persons_max']}, ids {st['ids']}, sessions {st['sessions']}")
    b = report.get("b")
    if b:
        r1, r2 = b["rooms"]["room1"], b["rooms"]["room2"]

        def room_line(name, r):
            due = "?" if r.get("dropped_due") is None else r["dropped_due"]       # None: a bridge without the field yet
            counts = r.get("frames"), r.get("frames_with_person")
            frames = (f"{counts[0]} in the window, {counts[1]} with a person" if None not in counts
                      else "? in the window, ? with a person")
            return (f"{name} {r['fps']} fps (frames the worker processed), dropped {r['dropped']} ({due} of them due), "
                    f"{frames}, {r['rx_kb_per_s']} KB/s")

        lines.append(f"B status: session {b['session']} up {b['uptime_s']} s, A reachable {b['a_reachable']} "
                     f"(mode {b['a_mode']}, last frame {r1['a_last_frame_age_s']} s ago, off_ab {b['off_ab']} s "
                     f"measured {b['off_ab_age_s']} s ago); CPU {b['cpu_pct']}%, BPU cores {b['bpu_core_ratio']}, "
                     f"restarts {b['bpu_restarts']}")
        lines.append("B rooms: " + room_line("room1", r1) + "; " + room_line("room2", r2)
                     + "   (dropped: frames overwritten in the slot or lost to the BPU; due: the ones a worker that "
                       "kept up would have processed, design.md 3.4)")
    elif report.get("b_error"):
        lines.append(f"B status: not available ({report['b_error']})")
    d = report.get("dashboard")
    if d:
        for room, r in d["rooms"].items():
            who = ", ".join(f"#{p['id']} {p['posture']}/{p['motion']} sat {p['sit_s']}s" for p in r["persons"]) or "-"
            lines.append(f"dashboard {room}: {r['state']}" + (" (unclocked)" if r["unclocked"] else "")
                         + f" [{who}], dwell {r['dwell_s']} s")
        lines.append(f"dashboard link: obs {d['obs']}, decode errors {d['decode_errors']}, processing errors "
                     f"{d['processing_errors']}, clock {d['clock']}; usage {d['usage']}, dwell {d['usage_dwell_s']}")
    elif report.get("dashboard_error"):
        lines.append(f"dashboard: not available ({report['dashboard_error']})")
    lines.append(f"decode errors {report.get('decode_errors')} (samples: {report.get('decode_error_samples')}), "
                 f"processing errors {report.get('processing_errors')}")
    off = report.get("off")
    if off:
        lines.append(f"power off: {off.get('power')} -- {off.get('detail')}")
    for name, st in (report.get("boards") or {}).items():
        lines.append(f"board {name}: {'clean' if st.get('clean') else 'NOT clean'}; reachable {st.get('reachable')}, "
                     f"processes {st.get('processes')}, ports {st.get('ports')}"
                     + (f", error {st['error']}" if st.get("error") else ""))
    h = report.get("history")
    if h:
        lines.append(f"history: {h['sessions']} session(s), last {h['last_session_b']} ended {h['last_ended']}, "
                     f"{h['segments']} segments, {h['events']} events")
    for name, p in (report.get("link") or {}).items():
        if "error" in p:
            lines.append(f"link PC -> {name} ({p['host']}): ping failed ({p['error']})")
        else:
            lines.append(f"link PC -> {name} ({p['host']}), {p['received']}/{p['sent']} pings answered, loss {p['loss_pct']}%, "
                         f"p50 {p['p50_ms']} ms (min {p['min_ms']}, avg {p['avg_ms']}, max {p['max_ms']} ms)")
    if report.get("other_topics"):
        lines.append(f"other topics seen: {report['other_topics']}")
    if report.get("saved"):
        lines.append(f"recording saved: {report['saved']}")
    fails = report.get("failures")
    if fails:
        lines.append("SMOKE FAIL:" if fails != ["interrupted"] else "SMOKE: interrupted")
        lines += [f"  - {f}" for f in fails]
    else:
        lines.append(f"SMOKE PASS: B processed >= {report['min_fps']:g} frames/s in both rooms, records came at the "
                     "cadence of design.md 3.2 with nothing lost by seq, no decode errors, nothing left on the boards")
    return "\n".join(lines)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="end-to-end smoke test on the real boards (design.md 0)")
    ap.add_argument("--duration", type=float, default=DEFAULT_DURATION_S,
                    help=f"seconds to collect records (default {DEFAULT_DURATION_S:g})")
    ap.add_argument("--min-fps", type=float, default=DEFAULT_MIN_FPS,
                    help=f"frames per second B's worker must process in each room, whatever is in the picture "
                         f"(default {DEFAULT_MIN_FPS:g})")
    ap.add_argument("--web", action="store_true",
                    help="power through a dashboard server's /api/power instead of pc/power.py directly")
    ap.add_argument("--empty-fps", type=float, default=None, metavar="N",
                    help="experiment: start B with --empty-fps N for this run (default: the design's 1.0); the "
                         "empty cadence is then not judged (not with --web)")
    ap.add_argument("--sample-every", type=int, default=None, metavar="N",
                    help="start A with --sample-every N for this run (every Nth camera frame).  A's default since "
                         "2026-12-23 is 2, 15 frames a second (pc/power.py); N = 1 is the camera's 30, the control "
                         "for that change; not with --web")
    ap.add_argument("--throttle-tol", type=float, default=None, metavar="SECONDS",
                    help="start B with --throttle-tol SECONDS for this run (design.md 4.1 tolerance, default "
                         "%.3f; board-notes.md 1.7: 0.002, the value until 2026-12-23, took every third frame of a "
                         "30 fps source; not with --web)" % THROTTLE_TOL_S)
    ap.add_argument("--records", default=None, help="B's records endpoint (default: config b_records)")
    ap.add_argument("--save", default=None, help="also write the records as a recording (scripts/record_obs.py format)")
    ap.add_argument("--db", default=None, help="history DB for the run (default: a temporary one)")
    ap.add_argument("--json", action="store_true", help="print the whole report as JSON after the summary")
    args = ap.parse_args(argv)
    if args.duration <= 0:
        ap.error("--duration must be > 0")
    if args.min_fps <= 0:
        ap.error("--min-fps must be > 0")
    if args.throttle_tol is not None and (args.web or args.throttle_tol <= 0):
        ap.error("--throttle-tol is > 0 seconds and goes with pc/power.py directly, not with --web")
    if args.sample_every is not None and (args.web or args.sample_every < 1):
        ap.error("--sample-every is N >= 1 and goes with pc/power.py directly, not with --web")
    if args.empty_fps is not None:
        if args.web:
            ap.error("--empty-fps goes with pc/power.py directly, not with --web (the button starts B as designed)")
        if args.empty_fps <= 0:
            ap.error("--empty-fps must be > 0")
    return args


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s", stream=sys.stderr)
    endpoint = args.records or config.setting("b_records")
    if not endpoint:
        print("smoke_e2e: no --records and no b_records in config.local.json", file=sys.stderr)
        return 2
    workdir = Path(tempfile.mkdtemp(prefix="edge_trio_smoke_"))
    db = Path(args.db) if args.db else workdir / "smoke.db"
    b_args = tuple(arg for name, value in (("--empty-fps", args.empty_fps), ("--throttle-tol", args.throttle_tol))
                   if value is not None for arg in (name, str(value)))
    a_args = ("--sample-every", str(args.sample_every)) if args.sample_every is not None else ()
    system = WebSystem(db, workdir) if args.web else DirectSystem(db, b_args, a_args)
    empty_fps = args.empty_fps if args.empty_fps is not None else DEFAULT_EMPTY_FPS   # what B runs with
    try:
        if args.web:
            system.start()
        report, code = run_smoke(system, endpoint, args.duration, args.min_fps,
                                 save=Path(args.save) if args.save else None,
                                 empty_fps=empty_fps, cadence=args.empty_fps is None)
    finally:
        system.close()
        if not args.db:
            try:
                for p in workdir.iterdir():
                    p.unlink()
                workdir.rmdir()
            except OSError:                       # a file still held: leave the temp directory, say where
                print(f"smoke_e2e: could not remove {workdir}", file=sys.stderr)
    print(fmt_report(report))
    if args.json:
        print(json.dumps(report, indent=1, ensure_ascii=False))
    return code


if __name__ == "__main__":
    sys.exit(main())
