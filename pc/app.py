"""The dashboard's backend: FastAPI + WebSocket over the pipeline's snapshot (docs/design.md 5.1).

    python -m pc.app                                   # power mode: the button owns the pipeline (pc/power.py)
    python -m pc.app --connect tcp://127.0.0.1:8557 --set sit.min_s=60
                                                       # external mode: the pipeline is started here (a replay
                                                       # on --connect) and runs until this process exits
    uvicorn --factory pc.app:build_default             # the same app under plain uvicorn (host, port, reload)

Endpoints (JSON; ``status`` is the pipeline's snapshot exactly as ``Pipeline.snapshot()``
gives it, plus ``power``, ``server`` and, on each sit alert, ``acknowledged``):

    GET   /                             dashboard/index.html (single page, no build step)
    GET   /vendor/*                     dashboard/vendor (Chart.js; no CDN)
    GET   /api/status                   the status
    WS    /ws                           the same status, pushed ``ws_hz`` times a second (default 10)
    GET   /api/config                   {"config": every key in force}
    POST  /api/config                   change thresholds: {"sit.min_s": 60} -> {"config": ...}
    GET   /api/power                    power.state(); {"power": "on", "busy": false, "detail": ...}
    POST  /api/power/on, /api/power/off power.on() / power.off(), run in a thread (they block for seconds:
                                       both boards are started or stopped over SSH first, pc/power.py)
    POST  /api/capture/{room}           B's ``capture`` (design 3.4) -> data/backgrounds/<room>.jpg and <room>.json
    GET   /api/backgrounds              {room: {url, w, h, ...} | null}
    GET   /api/backgrounds/{room}.jpg   the room's photo
    POST  /api/alerts/ack               "知道了": an alert stays hidden until it fires again
    GET   /api/history?limit=20&session=3   the latest sessions, and one session's events, segments, usage

Nothing here touches a board except through the objects it is given: the
pipeline (snapshots, ``set_config``), the power manager (``pc/power.py``), the
control client (``ControlClient``, for ``capture``) and the history store.
``create_app`` takes them all, so the tests run it on fakes; ``build_default``
wires the real ones.

Thresholds changed from the page are remembered in a ``ConfigStore`` and handed
to every pipeline built afterwards, so "set sit.min_s to 60, then power on"
works, and so does changing it while running (``Pipeline.set_config``).

Without a pipeline (the system is off) the status is the snapshot of an idle
``Pipeline`` -- the same shape as a live one, with ``running`` false -- with the
remembered thresholds in ``config``.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import sys
import threading
import time
from collections import deque
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Literal, Mapping

import uvicorn
import zmq
from fastapi import FastAPI, HTTPException, Query, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, Response
from fastapi.staticfiles import StaticFiles

from common.config import setting
from common.protocol import CaptureReply, CaptureRequest, ErrorReply
from pc.activity.events import event_from_keys
from pc.activity.location import load_zones
from pc.activity.motion import motion_from_keys
from pc.activity.posture import posture_from_keys
from pc.activity.room import room_from_keys
from pc.history import HistoryStore
from pc.pipeline import (ControlClient, ControlError, PIPELINE_KEYS, Pipeline, merge_config, parse_key_values,
                         pipeline_from_keys)
from pc.power import PowerManager
from pc.records import ROOMS, clock_from_keys

logger = logging.getLogger(__name__)

ROOT = Path(__file__).resolve().parents[1]
DASHBOARD = ROOT / "dashboard"
VENDOR = DASHBOARD / "vendor"
RoomName = Literal["room1", "room2"]
WS_HZ = 10.0                              # design 5.1: "about ten times a second"
ACK_KEEP = 200                            # alerts remembered as acknowledged (they are rare: once per sit)
_HISTORY_ALL = 1_000_000                  # every session row, to tell an unknown id from an old one


def default_db() -> Path:
    return Path(os.environ.get("EDGE_DB") or ROOT / "data" / "history.db")


def default_backgrounds() -> Path:
    return Path(os.environ.get("EDGE_BACKGROUNDS") or ROOT / "data" / "backgrounds")


# --------------------------------------------------------------- helpers --

def jsonable(value: Any) -> Any:
    """A copy of `value` that ``json.dumps(allow_nan=False)`` accepts and a browser's
    ``JSON.parse`` parses: tuples become lists, a non-finite float (a percentile of
    nothing, a confidence gone wrong) becomes None instead of a dead page."""
    if isinstance(value, Mapping):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [jsonable(v) for v in value]
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if value is None or isinstance(value, (bool, int, str)):
        return value
    if hasattr(value, "item"):              # numpy scalar
        try:
            return jsonable(value.item())
        except (ValueError, AttributeError):
            pass
    return str(value)


def dumps(obj: Any) -> str:
    return json.dumps(jsonable(obj), ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def validate_config(base: Mapping, patch) -> dict:
    """Check `patch` the way ``Pipeline.set_config`` would apply it, without applying
    anything: every key must be one the pipeline reads, every value a finite number
    (``clock.pings`` an int; ``sit.rooms`` room names) that the module that owns the
    key accepts.  Returns the whole config (defaults under `base` under `patch`).
    ValueError, in Chinese, on the first problem."""
    if not isinstance(patch, Mapping):
        raise ValueError('请求体要是一个 JSON 对象，例如 {"sit.min_s": 60}')
    for key, value in patch.items():
        if key not in PIPELINE_KEYS:
            raise ValueError(f"不认识的配置键 {key!r}；能改的键见 GET /api/config")
        if key == "sit.rooms":
            ok = isinstance(value, (str, list, tuple)) and not isinstance(value, bool)
            if not ok:
                raise ValueError(f"{key} 要是房间名的数组，例如 [\"room1\"]，收到 {value!r}")
            continue                                     # the names themselves: event_from_keys below
        ok = (isinstance(value, int) and not isinstance(value, bool)) or \
             (isinstance(value, float) and math.isfinite(value))
        if not ok:
            raise ValueError(f"{key} 要是一个有限的数字，收到 {value!r}")
        if key == "clock.pings" and not isinstance(value, int):
            raise ValueError("clock.pings 要是一个整数")
    new = merge_config(base, patch)
    try:
        pipeline_from_keys(new)
        clock_from_keys(new)
        event_from_keys(new)
        room_from_keys(new)
        posture_from_keys(new)
        motion_from_keys(new)
    except (ValueError, TypeError) as e:
        raise ValueError(f"这个值不被接受：{e}") from None
    new["sit.rooms"] = event_from_keys(new).sit_rooms                 # room names, whatever form they came in
    return new


class ConfigStore:
    """Thresholds set from the page or the command line, kept across power cycles:
    every pipeline built later starts with them (``overrides()``)."""

    def __init__(self, initial: Mapping | None = None) -> None:
        self._lock = threading.Lock()
        self._overrides: dict = {}
        if initial:
            self.update(initial)

    def overrides(self) -> dict:
        with self._lock:
            return dict(self._overrides)

    def update(self, patch) -> dict:
        """Validate `patch` over what is remembered so far, then remember it."""
        with self._lock:
            validate_config(self._overrides, patch)
            self._overrides.update(dict(patch))
            return dict(self._overrides)


def save_background(directory: Path, room: str, reply: CaptureReply) -> dict:
    """Write B's capture as ``<room>.jpg`` (replacing the old one whole) and its
    facts as ``<room>.json``.  Returns what ``/api/backgrounds`` reports."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    tmp = directory / f"{room}.jpg.tmp"
    tmp.write_bytes(reply.jpeg)
    os.replace(tmp, directory / f"{room}.jpg")      # a reader sees the old or the new photo, never a half
    info = {"room": room, "w": reply.w, "h": reply.h, "t_cap": reply.t_cap,
            "captured_at": time.time(), "bytes": len(reply.jpeg)}
    (directory / f"{room}.json").write_text(json.dumps(info), encoding="utf-8")
    return background_info(directory, room)


def background_info(directory: Path, room: str) -> dict | None:
    """What is known about a room's photo: None without a ``<room>.jpg``.  ``w`` and
    ``h`` are the photo's -- the ``obs`` frame's (design 5.4) -- from the sidecar;
    a photo put there by hand has none, and the browser uses the image's own size."""
    directory = Path(directory)
    jpg = directory / f"{room}.jpg"
    if not jpg.is_file():
        return None
    info = {"room": room, "w": None, "h": None, "t_cap": None, "captured_at": None, "bytes": jpg.stat().st_size}
    sidecar = directory / f"{room}.json"
    if sidecar.is_file():
        try:
            saved = json.loads(sidecar.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            saved = {}
        if isinstance(saved, dict):
            info.update({k: saved[k] for k in ("w", "h", "t_cap", "captured_at") if k in saved})
    info["url"] = f"/api/backgrounds/{room}.jpg?v={jpg.stat().st_mtime_ns}"     # a new photo busts the cache
    return info


# ---------------------------------------------------------------- backend --

@dataclass
class Wiring:
    """What ``build_default`` put together; the CLI of pc/power.py wants the same."""
    power: PowerManager
    history: HistoryStore
    config: ConfigStore


def ack_key_of(alert: Mapping) -> tuple:
    """What tells one sit alert from the next one: the room, the person and when it fired
    (to the millisecond: it goes through the browser and back unchanged)."""
    return (alert["room"], alert["person_id"], round(float(alert["t_fired"]), 3))


class Dashboard:
    """Everything the endpoints do, without FastAPI (so each piece is testable)."""

    def __init__(self, *, pipeline: Callable[[], Any | None], history: HistoryStore | None = None,
                 power: Any | None = None, control: Any | None = None,
                 backgrounds_dir: Path | str = default_backgrounds(), config: ConfigStore | None = None,
                 ws_hz: float = WS_HZ) -> None:
        if not (ws_hz > 0):
            raise ValueError("ws_hz must be > 0")
        self.pipeline = pipeline              # () -> the running Pipeline (anything with snapshot()/set_config()), or None
        self.history = history
        self.power = power                    # pc/power.py's contract: on(), off(), state()
        self.control = control                # ControlClient-like: request(CaptureRequest) -> CaptureReply
        self.backgrounds_dir = Path(backgrounds_dir)
        self.config = config if config is not None else ConfigStore()
        self.interval = 1.0 / float(ws_hz)
        self._idle = Pipeline()               # the status while off: a snapshot's shape, nothing running
        self._acked: deque = deque()                        # (room, person_id, t_fired) the user said "知道了" to, oldest first
        self._acked_set: set = set()
        self._op_lock = threading.Lock()      # one power operation at a time

    # ------------------------------------------------------------ status --

    def status(self) -> dict:
        """The pipeline's snapshot (the idle one while off) plus ``power`` and the alerts' ``acknowledged``."""
        pipe = self.pipeline()
        snap = pipe.snapshot() if pipe is not None else self._idle.snapshot()
        out = jsonable(snap)
        if pipe is None:
            out["config"] = jsonable(merge_config(self.config.overrides()))
        out["power"] = self.power_state()
        out["server"] = {"control": self.control is not None, "ws_hz": round(1.0 / self.interval, 3)}
        for alert in out.get("sit_alerts") or ():
            alert["acknowledged"] = self._key(alert) in self._acked_set
        return out

    def status_json(self) -> str:
        return dumps(self.status())

    def power_state(self) -> dict:
        """``power.state()`` normalised; ``managed`` false when this app has no power manager.
        A manager that cannot answer must not take the whole status down with it."""
        if self.power is None:
            return {"power": "on", "busy": False, "detail": "流水线不是从这个网页启动的，这里不能开关机", "managed": False}
        try:
            st = self.power.state()
            if not isinstance(st, Mapping):
                raise TypeError(f"state() returned {type(st).__name__}, not a dict")
        except Exception as e:
            logger.exception("power state failed")
            st = {"power": "off", "detail": f"电源管理没有给出状态：{type(e).__name__}: {e}"}
        out = {"power": "on" if st.get("power") == "on" else "off", "busy": bool(st.get("busy")),
               "detail": str(st.get("detail") or ""), "managed": True}
        out.update({k: v for k, v in st.items() if k not in out})
        return jsonable(out)

    # ------------------------------------------------------------ alerts --

    _key = staticmethod(ack_key_of)

    def ack(self, body) -> int:
        """Mark the alerts of `body` acknowledged (``{"alerts": [...]}`` or one alert,
        each with room, person_id and t_fired as /api/status gives them).  ValueError on
        anything else.  Returns how many."""
        if not isinstance(body, Mapping):
            raise ValueError("请求体要是一个 JSON 对象")
        items = body["alerts"] if "alerts" in body else [body]
        if not isinstance(items, list) or not items:
            raise ValueError("alerts 要是一个不为空的数组")
        keys = []
        for a in items:
            ok = (isinstance(a, Mapping) and a.get("room") in ROOMS
                  and isinstance(a.get("person_id"), int) and not isinstance(a.get("person_id"), bool)
                  and isinstance(a.get("t_fired"), (int, float)) and not isinstance(a.get("t_fired"), bool)
                  and math.isfinite(a["t_fired"]))
            if not ok:
                raise ValueError("提醒的标识不对：要 room、person_id、t_fired 三个字段，照 /api/status 里的 sit_alerts 原样填")
            keys.append(self._key(a))
        for k in keys:
            if k not in self._acked_set:
                self._acked.append(k)
                self._acked_set.add(k)
        while len(self._acked) > ACK_KEEP:                 # the oldest are forgotten as one
            self._acked_set.discard(self._acked.popleft())
        return len(keys)

    # ------------------------------------------------------------ power --

    async def power_call(self, action: str) -> dict:
        """``on`` or ``off`` in a worker thread; one at a time."""
        if self.power is None:
            raise HTTPException(503, "这个网页不负责开关机")
        if not self._op_lock.acquire(blocking=False):
            raise HTTPException(409, "上一次开机或关机还没有结束，请稍等再试")
        try:
            try:
                return await asyncio.get_running_loop().run_in_executor(None, getattr(self.power, action))
            except Exception as e:                 # the manager raised instead of answering: say what
                logger.exception("power %s failed", action)
                raise HTTPException(502, f"{'开机' if action == 'on' else '关机'}出错：{type(e).__name__}: {e}") from None
        finally:
            self._op_lock.release()

    # ----------------------------------------------------------- capture --

    def capture(self, room: str) -> dict:
        """Ask B for the room's latest frame (design 3.4) and save it as the background photo."""
        if self.control is None:
            raise HTTPException(503, "没有控制信道（流水线没有连 B 的控制端口），拍不了背景照片")
        try:
            reply = self.control.request(CaptureRequest(room=room))
        except TimeoutError:
            raise HTTPException(504, f"B 没有在规定时间内应答 capture（{room}）") from None
        except ControlError as e:
            raise HTTPException(502, f"B 拒绝了 capture：{e}") from None
        except (ValueError, zmq.ZMQError, OSError) as e:
            raise HTTPException(502, f"capture 没有成功：{type(e).__name__}: {e}") from None
        if isinstance(reply, ErrorReply):         # ControlClient hands B's {"ok": false} back as it is
            raise HTTPException(502, f"B 没有给出画面：{reply.error}") from None
        if not isinstance(reply, CaptureReply):
            raise HTTPException(502, f"B 的 capture 应答不是一张照片：{type(reply).__name__}")
        try:
            return save_background(self.backgrounds_dir, room, reply)
        except OSError as e:
            raise HTTPException(503, f"背景照片没有存下来：{e}") from None

    # ----------------------------------------------------------- history --

    def history_read(self, limit: int, session: int | None) -> dict:
        if self.history is None:
            raise HTTPException(503, "没有历史库")
        rows = self.history.sessions(_HISTORY_ALL)
        if session is None:
            session = rows[0]["id"] if rows else None
        elif not any(r["id"] == session for r in rows):
            raise HTTPException(404, f"没有编号为 {session} 的会话")
        return {"sessions": rows[:limit], "session_id": session,
                "events": self.history.events(session) if session is not None else [],
                "segments": self.history.segments(session) if session is not None else [],
                "usage": self.history.usage(session) if session is not None else None}


# ------------------------------------------------------------------ app --

def create_app(*, pipeline: Callable[[], Any | None], history: HistoryStore | None = None,
               power: Any | None = None, control: Any | None = None,
               backgrounds_dir: Path | str = default_backgrounds(), config: ConfigStore | None = None,
               ws_hz: float = WS_HZ, on_shutdown: Callable[[], None] | None = None) -> FastAPI:
    """The dashboard's app over the given objects (see the module docstring).

    ``pipeline``: () -> the running pipeline (``snapshot()``, ``set_config()``, ``close()``)
    or None while the system is off.  ``history``: a HistoryStore (None: /api/history
    answers 503).  ``power``: pc/power.py's manager (None: the power endpoints answer
    503 and the status says ``managed`` false).  ``control``: a ControlClient (None:
    /api/capture answers 503).  ``on_shutdown``: called in a thread when the server
    stops (stop the pipeline, close the store).
    """
    dash = Dashboard(pipeline=pipeline, history=history, power=power, control=control,
                     backgrounds_dir=backgrounds_dir, config=config, ws_hz=ws_hz)

    @asynccontextmanager
    async def lifespan(_app: FastAPI):
        yield
        if on_shutdown is not None:
            await asyncio.get_running_loop().run_in_executor(None, on_shutdown)

    app = FastAPI(title="edge-trio dashboard", lifespan=lifespan, docs_url=None, redoc_url=None)
    app.state.dashboard = dash
    if VENDOR.is_dir():
        app.mount("/vendor", StaticFiles(directory=str(VENDOR)), name="vendor")

    @app.get("/", include_in_schema=False)
    def index() -> FileResponse:
        return FileResponse(DASHBOARD / "index.html", media_type="text/html",
                            headers={"Cache-Control": "no-cache"})

    @app.get("/api/status")
    def status() -> dict:
        return dash.status()

    @app.websocket("/ws")
    async def stream(ws: WebSocket) -> None:
        await ws.accept()
        logger.debug("websocket client")
        loop = asyncio.get_running_loop()
        next_at = loop.time()                   # a fixed cadence: the time a push takes is not added to the interval
        while True:
            payload = dash.status_json()        # outside the try: a bug here must surface, not look like a disconnect
            try:
                await ws.send_text(payload)
            except (WebSocketDisconnect, RuntimeError, OSError):   # the client went away
                break
            next_at += dash.interval
            behind = next_at - loop.time()
            if behind < 0:                      # fell behind (a slow client): resume now, never in a burst
                next_at = loop.time()
            await asyncio.sleep(max(0.0, behind))

    @app.get("/api/config")
    def get_config() -> dict:
        return {"config": dash.status()["config"]}

    @app.post("/api/config")
    async def set_config(request: Request) -> dict:
        try:
            patch = await request.json()
        except ValueError:
            raise HTTPException(400, "请求体不是 JSON") from None
        pipe = dash.pipeline()
        try:
            if pipe is None:                       # off: check and remember, the next pipeline starts with it
                validate_config(dash.config.overrides(), patch)
                dash.config.update(patch)
                current = merge_config(dash.config.overrides())
            else:                                  # running: check first, so the pipeline never sees a bad patch
                validate_config(pipe.snapshot()["config"], patch)
                current = pipe.set_config(patch)
                dash.config.update(patch)
        except (ValueError, TypeError) as e:
            raise HTTPException(400, str(e)) from None
        return {"config": jsonable(current)}

    @app.get("/api/power")
    def get_power() -> dict:
        if dash.power is None:
            raise HTTPException(503, "这个网页不负责开关机")
        return dash.power_state()

    @app.post("/api/power/on")
    async def power_on() -> dict:
        return await dash.power_call("on")

    @app.post("/api/power/off")
    async def power_off() -> dict:
        return await dash.power_call("off")

    @app.post("/api/capture/{room}")
    async def capture(room: RoomName) -> dict:
        return await asyncio.get_running_loop().run_in_executor(None, dash.capture, room)

    @app.get("/api/backgrounds")
    def backgrounds() -> dict:
        return {room: background_info(dash.backgrounds_dir, room) for room in ROOMS}

    @app.get("/api/backgrounds/{room}.jpg", include_in_schema=False)
    def background(room: RoomName) -> FileResponse:
        path = dash.backgrounds_dir / f"{room}.jpg"
        if not path.is_file():
            raise HTTPException(404, f"{room} 还没有背景照片")
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "no-cache"})

    @app.post("/api/alerts/ack")
    async def ack_alerts(request: Request) -> dict:
        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(400, "请求体不是 JSON") from None
        try:
            return {"acknowledged": dash.ack(body)}
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.get("/api/history")
    def history(limit: int = Query(20, ge=1, le=200, description="列表里最新的几个会话"),
                session: int | None = Query(None, ge=1, description="要看哪一个会话；不给就是最新的")) -> dict:
        return dash.history_read(limit, session)

    @app.get("/api/health", include_in_schema=False)
    def health() -> Response:
        return Response(content="ok", media_type="text/plain")

    return app


# ----------------------------------------------------------- real wiring --

def load_zones_file(zones_path=None) -> dict:
    """{room: [Zone, ...]} from data/zones.json (design 5.4); {} without the file.  A bad
    file is a ValueError: refuse to start, as pc.pipeline's command line does."""
    path = Path(zones_path or ROOT / "data" / "zones.json")
    return load_zones(path) if path.exists() else {}


def default_power(history: HistoryStore | None = None, config: ConfigStore | None = None,
                  db: Path | str | None = None, zones_path=None, *, overrides=None, b_args=(), a_args=()) -> Wiring:
    """The real power manager over the real factory: every pipeline it builds carries the
    history store and the remembered thresholds, and subscribes to ``b_records`` /
    ``b_control`` from config.local.json.  ``b_args`` / ``a_args``: extra command-line
    arguments for B's bridge / A's streamer (scripts/smoke_e2e.py; the button passes none)."""
    store = history if history is not None else HistoryStore(db or default_db())
    cfg = config if config is not None else ConfigStore(overrides)
    zones = load_zones_file(zones_path)

    def make_pipeline() -> Pipeline:
        return Pipeline(cfg.overrides(), zones=zones, history=store)

    # setting goes in by name: the boards' addresses, users and keys (pi_*, x3_*) are read
    # through the same function as b_records / b_control
    power = PowerManager(make_pipeline, setting("b_records"), setting("b_control"), setting=setting,
                         b_args=b_args, a_args=a_args)
    return Wiring(power=power, history=store, config=cfg)


def build_default(*, db: Path | str | None = None, backgrounds: Path | str | None = None,
                  overrides=None, connect: str | None = None, control: str | None = None,
                  zones_path=None, ws_hz: float = WS_HZ) -> FastAPI:
    """The app over the real objects.  With ``connect`` the pipeline is started here
    and runs with the server (a replay, a dev run: no power button); without it the
    power manager owns the pipeline and the button works."""
    if connect:
        store = HistoryStore(db or default_db())
        cfg = ConfigStore(overrides)
        zones = load_zones_file(zones_path)
        pipe = Pipeline(cfg.overrides(), zones=zones, history=store)
        pipe.start(connect, control)
        return create_app(pipeline=lambda: pipe, history=store, power=None,
                          control=ControlClient(control) if control else None,
                          backgrounds_dir=backgrounds or default_backgrounds(), config=cfg, ws_hz=ws_hz,
                          on_shutdown=lambda: (pipe.close(), store.close()))
    wiring = default_power(db=db, zones_path=zones_path, overrides=overrides)
    control_endpoint = setting("b_control")
    store, power = wiring.history, wiring.power

    def shutdown() -> None:
        try:
            if power.pipeline() is not None:   # started from the page: stop the boards too (design 10)
                power.off()
        finally:
            store.close()

    return create_app(pipeline=power.pipeline, history=store, power=power,
                      control=ControlClient(control_endpoint) if control_endpoint else None,
                      backgrounds_dir=backgrounds or default_backgrounds(), config=wiring.config, ws_hz=ws_hz,
                      on_shutdown=shutdown)


# -------------------------------------------------------------------- CLI --

def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="dashboard backend: FastAPI + WebSocket over the pipeline's snapshot")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--db", help="SQLite file for the history (default data/history.db)")
    ap.add_argument("--connect", help="B's records endpoint; given, the pipeline is started here and the power "
                                      "button is off (a replay on tcp://127.0.0.1:...); default: the button")
    ap.add_argument("--control", help="B's control endpoint for --connect (default: none: no clock probe, no capture)")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="one config key from the start, e.g. --set sit.min_s=60 (repeatable)")
    ap.add_argument("--zones", default=None, help="data/zones.json (design 5.4)")
    ap.add_argument("--ws-hz", type=float, default=WS_HZ, help="pushes per second on /ws (default 10)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    try:
        overrides = parse_key_values(args.set)
        validate_config({}, overrides)
        app = build_default(db=args.db, overrides=overrides, connect=args.connect, control=args.control,
                            zones_path=args.zones, ws_hz=args.ws_hz)
    except (ValueError, OSError) as e:
        print(f"config: {e}", file=sys.stderr)
        return 2
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
