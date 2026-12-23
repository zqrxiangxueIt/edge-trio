"""pc.app: every endpoint on FastAPI's TestClient, over a fake snapshot, a fake power
manager, a fake control channel and a real HistoryStore in a temp directory; the
control channel once over real ZMQ on loopback; the status once against a real
Pipeline fed synthetic records, so the shape the dashboard reads is the pipeline's.
"""

import copy
import json
import sqlite3
import tempfile
import threading
import time
from pathlib import Path

import pytest
import zmq
from fastapi import FastAPI
from fastapi.testclient import TestClient

import synth_obs as so
from common import protocol as P
from pc import app as app_module
from pc.app import (ACK_KEEP, ConfigStore, Dashboard, ack_key_of, background_info, build_default, create_app,
                    default_power, jsonable, parse_args, validate_config)
from pc.history import HistoryStore
from pc.pipeline import ControlClient, ControlError, Pipeline
from pc.power import SshResult

T0 = 1000.0                       # first t_cap on B's clock (= the PC's: offset 0 given on purpose)


@pytest.fixture(autouse=True)
def no_real_boards(monkeypatch):
    """The power manager is real now (pc/power.py): a test that forgets to give it a board
    runner must fail loudly here instead of reaching the boards over ssh."""
    def forbidden(*args, **kwargs):
        raise AssertionError("a test must not reach a real board")

    from pc import power as power_module
    monkeypatch.setattr(power_module, "run_ssh", forbidden)
    monkeypatch.setattr(power_module, "_default_setting", lambda name, default=None: None)


def golden_capture() -> bytes:
    """The wire bytes of the capture reply in tests/fixtures/ctrl_replies_golden.jsonl."""
    path = Path(__file__).resolve().parent / "fixtures" / "ctrl_replies_golden.jsonl"
    line = path.read_text(encoding="utf-8").splitlines()[5]
    return json.dumps(json.loads(line), separators=(",", ":")).encode("utf-8")


# ------------------------------------------------------------------ fakes --

class FakePipeline:
    """Anything the app reads: snapshot() and set_config(), over one mutable dict."""

    def __init__(self, snap):
        self.snap = copy.deepcopy(snap)
        self.calls = []

    def snapshot(self):
        return copy.deepcopy(self.snap)

    def set_config(self, patch):
        self.calls.append(("set_config", dict(patch)))
        self.snap["config"] = validate_config(self.snap["config"], patch)
        return dict(self.snap["config"])


class FakePower:
    def __init__(self, results=None):
        self.results = results or {}
        self.calls = []

    def state(self):
        return self.results.get("state", {"power": "off", "busy": False, "detail": "未开机"})

    def on(self):
        self.calls.append("on")
        return self.results.get("on", {"power": "on", "busy": False, "detail": "已开机"})

    def off(self):
        self.calls.append("off")
        return self.results.get("off", {"power": "off", "busy": False, "detail": "已关机"})


class FakeControl:
    """ControlClient-shaped: request() answers from `replies` by cmd, or raises."""

    def __init__(self, reply=None, error=None):
        self.reply, self.error, self.requests = reply, error, []

    def request(self, req, timeout_s=None):
        self.requests.append(req)
        if self.error is not None:
            raise self.error
        return self.reply


def fake_snapshot(**over) -> dict:
    """One status dict in the layout of Pipeline.snapshot() (pc/pipeline.py, _build)."""
    kps = [[260.3, 108.5, 0.91]] + [[-1.0, -1.0, 0.0]] * 16
    snap = {
        "t": 1797864003.5, "mono": 5003.5, "running": True, "live": True,
        "session": "9f2c1a7e", "session_started_at": 1797864000.0,
        "clock": {"off_bp": -1.16, "rtt_s": 0.046, "age_s": 12.4, "probes": 3, "failures": 0},
        "rooms": {
            "room1": {"occupancy": "present", "state": "present", "unclocked": False, "t": 1797864003.4,
                      "since_record_s": 0.1, "unknown_for_s": None, "multi_person": False, "has_rest_zone": False,
                      "persons": [{"id": 1, "posture": "sitting", "posture_conf": 0.9, "posture_raw": "sitting",
                                   "motion": "still", "motion_conf": 0.8, "location": "other",
                                   "box": [120.0, 80.0, 400.0, 520.0], "kps": kps, "held": False,
                                   "first_seen_t": 1797864000.0, "last_seen_t": 1797864003.4,
                                   "sit_s": 1900.0, "sit_break_s": None,
                                   "sit_alert": {"room": "room1", "person_id": 1, "t_fired": 1797864301.0,
                                                 "sit_s_at_fire": 1800.0, "sit_s": 1900.0, "min_s": 1800.0}}],
                      "dwell_s": 1900.0},
            "room2": {"occupancy": "unknown", "state": "unknown", "unclocked": True, "t": None,
                      "since_record_s": None, "unknown_for_s": None, "multi_person": False, "has_rest_zone": False,
                      "persons": [], "dwell_s": 0.0}},
        "sit_alerts": [{"room": "room1", "person_id": 1, "t_fired": 1797864301.0, "sit_s_at_fire": 1800.0,
                        "sit_s": 1900.0, "min_s": 1800.0}],
        "usage": {"sit_s": 1900.0, "stand_s": 300.0, "other_s": 10.0, "unknown_s": 0.0, "person_s": 2210.0,
                  "dwell_s": {"room1": 1900.0}},
        "link": {"obs": 100, "thumbs": 0, "crops": 0, "decode_errors": 0, "unknown_version": 0, "unknown_topic": 0,
                 "processing_errors": 0, "control_errors": 0, "b_status_errors": 0, "clock_probe_failures": 0,
                 "gpu_frame_dropped": 0, "last_error": None,
                 "rooms": {"room1": {"records": 100, "fps": 15.0, "dropped": 3, "a_dropped": 4, "seq": 104,
                                     "e2e_p50_s": 0.05, "since_record_s": 0.1, "b_ms_p50": {"total": 35.0}},
                           "room2": {"records": 0, "fps": 0.0, "dropped": 0, "a_dropped": 0, "seq": None,
                                     "e2e_p50_s": None, "since_record_s": None, "b_ms_p50": {"total": None}}}},
        "b": {"running": True, "session": "9f2c1a7e", "uptime_s": 123.4, "cpu_pct": 78.5,
              "bpu": {"core_ratio": [0.31, 0.28], "restarts": 0}, "a_mode": "raw", "a_reachable": True,
              "off_ab": 0.01, "off_ab_age_s": 12.4, "age_s": 0.5, "errors": 0},
        "events": [{"type": "prolonged_sit", "room": "room1", "person_id": 1, "t": 1797864301.0,
                    "t_start": 1797864301.0 - 1800.0, "t_end": None, "confidence": 0.9,
                    "data": {"location": "other", "sit_s": 1800.0}}],
        "config": {"sit.min_s": 1800.0, "sit.break_s": 20.0, "offline_s": 3.0, "clock.pings": 10},
    }
    snap.update(over)
    return snap


@pytest.fixture()
def tmpdir():
    # tempfile instead of pytest tmp_path: the default basetemp is not writable on this machine
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


@pytest.fixture()
def fake():
    return FakePipeline(fake_snapshot())


def make(fake_pipe, **kw) -> TestClient:
    app = create_app(pipeline=(lambda: fake_pipe) if fake_pipe is not None else (lambda: None), **kw)
    return TestClient(app)


# ------------------------------------------------------------------ status --

def test_status_is_the_pipeline_snapshot_plus_power_server_and_acknowledged(fake, tmpdir):
    with make(fake, backgrounds_dir=tmpdir) as c:
        r = c.get("/api/status")
        assert r.status_code == 200
        st = r.json()
        snap = fake.snapshot()
        for key in snap:
            if key != "sit_alerts":
                assert st[key] == snap[key], key
        assert st["sit_alerts"][0] == {**snap["sit_alerts"][0], "acknowledged": False}
        assert st["power"] == {"power": "on", "busy": False, "detail": "流水线不是从这个网页启动的，这里不能开关机", "managed": False}
        assert st["server"] == {"control": False, "ws_hz": 10.0}


def test_status_without_a_pipeline_is_the_idle_state_with_the_remembered_thresholds(tmpdir):
    calls = []

    def pipeline():
        calls.append(1)
        return None

    cfg = ConfigStore({"sit.min_s": 60.0})
    with TestClient(create_app(pipeline=pipeline, backgrounds_dir=tmpdir, config=cfg)) as c:
        st = c.get("/api/status").json()
    idle = Pipeline().snapshot()
    assert st["running"] is False and st["session"] is None and st["sit_alerts"] == [] and st["events"] == []
    assert set(st["rooms"]) == {"room1", "room2"} and all(r["state"] == "unknown" for r in st["rooms"].values())
    for key in idle:
        if key not in ("config", "t", "mono"):              # the clocks: taken at another instant
            assert st[key] == jsonable(idle[key]), key      # the same shape and content as a live snapshot
    assert st["config"]["sit.min_s"] == 60.0 and len(st["config"]) == len(idle["config"])
    assert st["power"]["power"] == "on" and st["power"]["managed"] is False


def test_a_non_finite_number_in_the_snapshot_becomes_null_instead_of_a_500(tmpdir):
    fake = FakePipeline(fake_snapshot())
    fake.snap["rooms"]["room1"]["persons"][0]["posture_conf"] = float("nan")
    fake.snap["link"]["rooms"]["room1"]["fps"] = float("inf")
    fake.snap["b"]["cpu_pct"] = float("nan")
    with make(fake, backgrounds_dir=tmpdir) as c:
        r = c.get("/api/status")
        assert r.status_code == 200
        st = r.json()
        assert "NaN" not in r.text and "Infinity" not in r.text
        assert st["rooms"]["room1"]["persons"][0]["posture_conf"] is None
        assert st["link"]["rooms"]["room1"]["fps"] is None and st["b"]["cpu_pct"] is None
        with c.websocket_connect("/ws") as ws:
            msg = ws.receive_json()
            assert msg["b"]["cpu_pct"] is None


def test_jsonable_copies_and_never_mutates():
    snap = fake_snapshot()
    before = copy.deepcopy(snap)
    out = jsonable(snap)
    assert json.dumps(out, allow_nan=False) and snap == before
    assert jsonable({"a": (1, 2), "b": float("-inf"), "c": None, "d": True}) == {"a": [1, 2], "b": None, "c": None, "d": True}


# ---------------------------------------------------------------------- ws --

def _stable(st: dict) -> dict:
    return {k: v for k, v in st.items() if k not in ("t", "mono")}


def test_ws_pushes_the_same_status_as_api_status(fake, tmpdir):
    with make(fake, backgrounds_dir=tmpdir) as c:
        http = _stable(c.get("/api/status").json())
        with c.websocket_connect("/ws") as ws:
            for _ in range(3):
                assert _stable(ws.receive_json()) == http
            fake.snap["rooms"]["room2"].update(state="empty", occupancy="empty")    # a change reaches the page
            fake.snap["sit_alerts"] = []
            fake.snap["rooms"]["room1"]["persons"][0]["sit_alert"] = None
            msgs = [ws.receive_json() for _ in range(3)]
        assert msgs[-1]["rooms"]["room2"]["state"] == "empty" and msgs[-1]["sit_alerts"] == []
        assert all(m["power"]["managed"] is False for m in msgs)


def test_ws_pushes_about_ten_times_a_second(fake, tmpdir):
    with make(fake, backgrounds_dir=tmpdir) as c:
        with c.websocket_connect("/ws") as ws:
            ws.receive_json()
            t0, n = time.perf_counter(), 1
            while time.perf_counter() - t0 < 1.5:
                ws.receive_json()
                n += 1
            rate = n / (time.perf_counter() - t0)
    assert 7.0 <= rate <= 13.0, rate


def test_ws_rate_is_configurable(fake, tmpdir):
    with make(fake, backgrounds_dir=tmpdir, ws_hz=50.0) as c:
        assert c.get("/api/status").json()["server"]["ws_hz"] == 50.0
        with c.websocket_connect("/ws") as ws:
            ws.receive_json()
            t0, n = time.perf_counter(), 1
            while time.perf_counter() - t0 < 0.5:
                ws.receive_json()
                n += 1
    assert n / (time.perf_counter() - t0) >= 30.0


def test_ws_survives_a_client_that_leaves_and_serves_the_next_one(fake, tmpdir):
    with make(fake, backgrounds_dir=tmpdir) as c:
        with c.websocket_connect("/ws") as ws:
            ws.receive_json()
            ws.receive_json()
        with c.websocket_connect("/ws") as ws2:              # the first client is gone; a new one is served
            assert ws2.receive_json()["session"] == "9f2c1a7e"
        assert c.get("/api/status").status_code == 200


def test_ws_hz_must_be_positive():
    with pytest.raises(ValueError):
        create_app(pipeline=lambda: None, ws_hz=0)


# ------------------------------------------------------------------ config --

def test_config_get_returns_the_keys_in_force(fake, tmpdir):
    with make(fake, backgrounds_dir=tmpdir) as c:
        assert c.get("/api/config").json() == {"config": fake.snap["config"]}


def test_config_post_applies_the_patch_to_the_pipeline_and_answers_the_whole_config(fake, tmpdir):
    with make(fake, backgrounds_dir=tmpdir) as c:
        r = c.post("/api/config", json={"sit.min_s": 60, "sit.break_s": 5.0})
        assert r.status_code == 200
        assert r.json()["config"]["sit.min_s"] == 60 and r.json()["config"]["sit.break_s"] == 5.0
        assert fake.calls == [("set_config", {"sit.min_s": 60, "sit.break_s": 5.0})]
        assert c.get("/api/status").json()["config"]["sit.min_s"] == 60


@pytest.mark.parametrize("patch, fragment", [
    ({"nope": 1}, "不认识的配置键 'nope'"),
    ({"sit.min_s": -1}, "sit_min_s must be >= 0"),
    ({"person.lost_s": 0}, "person_lost_s must be > 0"),
    ({"sit.min_s": "abc"}, "要是一个有限的数字"),
    ({"sit.min_s": True}, "要是一个有限的数字"),
    ({"sit.min_s": None}, "要是一个有限的数字"),
    ({"sit.min_s": [60]}, "要是一个有限的数字"),
    ({"clock.pings": 2.5}, "clock.pings 要是一个整数"),
])
def test_config_post_refuses_a_bad_patch_and_leaves_the_pipeline_alone(fake, tmpdir, patch, fragment):
    before = fake.snapshot()["config"]
    with make(fake, backgrounds_dir=tmpdir) as c:
        r = c.post("/api/config", json=patch)
        assert r.status_code == 400 and fragment in r.json()["detail"]
        assert fake.calls == [] and fake.snapshot()["config"] == before
        assert c.get("/api/config").json()["config"] == before


def test_config_post_refuses_nan_and_a_body_that_is_not_an_object(fake, tmpdir):
    with make(fake, backgrounds_dir=tmpdir) as c:
        r = c.post("/api/config", content=b'{"sit.min_s": NaN}', headers={"Content-Type": "application/json"})
        assert r.status_code == 400 and "有限的数字" in r.json()["detail"]
        for body in ([60], "x", b"not json"):
            r = c.post("/api/config", content=body if isinstance(body, bytes) else json.dumps(body),
                       headers={"Content-Type": "application/json"})
            assert r.status_code == 400, body
        assert fake.calls == []


def test_config_set_while_off_is_remembered_for_the_next_pipeline(tmpdir):
    cfg = ConfigStore()
    with TestClient(create_app(pipeline=lambda: None, backgrounds_dir=tmpdir, config=cfg)) as c:
        assert c.get("/api/config").json()["config"]["sit.min_s"] == 1800.0      # the defaults
        r = c.post("/api/config", json={"sit.min_s": 60})
        assert r.status_code == 200 and r.json()["config"]["sit.min_s"] == 60
        assert c.get("/api/config").json()["config"]["sit.min_s"] == 60
        assert c.get("/api/status").json()["config"]["sit.min_s"] == 60
    assert cfg.overrides() == {"sit.min_s": 60}
    pipe = Pipeline(cfg.overrides())                 # the factory hands them to the next pipeline
    assert pipe.snapshot()["config"]["sit.min_s"] == 60


def test_config_store_validates_its_initial_values_and_keeps_only_the_patch():
    store = ConfigStore({"sit.min_s": 60, "clock.probe_every_s": 30})
    assert store.overrides() == {"sit.min_s": 60, "clock.probe_every_s": 30}
    store.update({"sit.min_s": 90})
    assert store.overrides() == {"sit.min_s": 90, "clock.probe_every_s": 30}
    with pytest.raises(ValueError, match="不认识的配置键"):
        ConfigStore({"typo": 1})
    with pytest.raises(ValueError):
        store.update({"offline_s": -3})


def test_validate_config_checks_every_module_and_accepts_the_design_keys():
    assert validate_config({}, {"sit.min_s": 60})["sit.min_s"] == 60
    full = validate_config({}, {"clock.max_dt_s": 2.0, "person.lost_s": 2.0, "fall.hold_s": 1.0, "link.window_s": 5.0,
                                "clock.pings": 5, "history.flush_s": 10.0})
    assert full["link.window_s"] == 5.0 and full["clock.pings"] == 5
    with pytest.raises(ValueError, match="offline_s must be > 0"):
        validate_config({}, {"offline_s": 0})


def test_config_takes_sit_rooms_as_room_names(tmpdir):
    """design.md 0: ``sit.rooms`` -- a list of room names, or "room1,room2" -- through the
    page's endpoint; a list on the wire, whatever came in (review 2026-12-23: the key
    was refused as "not a number")."""
    assert validate_config({}, {"sit.rooms": ["room1"]})["sit.rooms"] == ("room1",)
    assert validate_config({}, {"sit.rooms": "room1,room2"})["sit.rooms"] == ("room1", "room2")
    assert validate_config({}, {"sit.rooms": []})["sit.rooms"] == ()
    with pytest.raises(ValueError, match="unknown room 'room3'"):
        validate_config({}, {"sit.rooms": ["room3"]})
    for bad in (3, True, {"room1": 1}):
        with pytest.raises(ValueError, match="房间名的数组"):
            validate_config({}, {"sit.rooms": bad})
    fake = FakePipeline(fake_snapshot())
    with make(fake, backgrounds_dir=tmpdir) as c:
        r = c.post("/api/config", json={"sit.rooms": ["room1", "room2"]})
        assert r.status_code == 200 and r.json()["config"]["sit.rooms"] == ["room1", "room2"]
        assert c.get("/api/status").json()["config"]["sit.rooms"] == ["room1", "room2"]
        assert ("set_config", {"sit.rooms": ["room1", "room2"]}) in fake.calls
        r = c.post("/api/config", json={"sit.rooms": ["room3"]})
        assert r.status_code == 400 and "unknown room" in r.json()["detail"]


# ------------------------------------------------------------------- power --

def test_power_endpoints_call_the_manager_and_normalise_its_answer(fake, tmpdir):
    power = FakePower({"state": {"power": "off", "busy": False, "detail": "未开机", "extra": 1}})
    with make(fake, power=power, backgrounds_dir=tmpdir) as c:
        assert c.get("/api/power").json() == {"power": "off", "busy": False, "detail": "未开机", "managed": True, "extra": 1}
        on = c.post("/api/power/on")
        assert on.status_code == 200 and on.json()["power"] == "on" and on.json()["detail"] == "已开机"
        off = c.post("/api/power/off")
        assert off.status_code == 200 and off.json()["power"] == "off"
        assert power.calls == ["on", "off"]
        assert c.get("/api/status").json()["power"]["managed"] is True


def test_power_endpoints_without_a_manager_answer_503(fake, tmpdir):
    with make(fake, backgrounds_dir=tmpdir) as c:
        for path in ("/api/power", "/api/power/on", "/api/power/off"):
            r = c.post(path) if path != "/api/power" else c.get(path)
            assert r.status_code == 503 and "不负责开关机" in r.json()["detail"]


def test_a_power_manager_that_raises_becomes_a_502(fake, tmpdir):
    class Exploding(FakePower):
        def on(self):
            raise RuntimeError("ssh: connect to host x3 timed out")

    with make(fake, power=Exploding(), backgrounds_dir=tmpdir) as c:
        r = c.post("/api/power/on")
        assert r.status_code == 502 and "RuntimeError: ssh: connect to host x3 timed out" in r.json()["detail"]
        assert c.get("/api/power").json()["power"] == "off"       # and the next call is not wedged


def test_power_state_is_json_safe(tmpdir):
    class Odd(FakePower):
        def state(self):
            return {"power": "on", "busy": False, "detail": None, "records": float("nan")}

    with make(None, power=Odd(), backgrounds_dir=tmpdir) as c:
        st = c.get("/api/power").json()
        assert st == {"power": "on", "busy": False, "detail": "", "managed": True, "records": None}


def test_a_power_manager_that_cannot_answer_state_does_not_take_the_status_down(fake, tmpdir):
    class Broken(FakePower):
        def state(self):
            raise OSError("ssh-agent vanished")

    class NotADict(FakePower):
        def state(self):
            return "on"

    with make(fake, power=Broken(), backgrounds_dir=tmpdir) as c:
        assert c.get("/api/status").status_code == 200                 # the rooms still come through
        assert c.get("/api/status").json()["power"] == {
            "power": "off", "busy": False, "detail": "电源管理没有给出状态：OSError: ssh-agent vanished", "managed": True}
        assert c.get("/api/power").status_code == 200
    with make(fake, power=NotADict(), backgrounds_dir=tmpdir) as c:
        assert "TypeError" in c.get("/api/power").json()["detail"] and c.get("/api/power").json()["power"] == "off"


# ----------------------------------------------------------------- capture --

def capture_reply(room="room2"):
    return P.decode_ctrl_reply(golden_capture(), "capture")


def test_capture_saves_the_photo_where_the_dashboard_finds_it(tmpdir):
    control = FakeControl(reply=capture_reply("room2"))
    with make(None, control=control, backgrounds_dir=tmpdir / "backgrounds") as c:
        assert c.get("/api/backgrounds").json() == {"room1": None, "room2": None}
        assert c.get("/api/backgrounds/room2.jpg").status_code == 404
        r = c.post("/api/capture/room2")
        assert r.status_code == 200, r.text
        info = r.json()
        assert (info["room"], info["w"], info["h"], info["t_cap"]) == ("room2", 96, 54, 1797864003.4912)
        assert (tmpdir / "backgrounds" / "room2.jpg").read_bytes() == capture_reply().jpeg
        assert json.loads((tmpdir / "backgrounds" / "room2.json").read_text(encoding="utf-8"))["w"] == 96
        assert not (tmpdir / "backgrounds" / "room2.jpg.tmp").exists()
        (req,) = control.requests
        assert isinstance(req, P.CaptureRequest) and req.room == "room2"
        photo = c.get("/api/backgrounds/room2.jpg")
        assert photo.status_code == 200 and photo.headers["content-type"] == "image/jpeg" and photo.content == capture_reply().jpeg
        listed = c.get("/api/backgrounds").json()
        assert listed["room1"] is None and listed["room2"]["url"].startswith("/api/backgrounds/room2.jpg?v=")
        assert listed["room2"]["w"] == 96 and listed["room2"]["h"] == 54 and listed["room2"]["bytes"] == len(capture_reply().jpeg)
        assert c.get("/api/status").json()["server"]["control"] is True


def test_capture_replaces_an_older_photo_whole(tmpdir):
    control = FakeControl(reply=capture_reply("room1"))
    with make(None, control=control, backgrounds_dir=tmpdir) as c:
        first = c.post("/api/capture/room1").json()
        time.sleep(0.01)
        second = c.post("/api/capture/room1").json()
    assert first["captured_at"] <= second["captured_at"] and first["url"] != second["url"]   # a new photo busts the cache
    assert sorted(p.name for p in tmpdir.iterdir()) == ["room1.jpg", "room1.json"]


@pytest.mark.parametrize("error, code, fragment", [
    (TimeoutError("no reply"), 504, "没有在规定时间内应答"),
    (ControlError("capture answered with an error: 'no frame'"), 502, "B 拒绝了 capture"),
    (ValueError("capture reply: missing key 'jpeg_b64'"), 502, "capture 没有成功"),
    (zmq.ZMQError(1, "generic"), 502, "capture 没有成功"),
])
def test_capture_turns_control_channel_failures_into_error_answers(tmpdir, error, code, fragment):
    with make(None, control=FakeControl(error=error), backgrounds_dir=tmpdir) as c:
        r = c.post("/api/capture/room1")
        assert r.status_code == code and fragment in r.json()["detail"]
    assert list(tmpdir.iterdir()) == []                       # nothing half-written


@pytest.mark.parametrize("reply, fragment", [
    (P.ErrorReply("no frame"), "B 没有给出画面：no frame"),      # what ControlClient.request returns for {"ok": false}
    (P.PongReply(t_reply=1.0), "应答不是一张照片：PongReply"),
])
def test_capture_turns_an_error_reply_into_502_without_a_python_repr(tmpdir, reply, fragment):
    with make(None, control=FakeControl(reply=reply), backgrounds_dir=tmpdir) as c:
        r = c.post("/api/capture/room1")
        assert r.status_code == 502 and fragment in r.json()["detail"] and "ErrorReply(" not in r.json()["detail"]
    assert list(tmpdir.iterdir()) == []


def test_capture_without_a_control_channel_or_for_an_unknown_room(tmpdir):
    with make(None, backgrounds_dir=tmpdir) as c:
        r = c.post("/api/capture/room1")
        assert r.status_code == 503 and "没有控制信道" in r.json()["detail"]
        assert c.post("/api/capture/room3").status_code == 422          # the path only takes room1 / room2
        assert c.get("/api/backgrounds/room3.jpg").status_code == 422
        assert c.get("/api/backgrounds/..%2F..%2Fx.jpg").status_code in (404, 422)   # no way out of the directory
        assert c.get("/vendor/../pc/app.py").status_code == 404


def test_capture_over_a_real_control_client_on_loopback_zmq(tmpdir):
    """The wiring with the real ControlClient: a REP socket answers B's golden bytes."""
    raw = golden_capture()
    ctx = zmq.Context.instance()
    rep = ctx.socket(zmq.REP)
    port = rep.bind_to_random_port("tcp://127.0.0.1")
    seen, stop = [], threading.Event()

    def serve():
        poller = zmq.Poller()
        poller.register(rep, zmq.POLLIN)
        while not stop.is_set():
            if not dict(poller.poll(50)):
                continue
            seen.append(rep.recv())
            rep.send(raw)

    t = threading.Thread(target=serve, daemon=True)
    t.start()
    try:
        client = ControlClient(f"tcp://127.0.0.1:{port}", timeout_s=2.0)
        with make(None, control=client, backgrounds_dir=tmpdir) as c:
            r = c.post("/api/capture/room2")
            assert r.status_code == 200 and r.json()["w"] == 96
        assert len(seen) == 1 and json.loads(seen[0]) == {"cmd": "capture", "v": 1, "arg": {"room": "room2"}}
    finally:
        stop.set()
        t.join(2.0)
        rep.close(linger=0)


def test_background_info_tolerates_a_photo_without_a_sidecar(tmpdir):
    (tmpdir / "room1.jpg").write_bytes(b"\xff\xd8fake")
    info = background_info(tmpdir, "room1")
    assert info["room"] == "room1" and info["w"] is None and info["bytes"] == 6 and info["url"].startswith("/api/backgrounds/room1.jpg?v=")
    (tmpdir / "room1.json").write_text("{not json", encoding="utf-8")
    assert background_info(tmpdir, "room1")["w"] is None
    assert background_info(tmpdir, "room2") is None


# ------------------------------------------------------------------ alerts --

def test_knowing_an_alert_hides_it_until_it_fires_again(fake, tmpdir):
    with make(fake, backgrounds_dir=tmpdir) as c:
        (a,) = c.get("/api/status").json()["sit_alerts"]
        assert a["acknowledged"] is False
        r = c.post("/api/alerts/ack", json={"alerts": [{"room": a["room"], "person_id": a["person_id"], "t_fired": a["t_fired"]}]})
        assert r.status_code == 200 and r.json() == {"acknowledged": 1}
        st = c.get("/api/status").json()
        assert st["sit_alerts"][0]["acknowledged"] is True and st["sit_alerts"][0]["t_fired"] == a["t_fired"]
        assert st["rooms"]["room1"]["persons"][0]["sit_alert"] is not None       # the pipeline's own copy is untouched
        with c.websocket_connect("/ws") as ws:
            assert ws.receive_json()["sit_alerts"][0]["acknowledged"] is True
        fake.snap["sit_alerts"].append({**a, "t_fired": a["t_fired"] + 500.0})    # sat again, fired again
        flags = sorted(x["acknowledged"] for x in c.get("/api/status").json()["sit_alerts"])
        assert flags == [False, True]
        r = c.post("/api/alerts/ack", json={"room": a["room"], "person_id": a["person_id"], "t_fired": a["t_fired"] + 500.0})
        assert r.status_code == 200
        assert all(x["acknowledged"] for x in c.get("/api/status").json()["sit_alerts"])


@pytest.mark.parametrize("body, fragment", [
    ({}, "标识不对"), ({"alerts": []}, "不为空的数组"), ({"alerts": "x"}, "不为空的数组"),
    ({"alerts": [{}]}, "标识不对"), ({"alerts": [{"room": "room3", "person_id": 1, "t_fired": 1.0}]}, "标识不对"),
    ({"alerts": [{"room": "room1", "person_id": "1", "t_fired": 1.0}]}, "标识不对"),
    ({"alerts": [{"room": "room1", "person_id": 1, "t_fired": "1.0"}]}, "标识不对"),
    ({"alerts": [{"room": "room1", "person_id": 1, "t_fired": None}]}, "标识不对"),
])
def test_ack_refuses_a_body_that_is_not_an_alert(tmpdir, body, fragment):
    dash = Dashboard(pipeline=lambda: None, backgrounds_dir=tmpdir)
    with pytest.raises(ValueError, match=fragment):
        dash.ack(body)
    assert dash._acked_set == set()
    with make(None, backgrounds_dir=tmpdir) as c:
        r = c.post("/api/alerts/ack", json=body)
        assert r.status_code == 400 and fragment in r.json()["detail"]
        assert c.post("/api/alerts/ack", content=b"nope", headers={"Content-Type": "application/json"}).status_code == 400
        assert c.post("/api/alerts/ack", json=[1]).status_code == 400
        assert c.get("/api/status").json()["sit_alerts"] == []


def test_ack_remembers_a_bounded_number_of_alerts(tmpdir):
    dash = Dashboard(pipeline=lambda: None, backgrounds_dir=tmpdir)
    for i in range(ACK_KEEP + 10):
        dash.ack({"room": "room1", "person_id": 1, "t_fired": float(i)})
    assert len(dash._acked_set) == ACK_KEEP and len(dash._acked) == ACK_KEEP
    assert (0.0) not in {k[2] for k in dash._acked_set} and float(ACK_KEEP + 9) in {k[2] for k in dash._acked_set}
    assert ack_key_of({"room": "room1", "person_id": 1, "t_fired": 1.2345678}) == ("room1", 1, 1.235)   # ms is enough to tell alerts


# ----------------------------------------------------------------- history --

def test_history_without_a_store_answers_503(tmpdir):
    with make(None, backgrounds_dir=tmpdir) as c:
        r = c.get("/api/history")
        assert r.status_code == 503 and "没有历史库" in r.json()["detail"]


def test_history_reads_sessions_events_segments_and_usage_from_the_store(tmpdir):
    store = HistoryStore(tmpdir / "h.db")
    old = store.open_session("aaaaaaaa", 1000.0, note="yesterday")
    store.add_segments(old, [{"room": "room1", "person_id": 1, "t_start": 1000.0, "t_end": 1060.0, "posture": "sitting",
                              "motion": "still", "location": "other"}])
    store.add_events(old, [{"type": "prolonged_sit", "room": "room1", "person_id": 1, "t_start": 1001.0, "t_end": 1070.0,
                            "confidence": 0.9, "data": {"sit_s": 60.0}}])
    store.end_session(old, 1100.0)
    new = store.open_session("bbbbbbbb", 2000.0)              # still going on
    store.add_segments(new, [{"room": "room2", "person_id": 1, "t_start": 2000.0, "t_end": 2030.0, "posture": "standing",
                              "motion": "walking", "location": "other"}])
    with make(None, history=store, backgrounds_dir=tmpdir) as c:
        h = c.get("/api/history").json()
        assert [s["session_b"] for s in h["sessions"]] == ["bbbbbbbb", "aaaaaaaa"] and h["session_id"] == new
        assert h["segments"][0]["room"] == "room2" and h["events"] == []
        assert h["usage"]["stand_s"] == 30.0 and h["usage"]["dwell_s"] == {"room2": 30.0}
        h = c.get("/api/history", params={"session": old}).json()
        assert h["session_id"] == old and h["sessions"][1]["note"] == "yesterday" and h["sessions"][1]["ended_at"] == 1100.0
        assert h["events"][0]["type"] == "prolonged_sit" and h["events"][0]["data"] == {"sit_s": 60.0}
        assert h["segments"][0]["posture"] == "sitting" and h["usage"]["sit_s"] == 60.0
        assert c.get("/api/history", params={"session": 999}).status_code == 404
        assert c.get("/api/history", params={"limit": 1}).json()["sessions"] == h["sessions"][:1]
        assert c.get("/api/history", params={"limit": 0}).status_code == 422
        assert c.get("/api/history", params={"limit": 201}).status_code == 422
    store.close()


def test_history_of_an_empty_store(tmpdir):
    store = HistoryStore(tmpdir / "h.db")
    with make(None, history=store, backgrounds_dir=tmpdir) as c:
        h = c.get("/api/history").json()
        assert h == {"sessions": [], "session_id": None, "events": [], "segments": [], "usage": None}
    store.close()


# ------------------------------------------------------------------ static --

def test_the_page_and_the_vendored_chart_js_are_served(tmpdir):
    root = Path(__file__).resolve().parents[1]
    with make(None, backgrounds_dir=tmpdir) as c:
        page = c.get("/")
        assert page.status_code == 200 and page.headers["content-type"].startswith("text/html")
        assert page.content == (root / "dashboard" / "index.html").read_bytes()
        assert b"/vendor/chart.umd.min.js" in page.content and b"/ws" in page.content
        vendor = c.get("/vendor/chart.umd.min.js")
        assert vendor.status_code == 200 and vendor.content == (root / "dashboard" / "vendor" / "chart.umd.min.js").read_bytes()
        assert c.get("/api/health").status_code == 200
        assert c.get("/api/nothing").status_code == 404


def test_on_shutdown_runs_when_the_server_stops(tmpdir):
    ran = []
    with TestClient(create_app(pipeline=lambda: None, backgrounds_dir=tmpdir, on_shutdown=lambda: ran.append(1))) as c:
        c.get("/api/status")
        assert ran == []
    assert ran == [1]


# ------------------------------------------------------- the real pipeline --

def test_status_follows_a_real_pipeline_fed_synthetic_records(tmpdir):
    """The dashboard reads what Pipeline.snapshot() gives: sit time, the alert, usage, the link."""
    pipe = Pipeline({"sit.min_s": 60.0}, clock_offset=0.0)
    st = so.Stream("room1")
    for i in range(65 * 15 + 1):
        so.feed(pipe, st.record(T0 + i / 15, [so.SIT]))
    with make(pipe, backgrounds_dir=tmpdir) as c:
        st_json = c.get("/api/status").json()
        expected = pipe.snapshot()
        for key in expected:
            if key not in ("t", "mono", "sit_alerts"):
                assert st_json[key] == jsonable(expected[key]), key
        room = st_json["rooms"]["room1"]
        assert room["state"] == "present" and room["unclocked"] is False
        (p,) = room["persons"]
        # 64.7: the first label confirms after posture.first_s (0.3 s), the alert came at 60.3 s
        assert p["posture"] == "sitting" and p["motion"] == "still" and p["sit_s"] == pytest.approx(64.7, abs=0.5)
        assert len(p["kps"]) == 17 and p["kps"][0][2] > 0 and p["kps"][1] == [-1.0, -1.0, 0.0]   # visible, and invisible as on the wire
        assert p["box"][2] > p["box"][0]
        (alert,) = st_json["sit_alerts"]
        assert alert["room"] == "room1" and alert["sit_s_at_fire"] == pytest.approx(60.0, abs=0.3) and alert["acknowledged"] is False
        assert st_json["usage"]["sit_s"] == pytest.approx(65.0, abs=1.0) and st_json["usage"]["dwell_s"] == {"room1": 65.0}
        assert st_json["link"]["rooms"]["room1"]["fps"] == pytest.approx(15.0, abs=0.5)
        assert st_json["rooms"]["room2"]["state"] == "unknown"
        assert st_json["events"][0]["type"] == "prolonged_sit" and st_json["events"][0]["t_end"] is None
        r = c.post("/api/config", json={"sit.min_s": 30})
        assert r.status_code == 200 and pipe.snapshot()["config"]["sit.min_s"] == 30


# ------------------------------------------------------------ real wiring --

def test_build_default_power_mode_refuses_unconfigured_boards_and_closes_the_store(tmpdir, monkeypatch):
    monkeypatch.setattr(app_module, "setting", lambda name, default=None: None)     # nothing configured: no b_records / b_control
    app = build_default(db=tmpdir / "h.db", backgrounds=tmpdir / "bg")
    assert isinstance(app, FastAPI)
    with TestClient(app) as c:
        assert (tmpdir / "h.db").exists()
        st = c.get("/api/status").json()
        assert st["running"] is False and st["power"]["managed"] is True and st["power"]["power"] == "off"
        r = c.post("/api/power/on")
        assert r.status_code == 200 and r.json()["power"] == "off" and "没有配置 b_records 和 b_control" in r.json()["detail"]
        assert c.get("/api/status").json()["running"] is False            # nothing was started
        assert c.post("/api/capture/room1").status_code == 503            # no b_control: no control channel
        assert c.get("/api/history").json() == {"sessions": [], "session_id": None, "events": [], "segments": [], "usage": None}
    assert app.state.dashboard.history._db is not None


def test_build_default_power_mode_starts_the_boards_through_the_power_manager(tmpdir, monkeypatch):
    """The button goes through pc/power.py with the dashboard's own settings: on() reads
    pi_* / x3_* through the same ``setting`` (the fake board runner records the scripts)."""
    calls = []

    def runner(board, cmd, timeout=None):
        calls.append((board.name, cmd))
        if "setsid nohup" in cmd:
            key = "streamer" if board.name == "pi" else "bridge"
            return SshResult(0, f"{key}=RUNNING\n", "")
        if cmd.startswith("pkill"):
            lines = ["bridge=STOPPED", "bpu_server=NONE", "ports="] if board.name == "x3" else ["streamer=STOPPED", "ports="]
            return SshResult(0, "\n".join(lines) + "\n", "")
        return SshResult(0, "ports=\n", "")

    config = {"b_records": "tcp://10.0.0.3:5557", "b_control": "tcp://10.0.0.3:5558",
              "pi_user": "pi", "pi_host": "10.0.0.2", "pi_key": "k1", "pi_python": "/py", "pi_stream": "tcp://10.0.0.2:5555",
              "x3_user": "root", "x3_host": "10.0.0.3", "x3_key": "k2"}
    monkeypatch.setattr(app_module, "setting", lambda name, default=None: config.get(name))
    from pc import power as power_module
    monkeypatch.setattr(power_module, "run_ssh", runner)                 # the manager's default runner
    good = json.loads((Path(__file__).parent / "fixtures" / "ctrl_replies_golden.jsonl").read_text(encoding="utf-8").splitlines()[1])
    good = P.decode_ctrl_reply(json.dumps(good).encode("utf-8"), "status").status

    class Control:
        def status(self, timeout_s=None):
            return good

        def ping(self, timeout_s=None):                                   # the pipeline's clock probe: no answer
            raise TimeoutError("no reply")

    monkeypatch.setattr("pc.pipeline.ControlClient", lambda *a, **k: Control())
    app = build_default(db=tmpdir / "h.db", backgrounds=tmpdir / "bg")
    try:
        with TestClient(app) as c:
            r = c.post("/api/power/on")
            assert r.status_code == 200 and r.json()["power"] == "on", r.json()
            assert c.get("/api/status").json()["running"] is True and c.get("/api/status").json()["power"]["power"] == "on"
            r = c.post("/api/power/off")
            assert r.json()["power"] == "off" and r.json()["detail"] == "已关机"
            assert c.get("/api/status").json()["running"] is False
    finally:
        app.state.dashboard.history.close()
    kinds = [(n, "start" if "setsid nohup" in s else "stop" if s.startswith("pkill") else "state") for n, s in calls]
    assert kinds == [("x3", "stop"), ("pi", "stop"), ("pi", "start"), ("x3", "start"), ("x3", "stop"), ("pi", "stop")]
    a_start = next(s for n, s in calls if n == "pi" and "setsid" in s)
    assert "/py -m a_edge.edge_main --source camera --mode raw --bind tcp://0.0.0.0:5555" in a_start
    b_start = next(s for n, s in calls if n == "x3" and "setsid" in s)
    assert "python3 -m b_edge.bridge_main --pi-stream tcp://10.0.0.2:5555" in b_start


def test_build_default_external_mode_starts_the_pipeline_and_stops_it_with_the_server(tmpdir, monkeypatch):
    monkeypatch.setattr(app_module, "setting", lambda name, default=None: None)
    app = build_default(db=tmpdir / "h.db", backgrounds=tmpdir / "bg", connect="tcp://127.0.0.1:1",
                        overrides={"sit.min_s": 60.0})
    with TestClient(app) as c:
        st = c.get("/api/status").json()
        assert st["running"] is True and st["live"] is True and st["config"]["sit.min_s"] == 60.0
        assert st["power"] == {"power": "on", "busy": False, "detail": "流水线不是从这个网页启动的，这里不能开关机",
                               "managed": False}
        assert c.post("/api/power/on").status_code == 503
        assert app.state.dashboard.pipeline().running is True


def test_default_power_wires_the_factory_to_the_history_and_the_thresholds(tmpdir, monkeypatch):
    monkeypatch.setattr(app_module, "setting", lambda name, default=None: {"b_records": "tcp://10.0.0.3:5557"}.get(name))
    wiring = default_power(db=tmpdir / "h.db", config=ConfigStore({"sit.min_s": 60.0}))
    try:
        assert wiring.power.state()["power"] == "off" and wiring.power.state()["records"] == "tcp://10.0.0.3:5557"
        pipe = wiring.power._make_pipeline()
        assert isinstance(pipe, Pipeline) and pipe.snapshot()["config"]["sit.min_s"] == 60.0 and pipe._history is wiring.history
    finally:
        wiring.history.close()


def test_build_default_stops_the_pipeline_it_started_on_shutdown(tmpdir, monkeypatch):
    """What ``uvicorn --factory pc.app:build_default`` gets: the pipeline started in
    external mode is closed when the server stops, the store with it."""
    monkeypatch.setattr(app_module, "setting", lambda name, default=None: None)
    app = build_default(db=tmpdir / "h.db", backgrounds=tmpdir / "bg", connect="tcp://127.0.0.1:1",
                        overrides={"sit.min_s": 60.0})
    store = app.state.dashboard.history
    with TestClient(app) as c:
        assert c.get("/api/status").json()["running"] is True
        assert store.sessions() == []                 # open while the server runs
        pipe = app.state.dashboard.pipeline()
    assert pipe.running is False                      # the server's shutdown closed both
    with pytest.raises(sqlite3.ProgrammingError):
        store.sessions()


def test_cli_arguments_and_a_bad_override():
    args = parse_args(["--connect", "tcp://127.0.0.1:8557", "--control", "tcp://127.0.0.1:8558", "--set", "sit.min_s=60",
                       "--set", "offline_s=5", "--port", "8123", "--db", "x.db"])
    assert (args.connect, args.control, args.set, args.port, args.db) == ("tcp://127.0.0.1:8557", "tcp://127.0.0.1:8558",
                                                                          ["sit.min_s=60", "offline_s=5"], 8123, "x.db")
    assert parse_args([]).ws_hz == 10.0 and parse_args([]).connect is None
    assert app_module.main(["--set", "bogus=1"]) == 2      # refused before any server starts
