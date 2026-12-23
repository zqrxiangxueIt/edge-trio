"""scripts/smoke_e2e.py: the statistics over synthetic records, the verdict, and whole
runs over a fake system fed by a local replay of synthetic records -- no board in it
(the real boards are the smoke test's own job, scripts/smoke_e2e.py on the PC)."""

import importlib.util
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import pytest
import zmq

import synth_obs as so
from common.protocol import ObsRecord
from pc.pipeline import Pipeline
from pc.records import Recording

REPO = Path(__file__).resolve().parents[1]
T0 = 1000.0


def load(name):
    """A script from scripts/ (not a package), as a module."""
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                 # dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


se = load("smoke_e2e")
gs = load("gen_synthetic")
rp = load("replay_obs")

CLEAN = {"reachable": True, "processes": [], "ports": [], "error": None, "clean": True}


def good_stats(**over):
    """A room as design.md 0 asks: records with a person only, never thinned (consecutive
    ones a processing interval apart)."""
    st = {"records": 301, "fps": 15.0, "span_s": 20.0, "seq": [1, 301], "dropped": 0,
          "records_with_person": 301, "records_empty": 0, "person_rate": 15.05, "empty_rate": 0.0,
          "person_min_gap_s": 0.067, "person_pair_rate": 14.9,
          "empty_gap_min_s": None, "empty_gap_max_s": None, "empty_stretch_rate": None,
          "person_share": 1.0, "persons_max": 1, "ids": [1], "t_cap_null": 0, "sessions": ["9f2c1a7e"]}
    st.update(over)
    return st


def empty_room(**over):
    """A room where nobody stands, as the default configuration delivers it: about one
    record without a person a second, a second or so apart (design.md 3.2)."""
    st = good_stats(records=20, fps=1.0, seq=[1, 20], records_with_person=0, records_empty=20, person_rate=0.0,
                    empty_rate=1.0, person_min_gap_s=None, person_pair_rate=None, empty_gap_min_s=0.98,
                    empty_gap_max_s=1.12, empty_stretch_rate=1.0, person_share=0.0, persons_max=0, ids=[])
    st.update(over)
    return st


B_FPS = {"room1": 9.9, "room2": 12.0}        # what B's status says of the two rooms' workers


# ------------------------------------------------------------- statistics --

def pairs_of(room, n, dt, poses=(), t0=T0, skip_seq=(), empty_every=0, a_skip=0, latency=0.035):
    """n records of `room` at `dt` seconds: seq skipping `skip_seq` numbers, every
    `empty_every`-th one without a person, t_proc = t_cap + latency, t_rx = t_cap + 0.05."""
    stream = so.Stream(room)
    out = []
    for i in range(n):
        poses_i = [] if (empty_every and i % empty_every == 0) else list(poses)
        rec = stream.record(t0 + i * dt, poses_i, skip=(1 if i in skip_seq else 0), a_skip=a_skip)
        out.append((rec, rec.t_cap + 0.05))
    return out


def test_room_stats_counts_rate_loss_latency_and_person_share():
    pairs = pairs_of("room1", 31, 1 / 15, [so.SIT], skip_seq={10}, empty_every=4, a_skip=2)
    st = se.room_stats(pairs, off_bp=-1.0)
    assert st["records"] == 31 and st["fps"] == pytest.approx(15.0, abs=0.1) and st["span_s"] == pytest.approx(2.0, abs=0.01)
    assert st["dropped"] == 1 and st["a_dropped"] == 61                   # 30 intervals x 2 skipped + the skipped record's own
    assert st["records_with_person"] == 23 and st["person_share"] == pytest.approx(23 / 31, abs=0.002)   # 8 of 31 empty (i = 0, 4, ..., 28)
    assert st["persons_max"] == 1 and st["ids"] == [1] and st["t_cap_null"] == 0 and st["sessions"] == ["9f2c1a7e"]
    assert st["e2e_ms_p50"] == pytest.approx(35.0, abs=0.1) and st["e2e_ms_p95"] == pytest.approx(35.0, abs=0.1)
    # t_rx - (t_cap - off_bp) = 50 ms + off_bp
    assert st["to_pc_ms_p50"] == pytest.approx(-950.0, abs=0.1)
    assert set(st["ms_p50"]) == set(se.STAGES) and st["ms_p50"]["total"] == 35.0
    assert st["records_empty"] == 8 and st["person_rate"] == pytest.approx(11.5) and st["empty_rate"] == pytest.approx(4.0)
    assert st["person_min_gap_s"] == pytest.approx(1 / 15, abs=0.001) and st["person_pair_rate"] == pytest.approx(15.0, abs=0.2)
    assert st["empty_gap_max_s"] is None                                  # every empty record stands alone here: no pair
    assert "a_dropped" not in se.room_stats(pairs_of("room2", 3, 0.1, [so.STAND]))   # a_seq exists for room1 only
    nothing = se.room_stats([], 0.0)
    assert nothing["records"] == 0 and nothing["fps"] == 0.0 and nothing["person_share"] is None and nothing["e2e_ms_p50"] is None
    one = se.room_stats(pairs_of("room2", 1, 0.1, [so.STAND]))
    assert one["fps"] == 0.0 and one["records_with_person"] == 1 and one["person_share"] == 1.0
    unknown = se.room_stats([(so.make_obs("room1", 1, None, [so.SIT], t_base=T0), T0 + 0.05),     # t_cap null: room1 only (design 3.2)
                             (so.make_obs("room1", 2, T0 + 0.1, [so.SIT]), T0 + 0.15)])
    assert unknown["t_cap_null"] == 1 and unknown["e2e_ms_p50"] == 35.0 and unknown["e2e_ms_p95"] == 35.0   # only the known t_cap


def test_room_stats_measures_the_cadence_of_3_2_on_bs_clock():
    """Empties a second apart, then a burst of records with a person (every processed
    frame), then empties again: the gaps between consecutive empties with no person record
    in between, and between consecutive records with a person, on B's clock (t_proc)."""
    stream = so.Stream("room2")
    pairs = []
    for t, poses in [(0.0, []), (1.0, []), (2.0, []), (2.5, [so.STAND]), (2.6, [so.STAND]), (2.7, [so.STAND]),
                     (3.2, []), (4.2, []), (5.2, []), (5.9, [])]:
        rec = stream.record(T0 + t, poses)
        pairs.append((rec, T0 + t + 0.05))
    st = se.room_stats(pairs)
    assert st["records"] == 10 and st["records_with_person"] == 3 and st["records_empty"] == 7
    assert st["person_min_gap_s"] == 0.1 and st["person_pair_rate"] == 10.0
    assert st["empty_gap_min_s"] == 0.7 and st["empty_gap_max_s"] == 1.0     # 5.2 -> 5.9 and the 1.0 s ones
    assert st["empty_stretch_rate"] == pytest.approx(6 / 5.7, abs=0.01)      # six empty pairs, their gaps summed
    assert st["person_rate"] == pytest.approx(3 / 5.9, abs=0.01) and st["empty_rate"] == pytest.approx(7 / 5.9, abs=0.01)


def test_verdict_follows_design_0_the_processed_rate_and_the_cadence_of_3_2():
    """Why the record rate is not the gate (design.md 0, 2026-12-23): by design (3.2) a
    room without a person gets at most ``empty_fps`` records a second however fast the
    chain runs, so "5 records a second in both rooms" could not hold in an empty room.
    B's processed frame rate gates both rooms; the record rate gates only records with
    a person (they are never thinned); records without a person must come at the
    ``empty_fps`` cadence, 0.5 to 1.5 a second."""
    boards = {"pi": dict(CLEAN), "x3": dict(CLEAN)}
    rooms = {"room1": good_stats(), "room2": empty_room()}
    assert se.verdict(rooms, 0, 0, boards, 5.0, b_fps=B_FPS) == []
    assert se.verdict(rooms, 0, 0, None, 5.0, b_fps=B_FPS) == []           # the boards not asked (yet): not a reason
    one = lambda st, **kw: se.verdict({"room1": st}, 0, 0, boards, 5.0, expected=("room1",), **kw)   # noqa: E731
    assert one(rooms["room1"], b_fps=B_FPS) == [] and one(rooms["room2"], b_fps=B_FPS) == []
    # B's processed frame rate: the gate for every room, with or without a person
    assert one(good_stats(), b_fps={"room1": 4.9}) == ["room1: B 的处理帧率 4.90 帧/秒，低于 5"]
    assert one(empty_room(), b_fps={"room1": 0.0}) == ["room1: B 的处理帧率 0.00 帧/秒，低于 5"]
    assert one(good_stats(), b_fps={}) == ["room1: 拿不到 B 的 status，处理帧率没法确认"]
    assert one(good_stats()) == ["room1: 拿不到 B 的 status，处理帧率没法确认"]
    # records with a person are never thinned: thinned ones would all lie 1 / empty_fps apart
    sparse = good_stats(records=4, records_with_person=4, person_min_gap_s=1.05, person_pair_rate=1.0)
    assert one(sparse, b_fps=B_FPS) == ["room1: 有人的记录 4 条，相邻两条最少也隔 1.05 秒，像是被节流了"]
    assert one(good_stats(records=2, records_with_person=2, person_min_gap_s=1.05), b_fps=B_FPS) == []   # too few to tell from missed detections
    assert one(good_stats(records=8, records_with_person=8, person_min_gap_s=0.1, person_pair_rate=10.0), b_fps=B_FPS) == []
    # records without a person at the empty_fps cadence: 0.5 to 1.5 a second
    assert one(empty_room(empty_gap_max_s=2.5), b_fps=B_FPS) == ["room1: 没人的记录最大间隔 2.50 秒，超过 2.0 秒（每秒 0.5 条的下限）"]
    assert one(empty_room(empty_gap_min_s=0.4), b_fps=B_FPS) == ["room1: 没人的记录最小间隔 0.40 秒，快过每秒 1.5 条的上限"]
    assert one(empty_room(empty_stretch_rate=0.45), b_fps=B_FPS) == ["room1: 没人的记录每秒 0.45 条，不在 0.5–1.5 条"]
    # the silence before the first record and after the last one counts as well
    assert one(empty_room(tail_s=4.5), b_fps=B_FPS) == ["room1: 最后一条记录之后 4.50 秒没有记录（窗口结尾）"]
    assert one(empty_room(lead_s=3.2), b_fps=B_FPS) == ["room1: 窗口开始后 3.20 秒才有第一条记录"]
    assert one(empty_room(lead_s=1.1, tail_s=1.9), b_fps=B_FPS) == []
    assert one(empty_room(tail_s=4.5), b_fps=B_FPS, cadence=False) == []
    assert one(empty_room(empty_gap_max_s=2.5), b_fps=B_FPS, cadence=False) == []    # B started with another --empty-fps
    assert one(empty_room(empty_gap_max_s=0.7), b_fps=B_FPS, empty_fps=1.5) == []    # the cadence follows empty_fps
    # everything else that fails the run
    assert one(good_stats(dropped=3), b_fps=B_FPS) == ["room1: 按 seq 丢了 3 条记录"]
    assert one(good_stats(sessions=["aaaa1111", "bbbb2222"]), b_fps=B_FPS) == ["room1: B 的 session 中途变了（aaaa1111, bbbb2222）"]
    fails = se.verdict({}, 3, 2, boards, 5.0, b_fps=B_FPS)
    assert fails == ["room1: 没有收到记录", "room2: 没有收到记录", "解码错误 3 条", "处理错误 2 条"]
    assert se.verdict({}, 0, 0, boards, 5.0, expected=()) == []           # only the boards asked: only they are judged
    left = {"pi": {**CLEAN, "processes": ["12 python -m a_edge.edge_main"], "ports": ["5555"], "clean": False},
            "x3": {**CLEAN, "reachable": False, "clean": False, "error": "ssh: connect to host x port 22: Connection timed out"}}
    fails = se.verdict(rooms, 0, 0, left, 5.0, b_fps=B_FPS)
    assert fails == ["pi: 关机后还有残留：进程 ['12 python -m a_edge.edge_main']，端口 ['5555']",
                     "x3: 关机后连不上，没法确认没有残留进程（ssh: connect to host x port 22: Connection timed out）"]


# ------------------------------------------------------- a run over a fake --

class FakeSystem:
    """What run_smoke needs: on / off / snapshot / board_state / history, each recorded."""
    kind = "fake"

    def __init__(self, on_result=None, boards=None, decode_errors=0, processing_errors=0):
        self.calls = []
        self.on_result = on_result or {"power": "on", "busy": False, "detail": "已开机"}
        self.boards = boards if boards is not None else {"pi": dict(CLEAN), "x3": dict(CLEAN)}
        self.decode_errors, self.processing_errors = decode_errors, processing_errors

    def on(self):
        self.calls.append("on")
        return dict(self.on_result)

    def off(self):
        self.calls.append("off")
        return {"power": "off", "busy": False, "detail": "已关机"}

    def snapshot(self):
        snap = Pipeline().snapshot()                       # the dashboard's shape, idle
        snap["session"] = "9f2c1a7e"
        snap["link"]["decode_errors"] = self.decode_errors
        snap["link"]["processing_errors"] = self.processing_errors
        return snap

    def board_state(self):
        self.calls.append("boards")
        return {k: dict(v) for k, v in self.boards.items()}

    def history(self):
        return {"sessions": 1, "last_session_b": "9f2c1a7e", "last_ended": True, "segments": 3, "events": 0}


def free_port() -> int:
    s = zmq.Context.instance().socket(zmq.PUB)
    port = s.bind_to_random_port("tcp://127.0.0.1")
    s.close(linger=0)
    return port


def status_reply_bytes(**over) -> bytes:
    """The golden status reply with `over` applied at dotted paths (e.g. rooms.room2.fps)."""
    line = (REPO / "tests" / "fixtures" / "ctrl_replies_golden.jsonl").read_text(encoding="utf-8").splitlines()[1]
    d = json.loads(line)
    for path, value in over.items():
        node = d
        *parents, key = path.split(".")
        for p in parents:
            node = node[p]
        node[key] = value
    return json.dumps(d, separators=(",", ":")).encode("utf-8")


class FakeB:
    """A REP that answers every request with the golden status reply, like B's 5558."""

    def __init__(self, delay_first_s: float = 0.0, **status_over):
        self.raw = status_reply_bytes(**status_over)
        self.delay_first_s = delay_first_s          # let the first request time out on the client's side
        self.rep = zmq.Context.instance().socket(zmq.REP)
        self.port = self.rep.bind_to_random_port("tcp://127.0.0.1")
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._serve, daemon=True)
        self.thread.start()

    def _serve(self):
        poller = zmq.Poller()
        poller.register(self.rep, zmq.POLLIN)
        if self.delay_first_s:
            self.stop.wait(self.delay_first_s)
        while not self.stop.is_set():
            if not dict(poller.poll(50)):
                continue
            self.rep.recv()
            self.rep.send(self.raw)

    @property
    def endpoint(self):
        return f"tcp://127.0.0.1:{self.port}"

    def close(self):
        self.stop.set()
        self.thread.join(2.0)
        self.rep.close(linger=0)


def replay_in_thread(beats, duration, endpoint, fps=15.0, **kw):
    path = Path(tempfile.mkdtemp()) / "smoke.jsonl"
    gs.write_recording(path, gs.make_records(beats, duration, fps=fps, t0=T0, **kw))
    out = {}

    def run():
        out.update(rp.replay(Recording(str(path)), endpoint, lead_in=1.0, tail=0.3))

    th = threading.Thread(target=run, daemon=True)
    th.start()
    return th, out


@pytest.fixture()
def fake_b():
    b = FakeB()
    try:
        yield b
    finally:
        b.close()


def test_a_whole_run_passes_when_both_rooms_deliver(fake_b):
    port = free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    th, replayed = replay_in_thread([gs.Beat("room1", 0.0, 5.0, "sit"), gs.Beat("room2", 0.0, 5.0, "stand")], 5.0, endpoint)
    system = FakeSystem()
    report, code = se.run_smoke(system, endpoint, 3.0, 5.0, b_control=fake_b.endpoint,
                                link_hosts={"x3": "192.0.2.3"}, ping_run=ping_run(PING_EN_LINUX))
    th.join(10.0)
    assert code == 0 and report["failures"] == [], report["failures"]
    assert report["link"]["x3"]["loss_pct"] == 0 and report["link"]["x3"]["p50_ms"] == 3.1
    assert report["b_args"] == [] and report["a_args"] == []
    assert report["b_fps"] == {"room1": 14.8, "room2": 15.0} and report["empty_fps"] == 1.0 and report["cadence_judged"]
    for room in ("room1", "room2"):
        st = report["rooms"][room]
        assert st["fps"] == pytest.approx(15.0, abs=1.0) and st["records"] >= 20 and st["dropped"] == 0   # 2 s of the replay in the window
        assert st["person_share"] == 1.0 and st["e2e_ms_p50"] == pytest.approx(35.0, abs=0.5) and st["to_pc_ms_p50"] is None
        assert st["records_empty"] == 0 and st["person_pair_rate"] == pytest.approx(15.0, abs=1.5) and st["empty_gap_max_s"] is None
    assert report["decode_errors"] == 0 and report["processing_errors"] == 0
    assert report["b"]["a_reachable"] is True and report["b"]["rooms"]["room1"]["a_last_frame_age_s"] == 0.03
    # design.md 3.4 since 2026-12-23: the dropped frames split into due and the rest, the window's frames and
    # how many showed a person (the golden status reply carries the design's example numbers)
    assert {k: report["b"]["rooms"]["room1"][k] for k in ("dropped", "dropped_due", "frames", "frames_with_person")} \
        == {"dropped": 3, "dropped_due": 1, "frames": 148, "frames_with_person": 120}
    assert {k: report["b"]["rooms"]["room2"][k] for k in ("dropped", "dropped_due", "frames", "frames_with_person")} \
        == {"dropped": 0, "dropped_due": 0, "frames": 150, "frames_with_person": 0}
    assert report["dashboard"]["session"] == "9f2c1a7e" and report["boards"] == {"pi": CLEAN, "x3": CLEAN}
    assert report["off"]["power"] == "off" and report["history"]["sessions"] == 1
    assert system.calls == ["on", "off", "boards"]
    text = se.fmt_report(report)
    assert "SMOKE PASS" in text and "room1:" in text and "B status" in text and "board pi: clean" in text
    assert "args" not in text.splitlines()[0]                               # nothing extra was given to the boards
    assert "link PC -> x3 (192.0.2.3), 2/2 pings answered, loss 0%, p50 3.1 ms" in text
    assert "room1: B processed 14.8 frames/s; records" in text and "with a person" in text and "without 0 (" in text
    assert ("B rooms: room1 14.8 fps (frames the worker processed), dropped 3 (1 of them due), 148 in the window, "
            "120 with a person, 612.0 KB/s; room2 15.0 fps (frames the worker processed), dropped 0 (0 of them due), "
            "150 in the window, 0 with a person, 598.0 KB/s") in text
    assert replayed["sent"] == 150                                        # the replay went on undisturbed after the window


def test_b_rooms_print_a_question_mark_for_a_bridge_without_the_new_fields(fake_b):
    """A bridge that does not send dropped_due / frames / frames_with_person yet (before
    2026-12-23): the line says so instead of inventing a number."""
    port = free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    th, _ = replay_in_thread([gs.Beat("room1", 0.0, 3.0, "sit"), gs.Beat("room2", 0.0, 3.0, "empty")], 3.0, endpoint)
    try:
        report, code = se.run_smoke(FakeSystem(), endpoint, 2.0, 5.0, b_control=fake_b.endpoint, link_hosts={})
    finally:
        th.join(10.0)
    assert code == 0 and report["failures"] == [], report["failures"]
    for room in ("room1", "room2"):
        d = json.loads(json.dumps(report["b"]["rooms"][room]))
        for k in ("dropped_due", "frames", "frames_with_person"):
            d[k] = None
        report["b"]["rooms"][room] = d
    line = [ln for ln in se.fmt_report(report).splitlines() if ln.startswith("B rooms:")][0]
    assert "dropped 3 (? of them due), ? in the window, ? with a person" in line


def test_a_room_without_a_person_passes_on_the_processed_rate_and_the_empty_cadence(fake_b):
    """The default configuration with nobody in room2 (design.md 0, 2026-12-23): the room
    passes on B's processed frame rate and on its empty records arriving at the
    ``empty_fps`` cadence -- a room without a person has one record a second by design
    (3.2), so its record rate is not held to 5 a second."""
    port = free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    th, _ = replay_in_thread([gs.Beat("room1", 0.0, 5.0, "sit"), gs.Beat("room2", 0.0, 5.0, "empty")], 5.0, endpoint)
    try:
        report, code = se.run_smoke(FakeSystem(), endpoint, 3.0, 5.0, b_control=fake_b.endpoint, link_hosts={})
    finally:
        th.join(10.0)
    assert code == 0 and report["failures"] == [], report["failures"]
    assert report["rooms"]["room1"]["fps"] == pytest.approx(15.0, abs=1.0)
    r2 = report["rooms"]["room2"]
    assert r2["records_with_person"] == 0 and r2["fps"] == pytest.approx(1.0, abs=0.3)
    assert 0.9 <= r2["empty_gap_min_s"] <= r2["empty_gap_max_s"] <= 1.2 and 0.9 <= r2["empty_stretch_rate"] <= 1.1
    text = se.fmt_report(report)
    assert "SMOKE PASS" in text and f"room2: B processed 15.0 frames/s; records {r2['records']}" in text
    assert f"with a person 0 (0.0/s over the window; no two in a row), without {r2['records']} (" in text


def test_a_status_request_that_the_link_drops_is_tried_again():
    """2026-12-23: one run lost B's status to a single 3 s timeout while its records
    were fine; the processed rate must still be confirmed, so the request is retried."""
    port = free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    th, _ = replay_in_thread([gs.Beat("room1", 0.0, 5.0, "sit"), gs.Beat("room2", 0.0, 5.0, "empty")], 5.0, endpoint)
    b = FakeB(delay_first_s=4.5)                  # the first request times out (3 s), the second is answered
    try:
        report, code = se.run_smoke(FakeSystem(), endpoint, 2.0, 5.0, b_control=b.endpoint, link_hosts={})
    finally:
        th.join(10.0)
        b.close()
    assert code == 0 and report["failures"] == [], report["failures"]
    assert report["b_fps"] == {"room1": 14.8, "room2": 15.0} and "b_error" not in report


def test_a_room_whose_worker_falls_behind_fails_whatever_the_records_look_like():
    """B's processed frame rate is the gate for a room even when nobody is in the picture."""
    port = free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    th, _ = replay_in_thread([gs.Beat("room1", 0.0, 3.0, "sit"), gs.Beat("room2", 0.0, 3.0, "empty")], 3.0, endpoint)
    b = FakeB(**{"rooms.room2.fps": 0.0})
    try:
        report, code = se.run_smoke(FakeSystem(), endpoint, 2.0, 5.0, b_control=b.endpoint, link_hosts={})
    finally:
        th.join(10.0)
        b.close()
    assert code == 1 and report["failures"] == ["room2: B 的处理帧率 0.00 帧/秒，低于 5"]


def test_the_run_fails_on_decode_errors_leftovers_and_an_unreachable_board(fake_b):
    port = free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    th, _ = replay_in_thread([gs.Beat("room1", 0.0, 5.0, "sit"), gs.Beat("room2", 0.0, 5.0, "stand")], 5.0, endpoint)
    boards = {"pi": {**CLEAN, "processes": ["12 python -m a_edge.edge_main"], "clean": False}, "x3": dict(CLEAN)}
    try:
        report, code = se.run_smoke(FakeSystem(boards=boards, decode_errors=2, processing_errors=1), endpoint, 2.0, 5.0,
                                    b_control=fake_b.endpoint, link_hosts={})
    finally:
        th.join(10.0)
    assert code == 1
    assert report["failures"] == ["解码错误 2 条", "处理错误 1 条", "pi: 关机后还有残留：进程 ['12 python -m a_edge.edge_main']，端口 []"]
    assert "SMOKE FAIL" in se.fmt_report(report)
    boards = {"pi": {**CLEAN, "reachable": False, "clean": False, "error": "ssh timed out"}, "x3": dict(CLEAN)}
    report, code = se.run_smoke(FakeSystem(boards=boards), endpoint, 0.5, 5.0, b_control=fake_b.endpoint, link_hosts={})
    assert code == 1 and "pi: 关机后连不上" in report["failures"][-1] and "ssh timed out" in report["failures"][-1]


def test_a_power_on_that_fails_still_switches_off_and_asks_the_boards(fake_b):
    system = FakeSystem(on_result={"power": "off", "busy": False, "detail": "开机失败：未配置板子"})
    report, code = se.run_smoke(system, "tcp://127.0.0.1:1", 1.0, 5.0, b_control=fake_b.endpoint, link_hosts={})
    assert code == 1 and report["failures"] == ["开机没有成功：开机失败：未配置板子"]
    assert system.calls == ["on", "off", "boards"] and "rooms" not in report
    assert report["boards"] == {"pi": CLEAN, "x3": CLEAN}


def test_a_system_that_raises_on_off_is_reported_and_the_boards_are_still_asked():
    class Broken(FakeSystem):
        def off(self):
            raise OSError("ssh went away")

    system = Broken()
    report, code = se.run_smoke(system, "tcp://127.0.0.1:1", 0.3, 5.0, b_control=None, link_hosts={})
    assert code == 1 and any(f.startswith("关机没有成功：OSError") for f in report["failures"])
    assert "off_error" in report and report["boards"] == {"pi": CLEAN, "x3": CLEAN}
    assert "room1: 没有收到记录" in report["failures"]


def test_the_collector_decodes_and_keeps_a_recording(fake_b):
    port = free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    th, _ = replay_in_thread([gs.Beat("room1", 0.0, 3.0, "walk")], 3.0, endpoint, thumbs=True)
    try:
        col = se.Collector(endpoint, 2.5, keep_parts=True)
        col.start()
        time.sleep(0.2)
        th.join(10.0)
        col.join(10.0)
    finally:
        th.join(10.0)
    assert col.errors == [] and len(col.pairs) >= 20 and col.other == {}        # subscribed to obs only: no thumb counted
    assert all(isinstance(r, ObsRecord) for r, _ in col.pairs)
    path = Path(tempfile.mkdtemp()) / "e2e.jsonl"
    se.write_recording(path, col.parts)
    rec = Recording(str(path))
    assert len(rec) == len(col.pairs) and rec.bad_lines == 0 and rec.topics[b"obs"] == len(rec)


def test_the_command_line():
    args = se.parse_args([])
    assert (args.duration, args.min_fps, args.web, args.empty_fps, args.save, args.db) == (20.0, 5.0, False, None, None, None)
    assert se.parse_args(["--empty-fps", "15"]).empty_fps == 15.0 and se.parse_args(["--web"]).web is True
    both = se.parse_args(["--empty-fps", "15", "--sample-every", "2", "--throttle-tol", "0.007"])
    assert (both.sample_every, both.throttle_tol) == (2, 0.007)
    for bad in (["--duration", "0"], ["--min-fps", "-1"], ["--empty-fps", "15", "--web"], ["--empty-fps", "0"],
                ["--sample-every", "2", "--web"], ["--sample-every", "0"], ["--throttle-tol", "0"], ["--throttle-tol", "x"]):
        with pytest.raises(SystemExit) as e:
            se.parse_args(bad)
        assert e.value.code == 2
    with pytest.raises(SystemExit) as e:                       # argparse's own exit for a bad command line
        se.main(["--records", "tcp://127.0.0.1:1", "--duration", "0"])
    assert e.value.code == 2


# -------------------------------------------------------------------- link --

PING_ZH = """
正在 Ping 192.0.2.10 具有 32 字节的数据:
来自 192.0.2.10 的回复: 字节=32 时间=3ms TTL=64
来自 192.0.2.10 的回复: 字节=32 时间=12ms TTL=64
来自 192.0.2.10 的回复: 字节=32 时间=2ms TTL=64
来自 192.0.2.10 的回复: 字节=32 时间<1ms TTL=64
请求超时。
请求超时。

192.0.2.10 的 Ping 统计信息:
    数据包: 已发送 = 20，已接收 = 4，丢失 = 16 (80% 丢失)，
往返行程的估计时间(以毫秒为单位):
    最短 = 0ms，最长 = 12ms，平均 = 4ms
"""
PING_EN_LINUX = """PING 10.0.0.2 (10.0.0.2) 56(84) bytes of data.
64 bytes from 10.0.0.2: icmp_seq=1 ttl=64 time=4.25 ms
64 bytes from 10.0.0.2: icmp_seq=2 ttl=64 time=1.9 ms

--- 10.0.0.2 ping statistics ---
2 packets transmitted, 2 received, 0% packet loss, time 1002ms
rtt min/avg/max/mdev = 1.900/3.075/4.250/0.550 ms
"""
PING_DEAD = """PING 10.255.255.1 (10.255.255.1) 56(84) bytes of data.

--- 10.255.255.1 ping statistics ---
3 packets transmitted, 0 received, 100% packet loss, time 2036ms
"""


def ping_run(text, code="utf-8"):
    """A stand-in for subprocess.run that answers `text` as the system ping would."""
    class Done:
        returncode = 0
        stderr = b""

        def __init__(self, out):
            self.stdout = out

    return lambda argv: Done(text.encode(code))


def test_parse_ping_reads_windows_chinese_and_linux_output():
    zh = se.parse_ping(PING_ZH)
    assert (zh["sent"], zh["received"], zh["loss_pct"]) == (20, 4, 80)
    assert (zh["p50_ms"], zh["min_ms"], zh["avg_ms"], zh["max_ms"]) == (2.5, 1.0, 4.5, 12.0)   # "<1ms" counts as 1
    en = se.parse_ping(PING_EN_LINUX)
    assert (en["sent"], en["received"], en["loss_pct"]) == (2, 2, 0)
    assert (en["p50_ms"], en["min_ms"], en["avg_ms"], en["max_ms"]) == (3.1, 1.9, 3.1, 4.2)
    dead = se.parse_ping(PING_DEAD)
    assert (dead["sent"], dead["received"], dead["loss_pct"], dead["p50_ms"]) == (3, 0, 100, None)
    nothing = se.parse_ping("ping: command not found")
    assert all(v is None for v in nothing.values())


def test_link_probe_runs_the_system_ping_and_reports_loss_or_failure():
    good = se.link_probe("192.0.2.3", n=2, run=ping_run(PING_ZH, "gbk"))
    assert good["host"] == "192.0.2.3" and good["loss_pct"] == 80 and good["p50_ms"] == 2.5 and "error" not in good
    dead = se.link_probe("10.255.255.1", n=3, run=ping_run(PING_DEAD))
    assert dead["loss_pct"] == 100 and dead["p50_ms"] is None and "error" not in dead
    broken = se.link_probe("x", n=2, run=ping_run("ping: command not found"))
    assert "error" in broken and broken["loss_pct"] is None

    def raised(argv):
        raise OSError("no ping here")

    assert "OSError" in se.link_probe("x", n=2, run=raised)["error"]
    both = se.probe_links({"x3": "192.0.2.3", "pi": "192.0.2.4"}, n=2, run=ping_run(PING_EN_LINUX))
    assert set(both) == {"x3", "pi"} and both["pi"]["p50_ms"] == 3.1
    assert se.probe_links({}) == {}
