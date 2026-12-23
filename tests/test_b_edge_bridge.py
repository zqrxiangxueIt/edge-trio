"""b_edge/bridge_main.py without a board: the slot, the throttle, the empty-record
throttle, model output -> persons, window statistics, the frame receiver and
the camera thread (zmq over loopback and a VideoCapture stand-in), A's clock
probe against a stand-in for A's control channel, the control thread's
replies, and the whole bridge with stand-in BPU servers end to end over
loopback.  The real path runs on the board (b_edge/selftest_bpu.py, the smoke
run recorded in docs/board-notes.md)."""

import base64
import json
import logging
import tempfile
import threading
import time
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import pytest
import zmq

from b_edge import bridge_main as B
from b_edge import bpu
from common import protocol as P
from common.tracker import Tracker

ROOT = Path(__file__).resolve().parents[1]
MJPG_FOURCC = cv2.VideoWriter_fourcc(*"MJPG")


def make_jpeg(img, quality=75):
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
    assert ok
    return buf.tobytes()


def picture(w=960, h=540, person=True):
    """A grey frame with (or without) a white block: what the stand-in BPU server looks at."""
    img = np.full((h, w, 3), 40, np.uint8)
    if person:
        img[20:320, 100:200] = 230
    return img


def kps19_for(n=1):
    """(n, 19, 3): points inside the block at (100..200, 20..320); confidence cycles 0.9, 0.1, 0.5, 0.25, 0.26."""
    pts = np.zeros((n, 19, 3), np.float32)
    conf = (0.9, 0.1, 0.5, 0.25, 0.26)
    for k in range(19):
        pts[:, k] = (110 + 4 * k, 30 + 10 * k, conf[k % 5])
    return pts


BOX = np.array([[100.0, 20.0, 200.0, 320.0, 0.9]], np.float32)
NOBODY = (np.zeros((0, 5), np.float32), np.zeros((0, 19, 3), np.float32))


# ------------------------------------------------------------ slot, throttle --

def test_slot_keeps_the_newest_and_counts_what_it_overwrote():
    slot = B.LatestSlot()
    assert slot.take(timeout=0.01) is None and not slot.pending
    slot.put("a")
    slot.put("b")                                   # "a" was never taken
    slot.put("c")
    assert slot.dropped == 2 and slot.pending
    assert slot.take() == ("c", [None, None]) and not slot.pending   # the items carry no t_src here
    assert slot.take(timeout=0.01) is None


def test_slot_take_wakes_on_put():
    slot = B.LatestSlot()
    threading.Timer(0.05, slot.put, ["x"]).start()
    assert slot.take(timeout=2.0) == ("x", [])


def test_slot_hands_out_what_was_overwritten_since_the_last_take():
    """design.md 3.4 ``dropped_due``: the slot counts every overwrite and keeps
    the capture time of each, for the worker to judge whether it was due; the
    list is handed out with the next item taken and starts over."""
    slot = B.LatestSlot()
    t0 = time.time()
    item = lambda t: B.FrameItem(jpeg=b"x", t_src=t0 + t)   # noqa: E731
    slot.put(item(0.0))
    slot.put(item(0.032))                           # overwrites the 0
    slot.put(item(0.064))                           # overwrites the 32 ms one
    taken, overwritten = slot.take()
    assert taken.t_src == t0 + 0.064 and overwritten == [t0, t0 + 0.032] and slot.dropped == 2
    slot.put(item(0.1))
    taken, overwritten = slot.take()
    assert taken.t_src == t0 + 0.1 and overwritten == []       # the list starts over after every take
    slot.put(item(0.2))
    slot.put(item(0.25))
    taken, overwritten = slot.take()
    assert taken.t_src == t0 + 0.25 and overwritten == [t0 + 0.2]
    for k in range(B.LatestSlot.MAX_OVERWRITTEN + 50):      # bounded: a worker that never takes
        slot.put(item(1.0 + k))
    assert slot.dropped == 3 + B.LatestSlot.MAX_OVERWRITTEN + 49      # the first of them found the slot empty
    assert len(slot.take()[1]) == B.LatestSlot.MAX_OVERWRITTEN


def test_throttle_is_one_frame_per_target_interval_minus_tolerance():
    step = 1.0 / 30.0
    assert B.due(None, 0.0, 15.0)                    # the first frame always
    assert not B.due(0.0, step, 15.0)                # 33 ms after: too soon for 15 fps
    assert B.due(0.0, 2 * step, 15.0)                # 67 ms: due
    assert not B.due(0.0, 0.0640, 15.0, 0.002)       # 64.0 ms < 66.7 - 2
    assert B.due(0.0, 0.0648, 15.0, 0.002)           # 64.8 ms >= 64.7: the 2 ms the design wrote until 2026-12-23
    assert not B.due(0.0, 0.0590, 15.0, 0.007)       # 59.0 ms < 66.7 - 7
    assert B.due(0.0, 0.0640, 15.0, 0.007)           # 64.0 ms >= 59.7: the 7 ms of 2026-12-23 morning
    assert not B.due(0.0, 0.0500, 15.0)              # 50.0 ms < 66.7 - 15
    assert B.due(0.0, 0.0517, 15.0)                  # 51.7 ms >= 66.7 - 15: the default since 2026-12-23 afternoon
    assert not B.due(0.0, 0.0365, 15.0)              # one beat of the 32 / 32 / 36 ms camera: never
    assert B.due(5.0, 1.0, 15.0)                     # the capture clock went backwards: process
    assert B.due(0.0, 0.001, 0.0)                    # no throttle


def emulate_throttle(stamps, target_fps, tol):
    """What the worker keeps of capture stamps ``stamps`` at ``target_fps``."""
    last, kept = None, []
    for tc in stamps:
        if B.due(last, tc, target_fps, tol):
            kept.append(tc)
            last = tc
    return kept


def rate_of(kept) -> float:
    """Frames a second over the span of what was kept."""
    return (len(kept) - 1) / (kept[-1] - kept[0])


def camera_beat(n):
    """``n`` capture times at the camera's 30 fps: the 32 / 32 / 36 ms beat of board-notes.md 1.7."""
    beat = (0.032, 0.032, 0.036)
    stamps, t = [], 0.0
    for k in range(n):
        stamps.append(t)
        t += beat[k % 3]
    return np.asarray(stamps)


def test_throttle_with_the_measured_capture_beat():
    """A's capture stamps at 30 fps run in a 32 / 32 / 36 ms beat (measured
    2026-12-22, board-notes.md 1.7).  With the 2 ms the design first wrote the
    second frame comes 64 ms after the last processed one and is skipped: every
    third frame is taken (10 fps, what the bridge measured on the board).  A
    7 ms tolerance takes every second frame (15 fps, also measured), and so does
    the 15 ms that is the default since 2026-12-23 afternoon."""
    stamps = camera_beat(3000)
    old = emulate_throttle(stamps, 15.0, 0.002)
    default = emulate_throttle(stamps, 15.0, B.THROTTLE_TOL_S)
    assert rate_of(old) == pytest.approx(10.0, abs=0.1)
    assert B.THROTTLE_TOL_S == 0.015                # design.md 4.1 as revised on 2026-12-23
    assert rate_of(default) == pytest.approx(15.0, abs=0.1)
    assert rate_of(emulate_throttle(stamps, 15.0, 0.007)) == pytest.approx(15.0, abs=0.1)
    assert rate_of(emulate_throttle(np.arange(3000) / 30.0, 15.0, B.THROTTLE_TOL_S)) == pytest.approx(15.0, abs=0.1)


def test_throttle_on_the_recorded_capture_stamps_of_desk_walk():
    """The kernel's own capture stamps of desk_walk (tests/fixtures/desk_walk_capture.ts,
    9000 frames) carry no replay jitter: B's throttle takes every second frame,
    15.00 frames a second, with either tolerance.  What took the baseline replay to
    13.6 was the jitter the replay added to these stamps, not the stamps (docs/
    benchmarks.md; a replay now stamps the planned time, a_edge/sources.py)."""
    from a_edge.sources import read_capture_stamps
    stamps = read_capture_stamps(Path(__file__).resolve().parent / "fixtures" / "desk_walk_capture.ts")
    assert len(stamps) == 9000
    for tol in (0.007, B.THROTTLE_TOL_S):
        kept = emulate_throttle(stamps, 15.0, tol)
        assert rate_of(kept) == pytest.approx(15.0, abs=0.01)
        gaps = Counter(np.diff(np.searchsorted(stamps, kept)).tolist())
        assert gaps == {2: 4499, 1: 1}              # one frame one beat after another: the 144 ms hole's edge
    assert rate_of(emulate_throttle(stamps, 15.0, 0.002)) == pytest.approx(10.0, abs=0.1)   # the 2 ms of the design


def test_throttle_holds_15_fps_on_the_measured_beat_with_white_noise():
    """The same beat with white noise of 5 ms standard deviation on every stamp
    -- A's ``ts_capture`` is taken after the frame is read out, so it carries
    that much jitter (4.55 ms measured on the replay of desk_walk,
    research-传输.md).  With 7 ms that jitter alone takes the worker to 13.6 fps
    (the baseline replay measured 13.6); with the 15 ms default it stays at
    14.8 fps or more on every seed.  The price, on this noise: some pairs one
    beat apart (32-36 ms) are both taken (12-29 in 300 s; 20 ms would take
    119-184), which is why the tolerance stops at 15 ms."""
    stamps = camera_beat(9000)                      # the length of desk_walk: 300 s
    ones = []
    for seed in range(100):
        noisy = stamps + np.random.default_rng(seed).normal(0.0, 0.005, len(stamps))
        kept = emulate_throttle(noisy, 15.0, B.THROTTLE_TOL_S)
        assert rate_of(kept) >= 14.8, f"seed {seed}"
        ones.append(int((np.diff(np.searchsorted(noisy, np.asarray(kept))) == 1).sum()))
    assert max(ones) <= 40
    seven = [rate_of(emulate_throttle(stamps + np.random.default_rng(s).normal(0.0, 0.005, len(stamps)), 15.0, 0.007))
             for s in range(20)]
    assert max(seven) < 14.8                        # the tolerance this replaces does not hold the rate


def test_empty_throttle_one_per_interval_and_first_after_a_person_at_once():
    th = B.EmptyThrottle(1.0)
    assert th.allow(True, 100.0)                     # first empty record (nothing before it)
    assert not th.allow(True, 100.3)
    assert not th.allow(True, 100.99)
    assert th.allow(True, 101.0)                     # a second later
    assert th.allow(False, 101.2)                    # a person: always sent, and it resets
    assert th.allow(True, 101.25)                    # the first empty record after the person: now
    assert not th.allow(True, 101.3)
    with pytest.raises(ValueError):
        B.EmptyThrottle(0.0)


# ------------------------------------------------------------ frame to persons --

def test_decode_jpeg():
    img = B.decode_jpeg(make_jpeg(picture()))
    assert img.shape == (540, 960, 3) and img.dtype == np.uint8
    with pytest.raises(B.FrameDecodeError):
        B.decode_jpeg(b"\xff\xd8 not a jpeg")
    with pytest.raises(B.FrameDecodeError):
        B.decode_jpeg(b"")


def test_build_persons_maps_to_the_source_and_marks_unseen_points():
    # a 960x540 source in a 960x544 input: scale 1, pad_y 2 (design.md 4.4)
    persons, tracked = B.build_persons(BOX, kps19_for(1), 1.0, 0, 2, (960, 540), 0.25, 6, Tracker(), 0.0)
    (p,) = persons
    assert tracked == [(1, (100.0, 18.0, 200.0, 318.0))]
    assert (p.id, p.box, p.score) == (1, (100.0, 18.0, 200.0, 318.0), 0.9)
    assert len(p.kps) == 17                             # 19 -> 17
    assert p.kps[0] == (110.0, 28.0, 0.9)               # y shifted back by pad_y, 0.1 px
    assert p.kps[1] == P.KPS_UNSEEN                     # 0.1 is not above 0.25
    assert p.kps[2] == (118.0, 48.0, 0.5)
    assert p.kps[3] == P.KPS_UNSEEN                     # 0.25 is not above 0.25
    assert p.kps[4] == (126.0, 68.0, 0.26)              # 0.26 is
    rec = P.ObsRecord(session="0a1b2c3d", room="room2", seq=1, t_cap=1.0, t_proc=1.1, w=960, h=540,
                      producer="bpu", b_ms={"dec": 9.0, "pipe": 3.0, "body": 16.0, "post": 1.0, "total": 30.0},
                      persons=persons)
    assert P.decode_obs(P.encode_obs(rec)) == rec      # it is a valid record


def test_build_persons_through_a_letterbox():
    """A 300x200 source in a 960x544 input: nv12.letterbox gives scale 2.72, pad_x 72, pad_y 0."""
    scale, new_w, new_h, pad_x, pad_y = B.nv12.letterbox(300, 200, 960, 544)
    assert (round(scale, 4), new_w, new_h, pad_x, pad_y) == (2.72, 816, 544, 72, 0)
    # the source box (100..200, 34..136) and the source points, as the model sees them
    boxes = np.array([[100 * scale + pad_x, 34 * scale, 200 * scale + pad_x, 136 * scale, 0.7]], np.float32)
    kps = kps19_for(1)
    kps[..., 0] = kps[..., 0] * scale + pad_x
    kps[..., 1] *= scale
    persons, _ = B.build_persons(boxes, kps, scale, pad_x, pad_y, (300, 200), 0.25, 6, Tracker(), 0.0)
    (p,) = persons
    assert p.box == (100.0, 34.0, 200.0, 136.0)
    assert p.kps[0] == (110.0, 30.0, 0.9) and p.kps[2] == (118.0, 50.0, 0.5)


def test_build_persons_best_first_capped_and_ids_in_order():
    boxes = np.array([[10, 10, 30, 30, 0.5], [40, 10, 60, 30, 0.9], [70, 10, 90, 30, 0.7]], np.float32)
    tr = Tracker()
    persons, tracked = B.build_persons(boxes, kps19_for(3), 1.0, 0, 0, (100, 40), 0.0, 2, tr, 0.0)
    assert [p.score for p in persons] == [0.9, 0.7]     # capped at max_persons, best first
    assert [tid for tid, _ in tracked] == [1, 2]        # new ids in the order they are given
    assert all(p.id == tid for p, (tid, _) in zip(persons, tracked))
    # next frame: the same people keep their ids; the third one is new
    persons, tracked = B.build_persons(boxes, kps19_for(3), 1.0, 0, 0, (100, 40), 0.0, 3, tr, 0.07)
    assert [p.id for p in persons] == [1, 2, 3] and [p.score for p in persons] == [0.9, 0.7, 0.5]


def test_build_persons_drops_degenerate_and_non_finite():
    boxes = np.array([[10, 10, 10, 30, 0.9],           # empty
                      [10, 10, 30, 30, float("nan")],   # no score
                      [500, 10, 600, 30, 0.9],          # outside a 100x40 picture
                      [10, 10, 30, 30, 2.0]], np.float32)    # a score above 1 is clipped
    persons, tracked = B.build_persons(boxes, kps19_for(4), 1.0, 0, 0, (100, 40), 0.25, 6, Tracker(), 0.0)
    assert len(persons) == 1 and persons[0].score == 1.0 and tracked == [(1, (10.0, 10.0, 30.0, 30.0))]
    assert B.build_persons(NOBODY[0], NOBODY[1], 1.0, 0, 0, (100, 40), 0.25, 6, Tracker(), 0.0) == ((), [])


def test_keypoint_rounding_to_zero_confidence_is_unseen():
    assert B._keypoint(10.04, 20.06, 0.0003) == P.KPS_UNSEEN
    assert B._keypoint(10.04, 20.06, 0.0006) == (10.0, 20.1, 0.001)
    assert B._keypoint(960.0, 540.0, 0.5) == (960.0, 540.0, 0.5)


# ----------------------------------------------------------------- statistics --

def test_room_stats_window():
    st = B.RoomStats(window_s=10.0)
    snap = st.snapshot()
    assert snap["fps"] == 0.0 and snap["ms_p50"]["total"] is None and snap["frames"] == 0
    assert snap["frames_with_person"] == 0
    st.start()
    t0 = time.monotonic()
    for i in range(20):
        st.note_rx(1024)
        st.note_frame({"dec": 9.0, "pipe": 3.0, "body": 16.0, "post": 1.0, "total": 30.0 + i}, with_person=i % 4 != 0)
    snap = st.snapshot(t0 + 2.0)
    assert snap["frames"] == 20 and snap["fps"] == pytest.approx(10.0, abs=0.01)   # 20 frames in the 2 s since start
    assert snap["frames_with_person"] == 15                                    # every fourth frame was empty
    assert snap["rx_kb_per_s"] == pytest.approx(10.0, abs=0.01)                     # 20 KB in 2 s
    assert snap["ms_p50"] == {"dec": 9.0, "pipe": 3.0, "body": 16.0, "post": 1.0, "total": 39.5}
    assert snap["ms_p95"]["total"] == pytest.approx(48.05, abs=0.1)
    snap = st.snapshot(t0 + 60.0)                     # everything has left the window
    assert snap["frames"] == 0 and snap["fps"] == 0.0 and snap["rx_kb_per_s"] == 0.0 and snap["frames_with_person"] == 0


def test_cpu_meter_reads_proc_stat():
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "stat")

        def write(busy, idle):
            Path(path).write_text(f"cpu  {busy} {busy} {busy} {idle} 0 0 0 0 0 0\n", encoding="utf-8")

        meter = B.CpuMeter(path)
        write(100, 100)
        assert meter.pct() == 0.0                     # the first reading has nothing to compare with
        write(150, 300)                               # 150 busy more, 200 idle more: 42.9 %
        assert meter.pct() == pytest.approx(100 * 150 / 350)
        assert B.CpuMeter(str(Path(d) / "none")).pct() == 0.0   # no /proc/stat (the PC)


def test_read_bpu_ratio(monkeypatch):
    with tempfile.TemporaryDirectory() as d:
        path = str(Path(d) / "bpu{}" / "ratio")
        monkeypatch.setattr(B, "BPU_RATIOS", path)
        assert B.read_bpu_ratio(0) is None            # nothing there
        Path(d, "bpu0").mkdir()
        Path(d, "bpu0", "ratio").write_text("89\n", encoding="utf-8")
        assert B.read_bpu_ratio(0) == pytest.approx(0.89)
        Path(d, "bpu0", "ratio").write_text("120", encoding="utf-8")   # over full scale is clipped
        assert B.read_bpu_ratio(0) == 1.0
        Path(d, "bpu0", "ratio").write_text("n/a", encoding="utf-8")
        assert B.read_bpu_ratio(0) is None


def test_throttled_log_once_per_interval(caplog):
    with caplog.at_level(logging.WARNING, logger="bridge"):
        th = B.ThrottledLog(0.2)
        assert th.log(logging.WARNING, "k", "first %d", 1)
        assert not th.log(logging.WARNING, "k", "second")
        assert th.log(logging.WARNING, "other", "other key")
        time.sleep(0.25)
        assert th.log(logging.WARNING, "k", "third")
    assert [r.getMessage() for r in caplog.records] == ["first 1", "other key", "third"]


# ------------------------------------------------------ stand-ins for the board --

class FakeBpuServer:
    input_w, input_h = 960, 544

    def __init__(self, core, person_boxes=BOX, person_kps=None):
        self.core = core
        self.person_boxes = person_boxes
        self.person_kps = person_kps if person_kps is not None else kps19_for(len(person_boxes))
        self.last_stats = {}
        self.calls = 0

    def infer_body(self, nv):
        self.calls += 1
        self.last_stats = {"ms": 16.0, "since_cmd_ms": 19.5}
        h = nv.shape[0] * 2 // 3
        bright = int((nv[:h] > 200).sum()) > 5000     # the white block lights up the Y plane
        if bright:
            return self.person_boxes, self.person_kps
        return NOBODY


class FakeServers:
    """What RoomWorker needs from a BpuSupervisor."""

    def __init__(self, cores=(0, 1), **kw):
        self._srv = {c: FakeBpuServer(c, **kw) for c in cores}
        self.down = set()
        self.restarts = 0
        self.started = 0
        self.stopped = 0

    def start(self):
        self.started += 1
        return self

    def stop(self):
        self.stopped += 1

    def server(self, core):
        if core in self.down:
            raise bpu.BpuError(f"bpu_server for core {core} is not running")
        return self._srv[core]


class FakePublisher:
    def __init__(self):
        self.messages = []

    def send(self, parts):
        self.messages.append([bytes(p) for p in parts])

    def close(self):
        pass


def state_with(cfg=None, **workers):
    """A BridgeState whose workers are given as {room: worker}."""
    st = B.BridgeState("0a1b2c3d", cfg or P.BConfig())
    st.workers = workers
    return st


def room1_item(seq=7, mode="raw", persons=None, ts=None, img=None):
    extra = {} if persons is None else {"persons": persons}
    header = P.FrameHeader(seq=seq, ts_capture=time.time() if ts is None else ts, mode=mode, w=1280, h=720,
                           extra=extra)
    return B.FrameItem(jpeg=make_jpeg(picture() if img is None else img), header=header,
                       t_src=header.ts_capture, nbytes=5000, t_rx=time.time())


def room2_item(img=None):
    now = time.time()
    return B.FrameItem(jpeg=make_jpeg(picture() if img is None else img), t_src=now, t_capture=now,
                       nbytes=4000, t_rx=now)


# ------------------------------------------------------------------- worker --

def make_worker(room, servers=None, state=None, publisher=None):
    servers = servers or FakeServers()
    state = state or state_with()
    publisher = publisher or FakePublisher()
    worker = B.RoomWorker(room, state.session, B.LatestSlot(), servers, publisher, state, threading.Event())
    worker.stats.start()
    return worker, state, publisher


def obs_records(publisher):
    out = []
    for topic, raw in publisher.messages:
        assert topic in (b"obs", b"thumb")
        if topic == b"obs":
            out.append(P.decode_obs(raw))
    return out


def test_worker_makes_a_room1_record_with_a_person():
    worker, state, pub = make_worker("room1")
    t0 = time.time()
    worker._process(room1_item(seq=7, persons=[[10, 10, 50, 90, 0.9]], mode="cascade"), state.config())
    (rec,) = obs_records(pub)
    assert (rec.room, rec.seq, rec.a_seq, rec.producer, rec.w, rec.h) == ("room1", 1, 7, "bpu", 960, 540)
    assert rec.a_mode == "cascade" and rec.a_gate is True
    assert rec.t_cap is None and rec.session == "0a1b2c3d"     # no off_ab measured: null, never 0
    assert t0 <= rec.t_proc <= time.time()
    (person,) = rec.persons
    assert person.box == (100.0, 18.0, 200.0, 318.0) and len(person.kps) == 17 and person.id == 1
    assert set(rec.b_ms) == {"dec", "pipe", "body", "post", "total"}
    assert rec.b_ms["body"] == 16.0 and rec.b_ms["pipe"] >= 0.0 and rec.b_ms["dec"] > 0.0
    assert rec.b_ms["total"] + 1e-9 >= sum(rec.b_ms[k] for k in P.B_MS_STAGES)
    assert "objects" not in rec.to_json()
    assert worker.seq == 1 and worker.stats.sent == 1 and worker.stats.snapshot()["frames"] == 1
    assert worker.last_frame[0].shape == (540, 960, 3) and worker.last_frame[1] is None
    assert P.b_ms_additive(rec.b_ms)


def test_worker_room1_t_cap_uses_the_measured_offset():
    worker, state, pub = make_worker("room1")

    class Clock:
        def off_ab(self):
            return 0.5                                   # A is 0.5 s ahead of B

    state.aclock = Clock()
    ts = 1797943228.75
    worker._process(room1_item(ts=ts), state.config())
    (rec,) = obs_records(pub)
    assert rec.t_cap == pytest.approx(ts - 0.5)          # t_cap = ts_capture - off_ab (design 6)
    assert worker.last_frame[1] == rec.t_cap


def test_worker_a_gate_false_without_persons_and_null_in_raw():
    worker, state, pub = make_worker("room1")
    worker._process(room1_item(mode="cascade"), state.config())
    worker._process(room1_item(seq=8, mode="raw", persons=[[1, 1, 2, 2, 0.9]]), state.config())
    a, b = obs_records(pub)
    assert a.a_gate is False and a.a_mode == "cascade" and len(a.persons) == 1
    assert b.a_gate is None and b.a_mode == "raw"        # raw mode has no gate


def test_worker_room2_record_and_its_own_clock():
    worker, state, pub = make_worker("room2")
    assert worker.core == 1
    item = room2_item()
    worker._process(item, state.config())
    (rec,) = obs_records(pub)
    assert (rec.room, rec.a_seq, rec.a_mode, rec.a_gate) == ("room2", None, None, None)
    assert rec.t_cap == item.t_capture and rec.w == 960 and rec.h == 540
    assert len(rec.persons) == 1 and rec.persons[0].id == 1


def test_worker_empty_records_are_throttled_but_still_counted():
    worker, state, pub = make_worker("room1")
    dark = picture(person=False)
    worker._process(room1_item(img=dark), state.config())            # the first empty record: sent at once
    worker._process(room1_item(seq=2, img=dark), state.config())     # too soon: not sent
    time.sleep(0.05)
    worker._process(room1_item(seq=3, img=dark), state.config())     # still inside the second: not sent
    assert len(obs_records(pub)) == 1
    assert worker.stats.snapshot()["frames"] == 3                   # all three were processed
    # a person resets the throttle; the next empty record goes out at once
    worker._process(room1_item(seq=4), state.config())
    worker._process(room1_item(seq=5, img=dark), state.config())
    recs = obs_records(pub)
    assert [r.seq for r in recs] == [1, 2, 3]
    assert [len(r.persons) for r in recs] == [0, 1, 0]
    assert [r.a_seq for r in recs] == [7, 4, 5] and worker.seq == 3


def test_worker_sends_a_thumb_when_enabled():
    state = state_with(P.BConfig(thumbs=True, thumb_w=240))
    worker, _, pub = make_worker("room2", state=state)
    worker._process(room2_item(), state.config())
    worker._process(room2_item(), state.config())        # too soon for a second thumb (thumb_fps 1)
    kinds = [m[0] for m in pub.messages]
    assert kinds == [b"obs", b"thumb", b"obs"]
    header, jpeg = P.decode_thumb(pub.messages[1])
    rec = P.decode_obs(pub.messages[0][1])
    assert (header.room, header.seq, header.session) == (rec.room, rec.seq, rec.session) == ("room2", 1, "0a1b2c3d")
    assert (header.w, header.h) == (240, 135) and header.t_cap == rec.t_cap
    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
    assert img.shape[:2] == (135, 240)


def run_worker(worker, feed, seconds=0.4):
    """Start a worker, let ``feed(slot)`` put frames, stop it again."""
    worker.start()
    try:
        feed(worker.slot)
        time.sleep(seconds)
    finally:
        worker.stop.set()
        worker.join(timeout=5)
    assert not worker.is_alive()


def test_worker_survives_a_dead_core():
    servers = FakeServers()
    worker, _, pub = make_worker("room2", servers=servers)

    def feed(slot):
        slot.put(room2_item())
        time.sleep(0.05)
        servers.down.add(1)                               # the core goes down: the frame is dropped, counted
        item = room2_item()
        item.t_src += 0.1                                 # later than 1 / target_fps: not throttled away
        slot.put(item)
        time.sleep(0.1)
        servers.down.clear()

    run_worker(worker, feed)
    assert worker.stats.dropped == 1 and worker.stats.errors == 0 and worker.seq == 1


def test_worker_skips_frames_the_throttle_calls_too_soon():
    state = state_with(P.BConfig(target_fps={"room1": 15.0, "room2": 15.0}))
    worker, _, pub = make_worker("room2", state=state)
    t0 = time.time()

    def feed(slot):                                      # a 30 fps source: captured at 0, 33, 67, 100 ms
        for k in range(4):
            item = room2_item()
            item.t_src = t0 + k / 30.0
            slot.put(item)
            time.sleep(0.02)

    run_worker(worker, feed)
    assert worker.stats.snapshot()["frames"] == 2 and worker.stats.dropped == 0   # the 0 and the 67 ms frames
    assert [r.seq for r in obs_records(pub)] == [1, 2]


def test_worker_survives_a_broken_jpeg():
    worker, _, pub = make_worker("room1")
    bad = B.FrameItem(jpeg=b"\xff\xd8truncated", header=P.FrameHeader(1, 1.0, "raw", 960, 540), t_src=1.0)

    def feed(slot):
        slot.put(bad)
        time.sleep(0.1)
        slot.put(room1_item())
        time.sleep(0.1)

    run_worker(worker, feed)
    assert worker.stats.decode_errors == 1 and worker.stats.errors == 0 and worker.seq == 1


# ---------------------------------------------------------- room1 receiver --

class FrameSource(threading.Thread):
    """A stand-in for device A: publishes frames (and junk) on a PUB socket."""

    def __init__(self, plan, rate=30.0):
        super().__init__(daemon=True)
        self.ctx = zmq.Context()
        self.sock = self.ctx.socket(zmq.PUB)
        self.port = self.sock.bind_to_random_port("tcp://127.0.0.1")
        self.endpoint = f"tcp://127.0.0.1:{self.port}"
        self.plan, self.rate = plan, rate
        self.stop = threading.Event()

    def run(self):
        time.sleep(0.3)                                    # let the subscriber connect
        seq = 0
        t_next = time.monotonic()
        while not self.stop.is_set():
            seq += 1
            what = self.plan[(seq - 1) % len(self.plan)]
            if what == "bad":
                self.sock.send_multipart([b"frame", b"{not json", b""])
            elif what == "topic":
                self.sock.send_multipart([b"other", b"{}", b""])
            else:
                img = picture() if what == "person" else picture(person=False)
                header = P.FrameHeader(seq=seq, ts_capture=time.time(), mode="raw", w=1280, h=720)
                self.sock.send_multipart(P.encode_frame(header, make_jpeg(img)))
            t_next += 1.0 / self.rate
            time.sleep(max(0.0, t_next - time.monotonic()))

    def close(self):
        self.stop.set()
        self.join(timeout=5)
        self.sock.close(0)
        self.ctx.term()


def test_receiver_puts_the_latest_frame_in_the_slot_and_skips_junk():
    src = FrameSource(["person", "bad", "topic", "empty", "empty"])
    ctx = zmq.Context()
    stats, slot, stop = B.RoomStats(), B.LatestSlot(), threading.Event()
    rx = B.FrameReceiver(ctx, src.endpoint, slot, stop, stats)
    src.start()
    rx.start()
    time.sleep(1.0)
    stop.set()
    rx.join(timeout=5)
    src.close()
    assert not rx.is_alive()
    assert stats.bad_frames >= 1                             # the malformed header was counted, not fatal
    item, _ = slot.take(timeout=0.1)
    assert item is not None and item.header.mode == "raw" and item.jpeg[:2] == b"\xff\xd8"
    assert item.nbytes == sum(len(p) for p in P.encode_frame(item.header, item.jpeg))   # header + JPEG + topic
    assert item.t_src == item.header.ts_capture and item.t_capture is None and item.bgr is None
    assert rx.last_rx_t is not None and rx.last_header.seq == item.header.seq
    assert stats.snapshot()["rx_kb_per_s"] > 0
    ctx.term()


# ------------------------------------------------------------- room2 camera --

class FakeCap:
    """cv2.VideoCapture stand-in: raw MJPG frames of a picture, paced at 30 fps.
    ``script`` maps the instance number to what that camera does."""

    instances = []
    script = {}

    def __init__(self, node, backend=None):
        self.index = len(FakeCap.instances)
        FakeCap.instances.append(self)
        cfg = FakeCap.script.get(self.index, {})
        self.open_ok = cfg.get("open", True)
        self.frames_left = cfg.get("frames", None)
        self.decoded = cfg.get("decoded", False)
        self.fourcc = cfg.get("fourcc", MJPG_FOURCC)
        self.set_props = {}
        self.released = 0
        self.reads = 0
        self._next = None
        self.jpeg = make_jpeg(picture())

    def isOpened(self):
        return self.open_ok

    def set(self, prop, value):
        self.set_props[prop] = value
        return True

    def get(self, prop):
        return {cv2.CAP_PROP_FRAME_WIDTH: 960.0, cv2.CAP_PROP_FRAME_HEIGHT: 540.0,
                cv2.CAP_PROP_FOURCC: float(self.fourcc), cv2.CAP_PROP_FPS: 30.0,
                cv2.CAP_PROP_CONVERT_RGB: 0.0}.get(prop, 0.0)

    def read(self):
        now = time.monotonic()
        if self._next is None:
            self._next = now
        else:
            time.sleep(max(0.0, self._next - now))
        self._next += 1.0 / 30.0
        self.reads += 1
        if not self.open_ok or (self.frames_left is not None and self.reads > self.frames_left):
            return False, None
        if self.decoded:
            return True, picture()
        return True, np.frombuffer(self.jpeg, np.uint8).reshape(1, -1).copy()

    def release(self):
        self.released += 1


@pytest.fixture()
def fake_camera(monkeypatch):
    FakeCap.instances = []
    FakeCap.script = {}
    monkeypatch.setattr(B.cv2, "VideoCapture", FakeCap)
    return FakeCap


def test_open_camera_sets_mjpg_and_reads_it_back(fake_camera, caplog):
    with caplog.at_level(logging.INFO, logger="bridge"):
        cap = B.open_camera("/dev/video8", 960, 540, 30)
    assert cap.set_props[cv2.CAP_PROP_FOURCC] == MJPG_FOURCC
    assert cap.set_props[cv2.CAP_PROP_FRAME_WIDTH] == 960 and cap.set_props[cv2.CAP_PROP_FRAME_HEIGHT] == 540
    assert cap.set_props[cv2.CAP_PROP_FPS] == 30
    assert cv2.CAP_PROP_CONVERT_RGB in cap.set_props and cap.set_props[cv2.CAP_PROP_CONVERT_RGB] == 0
    assert cv2.CAP_PROP_BUFFERSIZE not in cap.set_props       # never 1 on the X3: it halves the frame rate
    assert "960x540 MJPG @ 30 fps, raw MJPG" in caplog.text


def test_open_camera_reports_what_the_driver_gave_and_uses_it(fake_camera, caplog):
    FakeCap.script[0] = {"fourcc": cv2.VideoWriter_fourcc(*"YUYV")}
    with caplog.at_level(logging.ERROR, logger="bridge"):
        cap = B.open_camera("/dev/video8", 960, 540, 30)
    assert cap is FakeCap.instances[0]
    assert "pixel format 'YUYV' instead of MJPG" in caplog.text


def test_open_camera_that_does_not_open_raises_and_releases(fake_camera):
    FakeCap.script[0] = {"open": False}
    with pytest.raises(B.CameraError):
        B.open_camera("/dev/video8", 960, 540, 30)
    assert FakeCap.instances[0].released == 1


def test_camera_thread_reads_raw_jpeg_and_reopens_after_failures(fake_camera, caplog):
    FakeCap.script[0] = {"frames": 5}                  # gives five frames, then nothing
    stats, slot, stop = B.RoomStats(), B.LatestSlot(), threading.Event()
    cam = B.CameraThread("/dev/video8", 960, 540, 30, slot, stop, stats, retry_s=0.1, reopen_after_s=0.3)
    with caplog.at_level(logging.INFO, logger="bridge"):
        cam.start()
        time.sleep(1.2)
        stop.set()
        cam.join(timeout=5)
    assert not cam.is_alive()
    assert cam.opens == 2 and FakeCap.instances[0].released == 1
    assert "camera read failed, retrying" in caplog.text and "camera reopened (no frame for" in caplog.text
    items = []
    while True:
        taken = slot.take(timeout=0.05)
        if taken is None:
            break
        items.append(taken[0])
    assert items and all(i.jpeg is not None and i.bgr is None for i in items)
    assert all(i.t_capture == i.t_src and i.nbytes == len(i.jpeg) for i in items)
    assert stats.snapshot()["rx_kb_per_s"] > 0


def test_camera_thread_retries_a_camera_that_does_not_open(fake_camera, caplog):
    FakeCap.script[0] = {"open": False}
    FakeCap.script[1] = {"decoded": True}              # then a camera that gives decoded frames
    stats, slot, stop = B.RoomStats(), B.LatestSlot(), threading.Event()
    cam = B.CameraThread("/dev/video8", 960, 540, 30, slot, stop, stats, retry_s=0.1, reopen_after_s=0.3)
    with caplog.at_level(logging.INFO, logger="bridge"):
        cam.start()
        time.sleep(0.8)
        stop.set()
        cam.join(timeout=5)
    assert cam.opens == 1 and cam.last_error is None
    assert "cannot open camera /dev/video8; retrying in 0.1 s" in caplog.text
    assert "rx_kb_per_s will read 0" in caplog.text
    item, _ = slot.take(timeout=0.1)
    assert item is not None and item.bgr is not None and item.jpeg is None and item.nbytes is None


# -------------------------------------------------------------- A's clock --

class FakeA(threading.Thread):
    """Device A's control channel (a_edge/edge_main.py): a REP on a random port
    that answers ping with its own clock (B's + ``offset``) and set_mode /
    set_rate_limit like the streamer does.  ``delay(cmd)`` is how long A takes
    on a request; ``refuse`` names modes A cannot switch to."""

    def __init__(self, offset=0.0, delay=None):
        super().__init__(daemon=True)
        self.offset = offset
        self.delay = delay or (lambda cmd: 0.0)
        self.refuse = set()
        self.ctx = zmq.Context()
        self.rep = self.ctx.socket(zmq.REP)
        self.port = self.rep.bind_to_random_port("tcp://127.0.0.1")
        self.endpoint = f"tcp://127.0.0.1:{self.port}"
        self.received = []
        self.mode = "raw"
        self.stop = threading.Event()

    def run(self):
        while not self.stop.is_set():
            if not self.rep.poll(100):
                continue
            req = json.loads(self.rep.recv())
            self.received.append(req)
            time.sleep(self.delay(req))
            reply = {"t_reply": time.time() + self.offset, "mode": self.mode, "seq": 3, "echo": req}
            cmd = req.get("cmd")
            if cmd == "set_mode":
                mode = (req.get("arg") or {}).get("mode")
                if mode in self.refuse:
                    reply["result"] = f"error: cannot switch to {mode}: no model"
                elif mode in ("raw", "cascade"):
                    self.mode = mode
                    reply.update(result="ok", mode=mode)
                else:
                    reply["result"] = f"error: unknown mode {mode!r}"
            elif cmd == "set_rate_limit":
                reply["result"] = f"ok (rate={(req.get('arg') or {}).get('kbps')} KB/s)"
            self.rep.send_json(reply)

    def close(self):
        self.stop.set()
        self.join(timeout=6)
        self.rep.close(0)
        self.ctx.term()


@pytest.fixture()
def fake_a():
    made = []

    def start(**kw):
        a = FakeA(**kw)
        a.start()
        made.append(a)
        return a

    yield start
    for a in made:
        a.close()


def test_off_ab_sign_and_value(fake_a):
    """off_ab = t_A - t_B: A half a second ahead gives +0.5, and
    t_cap = ts_capture - off_ab brings A's capture time onto B's clock."""
    a = fake_a(offset=0.5)
    ctx = zmq.Context()
    clock = B.AClock(ctx, a.endpoint)
    try:
        rtt, off = clock.ping()
        assert rtt < 0.5 and off == pytest.approx(0.5, abs=0.05)
        assert clock.measure()
        assert clock.off_ab() == pytest.approx(0.5, abs=0.05) and clock.age_s() < 1.0
        assert clock.reachable(10.0)
        ts = time.time() + 0.5                          # a frame A captured "now"
        assert (ts - clock.off_ab()) == pytest.approx(time.time(), abs=0.05)
    finally:
        clock.close()
        ctx.term()


def test_measure_keeps_the_fastest_sample_and_drops_slow_ones(fake_a):
    a = fake_a(offset=-0.25)
    a.delay = lambda req: 0.001 if len(a.received) % 2 else 0.08
    ctx = zmq.Context()
    clock = B.AClock(ctx, a.endpoint)
    try:
        assert clock.measure()
        # the 80 ms replies are dropped (over clock.rtt_max_s); the fast ones carry the true offset
        assert clock.off_ab() == pytest.approx(-0.25, abs=0.02)
        assert len(a.received) == B.CLOCK_PINGS
    finally:
        clock.close()
        ctx.term()


def test_measure_does_not_replace_a_value_that_barely_moved(fake_a):
    a = fake_a(offset=0.10)
    ctx = zmq.Context()
    clock = B.AClock(ctx, a.endpoint)
    try:
        assert clock.measure()
        first = clock.off_ab()
        time.sleep(0.05)
        a.offset = 0.105                                # 5 ms apart: under clock.update_step_s
        assert clock.measure()
        assert clock.off_ab() == first and clock.age_s() < 0.05       # kept, but freshly measured
        a.offset = 0.30                                 # 200 ms apart: replaced
        assert clock.measure()
        assert clock.off_ab() == pytest.approx(0.30, abs=0.02)
    finally:
        clock.close()
        ctx.term()


def test_unreachable_a_is_a_timeout_not_a_hang_and_the_socket_recovers(fake_a):
    a = fake_a()
    ctx = zmq.Context()
    clock = B.AClock(ctx, "tcp://127.0.0.1:1")         # nothing there
    silent = ctx.socket(zmq.REP)
    try:
        t0 = time.monotonic()
        assert clock.ping(timeout_s=0.2) is None
        assert time.monotonic() - t0 < 2.0 and "did not answer" in clock.last_error
        assert clock.measure() is False and clock.off_ab() is None and not clock.reachable(10.0)
        # a silent A (the port is open but nobody answers): the REQ is reset, then works again
        port = silent.bind_to_random_port("tcp://127.0.0.1")
        clock.endpoint = f"tcp://127.0.0.1:{port}"
        assert clock.ping(timeout_s=0.2) is None
        clock.endpoint = a.endpoint
        rtt, off = clock.ping()
        assert rtt >= 0 and off == pytest.approx(0.0, abs=0.05)
    finally:
        silent.close(0)
        clock.close()
        ctx.term()


def test_forwarded_commands_use_a_own_format(fake_a):
    a = fake_a()
    ctx = zmq.Context()
    clock = B.AClock(ctx, a.endpoint)
    try:
        reply = clock.command("set_mode", {"mode": "cascade"})
        assert reply["result"] == "ok" and reply["mode"] == "cascade" and a.mode == "cascade"
        reply = clock.command("set_rate_limit", {"kbps": 500.0})
        assert reply["result"] == "ok (rate=500.0 KB/s)"
        assert a.received[0]["cmd"] == "set_mode" and a.received[0]["arg"] == {"mode": "cascade"}
        assert a.received[1]["cmd"] == "set_rate_limit" and a.received[1]["arg"] == {"kbps": 500.0}
        assert all("ts" in r for r in a.received)        # the ControlMessage of the previous version
    finally:
        clock.close()
        ctx.term()


# ------------------------------------------------------------------ control --

class ControlHarness:
    """A ControlThread's request handling without its socket: handle(bytes)."""

    def __init__(self, a_endpoint=None, cfg=None, **workers):
        self.ctx = zmq.Context()
        self.state = state_with(cfg, **workers)
        self.thread = B.ControlThread(self.ctx, "tcp://127.0.0.1:1", self.state, a_endpoint, threading.Event())
        if a_endpoint:
            self.state.aclock = B.AClock(self.ctx, a_endpoint)

    def ask(self, request) -> P.CtrlReply:
        return self.thread.handle(P.encode_ctrl_request(request))

    def ask_raw(self, raw: bytes):
        return self.thread.handle(raw)

    def close(self):
        if self.state.aclock is not None:
            self.state.aclock.close()
        self.ctx.term()


def test_control_ping_and_status():
    worker, _, _ = make_worker("room2")
    h = ControlHarness()
    h.state.workers = {"room2": worker}
    h.state.receiver = B.FrameReceiver(h.ctx, "tcp://127.0.0.1:1", B.LatestSlot(), threading.Event(), worker.stats)
    h.state.receiver.last_rx_t = time.time() - 0.25
    h.state.receiver.last_header = P.FrameHeader(1, 0.0, "raw", 1280, 720)
    try:
        pong = h.ask(P.PingRequest(t0=time.time()))
        assert isinstance(pong, P.PongReply) and abs(pong.t_reply - time.time()) < 1.0
        assert P.decode_ctrl_reply(P.encode_ctrl_reply(pong), "ping") == pong
        reply = h.ask(P.StatusRequest())
        st = reply.status
        assert st.running and st.session == "0a1b2c3d" and 0.0 <= st.uptime_s < 5.0
        assert set(st.rooms) == {"room1", "room2"}
        assert st.rooms["room1"].a_last_frame_age_s == pytest.approx(0.25, abs=0.1)   # A's last frame
        assert st.rooms["room2"].a_last_frame_age_s is None
        assert st.rooms["room1"].fps == 0.0 and st.rooms["room2"].seq == 0            # nothing processed yet
        assert st.rooms["room1"].ms_p50["total"] is None
        assert st.a_mode == "raw" and st.a_reachable is False                        # no A to ping
        assert st.off_ab is None and st.off_ab_age_s is None
        ratios = st.bpu.core_ratio                         # None off the board, 0.0 idle on it
        assert all(r is None or r == 0.0 for r in ratios) and st.bpu.restarts == 0
        assert st.config == P.BConfig()
        assert P.decode_ctrl_reply(P.encode_ctrl_reply(reply), "status") == reply
    finally:
        h.close()


def test_control_status_reflects_a_room_at_work(fake_a):
    a = fake_a(offset=-0.75)
    servers = FakeServers()
    worker, _, _ = make_worker("room1", servers=servers)
    h = ControlHarness(a.endpoint)
    h.state.workers = {"room1": worker}
    h.state.servers = servers
    try:
        assert h.state.aclock.measure()
        first = h.state.aclock.off_ab()
        assert h.state.aclock.measure() and h.state.aclock.off_ab() == first     # measured again, same value
        for seq in (1, 2, 3):
            worker.slot.put(room1_item(seq=seq))
            worker._process(worker.slot.take()[0], h.state.config())
        st = h.ask(P.StatusRequest()).status
        assert st.rooms["room1"].seq == 3 and st.rooms["room1"].fps > 0.0
        assert st.rooms["room1"].ms_p50["body"] == 16.0 and st.rooms["room1"].ms_p50["total"] > 0
        assert st.rooms["room1"].rx_kb_per_s == 0.0      # rx is noted by the receiver, not by the worker
        # the window's counts (design.md 3.4): three frames processed, each with the block the stand-in BPU sees
        assert (st.rooms["room1"].frames, st.rooms["room1"].frames_with_person) == (3, 3)
        assert (st.rooms["room1"].dropped, st.rooms["room1"].dropped_due) == (0, 0)
        assert (st.rooms["room2"].frames, st.rooms["room2"].frames_with_person, st.rooms["room2"].dropped_due) \
            == (0, 0, 0)                                 # a room without a worker: zeros, not null
        assert st.off_ab == pytest.approx(-0.75, abs=0.05) and st.off_ab_age_s is not None and st.off_ab_age_s < 5.0
        assert st.a_reachable is True and st.a_mode is None
        assert st.rooms["room2"].seq == 0 and st.rooms["room2"].producer == "bpu"
        assert st.bpu.restarts == 0
    finally:
        h.close()


def test_control_set_config_changes_only_what_is_given():
    h = ControlHarness()
    try:
        reply = h.ask(P.SetConfigRequest(P.ConfigPatch(target_fps={"room1": 10})))
        assert isinstance(reply, P.ConfigReply)
        assert reply.config.target_fps == {"room1": 10.0, "room2": 15.0}
        reply = h.ask(P.SetConfigRequest(P.ConfigPatch(thumbs=True, max_persons=2, kps_conf_min=0.4)))
        assert (reply.config.thumbs, reply.config.max_persons, reply.config.kps_conf_min) == (True, 2, 0.4)
        assert reply.config.target_fps == {"room1": 10.0, "room2": 15.0}       # untouched
        assert h.state.config() is reply.config
        assert h.ask(P.SetConfigRequest(P.ConfigPatch())).config == reply.config   # nothing given: a no-op
    finally:
        h.close()


def test_control_set_config_rejects_what_it_cannot_do():
    h = ControlHarness()
    try:
        reply = h.ask(P.SetConfigRequest(P.ConfigPatch(producer={"room1": "gpu"})))
        assert isinstance(reply, P.ErrorReply) and "not available" in reply.error
        assert h.state.config().producer == {"room1": "bpu", "room2": "bpu"}      # unchanged
        raw = json.dumps({"cmd": "set_config", "v": 1, "arg": {"target_fps": {"room1": 0}}}).encode()
        reply = h.ask_raw(raw)
        assert isinstance(reply, P.ErrorReply) and reply.error.startswith("bad request:")
        assert h.state.config().target_fps["room1"] == 15.0
    finally:
        h.close()


def test_control_forwards_set_a_mode_and_set_rate_limit(fake_a):
    a = fake_a()
    h = ControlHarness(a.endpoint)
    try:
        assert h.ask(P.SetAModeRequest("cascade")) == P.ModeReply(result="ok", mode="cascade")
        assert a.mode == "cascade"
        assert h.ask(P.SetRateLimitRequest(500.0)) == P.RateLimitReply(result="ok (rate=500.0 KB/s)")
        assert a.received[-1]["arg"] == {"kbps": 500.0}              # the number goes in unchanged
        # a mode design.md 3.4 does not allow is not forwarded
        raw = json.dumps({"cmd": "set_a_mode", "v": 1, "arg": {"mode": "event"}}).encode()
        assert h.ask_raw(raw) == P.ErrorReply(error="mode not allowed: event")
        assert all((r.get("arg") or {}).get("mode") != "event" for r in a.received)
    finally:
        h.close()


def test_control_set_a_mode_when_a_refuses_or_is_gone(fake_a):
    a = fake_a()
    a.refuse.add("cascade")
    h = ControlHarness(a.endpoint)
    try:
        reply = h.ask(P.SetAModeRequest("cascade"))
        assert isinstance(reply, P.ErrorReply)
        assert reply.error == "A refused: error: cannot switch to cascade: no model"
        assert a.mode == "raw"
    finally:
        h.close()
    h = ControlHarness("tcp://127.0.0.1:1")              # nobody at that address
    try:
        t0 = time.monotonic()
        reply = h.ask(P.SetAModeRequest("raw"))
        assert isinstance(reply, P.ErrorReply) and reply.error.startswith("A unreachable")
        assert time.monotonic() - t0 < 5.0
        assert h.ask(P.SetRateLimitRequest(0.0)).error.startswith("A unreachable")
    finally:
        h.close()


def test_control_set_a_mode_when_a_is_too_slow_then_recovers(fake_a):
    a = fake_a()
    a.delay = lambda req: 2.0 if (req.get("cmd") == "set_mode" and len(a.received) == 1) else 0.0
    h = ControlHarness(a.endpoint)
    try:
        t0 = time.monotonic()
        reply = h.ask(P.SetAModeRequest("cascade"))
        assert isinstance(reply, P.ErrorReply) and reply.error.startswith("A unreachable")
        assert B.CMD_TIMEOUT_S <= time.monotonic() - t0 < B.CMD_TIMEOUT_S + 1.0
        time.sleep(B.CMD_TIMEOUT_S + 0.5)               # A is still busy with the first command
        assert h.ask(P.SetAModeRequest("cascade")) == P.ModeReply("ok", "cascade")   # then answers
    finally:
        h.close()


def test_control_capture_reply_and_no_frame():
    worker, _, _ = make_worker("room2")
    h = ControlHarness(cfg=P.BConfig(), room2=worker)
    try:
        assert h.ask(P.CaptureRequest("room2")) == P.ErrorReply("no frame")     # nothing decoded yet
        worker._process(room2_item(), h.state.config())
        reply = h.ask(P.CaptureRequest("room2"))
        assert isinstance(reply, P.CaptureReply) and (reply.w, reply.h, reply.room) == (960, 540, "room2")
        assert reply.t_cap == worker.last_frame[1]
        img = cv2.imdecode(np.frombuffer(reply.jpeg, np.uint8), cv2.IMREAD_COLOR)
        assert img.shape == (540, 960, 3) and base64.b64decode(reply.jpeg_b64) == reply.jpeg
        assert P.decode_ctrl_reply(P.encode_ctrl_reply(reply), "capture") == reply
        worker.last_frame = (worker.last_frame[0], worker.last_frame[1], time.time() - B.OFFLINE_S - 0.5)
        assert h.ask(P.CaptureRequest("room2")) == P.ErrorReply("no frame")      # older than offline_s
        assert h.ask(P.CaptureRequest("room1")) == P.ErrorReply("no frame")      # the room is off
    finally:
        h.close()


def test_control_answers_everything_else_with_an_error():
    h = ControlHarness()
    try:
        assert h.ask_raw(b'{"cmd":"reboot","v":1}') == P.ErrorReply("unknown cmd")
        assert h.ask_raw(b'{"cmd":"status","v":2}').error == "unsupported v: 2"
        assert h.ask_raw(b"not json").error.startswith("bad request:")
        assert h.ask_raw(b'{"cmd":"ping","v":1}').error.startswith("bad request:")      # no t0
        assert h.ask_raw(b'{"cmd":"status","v":1,"extra":1}').error.startswith("bad request:")

        def boom():
            raise RuntimeError("kaboom")

        h.state.status = boom                           # a handler that blows up still gets an answer
        reply = h.ask_raw(b'{"cmd":"status","v":1}')
        assert isinstance(reply, P.ErrorReply) and reply.error.startswith("internal error: RuntimeError: kaboom")
        assert h.thread.errors >= 1
    finally:
        h.close()


def test_control_thread_probes_a_and_serves_a_req_socket(fake_a):
    """The thread as it runs: REP answered while the probe measures off_ab."""
    a = fake_a(offset=0.3)
    ctx = zmq.Context()
    probe = ctx.socket(zmq.REP)
    port = probe.bind_to_random_port("tcp://127.0.0.1")
    probe.close(0)
    state = state_with()
    stop = threading.Event()
    thread = B.ControlThread(ctx, f"tcp://127.0.0.1:{port}", state, a.endpoint, stop,
                             probe_every_s=0.2, clock_every_s=0.5)
    thread.start()
    req = ctx.socket(zmq.REQ)
    req.setsockopt(zmq.LINGER, 0)
    req.connect(f"tcp://127.0.0.1:{port}")
    try:
        req.send(P.encode_ctrl_request(P.PingRequest(t0=time.time())))
        assert req.poll(5000)
        assert isinstance(P.decode_ctrl_reply(req.recv(), "ping"), P.PongReply)
        deadline = time.monotonic() + 5.0
        while state.off_ab() is None and time.monotonic() < deadline:
            time.sleep(0.05)
        req.send(P.encode_ctrl_request(P.StatusRequest()))
        assert req.poll(5000)
        st = P.decode_ctrl_reply(req.recv(), "status").status
        assert st.a_reachable is True and st.off_ab == pytest.approx(0.3, abs=0.05) and st.off_ab_age_s is not None
        assert a.received and all(r["cmd"] == "ping" for r in a.received)
    finally:
        stop.set()
        thread.join(timeout=5)
        req.close(0)
        ctx.term()
    assert not thread.is_alive()


# ------------------------------------------------------------- end to end --

def free_endpoint():
    ctx = zmq.Context()
    s = ctx.socket(zmq.PUB)
    port = s.bind_to_random_port("tcp://127.0.0.1")
    s.close(0)
    ctx.term()
    return f"tcp://127.0.0.1:{port}"


def test_bridge_end_to_end_over_loopback(fake_camera, fake_a):
    """Both rooms through the real threads and sockets, with stand-ins for
    device A, the camera and the BPU servers."""
    a = fake_a(offset=0.4)
    cfg = P.BConfig(target_fps={"room1": 15.0, "room2": 15.0})
    src = FrameSource(["person", "person", "empty"])
    bind_obs, bind_ctrl = free_endpoint(), free_endpoint()
    servers = FakeServers()
    bridge = B.Bridge(cfg, src.endpoint, a.endpoint, None, bind_obs, bind_ctrl, servers=servers)
    sub_ctx = zmq.Context()
    try:
        src.start()
        bridge.start()
        sub = sub_ctx.socket(zmq.SUB)
        sub.setsockopt(zmq.SUBSCRIBE, b"")
        sub.connect(bind_obs)
        got = []
        t_end = time.monotonic() + 2.0
        while time.monotonic() < t_end:
            if sub.poll(200):
                got.append(sub.recv_multipart())
        req = sub_ctx.socket(zmq.REQ)                    # status through the control socket
        req.setsockopt(zmq.LINGER, 0)
        req.connect(bind_ctrl)
        req.send(P.encode_ctrl_request(P.StatusRequest()))
        assert req.poll(5000)
        st = P.decode_ctrl_reply(req.recv(), "status").status
        sub.close(0)
        req.close(0)
        threads = list(bridge.threads)
        bridge.stop_all()
    finally:
        src.close()
        sub_ctx.term()
    assert all(not t.is_alive() for t in threads)
    assert servers.started == 1 and servers.stopped == 1
    recs = [P.decode_obs_message(m) for m in got]          # every record decodes
    assert {r.room for r in recs} == {"room1", "room2"}
    for room in ("room1", "room2"):
        mine = [r for r in recs if r.room == room]
        seqs = [r.seq for r in mine]
        # no gaps; the leading ones may be lost to ZMQ's slow joiner (the SUB connects after the PUB binds)
        assert len(mine) >= 5 and all(b - a == 1 for a, b in zip(seqs, seqs[1:]))
        assert all(r.producer == "bpu" and (r.w, r.h) == (960, 540) for r in mine)
    r1 = [r for r in recs if r.room == "room1"]
    assert all(r.a_mode == "raw" and r.a_gate is None for r in r1)
    assert any(r.persons for r in r1) and any(not r.persons for r in r1)
    assert any(r.persons for r in recs if r.room == "room2")               # the camera sees the block
    assert [r.a_seq for r in r1] == sorted(r.a_seq for r in r1)
    with_cap = [r for r in r1 if r.t_cap is not None]
    assert with_cap and all(0.0 < r.t_proc - r.t_cap < 1.0 for r in with_cap)   # A's clock came across
    assert st.rooms["room1"].fps > 5.0 and st.rooms["room2"].fps > 5.0
    assert st.rooms["room1"].rx_kb_per_s > 0 and st.rooms["room2"].rx_kb_per_s > 0
    assert st.off_ab == pytest.approx(0.4, abs=0.05) and st.a_reachable is True and st.a_mode == "raw"


# ------------------------------------------------- start-up and shut-down failures --

def occupy(endpoint):
    """A PUB socket bound on `endpoint`, as another program holding the port would."""
    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.bind(endpoint)
    return ctx, sock


def start_in_thread(bridge):
    """bridge.start() in a thread: (the thread, what start() raised or None)."""
    outcome = {}

    def run():
        try:
            bridge.start()
        except BaseException as e:                # noqa: BLE001 - handed to the test
            outcome["error"] = e
        else:
            outcome["error"] = None

    t = threading.Thread(target=run, daemon=True)
    t.start()
    t.join(10.0)
    return t, outcome.get("error", AssertionError("start() did not return within 10 s"))


def bridge_threads_alive():
    return [th.name for th in threading.enumerate()
            if th.name in ("rx-room1", "work-room1", "camera-room2", "work-room2", "control")]


def test_bridge_start_fails_at_once_when_the_record_port_is_taken():
    """Review 2026-12-23: with 5557 taken, start() used to hang forever in ctx.term()
    (a half-built PUB socket stayed open) and the bpu_servers were never stopped."""
    bind_obs, bind_ctrl = free_endpoint(), free_endpoint()
    holder_ctx, holder = occupy(bind_obs)
    servers = FakeServers()
    bridge = B.Bridge(P.BConfig(), "tcp://127.0.0.1:1", None, None, bind_obs, bind_ctrl, ("room1",), servers=servers)
    try:
        t, error = start_in_thread(bridge)
    finally:
        holder.close(0)
        holder_ctx.term()
    assert not t.is_alive(), "start() hung on a taken record port"
    assert isinstance(error, zmq.ZMQError)
    assert servers.started == 1 and servers.stopped == 1          # what start() started is stopped again
    assert bridge.ctx is None and bridge.threads == [] and bridge_threads_alive() == []


def test_bridge_start_fails_at_once_when_the_control_port_is_taken(fake_camera):
    """Review 2026-12-23: with 5558 taken, the control thread used to die quietly and
    the bridge ran on without a control channel; now start() raises at once."""
    bind_obs, bind_ctrl = free_endpoint(), free_endpoint()
    holder_ctx, holder = occupy(bind_ctrl)
    servers = FakeServers()
    bridge = B.Bridge(P.BConfig(), "tcp://127.0.0.1:1", None, None, bind_obs, bind_ctrl, ("room2",), servers=servers)
    try:
        t, error = start_in_thread(bridge)
    finally:
        holder.close(0)
        holder_ctx.term()
    assert not t.is_alive(), "start() hung on a taken control port"
    assert isinstance(error, zmq.ZMQError)
    assert servers.started == 1 and servers.stopped == 1
    assert bridge.threads == [] and bridge.ctx is None and bridge_threads_alive() == []


def test_control_thread_that_cannot_bind_ends_cleanly_and_the_context_still_terminates():
    """The thread alone (no Bridge): a taken port is recorded in ``error``, the thread
    ends, and the context it drew its socket from can still be destroyed at once."""
    endpoint = free_endpoint()
    holder_ctx, holder = occupy(endpoint)
    ctx = zmq.Context()
    try:
        thread = B.ControlThread(ctx, endpoint, state_with(), None, threading.Event())
        thread.start()
        thread.join(5.0)
        assert not thread.is_alive() and isinstance(thread.error, zmq.ZMQError) and thread._rep is None
        t0 = time.monotonic()
        ctx.destroy(0)
        assert time.monotonic() - t0 < 2.0
    finally:
        holder.close(0)
        holder_ctx.term()


def test_stop_all_stops_the_servers_even_if_a_thread_does_not_end():
    """The servers go whatever the threads do: a stuck thread costs the join timeout
    (5 s), not the bpu_servers."""
    servers = FakeServers()
    servers.start()
    bridge = B.Bridge(P.BConfig(), "tcp://127.0.0.1:1", None, None, free_endpoint(), free_endpoint(), ("room2",),
                      servers=servers)
    bridge.servers = servers                       # what Bridge.start() would have set
    bridge.ctx = zmq.Context()

    class Stuck(threading.Thread):
        def __init__(self):
            super().__init__(name="stuck", daemon=True)
            self.gate = threading.Event()

        def run(self):
            self.gate.wait(20.0)

    stuck = Stuck()
    stuck.start()
    bridge.threads = [stuck]
    try:
        t0 = time.monotonic()
        bridge.stop_all()
        elapsed = time.monotonic() - t0
        assert stuck.is_alive()                                   # still stuck: the join timed out
    finally:
        stuck.gate.set()
        stuck.join(5.0)
    assert servers.stopped == 1 and bridge.ctx is None and bridge.threads == []
    assert 4.0 <= elapsed < 15.0


def test_status_dropped_counts_the_frames_overwritten_in_the_slot():
    """Review 2026-12-23: design.md 3.4's ``dropped`` is the frames the worker was too
    busy to take; they used to be counted in the slot and never read.  ``dropped_due``
    is the part of it that was due (here: nothing was judged yet, so none)."""
    worker, state, _ = make_worker("room2")
    for _ in range(5):
        worker.slot.put(room2_item())                             # nobody takes them: four are overwritten
    worker.stats.dropped = 2                                      # ... and two the BPU was down for
    worker.stats.dropped_due = 2                                  # those were due
    state.workers = {"room2": worker}
    st = state.status().status
    assert worker.slot.dropped == 4 and st.rooms["room2"].dropped == 6
    assert st.rooms["room2"].dropped_due == 2


def test_status_dropped_splits_overwritten_frames_into_due_and_the_rest():
    """design.md 3.4, 2026-12-23: a 30 fps source at 15 fps target.  The worker is
    busy with the frame captured at 0 while the frames at 32, 64, 96 and 128 ms
    arrive; it takes the one at 160.  Overwritten: 32, 64, 96, 128 (dropped 4).
    Due among them, judged as a worker that kept up would have: 64 and 128 (64 is
    64 ms after 0; 96 is 32 ms after 64; 128 is 64 ms after 64) -- so two frames
    of work were lost, and that is ``dropped_due``."""
    state = state_with(P.BConfig(target_fps={"room1": 15.0, "room2": 15.0}))
    worker, _, pub = make_worker("room2", state=state)
    state.workers = {"room2": worker}
    t0 = time.time() + 10.0                                       # in the future: nothing is due by wall clock
    real = worker._process

    def busy(item, cfg):
        time.sleep(0.25)                                          # 0 -> 250 ms: everything up to 160 is overwritten
        real(item, cfg)

    worker._process = busy

    def feed(slot):
        for t in (0.0, 0.032, 0.064, 0.096, 0.128, 0.160):
            item = room2_item()
            item.t_src = item.t_capture = t0 + t
            slot.put(item)
            time.sleep(0.03)

    run_worker(worker, feed, seconds=0.5)
    assert [round(r.t_cap - t0, 3) for r in obs_records(pub)] == [0.0, 0.16]   # the first and the last: 160 is
    assert worker.slot.dropped == 4 and worker.stats.dropped == 0              # due against the processed 0
    assert worker.dropped_due == 2
    st = state.status().status
    assert (st.rooms["room2"].dropped, st.rooms["room2"].dropped_due) == (4, 2)


def test_status_dropped_grows_when_the_worker_is_too_slow(fake_camera):
    """A worker that takes 0.2 s a frame while 30 frames a second arrive: the frames it
    never got to show in ``status`` (they used not to), and most of them were due."""
    worker, state, _ = make_worker("room2")
    real = worker._process

    def slow(item, cfg):
        time.sleep(0.2)
        real(item, cfg)

    worker._process = slow
    state.workers = {"room2": worker}

    def feed(slot):
        t_end = time.monotonic() + 1.2
        while time.monotonic() < t_end:
            slot.put(room2_item())
            time.sleep(1 / 30)

    run_worker(worker, feed, seconds=0.5)
    st = state.status().status
    assert worker.stats.snapshot()["frames"] <= 8                  # about a frame every 0.2 s
    assert st.rooms["room2"].dropped == worker.slot.dropped and st.rooms["room2"].dropped >= 15
    # at 30 fps in and one frame processed every 200 ms, five are overwritten between two processed
    # frames, and a worker that kept up would have taken two of them (66 and 133 ms after the last
    # processed one); the other three were never going to be processed
    assert 0.3 * st.rooms["room2"].dropped <= st.rooms["room2"].dropped_due <= 0.55 * st.rooms["room2"].dropped


# ------------------------------------------------------------------- misc --

def test_control_endpoint_and_camera_settings(monkeypatch):
    assert B.control_endpoint("tcp://10.23.0.5:5555") == "tcp://10.23.0.5:5556"
    assert B.control_endpoint("tcp://[::1]:5555") == "tcp://[::1]:5556"
    assert B.control_endpoint("garbage") is None
    monkeypatch.setattr(B.config, "subsetting", lambda name, key, default=None: default)
    args = B.build_arg_parser().parse_args([])
    assert B.camera_settings(args) == {"node": "/dev/video8", "width": 960, "height": 540, "fps": 30}
    args = B.parse_args(["--camera-node", "/dev/video9", "--camera-width", "1280", "--camera-height", "720",
                         "--camera-fps", "15", "--pi-stream", "tcp://10.0.0.2:5555"])
    assert B.camera_settings(args) == {"node": "/dev/video9", "width": 1280, "height": 720, "fps": 15}
    assert args.pi_control == "tcp://10.0.0.2:5556"
    cfg = B.initial_config(B.parse_args(["--target-fps", "10", "--kps-conf-min", "0.3", "--max-persons", "3",
                                         "--thumbs"]))
    assert cfg.target_fps == {"room1": 10.0, "room2": 10.0} and cfg.kps_conf_min == 0.3
    assert cfg.max_persons == 3 and cfg.thumbs is True
    assert B.parse_args([]).throttle_tol == 0.015 and B.parse_args(["--throttle-tol", "0.007"]).throttle_tol == 0.007
    assert B.parse_args([]).kps_conf_min is None                     # the protocol's default, in one place
    assert B.initial_config(B.parse_args([])).kps_conf_min == P.KPS_CONF_MIN_DEFAULT == 0.40
    assert B.initial_config(B.parse_args(["--kps-conf-min", "0.25"])).kps_conf_min == 0.25   # the value until 2026-12-23
    with pytest.raises(P.ProtocolError):
        B.initial_config(B.parse_args(["--target-fps", "0"]))     # the same checks as set_config


def test_python_310_syntax():
    """b_edge/, common/ and a_edge/ run on Python 3.10 (the X3; a_edge is only
    on the Pi, so it is checked where it can be imported)."""
    import ast
    import importlib
    modules = []
    for name in ("b_edge.bridge_main", "common.tracker", "a_edge.cascade", "a_edge.preprocess", "a_edge.edge_main"):
        try:
            modules.append(importlib.import_module(name))
        except ModuleNotFoundError:                   # a_edge on the board
            pass
    assert len(modules) >= 2
    for module in modules:
        ast.parse(Path(module.__file__).read_text(encoding="utf-8"), feature_version=(3, 10))
