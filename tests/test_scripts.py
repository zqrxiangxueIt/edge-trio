"""scripts/gen_synthetic.py and scripts/replay_obs.py: synthetic records in the
recording format, and the replay of a recording at its own pace over ZMQ."""

import importlib.util
import json
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest
import zmq

import synth_obs as so
import synth_pose as sp
from common.protocol import decode_obs_message, decode_thumb
from pc.pipeline import Pipeline
from pc.records import Recording

REPO = Path(__file__).resolve().parents[1]


def load(name):
    """A script from scripts/ (not a package), as a module."""
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod                 # dataclasses resolve their annotations through sys.modules
    spec.loader.exec_module(mod)
    return mod


gs = load("gen_synthetic")
rp = load("replay_obs")


def obs_of(messages):
    """[(rec, rx)] of the obs messages, decoded."""
    return [(decode_obs_message([b"obs"] + m["parts"]), m["rx"]) for m in messages if m["topic"] == "obs"]


def by_room(messages):
    out = {"room1": [], "room2": []}
    for rec, rx in obs_of(messages):
        out[rec.room].append((rec, rx))
    return out


def temp_file(name, lines=None):
    d = tempfile.mkdtemp()
    path = Path(d) / name
    if lines is not None:
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


# ------------------------------------------------------------- gen_synthetic

def test_records_decode_and_follow_the_scenario():
    msgs = gs.make_records(gs.SCENARIOS["sit"], 30.0, t0=1000.0)
    rooms = by_room(msgs)
    r1, r2 = rooms["room1"], rooms["room2"]
    assert len(r1) == 30 * 15 and [r.seq for r, _ in r1] == list(range(1, len(r1) + 1))   # 30 s x 15 fps
    assert all(len(r.persons) == 1 and r.producer == "bpu" and r.session == "9f2c1a7e" for r, _ in r1)
    assert all(r.a_mode == "raw" and r.a_gate is None and r.a_seq is not None for r, _ in r1)
    assert r1[0][0].a_seq == 1 and r1[-1][0].a_seq == len(r1)
    (p,) = r1[0][0].persons
    assert p.id == 1 and len(p.kps) == 17 and p.kps[sp.L_KNEE] == (-1.0, -1.0, 0.0)   # behind the desk
    assert p.kps[sp.L_SHOULDER][2] > 0.8 and 0.0 < p.score <= 1.0
    assert r1[0][0].w == 960 and r1[0][0].h == 540 and r1[0][0].t_cap == pytest.approx(1000.0)
    assert r1[1][0].t_cap - r1[0][0].t_cap == pytest.approx(1 / 15.0, abs=1e-4)   # 15 fps (t_cap to 0.1 ms)
    assert r1[3][0].t_proc == pytest.approx(r1[3][0].t_cap + 0.035)
    assert all(r.a_seq is None and r.a_mode is None and r.a_gate is None for r, _ in r2)
    # room2 is empty for 20 s: empty records thinned to one a second (design 3.2), then 15 fps
    empties = [r for r, _ in r2 if not r.persons]
    assert len(empties) == 20 and [round(r.t_cap - 1000.0, 3) for r in empties[:4]] == [0.0, 1.0, 2.0, 3.0]
    full = [r for r, _ in r2 if r.persons]
    assert full[0].t_cap == pytest.approx(1020.0) and len(full) == 10 * 15
    # the receive time follows B's processing and the trip
    rec, rx = r1[0]
    assert 0.035 <= rx - rec.t_cap <= 0.045


def test_fps_drop_miss_and_unknown_intervals():
    """--fps, --drop, --miss and --unknown do what they say; lost records show as
    seq gaps, missed detections as empty records."""
    msgs = gs.make_records(gs.SCENARIOS["sit"], 40.0, fps=5.0, drop=0.3, miss=0.3,
                           unknown=[("room2", 8.0, 12.0)], t0=1000.0, seed=7, empty_fps=0.0)
    rooms = by_room(msgs)
    r1 = [r for r, _ in rooms["room1"]]
    # 200 frames at 5 fps, about 30 % lost: each lost one leaves a gap in seq
    gaps = sum(b.seq - a.seq - 1 for a, b in zip(r1, r1[1:]))
    assert r1[-1].seq <= 200 and 45 <= gaps <= 75 and len(r1) == r1[-1].seq - gaps   # what B sent reached or not
    assert all(b.t_cap - a.t_cap >= 0.2 - 1e-6 for a, b in zip(r1, r1[1:]))    # never faster than 5 fps
    empty = [r for r in r1 if not r.persons]
    assert 35 <= len(empty) <= 65            # the misses that survived --drop (~30 % of 200, 30 % lost)
    assert any(a.persons and not b.persons for a, b in zip(r1, r1[1:]))       # a miss in the middle of a sit
    r2 = [r for r, _ in rooms["room2"]]
    inside = [r for r in r2 if 1008.0 <= r.t_cap < 1012.0]
    assert inside == []                                                    # the link is down: nothing
    before = [r for r in r2 if r.t_cap < 1008.0]
    after = [r for r in r2 if r.t_cap >= 1012.0]
    assert before[-1].seq + 21 == pytest.approx(after[0].seq)              # 20 frames lost with the link (+1)
    assert after[0].t_cap == pytest.approx(1012.0)


def test_a_person_back_after_lost_s_gets_a_new_id():
    beats = [gs.Beat("room1", 0.0, 5.0, "stand"), gs.Beat("room1", 5.0, 8.0, "empty"),
             gs.Beat("room1", 8.0, 12.0, "stand")]
    msgs = gs.make_records(beats, 12.0, t0=1000.0)
    ids = [r.persons[0].id for r, _ in obs_of(msgs) if r.persons]
    assert ids == [1] * 75 + [2] * 60                                      # 5 s, gone 3 s, back: a new id


def test_the_same_seed_gives_the_same_recording():
    a = gs.make_records(gs.SCENARIOS["walk"], 20.0, drop=0.2, miss=0.2, t0=1000.0, seed=3)
    b = gs.make_records(gs.SCENARIOS["walk"], 20.0, drop=0.2, miss=0.2, t0=1000.0, seed=3)
    c = gs.make_records(gs.SCENARIOS["walk"], 20.0, drop=0.2, miss=0.2, t0=1000.0, seed=4)
    lines_a = [gs.encode_recording_line(m["topic"], m["rx"], m["parts"]) for m in a]
    assert lines_a == [gs.encode_recording_line(m["topic"], m["rx"], m["parts"]) for m in b]
    assert lines_a != [gs.encode_recording_line(m["topic"], m["rx"], m["parts"]) for m in c]


def test_thumbs_are_real_jpegs_of_the_figure():
    msgs = gs.make_records([gs.Beat("room1", 0.0, 3.0, "stand")], 3.0, t0=1000.0, thumbs=True, thumb_w=64)
    thumbs = [m for m in msgs if m["topic"] == "thumb"]
    assert len(thumbs) == 6                                                 # one a second, per room
    hdr, jpeg = decode_thumb([b"thumb"] + thumbs[0]["parts"])
    assert hdr.room == "room1"
    assert (hdr.w, hdr.h) == (64, 36) and hdr.room == "room1" and jpeg[:2] == b"\xff\xd8"
    import cv2
    img = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
    assert img.shape == (36, 64, 3) and (img[:, :, 2] > 150).any()            # red bones on the grey background


def test_cli_writes_what_the_recorder_would_have():
    path = temp_file("cli.jsonl")
    assert gs.main(["--out", str(path), "--duration", "4", "--fps", "5"]) == 0
    rec = Recording(str(path))
    assert len(rec) and rec.bad_lines == 0 and rec.topics[b"obs"] == len(rec)
    assert all(bytes(m[0][0]) == b"obs" for m in rec.messages)
    assert gs.main(["--out", str(path), "--unknown", "room9:1-2"]) == 2
    assert gs.main(["--out", str(path), "--drop", "1.5"]) == 2


def test_scenarios_cover_both_rooms_and_the_known_kinds():
    for name, beats in gs.SCENARIOS.items():
        rooms = {b.room for b in beats}
        assert rooms == {"room1", "room2"} and beats[0].t0 == 0.0
        assert all(b.kind in gs.KINDS for b in beats)
    with pytest.raises(ValueError):
        gs.Beat("room3", 0.0, 1.0, "stand")
    with pytest.raises(ValueError):
        gs.Beat("room1", 1.0, 1.0, "stand")
    with pytest.raises(ValueError):
        gs.make_records(gs.SCENARIOS["walk"], 5.0, drop=1.0)


def test_a_recording_runs_through_the_pipeline_from_the_file():
    path = temp_file("sit.jsonl")
    msgs = gs.make_records(gs.SCENARIOS["sit"], 70.0, t0=1000.0)
    gs.write_recording(path, msgs)
    pipe = Pipeline({"sit.min_s": 60.0}, clock_offset=0.0)
    n = pipe.run_file(str(path))
    snap = pipe.snapshot()
    assert n == len(msgs) == snap["link"]["obs"] and snap["link"]["decode_errors"] == 0
    r1 = snap["rooms"]["room1"]
    (p,) = r1["persons"]
    assert r1["state"] == "present" and p["posture"] == "sitting" and p["location"] == "other"
    assert snap["sit_alerts"] and snap["usage"]["sit_s"] > 60.0
    assert snap["link"]["rooms"]["room1"]["e2e_p50_s"] == pytest.approx(0.042, abs=0.004)
    assert snap["rooms"]["room2"]["state"] == "present"                        # standing since t = 20 s
    assert snap["link"]["rooms"]["room2"]["fps"] == pytest.approx(15.0, abs=0.5)


# -------------------------------------------------------------- replay_obs

def free_port() -> int:
    s = zmq.Context.instance().socket(zmq.PUB)
    port = s.bind_to_random_port("tcp://127.0.0.1")
    s.close(linger=0)
    return port


def open_collector(endpoint):
    """A SUB on everything `endpoint` publishes, connecting now: a PUB drops what
    it sends before a subscriber's subscription has arrived (the slow joiner), so
    the socket is opened in the test thread and given a moment."""
    sub = zmq.Context.instance().socket(zmq.SUB)
    sub.setsockopt_string(zmq.SUBSCRIBE, "")
    sub.setsockopt(zmq.RCVHWM, 1_000_000)
    sub.setsockopt(zmq.LINGER, 0)
    sub.connect(endpoint)
    return sub


def collect(sub, stop, out):
    """Append (arrival perf_counter, message) to `out` until `stop` is set."""
    poller = zmq.Poller()
    poller.register(sub, zmq.POLLIN)
    while not stop.is_set():
        if dict(poller.poll(timeout=100)):
            out.append((time.perf_counter(), sub.recv_multipart()))


def test_replay_keeps_the_messages_and_the_recorded_pace():
    """design 3.6: the content is republished unchanged, spaced by the recorded
    receive times."""
    msgs = gs.make_records([gs.Beat("room1", 0.0, 3.0, "walk")], 3.0, fps=10.0, t0=1000.0)
    path = temp_file("pace.jsonl")
    gs.write_recording(path, msgs)
    rec = Recording(str(path))
    port = free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    got, stop = [], threading.Event()
    collector = open_collector(endpoint)
    sub = threading.Thread(target=collect, args=(collector, stop, got), daemon=True)
    sub.start()
    time.sleep(0.4)                                              # the subscriber is in place first
    try:
        summary = rp.replay(rec, endpoint, lead_in=0.5, tail=0.2)
    finally:
        time.sleep(0.2)
        stop.set()
        sub.join(2.0)
        collector.close(linger=0)
    assert summary["sent"] == len(msgs) == len(got)
    assert summary["rounds"] == 1 and summary["late"] <= 2 and summary["max_late_ms"] < 30.0
    assert [m for _, m in got] == [[b"obs"] + m["parts"] for m in msgs]        # byte for byte
    arrivals = [t for t, _ in got]
    span = arrivals[-1] - arrivals[0]
    assert span == pytest.approx(rec.duration_s, abs=0.15)                    # 3 s of recording, 3 s of replay
    gaps = [b - a for a, b in zip(arrivals, arrivals[1:])]
    assert 0.06 < sum(gaps) / len(gaps) < 0.14                                  # 10 fps on average


def test_replay_feeds_the_pipeline_over_zmq_end_to_end():
    msgs = gs.make_records(gs.SCENARIOS["sit"], 20.0, fps=15.0, t0=1000.0, drop=0.05, miss=0.05, seed=5)
    path = temp_file("e2e.jsonl")
    gs.write_recording(path, msgs)
    rec = Recording(str(path))
    n_obs = sum(m["topic"] == "obs" for m in msgs)
    port = free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    pipe = Pipeline({"sit.min_s": 10.0}, clock_offset=0.0)
    pipe.start(endpoint)
    time.sleep(0.3)                                  # the subscription is in place before the replay
    summary = {}

    def run():
        summary.update(rp.replay(rec, endpoint, lead_in=0.3, tail=0.3))

    th = threading.Thread(target=run)
    th.start()
    try:
        deadline = time.time() + rec.duration_s + 10.0
        while time.time() < deadline and pipe.snapshot()["link"]["obs"] < n_obs:
            time.sleep(0.05)
    finally:
        th.join(15.0)
        snap = pipe.snapshot()
        pipe.stop()
    link = snap["link"]
    assert summary["sent"] == len(msgs)                               # everything recorded went out
    assert link["obs"] == n_obs and summary["late"] <= 5              # and everything arrived, on time
    assert link["decode_errors"] == 0 and snap["rooms"]["room1"]["state"] == "present"
    (p,) = snap["rooms"]["room1"]["persons"]
    assert p["posture"] == "sitting" and len(snap["sit_alerts"]) == 1       # sat 20 s >= sit.min_s 10
    assert snap["usage"]["sit_s"] == pytest.approx(19.0, abs=1.5)
    assert link["rooms"]["room1"]["fps"] == pytest.approx(15.0, abs=1.0)


def test_replay_filters_topics_and_loops():
    msgs = gs.make_records([gs.Beat("room1", 0.0, 1.0, "stand")], 1.0, fps=5.0, t0=1000.0, thumbs=True)
    path = temp_file("topics.jsonl")
    gs.write_recording(path, msgs)
    rec = Recording(str(path))
    port = free_port()
    endpoint = f"tcp://127.0.0.1:{port}"
    got, stop = [], threading.Event()
    collector = open_collector(endpoint)
    sub = threading.Thread(target=collect, args=(collector, stop, got), daemon=True)
    sub.start()
    time.sleep(0.4)
    stop_evt = threading.Event()
    try:
        th = threading.Thread(target=lambda: rp.replay(rec, endpoint, lead_in=0.3, tail=0.1, loop=True,
                                                       topics={"thumb"}, stop=stop_evt, speed=4.0))
        th.start()
        time.sleep(1.2)
        stop_evt.set()
        th.join(5.0)
    finally:
        time.sleep(0.2)
        stop.set()
        sub.join(2.0)
        collector.close(linger=0)
    kinds = {bytes(m[0]) for _, m in got}
    assert kinds == {b"thumb"} and len(got) >= 2                  # more than one round of the thumbs


def test_replay_info_and_errors(capsys):
    path = temp_file("info.jsonl")
    msgs = gs.make_records(gs.SCENARIOS["walk"], 12.0, t0=1000.0, drop=0.2, seed=1)
    gs.write_recording(path, msgs)
    assert rp.main(["--file", str(path), "--info"]) == 0
    info = json.loads(capsys.readouterr().out)
    assert info["messages"] == len(msgs) and info["bad_lines"] == 0
    assert info["rooms"]["room1"]["seq_gaps"] > 0                     # --drop leaves seq gaps
    assert rp.main(["--file", str(temp_file("x.jsonl", ["{oops"])), "--info", "--strict"]) == 2
    empty = temp_file("empty.jsonl", [])
    assert rp.main(["--file", str(empty), "--info"]) == 0                       # empty file: nothing to replay
    assert rp.main(["--file", str(Path(tempfile.mkdtemp()) / "missing.jsonl"), "--info"]) == 2
    with pytest.raises(ValueError):
        rp.replay(Recording(str(path)), "tcp://127.0.0.1:1", speed=0.0)


def test_a_bad_line_is_skipped_unless_strict(capsys):
    path = temp_file("bad.jsonl")
    gs.write_recording(path, gs.make_records([gs.Beat("room2", 0.0, 1.0, "stand")], 1.0, fps=5.0, t0=1000.0))
    with open(path, "a", encoding="utf-8") as f:
        f.write("{not a line\n")
    rec = Recording(str(path))
    assert rec.bad_lines == 1 and len(rec) == 6
    assert rp.main(["--file", str(path), "--info", "--strict"]) == 2
