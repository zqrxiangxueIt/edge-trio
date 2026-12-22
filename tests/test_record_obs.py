"""scripts/record_obs.py: the jsonl format replay_obs.py depends on (design.md
3.6), written by the real script against a PUB on loopback."""

import base64
import json
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest
import zmq

from common import protocol as P

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "scripts" / "record_obs.py"


def obs(seq, room="room1", persons=(1,)):
    pts = tuple((100.0 + i, 200.0 + i, 0.9) for i in range(17))
    return P.ObsRecord(
        session="9f2c1a7e", room=room, seq=seq, a_seq=seq + 10 if room == "room1" else None,
        t_cap=1797944000.0 + seq / 15.0 if room == "room2" else None, t_proc=1797944000.04 + seq / 15.0,
        w=960, h=540, producer="bpu", a_mode="raw" if room == "room1" else None,
        a_gate=None, b_ms={"dec": 9.0, "pipe": 3.0, "body": 16.0, "post": 1.0, "total": 30.0},
        persons=tuple(P.Person(id=i + 1, box=(10.0, 10.0, 50.0, 90.0), score=0.9,
                               kps=pts if i == 0 else None) for i in range(len(persons))) if persons else ())


def record(messages, duration=1.0, extra=()):
    """Run record_obs.py against a PUB that sends ``messages``; returns (lines, exit code, stdout)."""
    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    out = ROOT / "data" / "obs_smoke_test" / "test.jsonl"
    proc = subprocess.Popen([sys.executable, str(SCRIPT), "--connect", f"tcp://127.0.0.1:{port}",
                             "--out", str(out), "--duration", str(duration), *extra],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.6)                                     # let the recorder connect (slow joiner)
    for m in messages:
        pub.send_multipart(m)
        time.sleep(0.02)
    stdout, stderr = proc.communicate(timeout=30)
    pub.close(0)
    ctx.term()
    lines = [json.loads(line) for line in out.read_text(encoding="utf-8").splitlines()] if out.exists() else []
    return lines, proc.returncode, stdout, stderr, out


def test_jsonl_line_is_topic_receive_time_and_base64_parts():
    msgs = [P.encode_obs_message(obs(1)), P.encode_obs_message(obs(2, room="room2"))]
    lines, code, stdout, stderr, out = record(msgs, extra=("--check",))
    try:
        assert code == 0, stderr
        assert len(lines) == 2
        topic, t_rx, parts = lines[0]["topic"], lines[0]["t_rx"], lines[0]["parts"]
        assert topic == "obs" and isinstance(t_rx, float) and abs(t_rx - time.time()) < 60
        # parts: every part of the message, the topic included, base64 -- the replay contract
        assert [base64.b64decode(p) for p in parts] == msgs[0]
        assert lines[0]["t_rx"] <= lines[1]["t_rx"]
        assert set(lines[0]) == {"topic", "t_rx", "parts"}
        summary = json.loads(stdout)
        assert summary["decoded_ok"] == 2 and summary["decode_errors"] == 0
        assert summary["rooms"]["room1"]["records"] == 1 and summary["rooms"]["room2"]["records"] == 1
        r2 = summary["rooms"]["room2"]
        assert r2["ms_p50"]["body"] == 16.0 and r2["latency_ms_p50"] == pytest.approx(40.0, abs=0.1)
        r1 = summary["rooms"]["room1"]
        assert r1["t_cap_null"] == 1 and r1["a_seq_gaps"] == 0 and r1["a_modes"] == ["raw"]
    finally:
        out.unlink(missing_ok=True)
        out.parent.rmdir()


def test_nothing_received_is_exit_2_and_a_bad_message_is_counted():
    ctx = zmq.Context()
    pub = ctx.socket(zmq.PUB)
    port = pub.bind_to_random_port("tcp://127.0.0.1")
    out = ROOT / "data" / "obs_smoke_test" / "empty.jsonl"
    proc = subprocess.Popen([sys.executable, str(SCRIPT), "--connect", f"tcp://127.0.0.1:{port}",
                             "--out", str(out), "--duration", "0.8"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    _, stderr = proc.communicate(timeout=30)
    assert proc.returncode == 2 and "recorded 0 messages" in stderr
    out.unlink(missing_ok=True)
    # a message that is not an obs: recorded, and with --check counted as a decode error (exit 1)
    proc = subprocess.Popen([sys.executable, str(SCRIPT), "--connect", f"tcp://127.0.0.1:{port}",
                             "--out", str(out), "--duration", "1.0", "--check"],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
    time.sleep(0.6)
    pub.send_multipart([b"obs", b"{not json"])
    pub.send_multipart([b"thumb", b"{}", b"\x00"])
    stdout, stderr = proc.communicate(timeout=30)
    try:
        assert proc.returncode == 1
        lines = out.read_text(encoding="utf-8").splitlines()
        assert len(lines) == 2 and json.loads(lines[1])["topic"] == "thumb"
        assert json.loads(stdout)["decode_errors"] == 1
    finally:
        out.unlink(missing_ok=True)
        out.parent.rmdir()
        pub.close(0)
        ctx.term()
