"""b_edge/bpu.py without a board: argument checks, the request timeout and the
child reaping, the reply reader, the supervisor's relaunch logic, the model
paths.  Real bpu_server processes are exercised on the board
(b_edge/selftest_bpu.py, scripts/x3_probe/supervisor_check.py); here the child
is a stand-in with real pipes but no process behind them."""

import io
import os
import select
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import pytest

from b_edge import bpu

LOAD_REPLY = (b'{"ok":true,"core":0,"outputs":[],"input":{"shape":[1,3,544,960]}}\n')
_KPS19 = ",".join("[%d,%d,0.5]" % (5 + i, 6 + i) for i in range(19))
INFER_REPLY = ('{"ms":1.0,"prep_ms":0.1,"decode_ms":0.1,"read_ms":0.5,"since_cmd_ms":1.2,'
               '"boxes":[[1,2,3,4,0.9]],"kps":[[' + _KPS19 + ']]}\n').encode()


# ----------------------------------------------------------- a child stand-in --

class _Harness:
    """What subprocess.Popen would hand back: the child's stdin is a file the
    test can read back (writes to it never block, which matters on Windows
    where a full pipe cannot be polled), its stdout a pipe the test writes to
    (``out_w`` = what the child would say).  No process behind it."""

    def __init__(self):
        self.dir = tempfile.TemporaryDirectory()
        self.in_path = os.path.join(self.dir.name, "child_stdin")
        open(self.in_path, "wb").close()
        self.in_writer = os.open(self.in_path, os.O_WRONLY | os.O_BINARY)
        self.out_r, self.out_w = os.pipe()
        self.proc = None

    def popen(self, *args, **kwargs):
        self.proc = _FakeProc(self)
        return self.proc

    def child_says(self, data: bytes):
        os.write(self.out_w, data)

    def child_exits(self):
        os.close(self.out_w)
        self.out_w = None

    def received(self) -> bytes:
        """Everything the server wrote to the child so far."""
        with open(self.in_path, "rb") as f:
            return f.read()

    def close(self):
        for fd in (self.in_writer, self.out_w):
            if fd is not None:
                try:
                    os.close(fd)
                except OSError:
                    pass
        self.in_writer = self.out_w = None
        if self.proc is not None:                  # a server the test left unclosed
            for stream in (self.proc.stdin, self.proc.stdout):
                try:
                    stream.close()
                except OSError:
                    pass
        self.dir.cleanup()


class _FakeProc:
    def __init__(self, harness):
        self.h = harness
        self.killed = False
        self.returncode = None
        self.stdin = os.fdopen(os.dup(harness.in_writer), "wb", buffering=0)
        self.stdout = os.fdopen(harness.out_r, "rb", buffering=0)
        self.stderr = None

    def poll(self):
        return self.returncode

    def kill(self):
        self.killed = True
        self.returncode = -9
        self._child_gone()

    def wait(self, timeout=None):
        self._child_gone()                       # a waited-for child has exited
        return self.returncode if self.returncode is not None else 0

    def _child_gone(self):
        if self.h.out_w is not None:
            os.close(self.h.out_w)               # a dead child closes its stdout
            self.h.out_w = None


@pytest.fixture()
def child(monkeypatch):
    h = _Harness()
    monkeypatch.setattr(bpu.subprocess, "Popen", h.popen)
    exe, model = os.path.join(h.dir.name, "bpu_server"), os.path.join(h.dir.name, "model.hbm")
    open(exe, "wb").close()
    open(model, "wb").close()
    h.exe, h.model = exe, model
    yield h
    h.close()


def _server(h, **kw):
    kw.setdefault("load_timeout_s", 0.3)
    kw.setdefault("infer_timeout_s", 0.3)
    kw.setdefault("pipe_size", 0)             # no F_SETPIPE_SZ on a stand-in
    return bpu.BpuServer(0, model=h.model, exe=h.exe, **kw)


# ------------------------------------------------------------ argument checks --

def test_bpu_server_rejects_bad_core():
    with pytest.raises(ValueError):
        bpu.BpuServer(2)
    with pytest.raises(ValueError):
        bpu.BpuServer("0")


def test_start_without_binary_says_how_to_build():
    # tmp_path is not writable on this machine (board-notes.md 3); make our own
    with tempfile.TemporaryDirectory() as d:
        srv = bpu.BpuServer(0, exe=os.path.join(d, "missing"))
        with pytest.raises(bpu.BpuError) as e:
            srv.start()
        assert "deploy_x3.sh" in str(e.value)
        assert not srv.alive


def test_start_without_model_file():
    with tempfile.TemporaryDirectory() as d:
        exe = Path(d) / "bpu_server"
        exe.write_bytes(b"")
        srv = bpu.BpuServer(0, model=str(Path(d) / "none.hbm"), exe=str(exe))
        with pytest.raises(bpu.BpuError) as e:
            srv.start()
        assert "model not found" in str(e.value)


def test_infer_body_needs_a_running_server():
    with pytest.raises(bpu.BpuError):
        bpu.BpuServer(0).infer_body(np.zeros((816, 960), np.uint8))


def test_close_without_start_is_harmless():
    srv = bpu.BpuServer(1)
    srv.close()
    srv.close(graceful=False)
    assert not srv.alive


# ------------------------------------------------------ start / request / fail --

def _start_with_reply(child, srv):
    """start() with the stand-in answering LOAD 50 ms later."""
    timer = threading.Timer(0.05, child.child_says, [LOAD_REPLY])
    timer.start()
    try:
        return srv.start()
    finally:
        timer.join()


def _answering_child(child, reply: bytes, expect_bytes: int = 8):
    """Answers with ``reply`` once at least ``expect_bytes`` bytes reached the
    child's stdin; polls the file, so nothing blocks."""
    def run():
        end = time.monotonic() + 5.0
        while time.monotonic() < end:
            if len(child.received()) >= expect_bytes:
                if child.out_w is not None:
                    child.child_says(reply)
                return
            time.sleep(0.005)
    t = threading.Thread(target=run, daemon=True)
    t.start()
    return t


def test_start_fails_when_the_child_never_answers_and_is_killed(child):
    srv = _server(child)
    t0 = time.monotonic()
    with pytest.raises(bpu.BpuError) as e:
        srv.start()
    assert "did not answer LOAD within 0.3 s" in str(e.value)
    assert time.monotonic() - t0 < 3.0
    assert not srv.alive and srv._proc is None
    assert child.proc.killed                    # reaped, not left behind


def test_start_fails_when_the_child_exits_during_load_and_reaps_it(child):
    srv = _server(child)
    child_exits = child.child_exits
    real_popen = child.popen

    def popen_then_exit(*a, **k):
        proc = real_popen(*a, **k)
        child_exits()
        return proc

    bpu.subprocess.Popen = popen_then_exit
    try:
        with pytest.raises(bpu.BpuError) as e:
            srv.start()
    finally:
        bpu.subprocess.Popen = real_popen
    assert "exited (stdout closed)" in str(e.value)
    assert srv._proc is None and not srv.alive and child.proc.killed


def test_start_succeeds_with_a_reply_and_load_is_timed(child):
    srv = _server(child)
    reply = _start_with_reply(child, srv)
    assert reply["ok"] and srv.alive and srv.info is reply
    assert srv.input_w == 960 and srv.input_h == 544 and srv.load_ms > 0
    srv.close()
    assert not srv.alive


def test_error_reply_raises_but_keeps_the_server(child):
    srv = _server(child)
    _start_with_reply(child, srv)
    t = _answering_child(child, b'{"error":"boom"}\n')
    with pytest.raises(bpu.BpuError) as e:
        srv._request("INFO", timeout=2.0)
    t.join(timeout=5)
    assert "bpu_server error: boom" in str(e.value)
    assert srv.alive and not child.proc.killed    # the stream is still aligned
    srv.close()


def test_request_times_out_when_the_child_goes_silent_and_is_killed(child):
    srv = _server(child)
    _start_with_reply(child, srv)
    with pytest.raises(bpu.BpuError) as e:
        srv._request("INFO", timeout=0.3)
    assert "did not answer INFO within 0.3 s" in str(e.value)
    assert not srv.alive and child.proc.killed and srv.last_error


def test_infer_body_round_trip(child):
    srv = _server(child)
    _start_with_reply(child, srv)
    t = _answering_child(child, INFER_REPLY, expect_bytes=783360)
    boxes, kps = srv.infer_body(np.zeros((816, 960), np.uint8))
    t.join(timeout=5)
    sent = child.received()
    command = b"INFER 960 544 960 783360" + bytes([10])   # the line, then the payload
    assert sent.endswith(command + bytes(783360))         # after the earlier LOAD line
    assert b"LOAD " in sent and sent.count(b"\n") == 2
    np.testing.assert_allclose(boxes, [[1, 2, 3, 4, 0.9]]) and kps.shape == (1, 19, 3)
    assert kps[0, 0].tolist() == [5, 6, 0.5] and kps[0, 18, 0] == 23
    assert srv.last_reply["ms"] == 1.0 and srv.last_stats["since_cmd_ms"] == 1.2
    srv.close()


def test_infer_body_frame_shape_is_checked(child):
    srv = _server(child)
    _start_with_reply(child, srv)
    # wrong height, wrong dtype, stride not a multiple of 16
    for frame in (np.zeros((540, 960), np.uint8), np.zeros((816, 960), np.float32),
                  np.zeros((816, 958), np.uint8)):
        with pytest.raises(ValueError):
            srv.infer_body(frame)
    assert srv.alive                     # rejected before anything was sent
    srv.close()


@pytest.mark.skipif(not hasattr(select, "poll"), reason="pipe polling is POSIX only")
def test_write_times_out_when_nobody_reads_the_pipe(child):
    srv = _server(child)
    _start_with_reply(child, srv)
    srv._proc.stdin.close()
    r, w = os.pipe()                               # a pipe nobody drains
    srv._proc.stdin = os.fdopen(w, "wb", buffering=0)
    big = b"x" * (4 << 20)                         # more than any pipe buffer
    t0 = time.monotonic()
    with pytest.raises(bpu.BpuError) as e:
        srv._request("INFER 960 544 960 %d" % len(big), timeout=0.5, payload=big)
    assert time.monotonic() - t0 < 3.0 and "I/O failed" in str(e.value)
    assert child.proc.killed and not srv.alive
    os.close(r)


# ------------------------------------------------------------------- reader --

def test_read_exact_reads_across_short_chunks():
    class Chunky:
        def __init__(self, data, n):
            self._b = io.BytesIO(data)
            self._n = n

        def read(self, k):
            return self._b.read(min(k, self._n))

    assert bpu._read_exact(Chunky(b"abcdefgh", 3), 8) == b"abcdefgh"
    with pytest.raises(bpu.BpuError):
        bpu._read_exact(Chunky(b"abc", 3), 8)


def test_reply_reader_parses_lines_blobs_and_eof():
    r, w = os.pipe()
    reader = bpu._ReplyReader(os.fdopen(r, "rb", buffering=0))
    os.write(w, b'{"ms":1.0,"bytes":[3,2]}\n' + b"abcde")
    os.write(w, b'{"error":"x"}\n')
    os.close(w)
    kind, reply = reader.queue.get(timeout=5)
    assert kind == "reply" and reply["ms"] == 1.0 and reply["_blobs"] == [b"abc", b"de"]
    kind, reply = reader.queue.get(timeout=5)
    assert kind == "reply" and reply == {"error": "x"}
    assert reader.queue.get(timeout=5) == ("eof", None)
    reader.join(timeout=5)
    assert not reader.is_alive()


# ---------------------------------------------------------------- supervisor --

class _FakeServer:
    """BpuServer stand-in for the supervisor: a dict-level view of each core."""

    fault = {"load": False}
    made = []

    def __init__(self, core, model, exe, stderr=None, load_timeout_s=0.0, infer_timeout_s=0.0):
        self.core = core
        self.running = False
        self.closes = 0
        self.last_error = None
        _FakeServer.made.append(self)

    def start(self):
        if _FakeServer.fault["load"]:
            raise bpu.BpuError("bpu_server exited (stdout closed)")
        self.running = True

    @property
    def alive(self):
        return self.running

    def close(self, timeout=2.0, graceful=True):
        self.running = False
        self.closes += 1


@pytest.fixture()
def fake_servers(monkeypatch):
    _FakeServer.fault["load"] = False
    _FakeServer.made = []
    monkeypatch.setattr(bpu, "BpuServer", _FakeServer)
    monkeypatch.setattr(bpu, "_POLL_S", 0.02)
    monkeypatch.setattr(bpu, "check_no_stray_servers", lambda: None)
    with tempfile.TemporaryDirectory() as d:
        exe, model = Path(d) / "bpu_server", Path(d) / "m.hbm"
        exe.write_bytes(b"")
        model.write_bytes(b"")
        _FakeServer.exe, _FakeServer.model = str(exe), str(model)
        yield
    for sup in _made_sup:
        sup.stop()


_made_sup = []


def _sup(delay):
    sup = bpu.BpuSupervisor(exe=_FakeServer.exe, model=_FakeServer.model, restart_delay_s=delay,
                            load_timeout_s=0.3, infer_timeout_s=0.3)
    _made_sup.append(sup)
    return sup


def _wait(pred, timeout=5.0):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if pred():
            return True
        time.sleep(0.01)
    return pred()


def test_supervisor_starts_one_server_per_core_and_stop_closes_them(fake_servers):
    sup = _sup(0.05).start()
    assert all(sup.alive(c) for c in (0, 1)) and sup.server(0) is not sup.server(1)
    assert sup.start() is sup                       # idempotent while healthy
    sup.stop()
    assert all(s.closes == 1 for s in _FakeServer.made) and not sup.alive(0)
    with pytest.raises(bpu.BpuError):
        sup.server(0)


def test_supervisor_relaunches_a_dead_core_after_the_delay(fake_servers):
    sup = _sup(0.2).start()
    old = sup.server(1)
    old.running = False                              # crashed
    assert _wait(lambda: sup.alive(1))
    assert sup.server(1) is not old and sup.restarts == 1 and old.closes >= 1
    assert _wait(lambda: old.closes >= 1)
    assert sup.server(0).running                     # the other core untouched


def test_failed_relaunch_is_retried_until_it_works(fake_servers):
    sup = _sup(0.05).start()
    _FakeServer.fault["load"] = True
    sup.server(1).running = False                    # crashed while LOAD fails
    assert _wait(lambda: sup.restarts >= 4)          # first relaunch + retries
    assert not sup.alive(1) and "exited" in sup.last_error
    with pytest.raises(bpu.BpuError):
        sup.server(1)
    _FakeServer.fault["load"] = False
    assert _wait(lambda: sup.alive(1))
    assert sup.last_error is None
    assert sup.server(0).running


def test_start_fails_while_load_fails_and_works_again_after(fake_servers):
    sup = _sup(0.05)
    _FakeServer.fault["load"] = True
    with pytest.raises(bpu.BpuError):
        sup.start()
    time.sleep(0.2)
    assert not any(s.running for s in _FakeServer.made)
    _FakeServer.fault["load"] = False
    sup.start()
    assert all(sup.alive(c) for c in (0, 1))


def test_stop_after_start_closes_every_server_made(fake_servers):
    sup = _sup(0.05)
    _FakeServer.fault["load"] = True
    with pytest.raises(bpu.BpuError):
        sup.start()
    _FakeServer.fault["load"] = False
    sup.start()
    sup.stop()
    assert _FakeServer.made and all(s.closes >= 1 for s in _FakeServer.made)


def test_supervisor_start_without_binary_says_how_to_build():
    import tempfile
    sup = bpu.BpuSupervisor(exe=os.path.join(tempfile.gettempdir(), "no_such_dir", "missing"))
    with pytest.raises(bpu.BpuError) as e:
        sup.start()
    assert "deploy_x3.sh" in str(e.value)
    sup.stop()
    sup.stop()


def test_stray_check_names_the_matching_pkill(monkeypatch):
    monkeypatch.setattr(bpu, "list_servers", lambda: [123, 456])
    with pytest.raises(bpu.BpuError) as e:
        bpu.check_no_stray_servers()
    assert "pid 123, 456" in str(e.value) and "pkill -x bpu_server" in str(e.value)


# --------------------------------------------------------------- model paths --

def test_model_paths_come_from_the_config(monkeypatch):
    monkeypatch.setattr(bpu.config, "subsetting",
                        lambda name, key, default=None: {"body_kps": "/x/body.hbm", "ssd": "/x/ssd.bin"}[key])
    assert bpu.BpuServer(0).model == "/x/body.hbm"
    assert bpu.SsdModel().model == "/x/ssd.bin"
    assert bpu.BpuSupervisor().model == "/x/body.hbm"


def test_model_paths_fall_back_to_the_board_paths(monkeypatch):
    monkeypatch.setattr(bpu.config, "subsetting", lambda name, key, default=None: default)
    assert bpu.BpuServer(0).model == bpu.BOARD_BODY_MODEL
    assert bpu.SsdModel().model == bpu.BOARD_SSD_MODEL


def test_model_path_rejects_a_non_path(monkeypatch):
    monkeypatch.setattr(bpu.config, "subsetting", lambda name, key, default=None: "")
    with pytest.raises(bpu.BpuError):
        bpu.BpuServer(0)


# ----------------------------------------------------------------------- SSD --

def test_ssd_detect_maps_to_source_with_fake_forward(monkeypatch):
    """The SSD path up to the model: boxes on the 300x300 input come back on
    the source image through decoders.box_to_source only."""
    ssd = bpu.SsdModel(score_thr=0.5)

    class _M:
        class inputs:
            pass

        def forward(self, buf):
            return _FakeSsdOutputs()

    def fake_load():
        ssd._m = _M()
        ssd.width, ssd.height = 300, 300

    monkeypatch.setattr(ssd, "load", fake_load)
    # a 600x400 source letterboxed into 300x300: scale 0.5, pad_y = 50; the
    # decoded box is the chosen prior, mapped back and clipped to the picture
    objects, stats = ssd.detect(np.zeros((400, 600, 3), np.uint8))
    assert len(objects) == 1
    cls, box, score = objects[0]
    assert cls == "person" and score == pytest.approx(1.0)
    px, py, scale = 0, 50, 0.5
    ref = _FakeSsdOutputs().box            # [l, t, r, b] on the 300x300 input

    def to_src(v, pad):
        return min(max((v - pad) / scale, 0.0), 600.0 if pad == px else 400.0)

    expect = [to_src(ref[0], px), to_src(ref[1], py), to_src(ref[2], px), to_src(ref[3], py)]
    assert box == pytest.approx(expect)
    assert set(stats) == {"prep_ms", "infer_ms", "decode_ms", "total_ms"}


class _FakeSsdOutputs(list):
    """Zero deltas and a sure 'person' on the prior with the largest area, so
    the decoded box is that prior's box (the last 1x1 anchor: 300x300 centre,
    ar 1/3 -> wide and short... whichever is largest); list of fake tensors."""

    def __init__(self):
        from b_edge import decoders
        fmaps = [(19, 19, 3), (10, 10, 6), (5, 5, 6), (3, 3, 6), (2, 2, 6), (1, 1, 6)]
        priors = decoders.ssd_priors(fmaps)
        loc = np.zeros((1917, 4), np.float32)
        logits = np.full((1917, 21), -50.0, np.float32)
        # last prior: the 1x1 map's last anchor (ar 1/3), we just want *a* box;
        # choose the prior with the largest area instead
        target = int(np.argmax(priors[:, 2] * priors[:, 3]))
        logits[target, 0] = 0.0
        logits[target, 15] = 50.0
        self._t = []
        off = 0
        for fh, fw, a in fmaps:
            n = fh * fw * a
            self._t.append(type("T", (), {"buffer": loc[off:off + n].reshape(1, fh, fw, a * 4)})())
            self._t.append(type("T", (), {"buffer": logits[off:off + n].reshape(1, fh, fw, a * 21)})())
            off += n
        cx, cy, w, h = priors[target]
        self.box = [(cx - w / 2) * 300, (cy - h / 2) * 300, (cx + w / 2) * 300, (cy + h / 2) * 300]
        list.__init__(self, self._t)
