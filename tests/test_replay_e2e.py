"""scripts/replay_e2e.py without boards: the replay's order of events (a clean board
first, the bridge, the subscribers, a settle, A), what it starts on this PC, and its
error paths -- a busy board is left alone, anything it started is stopped, the bridge
included, and the board is checked afterwards."""

import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path

import pytest

from a_edge.sources import read_capture_stamps
from common import config
from pc import power

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("replay_e2e", REPO / "scripts" / "replay_e2e.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["replay_e2e"] = mod
    spec.loader.exec_module(mod)
    return mod


X = load()

SETTINGS = {"x3_user": "root", "x3_host": "x3.example", "x3_key": "C:/keys/x3", "x3_dir": "/root/edge_trio",
            "b_records": "tcp://x3.example:5557", "b_control": "tcp://x3.example:5558",
            "pc_stream": "tcp://192.0.2.10:5555"}
CLEAN = "ports=\n"
BUSY = "proc 4242 python3 -m b_edge.bridge_main --pi-stream tcp://x:5555\nports=5557 5558\n"
STARTED = "bridge=RUNNING\n2026-12-23 08:00:00 INFO: bridge 9f2c1a7e up: rooms room1\n"
STOPPED = "bridge=STOPPED\nbpu_server=NONE\nports=\n"


class FakeProc:
    """What ``launch`` returns: ends with ``rc`` once ``wait`` is called the first time."""

    def __init__(self, rc):
        self.rc, self.returncode, self.pid = rc, None, 4242
        self.terminated = False

    def wait(self, timeout=None):
        if self.returncode is None:
            self.returncode = self.rc
        return self.returncode

    def poll(self):
        return self.returncode


class Fake:
    """The board calls, the process starts, the clock: recorded, scripted."""

    def __init__(self, *, state=CLEAN, start=STARTED, stop=STOPPED, a_rc=0):
        self.state, self.start, self.stop = state, start, stop
        self.scripts, self.argvs = [], []
        self.a_rc = a_rc
        self.clock = 1_000_000.0
        self.status_lines = 0

    def setting(self, name, default=None):
        return SETTINGS.get(name, default)

    def runner(self, board, script):
        self.scripts.append(script)
        if "setsid nohup" in script:
            out = self.start
        elif "pkill" in script:
            out = self.stop
        elif script.startswith("tail -n 400"):
            out = "bridge log line\n"
        else:
            out = self.state if len(self.scripts) == 1 else CLEAN     # before: as scripted; after: clean
        return power.SshResult(0, out, "")

    def launch(self, argv, log_path, cwd=REPO):
        self.argvs.append([str(a) for a in argv])
        return FakeProc(self.a_rc if "a_edge.edge_main" in " ".join(map(str, argv)) else 0)

    def sleep(self, s):
        self.clock += s

    def now(self):
        return time.time() if self.clock == 1_000_000.0 else self.clock


def clip(tmp: Path, n=40):
    """A tiny clip: the .mjpg is never opened here (A is a stand-in), the .ts is read."""
    (tmp / "clips" / "room1").mkdir(parents=True, exist_ok=True)
    (tmp / "clips" / "room1" / "take.mjpg").write_bytes(b"\xff\xd8\xff\xd9")
    (tmp / "clips" / "room1" / "take.ts").write_text("# mono_offset 1.0\n" + "".join(f"{10 + i / 30:.6f}\n"
                                                                                       for i in range(n)))
    return tmp / "clips"


def make(tmp: Path, fake: Fake, **kw):
    return X.Replay("take", clip(tmp), tmp / "out", sit_min=60, extra_set=(), settle_s=3.0, tail_s=12.0,
                    status_every_s=5.0, duration_s=0.0, setting=fake.setting, runner=fake.runner,
                    launch=fake.launch, sleep=fake.sleep, now=fake.now, **kw)


def test_helpers():
    assert X.port_of("tcp://192.0.2.10:5555") == "5555"
    with pytest.raises(ValueError):
        X.port_of("192.0.2.10")
    assert X.board_is_clean({"processes": [], "ports": []}) and not X.board_is_clean({"processes": ["x"], "ports": []})
    with pytest.raises(Exception):
        X.parse_set("sit.min_s")
    assert X.parse_set(" sit.min_s = 60 ") == "sit.min_s=60"
    with tempfile.TemporaryDirectory() as d:
        ts = Path(d) / "c.ts"
        ts.write_text("# mono_offset 1.0\n5.0\n5.5\n6.0\n")
        assert X.clip_length_s(ts) == 1.0
        assert read_capture_stamps(ts) == [5.0, 5.5, 6.0]


def test_the_replay_in_order_and_clean_afterwards():
    with tempfile.TemporaryDirectory() as d:
        fake = Fake()
        rep = make(Path(d), fake)
        assert rep.run() == 0
        kinds = ["start" if "setsid nohup" in s else "stop" if "pkill" in s else "log" if s.startswith("tail") else
                 "state" for s in fake.scripts]
        assert kinds == ["state", "start", "log", "stop", "state"]          # clean board, bridge, ..., stop, clean again
        assert [a[1:4] for a in fake.argvs] == [["scripts/record_obs.py", "--connect", "tcp://x3.example:5557"],
                                                ["-m", "pc.pipeline", "--connect"],
                                                ["-m", "a_edge.edge_main", "--source"]]
        pipeline = fake.argvs[1]
        assert pipeline[pipeline.index("--set") + 1] == "sit.min_s=60"
        assert pipeline[pipeline.index("--control") + 1] == "tcp://x3.example:5558"
        edge = fake.argvs[2]
        assert edge[edge.index("--bind") + 1] == "tcp://0.0.0.0:5555" and edge[edge.index("--mode") + 1] == "raw"
        assert edge[edge.index("--sample-every") + 1] == "2" and "--handout-ts" not in edge   # as the Pi sends since 2026-12-23
        assert fake.scripts[1].count("--no-room2") == 1 and "tcp://192.0.2.10:5555" in fake.scripts[1]
        assert "--throttle-tol" not in fake.scripts[1]                                   # the bridge's own default
        summary = json.loads((rep.dir / "summary.json").read_text(encoding="utf-8"))
        assert summary["board_after"] == {"processes": [], "ports": []} and "error" not in summary
        assert summary["a_is"].startswith("the PC") and summary["exit_codes"] == {"record": 0, "pipeline": 0, "edge": 0}
        assert summary["a_sample_every"] == 2 and summary["b_throttle_tol"] == "bridge default"
        assert "planned time" in summary["a_ts_capture"]
        assert abs(summary["duration_s"] - (39 / 30 + 12)) < 0.1            # the clip's length plus the tail
        assert (rep.dir / "bridge.log").read_text(encoding="utf-8") == "bridge log line\n"


def test_the_replay_before_2026_12_23_can_still_be_asked_for():
    """A at 30 frames a second stamping the hand-out time, B's throttle tolerance of
    that morning: what the baseline replay ran with (docs/benchmarks.md)."""
    with tempfile.TemporaryDirectory() as d:
        fake = Fake()
        rep = make(Path(d), fake, a_sample_every=1, a_handout_ts=True, throttle_tol=0.007)
        assert rep.run() == 0
        edge = fake.argvs[2]
        assert edge[edge.index("--sample-every") + 1] == "1" and "--handout-ts" in edge
        assert fake.scripts[1].count("--throttle-tol 0.007") == 1 and fake.scripts[1].count("--no-room2") == 1
        summary = json.loads((rep.dir / "summary.json").read_text(encoding="utf-8"))
        assert (summary["a_sample_every"], summary["b_throttle_tol"]) == (1, 0.007) and "handed out" in summary["a_ts_capture"]
    assert X.main(["--a-sample-every", "0"]) == 2 and X.main(["--throttle-tol", "0"]) == 2


def test_a_busy_board_is_left_alone():
    with tempfile.TemporaryDirectory() as d:
        fake = Fake(state=BUSY)
        rep = make(Path(d), fake)
        assert rep.run() == 1
        assert len(fake.scripts) == 2 and fake.argvs == []                   # a look before and after; nothing started
        assert "busy" in rep.summary["error"]


def test_a_bridge_that_does_not_start_is_stopped_and_nothing_else_runs():
    with tempfile.TemporaryDirectory() as d:
        fake = Fake(start="bridge=FAILED\n2026-12-23 INFO cannot start: stray bpu_server\n")
        rep = make(Path(d), fake)
        assert rep.run() == 1
        assert len(fake.scripts) == 5 and "pkill" in fake.scripts[3] and fake.argvs == []
        assert rep.summary["bridge_start"] == "FAILED" and "did not come up" in rep.summary["error"]


def test_a_failing_streamer_fails_the_run_but_the_board_ends_clean():
    with tempfile.TemporaryDirectory() as d:
        fake = Fake(a_rc=2)
        rep = make(Path(d), fake)
        assert rep.run() == 1
        assert "A exited with 2" in rep.summary["error"] and rep.summary["a_exit"] == 2
        assert any("pkill" in s for s in fake.scripts)
        assert rep.summary["board_after"] == {"processes": [], "ports": []}


def test_the_board_left_dirty_afterwards_is_a_failure():
    with tempfile.TemporaryDirectory() as d:
        fake = Fake()
        rep = make(Path(d), fake)
        scripts = []
        orig = fake.runner

        def runner(board, script):
            r = orig(board, script)
            scripts.append(script)
            if len(scripts) == 5:                                       # the last state call: something is left
                return power.SshResult(0, BUSY, "")
            return r
        rep._runner = runner
        assert rep.run() == 1
        assert rep.summary["board_after"]["processes"]


def test_not_configured_or_no_clip_is_a_setup_error(capsys):
    with tempfile.TemporaryDirectory() as d:
        fake = Fake()
        rep = make(Path(d), fake)
        rep._setting = lambda name, default=None: SETTINGS.get(name, default) if name != "pc_stream" else None
        with pytest.raises(X.ReplayError, match="pc_stream"):
            rep.run()
        assert rep.exit_code == 2 and rep.dir is None and fake.scripts == []
        rep = make(Path(d), fake)
        rep._setting = lambda name, default=None: None
        with pytest.raises(X.ReplayError, match="not configured"):
            rep.run()
        rep = X.Replay("nope", clip(Path(d)), Path(d) / "out", sit_min=60, extra_set=(), settle_s=3.0, tail_s=12.0,
                       status_every_s=5.0, duration_s=0.0, setting=fake.setting)
        with pytest.raises(X.ReplayError, match="no clip"):
            rep.run()
        assert X.main(["--settle", "-1"]) == 2
        with pytest.raises(SystemExit) as e:                              # argparse's own exit status is 2 as well
            X.main(["--set", "bogus"])
        assert e.value.code == 2


def test_status_poller_files_the_replies_and_the_errors():
    class Client:
        calls = 0

        def status(self):
            Client.calls += 1
            if Client.calls % 2:
                raise TimeoutError("no reply")

            class Reply:
                def to_json(self):
                    return {"running": True, "rooms": {}}
            return Reply()

    import threading
    stop = threading.Event()
    stop.set()
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "status.jsonl"
        assert X.poll_status("tcp://x:5558", path, 0.01, stop, client_factory=lambda *a: Client()) == 0
        stop.clear()
        threading.Timer(0.05, stop.set).start()
        n = X.poll_status("tcp://x:5558", path, 0.01, stop, client_factory=lambda *a: Client())
        lines = [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines()]
        assert n == len(lines) >= 2 and lines[0]["error"].startswith("TimeoutError") and lines[1]["status"]["running"]
        assert config.setting("pc_stream") is None or isinstance(config.setting("pc_stream"), str)
