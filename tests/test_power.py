"""pc/power.py over fake boards: what on() and off() send over ssh, in which order, and
what they answer when a board is missing, unreachable or does not come up; the remote
scripts' text; the command line.  No test here may reach a real board: the runner is
always a fake and the configuration never comes from config.local.json (the autouse
fixture sees to both)."""

import json
import logging
import shlex
import signal
import shutil
import subprocess
import tempfile
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from common import protocol as P
from pc import pipeline as pipeline_module
from pc import power as power_module
from pc.history import HistoryStore
from pc.pipeline import Pipeline
from pc.power import (A_PATTERN, B_PATTERN, BPU_SERVER, NOT_CONFIGURED, Boards, PowerManager, SshResult,
                      connect_failure, key_values, log_tail, parse_state, q_dir, start_a_script, start_b_script,
                      state_a_script, state_b_script, status_missing, stop_a_script, stop_b_script)

SETTINGS = {"pi_user": "pi", "pi_host": "10.0.0.2", "pi_key": "C:/keys/pi", "pi_dir": "edge_trio",
            "pi_python": "/home/pi/venv/bin/python", "pi_stream": "tcp://10.0.0.2:5555",
            "x3_user": "root", "x3_host": "10.0.0.3", "x3_key": "C:/keys/x3", "x3_dir": "/root/edge_trio"}
RECORDS, CONTROL = "tcp://10.0.0.3:5557", "tcp://10.0.0.3:5558"
CONNECT_ERROR = "ssh: connect to host {host} port 22: Connection timed out"

_CMDLINE = {"streamer": "101 /home/pi/venv/bin/python -m a_edge.edge_main --source camera --mode raw "
                        "--bind tcp://0.0.0.0:5555",
            "bridge": "202 python3 -m b_edge.bridge_main --pi-stream tcp://10.0.0.2:5555",
            "bpu_server": "203 /root/edge_trio/b_edge/bpu_server/bpu_server --core 0"}
_PORTS = {"pi": "5555 5556", "x3": "5557 5558"}


def settings(**drop):
    """A ``setting`` over SETTINGS; the keys in `drop` are not set."""
    def read(name, default=None):
        return None if name in drop else SETTINGS.get(name, default)
    return read


@pytest.fixture(autouse=True)
def no_real_boards(monkeypatch):
    """Every test: the real runner must not be reached, and nothing reads config.local.json."""
    def forbidden(*args, **kwargs):
        raise AssertionError("a test must not reach a real board")

    monkeypatch.setattr(power_module, "run_ssh", forbidden)
    monkeypatch.setattr(power_module, "_default_setting", settings())
    monkeypatch.setattr(power_module, "time", SimpleNamespace(sleep=lambda s: None, monotonic=time.monotonic))


@pytest.fixture()
def tmpdir():
    # tempfile instead of pytest's tmp_path: the default basetemp is not writable on this machine
    with tempfile.TemporaryDirectory() as d:
        yield Path(d)


# ------------------------------------------------------------------ fakes --

class FakeBoards:
    """Stands in for ssh: holds what runs on each board and answers the scripts the way
    the board would.  Failure modes are switched on per board name."""

    def __init__(self):
        self.calls = []                       # (board name, script), in order
        self.running = {"pi": [], "x3": []}   # the project's processes: streamer / bridge / bpu_server
        self.fail_start = set()               # the program dies at once: FAILED and a log line
        self.stubborn = set()                 # processes that survive SIGKILL
        self.unreachable = set()              # every call fails to connect
        self.hang_on_start = set()            # the start call never comes back; the program is up ...
        self.hang_dead = set()                # ... unless its name is here too: nothing came up
        self.no_bpu_server = False            # X3: the binary is missing

    def __call__(self, board, cmd, timeout=None):
        self.calls.append((board.name, cmd))
        if board.name in self.unreachable:
            return SshResult(255, "", CONNECT_ERROR.format(host=board.host))
        if "setsid nohup" in cmd:
            return self._start(board)
        if cmd.startswith("pkill"):
            return self._stop(board)
        if "| sed 's/^/proc /'" in cmd:
            return self._state(board)
        raise AssertionError(f"unknown script for {board.name}: {cmd[:80]!r}")

    def _start(self, board):
        key = "streamer" if board.name == "pi" else "bridge"
        if board.name in self.hang_on_start:
            if board.name not in self.hang_dead:
                self.running[board.name].append(key)
            return SshResult(None, "", "", True)
        if board.name in self.fail_start:
            return SshResult(0, f"{key}=FAILED\n[edge] camera busy\n", "")
        if board.name == "x3" and self.no_bpu_server:
            return SshResult(0, "bridge=FAILED\nb_edge/bpu_server/bpu_server is not built: run scripts/deploy_x3.sh\n", "")
        self.running[board.name].append(key)
        if board.name == "x3":
            self.running["x3"] += ["bpu_server", "bpu_server"]
        return SshResult(0, f"{key}=RUNNING\n[log] up\n", "")

    def _stop(self, board):
        name = board.name
        self.running[name] = [p for p in self.running[name] if p in self.stubborn]
        if name == "x3":
            bridge = "STILL" if "bridge" in self.running["x3"] else "STOPPED"
            bpu = "STILL" if "bpu_server" in self.running["x3"] else "NONE"
            return SshResult(0, f"bridge={bridge}\nbpu_server={bpu}\nports={_PORTS['x3'] if bridge == 'STILL' else ''}\n", "")
        streamer = "STILL" if "streamer" in self.running["pi"] else "STOPPED"
        return SshResult(0, f"streamer={streamer}\nports={_PORTS['pi'] if streamer == 'STILL' else ''}\n", "")

    def _state(self, board):
        running = self.running[board.name]
        lines = [f"proc {_CMDLINE[p]}" for p in running]
        holder = "bridge" if board.name == "x3" else "streamer"        # the process that holds the ports
        return SshResult(0, "\n".join(lines + [f"ports={_PORTS[board.name] if holder in running else ''}"]) + "\n", "")

    def kinds(self, board=None):
        """Per call so far: (board, "stop" | "start" | "state"), `board` only when given."""
        out = []
        for name, cmd in self.calls:
            if board is not None and name != board:
                continue
            out.append((name, "start" if "setsid nohup" in cmd else "stop" if cmd.startswith("pkill") else "state"))
        return out


class Counting:
    def __init__(self):
        self.n, self.pipes = 0, []

    def __call__(self):
        self.n += 1
        pipe = Pipeline()
        self.pipes.append(pipe)
        return pipe


class FakeControl:
    """ControlClient-shaped: ``status()`` gives `answers` in order, the last one for ever."""

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = 0

    def status(self, timeout_s=None):
        self.calls += 1
        answer = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        if isinstance(answer, Exception):
            raise answer
        return answer

    def ping(self, timeout_s=None):                        # the pipeline's clock probe: no answer
        raise TimeoutError("no reply")


def status_reply(**over):
    """B's golden status reply (tests/fixtures) with `over` applied at dotted paths."""
    line = (Path(__file__).parent / "fixtures" / "ctrl_replies_golden.jsonl").read_text(encoding="utf-8").splitlines()[1]
    d = json.loads(line)
    for path, value in over.items():
        node = d
        *parents, key = path.split(".")
        for p in parents:
            node = node[p]
        node[key] = value
    return P.decode_ctrl_reply(json.dumps(d).encode("utf-8"), "status").status


GOOD = status_reply()


class System:
    """A PowerManager over the fakes."""

    def __init__(self, monkeypatch, boards=None, control=None, make=None, setting=None, **kw):
        self.boards = boards if boards is not None else FakeBoards()
        self.control = control if control is not None else FakeControl(GOOD)
        self.make = make if make is not None else Counting()
        monkeypatch.setattr(pipeline_module, "ControlClient", lambda *args, **kwargs: self.control)
        self.pm = PowerManager(self.make, RECORDS, CONTROL, setting=setting if setting is not None else settings(),
                               runner=self.boards, **kw)

    def on(self):
        return self.pm.on()


# ------------------------------------------------------------------ config --

@pytest.mark.parametrize("key", ["pi_user", "pi_key", "pi_python", "pi_stream", "x3_host", "x3_key"])
def test_a_missing_key_is_reported_before_any_board_is_contacted(key):
    boards, make = FakeBoards(), Counting()
    pm = PowerManager(make, RECORDS, CONTROL, setting=settings(**{key: None}), runner=boards)
    r = pm.on()
    assert r["power"] == "off" and r["busy"] is False
    assert r["detail"].startswith("开机失败：" + NOT_CONFIGURED.format(keys=key))
    assert boards.calls == [] and make.n == 0


def test_the_factory_and_the_endpoints_are_checked_before_the_boards_are_touched():
    boards, make = FakeBoards(), Counting()
    r = PowerManager(None, RECORDS, CONTROL, setting=settings(), runner=boards).on()
    assert r["power"] == "off" and "构造函数" in r["detail"]
    r = PowerManager(make, None, CONTROL, setting=settings(), runner=boards).on()
    assert r["power"] == "off" and "b_records 和 b_control" in r["detail"]
    r = PowerManager(make, RECORDS, None, setting=settings(), runner=boards).on()
    assert r["power"] == "off" and "b_records 和 b_control" in r["detail"]
    assert boards.calls == [] and make.n == 0


def test_boards_from_config_reads_the_keys_and_defaults_the_directories():
    boards = Boards.from_config(settings())
    assert (boards.pi.target, boards.pi.directory, boards.x3.target, boards.x3.directory) == (
        "pi@10.0.0.2", "edge_trio", "root@10.0.0.3", "/root/edge_trio")
    assert boards.pi_python == "/home/pi/venv/bin/python" and boards.pi_stream == "tcp://10.0.0.2:5555"
    assert boards.missing == ()
    half = Boards.from_config(settings(pi_stream=None))           # a board that can be reached can still be stopped
    assert half.pi is not None and half.x3 is not None and half.missing == ("pi_stream",)
    bare = Boards.from_config(lambda name, default=None: {"pi_user": "pi", "pi_host": "h", "pi_key": "k"}.get(name))
    assert bare.pi.directory == "edge_trio" and bare.x3 is None
    assert bare.missing == ("pi_python", "pi_stream", "x3_user", "x3_host", "x3_key")


# --------------------------------------------------------------------- on --

def test_on_clears_each_board_in_its_own_call_then_starts_a_then_b_and_waits_for_b(monkeypatch):
    sys = System(monkeypatch)
    sys.boards.running["pi"].append("streamer")               # a leftover of an earlier run
    r = sys.on()
    assert r["power"] == "on" and r["busy"] is False and "已开机" in r["detail"]
    assert sys.boards.kinds() == [("x3", "stop"), ("pi", "stop"), ("pi", "start"), ("x3", "start")]
    assert sys.control.calls == 1 and sys.make.n == 1
    pipe = sys.pm.pipeline()
    assert isinstance(pipe, Pipeline) and pipe.running is True
    assert sys.boards.running == {"pi": ["streamer"], "x3": ["bridge", "bpu_server", "bpu_server"]}
    r = sys.pm.on()                                            # already on: nothing is started twice
    assert r["power"] == "on" and r["detail"] == "已经在运行" and sys.pm.pipeline() is pipe
    assert len(sys.boards.calls) == 4 and sys.make.n == 1


def test_the_start_and_stop_scripts_say_what_the_design_asks():
    def words(*ws):
        return " ".join(shlex.quote(w) for w in ws)

    a = start_a_script("edge_trio", "/home/pi/venv/bin/python")
    b = start_b_script("/root/edge_trio", "tcp://10.0.0.2:5555")
    # A: raw mode from the camera, bound on every interface (design 0, 3.1), every other frame since
    # 2026-12-23 (design 4.1: B's target_fps of 15 uses half of the camera's 30 a second); B: the bridge
    # with A's address
    assert words("/home/pi/venv/bin/python", "-m", "a_edge.edge_main", "--source", "camera", "--mode", "raw",
                 "--bind", "tcp://0.0.0.0:5555", "--sample-every", "2") in a
    assert a.count("--sample-every") == 1
    assert words("python3", "-m", "b_edge.bridge_main", "--pi-stream", "tcp://10.0.0.2:5555") in b
    assert '"$HOME/edge_trio"' in a and "/root/edge_trio" in b               # pi_dir is relative to the home directory
    assert "setsid nohup sh -c" in a and "2>&1 < /dev/null &" in a and "edge.log" in a   # detached, output in a log
    assert "[ -x " in b and "b_edge/bpu_server/bpu_server" in b               # design 4.3: the binary is checked first
    assert "bridge.log" in b and "bridge.pid" in b
    # extra arguments go in as words of their own; --sample-every replaces A's default instead of doubling it
    assert words("--throttle-tol", "0.007") in start_b_script("/r", "tcp://h:5555", ["--throttle-tol", "0.007"])
    assert words("--width", "1280") in start_a_script("/r", "/x/python", ["--width", "1280"])
    every_one = start_a_script("/r", "/x/python", ["--sample-every", "1"])
    assert words("--sample-every", "1") in every_one and every_one.count("--sample-every") == 1
    # A's streamer is found again through the [.] pattern, never through the plain text (board-notes.md 1.6)
    stop_a, stop_b = stop_a_script("edge_trio"), stop_b_script("/root/edge_trio")
    assert f"pkill -f '{A_PATTERN}'" in stop_a and f"pkill -9 -f '{A_PATTERN}'" in stop_a and "a_edge.edge_main" not in stop_a
    assert f"pkill -f '{B_PATTERN}'" in stop_b and f"pkill -9 -f '{B_PATTERN}'" in stop_b and "b_edge.bridge_main" not in stop_b
    assert f"pkill -x {BPU_SERVER}" in stop_b and BPU_SERVER not in stop_a     # the servers by exact name, B only
    assert "5555|5556" in stop_a and "5555|5556" in state_a_script("x") and "5557|5558" in stop_b
    # the kill and the start are different scripts: the start's text holds what the kill looks for
    assert "pkill" not in a and "pkill" not in b and "setsid" not in stop_a and "setsid" not in stop_b


@pytest.mark.skipif(shutil.which("bash") is None, reason="needs bash to parse the scripts")
@pytest.mark.parametrize("script", [
    stop_a_script("edge_trio"), stop_b_script("/root/edge_trio"), state_a_script("edge_trio"), state_b_script("x"),
    start_a_script("edge_trio", "/home/pi/venv/bin/python"), start_b_script("/root/edge_trio", "tcp://10.0.0.2:5555"),
    start_a_script("my dir's", "/x/py thon", ["--width", "1280"]),
    start_b_script("/root/edge trio", "tcp://h:5555", ["--throttle-tol", "0.007"]),
], ids=lambda s: s.splitlines()[0][:40])
def test_the_remote_scripts_are_valid_sh(script):
    """bash -n over each script, also with a space and a quote in the configured values."""
    r = subprocess.run([shutil.which("bash"), "-n"], input=script.encode("utf-8"), capture_output=True, timeout=20)
    assert r.returncode == 0, r.stderr.decode("utf-8", "replace")


def test_status_wait_requires_running_a_reachable_fresh_a_frame_and_room2_frames(monkeypatch):
    """B is polled until its status lacks nothing; each lack alone keeps the system from
    coming on, and then nothing is left running."""
    assert status_missing(GOOD) is None
    control = FakeControl(TimeoutError("no reply"), status_reply(a_reachable=False),
                          status_reply(**{"rooms.room2.fps": 0.0}), GOOD)
    boards = FakeBoards()
    sys = System(monkeypatch, boards=boards, control=control)
    assert sys.on()["power"] == "on" and control.calls == 4 and sys.pm.pipeline() is not None
    assert sys.pm.off()["detail"] == "已关机"                                # four polls: three lacked something, the fourth not
    for answer, fragment in ((TimeoutError("no reply"), "控制信道没有应答"), (status_reply(a_reachable=False), "ping 不通"),
                             (status_reply(**{"rooms.room1.a_last_frame_age_s": None}), "还没有收到 A 的帧"),
                             (status_reply(**{"rooms.room1.a_last_frame_age_s": 4.0}), "4.0 秒前"),
                             (status_reply(**{"rooms.room2.fps": 0.0}), "room2"),
                             (status_reply(running=False), "没有在运行")):
        boards = FakeBoards()
        sys = System(monkeypatch, boards=boards, control=FakeControl(answer), startup_timeout_s=1.0)
        r = sys.on()
        assert r["power"] == "off" and fragment in r["detail"] and "等了 1 秒" in r["detail"], r["detail"]
        assert sys.make.n == 0 and sys.pm.pipeline() is None
        assert boards.kinds() == [("x3", "stop"), ("pi", "stop"), ("pi", "start"), ("x3", "start"), ("x3", "stop"), ("pi", "stop")]
        assert boards.running == {"pi": [], "x3": []} and "都停掉了" in r["detail"]


def test_a_streamer_that_dies_at_once_stops_everything_and_shows_the_log(monkeypatch):
    boards = FakeBoards()
    boards.fail_start.add("pi")
    sys = System(monkeypatch, boards=boards)
    r = sys.on()
    assert r["power"] == "off" and "A 的推流（树莓派）没有起来" in r["detail"] and "[edge] camera busy" in r["detail"]
    assert boards.kinds() == [("x3", "stop"), ("pi", "stop"), ("pi", "start"), ("x3", "stop"), ("pi", "stop")]
    assert sys.control.calls == 0 and sys.make.n == 0                 # B is never started


def test_b_without_the_bpu_server_binary_is_not_started(monkeypatch):
    boards = FakeBoards()
    boards.no_bpu_server = True
    sys = System(monkeypatch, boards=boards)
    r = sys.on()
    assert r["power"] == "off" and "B 的桥接程序（X3）没有起来" in r["detail"] and "is not built" in r["detail"]
    assert "deploy_x3.sh" in r["detail"] and sys.control.calls == 0
    assert boards.running == {"pi": [], "x3": []} and sys.make.n == 0


def test_a_start_ssh_that_hangs_is_judged_by_what_runs_on_the_board(monkeypatch):
    boards = FakeBoards()
    boards.hang_on_start.add("pi")
    sys = System(monkeypatch, boards=boards)
    r = sys.on()
    assert r["power"] == "on"                                             # the streamer is up; the hang is no verdict
    assert boards.kinds() == [("x3", "stop"), ("pi", "stop"), ("pi", "start"), ("pi", "state"), ("x3", "start")]


def test_a_start_ssh_that_hangs_and_nothing_runs_is_a_failure(monkeypatch):
    boards = FakeBoards()
    boards.hang_on_start.add("x3")
    boards.hang_dead.add("x3")                                             # the call hung and nothing came up
    sys = System(monkeypatch, boards=boards)
    r = sys.on()
    assert r["power"] == "off" and "B 的桥接程序（X3）没有起来" in r["detail"] and "ssh 30 秒内没有回来" in r["detail"]
    assert boards.kinds()[-2:] == [("x3", "stop"), ("pi", "stop")] and boards.running == {"pi": [], "x3": []}


def test_a_leftover_that_survives_the_kill_stops_the_start(monkeypatch):
    boards = FakeBoards()
    boards.running["x3"].append("bridge")
    boards.stubborn.add("bridge")
    sys = System(monkeypatch, boards=boards)
    r = sys.on()
    assert r["power"] == "off" and "板子没有清理干净" in r["detail"] and "X3 上 bridge 还在运行" in r["detail"]
    assert boards.kinds() == [("x3", "stop"), ("pi", "stop")] and sys.make.n == 0    # nothing was started next to it


def test_a_connection_that_never_opens_is_tried_again_and_then_fails_cleanly(monkeypatch):
    boards = FakeBoards()
    boards.unreachable.add("x3")
    sys = System(monkeypatch, boards=boards)
    r = sys.on()
    assert r["power"] == "off" and "板子没有清理干净" in r["detail"] and "Connection timed out" in r["detail"]
    assert boards.kinds("x3") == [("x3", "stop")] * power_module.SSH_ATTEMPTS   # tried SSH_ATTEMPTS times, then given up
    assert boards.kinds("pi") == [("pi", "stop")] and boards.running == {"pi": [], "x3": []}


def test_a_connection_that_opens_on_the_second_try_costs_one_call(monkeypatch):
    boards = FakeBoards()
    real = boards.__call__
    x3_calls = []

    def flaky(board, cmd, timeout=None):
        if board.name == "x3" and not x3_calls:
            x3_calls.append(cmd)
            boards.calls.append(("x3", cmd))
            return SshResult(255, "", CONNECT_ERROR.format(host=board.host))
        return real(board, cmd, timeout)

    sys = System(monkeypatch)
    sys.pm._runner = flaky
    r = sys.on()
    assert r["power"] == "on" and x3_calls and "pkill" in x3_calls[0]
    assert [k for n, k in boards.kinds() if n == "x3"] == ["stop", "stop", "start"]


def test_a_script_that_ran_is_not_run_twice():
    assert connect_failure(SshResult(255, "", "ssh: connect to host h port 22: Connection timed out"))
    assert connect_failure(SshResult(255, "", "ssh: Could not resolve hostname h: Name or service not known"))
    assert not connect_failure(SshResult(255, "streamer=FAILED\n", "kex_exchange_identification: Connection closed"))
    assert not connect_failure(SshResult(None, "", "", True))                 # a hang is not a connect failure
    assert not connect_failure(SshResult(1, "", "some other failure"))



def test_the_wait_for_b_is_60_s_and_logs_what_is_missing_every_10_s(monkeypatch, caplog):
    """The router moved the X3 between cells on 2026-12-22 and B needed a while; the window
    is 60 s, and what is still missing is logged every 10 s of it."""
    assert power_module.STARTUP_TIMEOUT_S == 60.0 and power_module.WAIT_PROGRESS_S == 10.0
    assert PowerManager(Counting(), RECORDS, CONTROL, setting=settings(), runner=FakeBoards()).startup_timeout_s == 60.0
    clock = {"t": 0.0}

    def tick():
        clock["t"] += 5.0
        return clock["t"]

    monkeypatch.setattr(power_module, "time", SimpleNamespace(sleep=lambda s: None, monotonic=tick))
    sys = System(monkeypatch, control=FakeControl(status_reply(a_reachable=False)))
    with caplog.at_level(logging.INFO, logger="pc.power"):
        r = sys.on()
    assert "ping 不通" in r["detail"] and "等了 60 秒" in r["detail"]
    progress = [rec.getMessage() for rec in caplog.records if "还在等 B 就绪" in rec.getMessage()]
    assert [m.split("（")[1].split(" 秒")[0] for m in progress] == ["10", "20", "30", "40", "50"]
    assert all("B ping 不通 A 的控制信道" in m for m in progress)

# --------------------------------------------------------------------- off --

def test_off_stops_b_then_a_and_the_detail_is_plain_when_both_are_clean(monkeypatch):
    sys = System(monkeypatch)
    sys.on()
    sys.boards.calls.clear()
    r = sys.pm.off()
    assert r["power"] == "off" and r["detail"] == "已关机" and r["busy"] is False
    assert sys.boards.kinds() == [("x3", "stop"), ("pi", "stop")] and sys.boards.running == {"pi": [], "x3": []}
    assert sys.pm.pipeline() is None and sys.make.pipes[0].running is False


def test_off_reports_what_survives_the_kill_and_what_it_cannot_reach(monkeypatch):
    sys = System(monkeypatch)
    sys.on()
    sys.boards.stubborn.add("bridge")
    r = sys.pm.off()
    assert r["power"] == "off" and "X3 上 bridge 还在运行" in r["detail"] and "X3 的端口 5557,5558 还被占着" in r["detail"]
    sys.boards.unreachable.add("pi")
    r = sys.pm.off()
    assert "树莓派 的 ssh 没有成功" in r["detail"] and "Connection timed out" in r["detail"]


def test_off_still_stops_the_boards_while_the_system_is_off(monkeypatch):
    """The safety net scripts/stop_system.bat relies on: no pipeline here, leftovers there."""
    boards = FakeBoards()
    boards.running = {"pi": ["streamer"], "x3": ["bridge", "bpu_server"]}
    sys = System(monkeypatch, boards=boards)
    r = sys.pm.off()
    assert r["power"] == "off" and r["detail"] == "已关机" and boards.running == {"pi": [], "x3": []}
    assert boards.kinds() == [("x3", "stop"), ("pi", "stop")]


def test_board_state_lists_what_runs_on_each_board(monkeypatch):
    boards = FakeBoards()
    boards.running = {"pi": ["streamer"], "x3": ["bpu_server"]}
    sys = System(monkeypatch, boards=boards)
    st = sys.pm.board_state()
    assert st["pi"] == {"reachable": True, "processes": [_CMDLINE["streamer"]], "ports": ["5555", "5556"],
                        "error": None, "clean": False}
    assert st["x3"]["processes"] == [_CMDLINE["bpu_server"]] and st["x3"]["ports"] == [] and st["x3"]["clean"] is False
    assert st["x3"]["reachable"] is True and st["x3"]["error"] is None
    boards.running = {"pi": [], "x3": []}
    st = sys.pm.board_state()
    assert st["pi"]["clean"] is True and st["x3"]["clean"] is True and st["x3"]["processes"] == []
    boards.unreachable.add("pi")
    st = sys.pm.board_state()
    assert st["pi"]["reachable"] is False and st["pi"]["clean"] is False and "Connection timed out" in st["pi"]["error"]
    unconfigured = {"reachable": False, "processes": [], "ports": [], "error": "未配置", "clean": False}
    st = PowerManager(setting=lambda name, default=None: None, runner=boards).board_state()
    assert st == {"pi": unconfigured, "x3": unconfigured}


# ------------------------------------------------------- bookkeeping (kept) --

def test_state_never_blocks_and_has_the_keys_the_dashboard_reads():
    pm = PowerManager(Counting(), RECORDS, CONTROL, setting=settings(), runner=FakeBoards())
    assert pm.state() == {"power": "off", "busy": False, "detail": "未开机", "records": RECORDS, "control": CONTROL}
    for _ in range(50):
        st = pm.state()
    assert {"power", "busy", "detail"} <= set(st) and pm.pipeline() is None


def test_a_crash_inside_on_leaves_nothing_running_and_says_what(monkeypatch):
    def broken_factory():
        raise OSError("history.db is locked")

    boards = FakeBoards()
    sys = System(monkeypatch, boards=boards, make=broken_factory)
    r = sys.on()
    assert r["power"] == "off" and r["busy"] is False and "OSError: history.db is locked" in r["detail"]
    assert boards.kinds()[-2:] == [("x3", "stop"), ("pi", "stop")] and boards.running == {"pi": [], "x3": []}


def test_a_pipeline_that_dies_at_start_is_closed_and_the_boards_stopped(monkeypatch):
    pipe = Pipeline()
    real_start = pipe.start

    def start(endpoint, control=None, topics=None):
        real_start(endpoint, control)
        raise RuntimeError("subscriber died")

    pipe.start = start
    boards = FakeBoards()
    sys = System(monkeypatch, boards=boards, make=lambda: pipe)
    r = sys.on()
    assert r["power"] == "off" and "subscriber died" in r["detail"] and pipe.running is False and sys.pm.pipeline() is None
    assert boards.running == {"pi": [], "x3": []}


def test_on_and_off_serialise(monkeypatch):
    sys = System(monkeypatch)
    gate, inside = threading.Event(), threading.Event()

    def slow():
        inside.set()
        gate.wait(5.0)
        return "A 的推流（树莓派）没有起来：[edge] camera busy"

    sys.pm._start_boards = slow
    t = threading.Thread(target=sys.pm.on)
    t.start()
    assert inside.wait(2.0)
    assert sys.pm.state()["busy"] is True and sys.pm.state()["detail"] == "正在开机…"
    t2 = threading.Thread(target=sys.pm.off)                     # waits for on() to finish
    t2.start()
    time.sleep(0.05)
    assert t2.is_alive() and sys.pm.state()["busy"] is True
    gate.set()
    t.join(5.0)
    t2.join(5.0)
    assert sys.pm.state()["busy"] is False and sys.pm.state()["power"] == "off"


def test_off_closes_the_pipeline_with_its_history(tmpdir, monkeypatch):
    store = HistoryStore(tmpdir / "h.db")
    sys = System(monkeypatch, make=lambda: Pipeline(history=store))
    sys.on()
    pipe = sys.pm.pipeline()
    sys.pm.off()
    assert pipe.running is False and sys.pm.pipeline() is None
    store.close()


# ------------------------------------------------------------ the helpers --

def test_the_small_helpers():
    assert key_values("streamer=STOPPED\nports=5555 5556\nsome log line\n") == {"streamer": "STOPPED", "ports": "5555 5556"}
    assert log_tail("streamer=FAILED\n[edge] camera busy\n\nstreamer=FAILED\n", "streamer") == "[edge] camera busy"
    assert log_tail("streamer=RUNNING\n[log] up\n", "streamer") == "[log] up"
    assert parse_state("proc 12 python -m x\nports=\nproc 13 y\n") == {"processes": ["12 python -m x", "13 y"], "ports": []}
    assert parse_state("proc 1 x\nports=5557 5558\n") == {"processes": ["1 x"], "ports": ["5557", "5558"]}
    assert q_dir("edge_trio") == '"$HOME/edge_trio"' and q_dir("/root/x") == "/root/x"
    assert q_dir("/root/x y") == shlex.quote("/root/x y") and q_dir("a b") == '"$HOME/a b"'
    assert q_dir('d$e') == '"$HOME/d\\$e"'                                  # $ in a name stays literal


def test_ssh_error_text():
    assert SshResult(None, "", "", True).error.startswith("ssh")
    assert SshResult(255, "", CONNECT_ERROR.format(host="h")).error.endswith("Connection timed out")
    assert SshResult(None, "", "FileNotFoundError: ssh").error == "FileNotFoundError: ssh"
    assert SshResult(0, "x", "").ok and not SshResult(1, "x", "").ok and not SshResult(0, "x", "", True).ok


# -------------------------------------------------------------------- CLI --

def json_docs(text):
    """The JSON documents ``main`` printed, one after the other."""
    dec, docs, i = json.JSONDecoder(), [], 0
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            break
        obj, i = dec.raw_decode(text, i)
        docs.append(obj)
    return docs


def test_the_command_line_status_on_off(tmpdir, monkeypatch, capsys):
    """``python -m pc.power status | on | off``: the dashboard's own wiring, a JSON
    answer, the store closed afterwards; ``status`` says what runs on each board -- a
    fresh process has no pipeline of its own, so its flags alone said "off" while the
    boards were on (review 2026-12-23); on() cannot reach a board that is not
    configured, and nothing is read from this machine's config.local.json."""
    monkeypatch.setenv("EDGE_DB", str(tmpdir / "cli.db"))
    monkeypatch.setenv("EDGE_BACKGROUNDS", str(tmpdir / "bg"))
    monkeypatch.setattr("pc.app.setting", lambda name, default=None: {"b_records": RECORDS, "b_control": CONTROL}.get(name))
    assert power_module.main(["status"]) == 0
    st = json.loads(capsys.readouterr().out)
    unconfigured = {"reachable": False, "processes": [], "ports": [], "error": "未配置", "clean": False}
    assert st["power"] == "off" and st["records"] == RECORDS and st["boards"] == {"pi": unconfigured, "x3": unconfigured}
    assert power_module.main(["on"]) == 1
    on = json.loads(capsys.readouterr().out)
    assert on["power"] == "off" and on["detail"].startswith("开机失败：" + NOT_CONFIGURED.format(keys="pi_user, pi_host, pi_key, "
                                                                                                   "pi_python, pi_stream, x3_user, "
                                                                                                   "x3_host, x3_key"))
    assert power_module.main(["off"]) == 0
    off = json.loads(capsys.readouterr().out)
    assert off["power"] == "off" and "没有配置，没法去停" in off["detail"]          # nothing configured: nothing to stop either
    assert (tmpdir / "cli.db").exists()
    for bad in (["reboot"], ["status", "--boards"], ["off", "--duration", "1"], ["on", "--duration", "x"]):
        with pytest.raises(SystemExit):                      # argparse refuses anything else
            power_module.main(bad)


def test_the_command_line_on_stays_at_the_helm_then_powers_off(tmpdir, monkeypatch, capsys):
    """Review 2026-12-23: ``on`` returned at once with its pipeline still running in a
    process that then exited -- the history was closed under it (the session never
    written) and the boards were left on.  Now ``on`` stays with the system (here for
    --duration 1 s) and powers off before it returns: the record that arrived is in the
    history, the pipeline is closed, the store after it, both boards stopped."""
    import synth_obs as so
    monkeypatch.setenv("EDGE_DB", str(tmpdir / "cli.db"))
    monkeypatch.setenv("EDGE_BACKGROUNDS", str(tmpdir / "bg"))
    boards, control, made = FakeBoards(), FakeControl(GOOD), []

    class Recording(Pipeline):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            made.append(self)

    def settings_all(name, default=None):
        return {**SETTINGS, "b_records": RECORDS, "b_control": CONTROL}.get(name)

    monkeypatch.setattr("pc.app.setting", settings_all)
    monkeypatch.setattr("pc.app.Pipeline", Recording)
    monkeypatch.setattr(power_module, "run_ssh", boards)
    monkeypatch.setattr(pipeline_module, "ControlClient", lambda *args, **kwargs: control)

    def feed_one():                                          # one record while the system runs
        for _ in range(200):
            if made:
                break
            time.sleep(0.02)
        if made:
            time.sleep(0.2)
            made[0].feed_record(so.make_obs("room1", 1, time.time(), []))

    threading.Thread(target=feed_one, daemon=True).start()
    t0 = time.monotonic()
    assert power_module.main(["on", "--duration", "1"]) == 0
    assert time.monotonic() - t0 >= 1.0                                     # it stayed for the duration
    on, end = json_docs(capsys.readouterr().out)
    assert on["power"] == "on" and end["power"] == "on" and end["ran_until"] == "duration"
    assert end["off"]["power"] == "off" and end["off"]["detail"] == "已关机"
    assert boards.kinds() == [("x3", "stop"), ("pi", "stop"), ("pi", "start"), ("x3", "start"), ("x3", "stop"), ("pi", "stop")]
    (pipe,) = made
    assert pipe.running is False                                            # closed by the off, before the store
    assert pipe._threads == [] and pipe._sub_thread is None                    # its threads are gone
    store = HistoryStore(tmpdir / "cli.db")
    try:
        rows = store.sessions()
        assert len(rows) == 1 and rows[0]["ended_at"] is not None and rows[0]["session_b"] == so.SESSION
    finally:
        store.close()
    assert power_module.main(["status"]) == 0
    st = json.loads(capsys.readouterr().out)
    assert st["power"] == "off" and st["boards"]["pi"]["clean"] and st["boards"]["x3"]["clean"]


class BrokenWait:
    """A threading.Event whose wait() is Ctrl+C."""

    def __init__(self, *args, **kwargs):
        pass

    def wait(self, timeout=None):
        raise KeyboardInterrupt

    def set(self):
        pass


def test_hold_ends_on_a_signal_and_gives_the_handlers_back(tmpdir, monkeypatch):
    """``hold`` ends on a signal, on --duration, on Ctrl+C, when the pipeline dies or is gone,
    and gives the signal handlers back each time."""
    import signal
    sigs = [sig for name in ("SIGTERM", "SIGINT", "SIGHUP") if (sig := getattr(signal, name, None)) is not None]
    before = {s: signal.getsignal(s) for s in sigs}
    threading.Timer(0.3, signal.raise_signal, args=(signal.SIGTERM,)).start()   # os.kill would end the process on Windows
    pm = PowerManager(Counting(), RECORDS, CONTROL, setting=settings(), runner=FakeBoards())
    pm._pipe = SimpleNamespace(error=None)                                # a pipeline that is alive
    t0 = time.monotonic()
    assert power_module.hold(pm) == "signal" and time.monotonic() - t0 < 3.0
    assert power_module.hold(pm, 0.1) == "duration"                       # --duration: back by itself
    pm._pipe.error = RuntimeError("subscriber died")
    assert power_module.hold(pm).startswith("pipeline died: RuntimeError")
    pm._pipe = None
    assert power_module.hold(pm) == "pipeline gone"
    pm._pipe = SimpleNamespace(error=None)
    fake_threading = SimpleNamespace(Event=BrokenWait, Lock=threading.Lock)   # every wait() is Ctrl+C
    with monkeypatch.context() as m:
        m.setattr(power_module, "threading", fake_threading)
        assert power_module.hold(pm) == "interrupted"                     # Ctrl+C: an orderly end, not a traceback
    assert {s: signal.getsignal(s) for s in before} == before              # the handlers are back
