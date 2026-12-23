"""Power: one call starts or stops the whole system -- A's stream, B's bridge, the PC pipeline.

docs/design.md 5.1 (``pc/power.py``: "通过 SSH 启停 A 的推流和 B 的桥接程序", the
previous version's ``server/power.py`` is the reference), section 0 (the
acceptance: both rooms have records after a power-on and nothing is left
running on either board after a power-off) and section 10 (the boards'
addresses, users and keys live in config.local.json, never in the repo).

The contract (what ``pc/app.py`` calls)
---------------------------------------
    PowerManager(make_pipeline, records, control)
        make_pipeline  () -> Pipeline   a fresh pipeline, NOT started, with the history attached
        records        B's records endpoint (``b_records``), what the pipeline subscribes to
        control        B's control endpoint (``b_control``): the start-up check; required
    .on()        -> dict   A's stream, B's bridge, then the PC pipeline
    .off()       -> dict   the PC pipeline (it writes the history), then B, then A
    .state()     -> dict   {"power": "on" | "off", "busy": bool, "detail": str, ...}; local
                            flags only -- the dashboard reads it ten times a second, so it
                            must not touch the network
    .pipeline()  -> Pipeline | None   the running pipeline the dashboard reads; None while off
    .board_state() -> dict  what runs on each board right now (one ssh call each): for scripts
                            and the command line, never for the dashboard

Rules:
* ``on()`` and ``off()`` block for seconds (SSH): the app runs them in a thread.
* They serialise themselves; a second call waits for the first.
* An expected failure (a board not configured or unreachable, a process that
  does not come up) is not an exception: the result says ``power: off`` and
  ``detail`` says why, and nothing is left running -- on the PC or on the boards.

What on() does on the boards
----------------------------
    0. every key must be configured and the pipeline factory must be there -- checked
       before any board is contacted.
    1. Leftovers go first, one ssh call per board: a streamer or a bridge that an earlier
       run never stopped holds the ports 5555-5558 or the BPU, which are shared (design 10).
       This is its own call because the start command's text contains the very pattern
       pkill looks for (board-notes.md 1.6).
    2. A (Raspberry Pi):  cd <pi_dir> && <pi_python> -m a_edge.edge_main --source camera
                           --mode raw --bind tcp://0.0.0.0:5555 --sample-every 2
                           (design 0: raw, no gate; every other camera frame since 2026-12-23)
    3. B (RDK X3):        cd <x3_dir> && python3 -m b_edge.bridge_main --pi-stream <pi_stream>
    4. Wait (``startup_timeout_s``, 60 s; what is still missing is logged every 10 s) for
       B's ``status`` to say: running, A reachable, a frame from A has arrived, room2's
       worker has processed a frame.
    Anything wrong on the way: whatever was started is stopped again, and ``detail`` says why.

What off() does: B first (SIGTERM to the bridge, which stops its own bpu_server children;
then, by exact name, any bpu_server that outlived it), then A.  Each board is then asked
what is still running and listening, and that goes into ``detail`` when it is not nothing.

Both processes run detached from their ssh session (setsid, nohup, no stdin) with their
pid in ``edge.pid`` / ``bridge.pid`` and their output in ``edge.log`` / ``bridge.log``
under the board's project directory.

Command line:

    python -m pc.power status               # the local state and what runs on each board (ssh)
    python -m pc.power on [--duration S]    # power on and stay at the helm until Ctrl+C, SIGTERM
                                            # or S seconds: then power off (history written,
                                            # boards stopped) and exit 0
    python -m pc.power off                  # exit 0 when both boards are off
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import shlex
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass

import zmq

from common.config import setting as _default_setting

logger = logging.getLogger(__name__)

# --------------------------------------------------------------- the boards --

PI_KEYS = ("pi_user", "pi_host", "pi_key", "pi_python", "pi_stream")     # design 10; pi_dir has a default
X3_KEYS = ("x3_user", "x3_host", "x3_key")                                # design 10; x3_dir has a default
NOT_CONFIGURED = ("未配置板子：config.local.json（或同名大写环境变量）里缺 {keys}，"
                  "见 config.example.json")

# A's streamer and B's bridge, as pkill / pgrep patterns.  [.] instead of . so that the
# pattern does not match the remote shell of the ssh command that carries it: that
# shell's command line holds the text with the brackets (board-notes.md 1.6).
A_PATTERN = "a_edge[.]edge_main"
B_PATTERN = "b_edge[.]bridge_main"
BPU_SERVER = "bpu_server"                 # the bridge's children: by exact name, as bpu.py suggests
A_PORTS = "5555|5556"                     # design 3.5: A's frame PUB and control REP
B_PORTS = "5557|5558"                     # design 3.5: B's record PUB and control REP
A_START_ARGS = ("--source", "camera", "--mode", "raw", "--bind", "tcp://0.0.0.0:5555",    # design 0
                "--sample-every", "2")   # every other camera frame: 15 of 30 a second, all B's target_fps of 15
                                         # uses (design.md 4.1), so half the bytes on the A -> B hop (2026-12-23)
A_PIDFILE, A_LOG = "edge.pid", "edge.log"
B_PIDFILE, B_LOG = "bridge.pid", "bridge.log"
B_EXE = "b_edge/bpu_server/bpu_server"    # design 4.3: checked before B is started

# As scripts/deploy_x3.sh has them: BatchMode (no password prompt, fail instead),
# ConnectTimeout, and ServerAlive* because the boards are on Wi-Fi -- without them a
# dropped link leaves ssh hanging forever instead of failing (board-notes.md 1.6).
SSH_OPTS = ("-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=accept-new", "-o", "ConnectTimeout=8",
            "-o", "ServerAliveInterval=5", "-o", "ServerAliveCountMax=3", "-o", "IdentitiesOnly=yes",
            "-o", "LogLevel=ERROR")
SSH_TIMEOUT_S = 30.0          # a start command sleeps 2 s inside; a hung ssh is given up after this
SETTLE_S = 2.0                # after a start: the process is checked alive this long later
STARTUP_TIMEOUT_S = 60.0      # how long B's status may take to say everything is up (the router moved
                             # the X3 between cells on 2026-12-22 and the link took a while to clear)
WAIT_PROGRESS_S = 10.0        # while waiting: what is still missing, logged this often
A_FRAME_MAX_AGE_S = 2.0       # status.rooms.room1.a_last_frame_age_s at most this for "A's link is up"
STOP_ATTEMPTS = 20            # the stop script waits 20 x 0.25 s for a SIGTERM to work, then SIGKILL
LOG_TAIL_LINES = 12


@dataclass(frozen=True)
class Board:
    """One board's ssh target and project directory (config.local.json, design 10)."""
    name: str                 # "pi" (device A, room 1) or "x3" (device B, room 2)
    user: str
    host: str
    key: str
    directory: str

    @property
    def target(self) -> str:
        return f"{self.user}@{self.host}"


@dataclass(frozen=True)
class Boards:
    """Both boards as configured.  A board is None when its user, host or key is
    missing; ``missing`` names every key that is not set, so a half-configured
    machine can still stop what it can reach but never starts anything."""
    pi: Board | None
    x3: Board | None
    pi_python: str | None = None
    pi_stream: str | None = None
    missing: tuple = ()

    @classmethod
    def from_config(cls, setting=_default_setting) -> "Boards":
        """From ``setting(name, default)``: config.local.json under the environment."""
        def need(key):
            value = setting(key)
            return str(value).strip() if value else None

        def board(name, keys, directory):
            values = {k: need(k) for k in keys}
            if all(values.values()):
                return Board(name, values[f"{name}_user"], values[f"{name}_host"], values[f"{name}_key"], directory)
            return None

        pi = board("pi", PI_KEYS[:3], need("pi_dir") or "edge_trio")              # relative to home, or absolute
        x3 = board("x3", X3_KEYS, need("x3_dir") or "/root/edge_trio")
        missing = tuple(k for k in PI_KEYS + X3_KEYS if not need(k))
        return cls(pi, x3, need("pi_python"), need("pi_stream"), missing)


# ------------------------------------------------------------- over ssh --

@dataclass(frozen=True)
class SshResult:
    """One ssh call: the remote exit status (None when ssh itself did not finish), what it printed."""
    rc: int | None
    out: str
    err: str
    timed_out: bool = False

    @property
    def ok(self) -> bool:
        return self.rc == 0 and not self.timed_out

    @property
    def error(self) -> str:
        """Why the call did not come back cleanly, in a few words."""
        if self.timed_out:
            return f"ssh {SSH_TIMEOUT_S:.0f} 秒内没有回来"
        text = (self.err.strip() or self.out.strip())[-200:]
        return text or (f"ssh 以 {self.rc} 退出" if self.rc is not None else "ssh 没有启动")


def run_ssh(board: Board, cmd: str, timeout: float = SSH_TIMEOUT_S) -> SshResult:
    """Run the script ``cmd`` on the board: ``ssh … bash -s`` with the script on ssh's
    stdin, so no quoting happens on the way (neither this machine's nor the board's
    login shell) and the bytes arrive as written.  Never raises: a board that cannot
    be reached is an ``SshResult`` that is not ``ok``."""
    argv = [shutil.which("ssh") or "ssh", *SSH_OPTS, "-i", board.key, board.target, "bash -s"]   # PATH order, pinned
    kwargs = {}
    if os.name == "nt":
        kwargs["creationflags"] = subprocess.CREATE_NO_WINDOW      # no console flash under pythonw
    try:
        r = subprocess.run(argv, input=cmd.encode("utf-8"), capture_output=True,
                           timeout=timeout, **kwargs)
    except subprocess.TimeoutExpired as e:
        logger.warning("ssh %s: no answer within %.0f s: %s", board.target, timeout, cmd[:80])
        return SshResult(None, _text(e.stdout), _text(e.stderr), True)
    except OSError as e:                       # no ssh on this machine, a bad key path, ...
        return SshResult(None, "", f"{type(e).__name__}: {e}")
    if r.returncode != 0:
        logger.debug("ssh %s exit %s: %s", board.target, r.returncode, r.stderr.strip()[-200:])
    return SshResult(r.returncode, _text(r.stdout), _text(r.stderr))


def _text(value) -> str:
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else (value or "")


# What ssh prints when it never got a session (so the script was not run); anything else
# -- a script that ran and failed, a timeout after output -- is left alone.
_CONNECT_ERRORS = ("connect to host", "Connection timed out", "Connection refused", "timed out waiting",
                   "No route to host", "kex_exchange_identification", "Connection reset", "Error connecting",
                   "Connection closed by remote host", "Could not resolve hostname")
SSH_ATTEMPTS = 3              # connection attempts per script
SSH_RETRY_S = 1.0             # between them


def connect_failure(r: SshResult) -> bool:
    """True when ``r`` says ssh never got a session with the board (nothing printed)."""
    return not r.timed_out and not r.out.strip() and any(s in r.err for s in _CONNECT_ERRORS)


def key_values(out: str) -> dict:
    """``key=value`` lines of a script's output ({}, apart from those)."""
    values = {}
    for line in out.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and " " not in key.strip():
            values[key.strip()] = value.strip()
    return values


def log_tail(out: str, key: str) -> str:
    """What a start script printed besides its ``key=RUNNING|FAILED`` line and blank
    lines: the end of the program's log."""
    verdicts = (f"{key}=RUNNING", f"{key}=FAILED")
    lines = [ln.rstrip() for ln in out.splitlines() if ln.strip() and not ln.startswith(verdicts)]
    return " | ".join(lines[-LOG_TAIL_LINES:])[-600:]


# ------------------------------------------------------- the remote scripts --
# Plain sh, interpreted by the board's login shell.  Values from the configuration go in
# through _dq() (inside double quotes) or shlex.quote() (as a word), so a space or a
# quote in a path is harmless.  The pid file is written by the sh that is about to exec
# the program ($$), so it holds the program's own pid whether or not setsid forked.

def remote_dir(directory: str) -> str:
    """The board's directory the way the remote shell takes it: ``~/<dir>`` unless absolute."""
    directory = str(directory).strip()
    return directory if directory.startswith("/") else "~/" + directory


def q_dir(directory: str) -> str:
    """``remote_dir`` as one shell word: ``$HOME``-based unless absolute, so a space in
    the name stays inside the word."""
    path = remote_dir(directory)
    if path.startswith("~/"):
        return '"$HOME/' + _dq(path[2:]) + '"'
    return shlex.quote(path)


def _dq(text) -> str:
    """`text` for inside a double-quoted string in sh."""
    for ch in ("\\", '"', "$", "`"):
        text = text.replace(ch, "\\" + ch)
    return text


def _launch(directory: str, pidfile: str, log: str, argv) -> str:
    """Start ``argv`` in ``directory`` detached from the ssh session (setsid, nohup, no
    stdin), its output in ``log``, its pid in ``pidfile``.  Nothing from the configuration
    sits inside a quoted script: the directory and the words go in as the inner sh's
    arguments, and that sh writes its own pid ($$) just before exec replaces it with the
    program -- so the pid file holds the program's pid whether or not setsid forked."""
    inner = 'd=$1; shift; cd "$d" || exit 1; echo $$ > "$d/' + pidfile + '"; exec "$@"'
    words = " ".join(shlex.quote(str(a)) for a in argv)
    return f"setsid nohup sh -c '{inner}' sh {q_dir(directory)} {words} > {q_dir(directory)}/{log} 2>&1 < /dev/null &\n"


def _listening(ports: str) -> str:
    """``$(...)``: the project's ports somebody listens on, space separated."""
    return (f"$(ss -H -ltn 2>/dev/null | awk '{{print $4}}' | grep -E ':({ports})$' "
            f"| sed 's/.*://' | tr '\\n' ' ')")


def _wait_gone(pattern: str) -> str:
    return (f'i=0; while pgrep -f \'{pattern}\' >/dev/null && [ "$i" -lt {STOP_ATTEMPTS} ]; '
            f'do sleep 0.25; i=$((i+1)); done\n'
            f"pgrep -f '{pattern}' >/dev/null && pkill -9 -f '{pattern}' 2>/dev/null && sleep 0.5\n")


def _verdict(key: str, test: str) -> str:
    return f'echo "{key}=$({test} >/dev/null && echo STILL || echo STOPPED)"\n'


def stop_a_script(directory: str) -> str:
    """A: stop the streamer (SIGTERM, then SIGKILL) and report what is left."""
    d = q_dir(directory)
    return (f"pkill -f '{A_PATTERN}' 2>/dev/null\n"
            + _wait_gone(A_PATTERN)
            + _verdict("streamer", f"pgrep -f '{A_PATTERN}'")
            + f'echo "ports={_listening(A_PORTS)}"\n'
            f"rm -f {d}/{A_PIDFILE}\n")


def stop_b_script(directory: str) -> str:
    """B: stop the bridge (SIGTERM: it stops its own bpu_server children; then SIGKILL),
    then any bpu_server that outlived it, and report what is left."""
    d = q_dir(directory)
    return (f"pkill -f '{B_PATTERN}' 2>/dev/null\n"
            + _wait_gone(B_PATTERN)
            + f"pkill -x {BPU_SERVER} 2>/dev/null; sleep 0.3\n"
            + _verdict("bridge", f"pgrep -f '{B_PATTERN}'")
            + f'echo "bpu_server=$(pgrep -x {BPU_SERVER} >/dev/null && echo STILL || echo NONE)"\n'
            f'echo "ports={_listening(B_PORTS)}"\n'
            f"rm -f {d}/{B_PIDFILE}\n")


def state_a_script(directory: str) -> str:
    """A: list the streamer and the ports it would hold."""
    return (f"pgrep -af '{A_PATTERN}' | sed 's/^/proc /'\n"
            f'echo "ports={_listening(A_PORTS)}"\n')


def state_b_script(directory: str) -> str:
    """B: list the bridge, every bpu_server and the ports they would hold."""
    return (f"pgrep -af '{B_PATTERN}' | sed 's/^/proc /'\n"
            f"pgrep -ax {BPU_SERVER} | sed 's/^/proc /'\n"
            f'echo "ports={_listening(B_PORTS)}"\n')


def _alive(d: str, pidfile: str, key: str, log: str) -> str:
    return (f'pid=$(cat {d}/{pidfile} 2>/dev/null)\n'
            f'echo "{key}=$(kill -0 "$pid" 2>/dev/null && echo RUNNING || echo FAILED)"\n'
            f"tail -n {LOG_TAIL_LINES} {d}/{log} 2>/dev/null\n")


def start_a_script(directory: str, python: str, extra=(), settle_s: float = SETTLE_S) -> str:
    """A: start the streamer in raw mode on 0.0.0.0:5555, every other camera frame
    (A_START_ARGS), and say RUNNING / FAILED.  ``--sample-every`` in ``extra``
    replaces that default (one value on the command line, not two)."""
    d = q_dir(directory)
    start = list(A_START_ARGS)
    extra_s = [str(a) for a in extra]
    if "--sample-every" in extra_s or any(a.startswith("--sample-every=") for a in extra_s):
        at = start.index("--sample-every")
        del start[at:at + 2]
    argv = [python, "-m", "a_edge.edge_main", *start, *extra]
    return (f'[ -d {d} ] || {{ echo "streamer=FAILED"; echo "no directory {remote_dir(directory)}"; exit 1; }}\n'
            + _launch(directory, A_PIDFILE, A_LOG, argv)
            + f"sleep {settle_s}\n"
            + _alive(d, A_PIDFILE, "streamer", A_LOG))


def start_b_script(directory: str, pi_stream: str, extra=(), settle_s: float = SETTLE_S,
                   python: str = "python3") -> str:
    """B: check bpu_server is built (design 4.3), start the bridge, say RUNNING / FAILED."""
    d = q_dir(directory)
    argv = [python, "-m", "b_edge.bridge_main", "--pi-stream", pi_stream, *extra]
    return (f'[ -d {d} ] || {{ echo "bridge=FAILED"; echo "no directory {remote_dir(directory)}"; exit 1; }}\n'
            f'[ -x {d}/{B_EXE} ] || {{ echo "bridge=FAILED"; echo "{B_EXE} is not built: run scripts/deploy_x3.sh"; exit 1; }}\n'
            + _launch(directory, B_PIDFILE, B_LOG, argv)
            + f"sleep {settle_s}\n"
            + _alive(d, B_PIDFILE, "bridge", B_LOG))


def parse_state(out: str) -> dict:
    """A state script's output: ``{"processes": [...], "ports": [...]}``."""
    processes, ports = [], []
    for line in out.splitlines():
        if line.startswith("proc "):
            processes.append(line[5:].strip())
        elif line.startswith("ports="):
            ports = [p for p in line[6:].split() if p]
    return {"processes": processes, "ports": ports}


# ----------------------------------------------------------- the manager --

def status_missing(st) -> str | None:
    """What B's ``status`` reply still lacks for the system to count as up; None when
    it lacks nothing (``pc/power.py`` module docstring, step 4)."""
    if not getattr(st, "running", False):
        return "B 的 status 说它没有在运行"
    rooms = getattr(st, "rooms", {}) or {}
    room1, room2 = rooms.get("room1"), rooms.get("room2")
    age = getattr(room1, "a_last_frame_age_s", None)
    if age is None:
        return "B 还没有收到 A 的帧"
    if age > A_FRAME_MAX_AGE_S:
        return f"A 的最后一帧是 {age:.1f} 秒前到 B 的"
    if not getattr(st, "a_reachable", False):
        return "B ping 不通 A 的控制信道"
    if room2 is None or not getattr(room2, "fps", 0.0) > 0:
        return "room2 的工作线程还没有处理过帧（B 本机的相机）"
    return None


class PowerManager:
    """See the module docstring.

    ``setting`` reads the configuration (``common.config.setting`` by default);
    ``runner`` runs a command on a board (``run_ssh`` by default -- the tests
    replace it).  ``a_args`` / ``b_args`` are extra command-line arguments for
    the streamer and the bridge (none by default: the design's own settings).
    """

    def __init__(self, make_pipeline=None, records: str | None = None, control: str | None = None, *,
                 setting=None, runner=None, a_args=(), b_args=(),
                 startup_timeout_s: float = STARTUP_TIMEOUT_S) -> None:
        self._make_pipeline = make_pipeline
        self._records = records
        self._control = control
        self._setting = setting if setting is not None else _default_setting
        self._runner = runner if runner is not None else run_ssh
        self._a_args = [str(a) for a in a_args]
        self._b_args = [str(a) for a in b_args]
        self.startup_timeout_s = float(startup_timeout_s)
        self._pipe = None
        self._lock = threading.Lock()      # serialises on() and off()
        self._busy = False
        self._detail = "未开机"

    # ------------------------------------------------------------- reads --

    def pipeline(self):
        """The running pipeline, or None while the system is off."""
        return self._pipe

    def state(self) -> dict:
        """Local flags only (the dashboard polls this): never blocks, never asks a board."""
        return {"power": "on" if self._pipe is not None else "off",
                "busy": self._busy,
                "detail": self._detail,
                "records": self._records,
                "control": self._control}

    def board_state(self) -> dict:
        """What runs on each board right now, one ssh call each (not for the dashboard):
        ``{"pi": {...}, "x3": {...}}`` with ``processes`` (pid and command line), ``ports``
        (the project's ports somebody listens on), ``reachable``, ``error`` and ``clean``
        (reachable, nothing of the project running, none of its ports held)."""
        boards = Boards.from_config(self._setting)
        out = {}
        for name, board, script in (("pi", boards.pi, state_a_script), ("x3", boards.x3, state_b_script)):
            if board is None:
                out[name] = {"reachable": False, "processes": [], "ports": [], "error": "未配置", "clean": False}
                continue
            r = self._ssh(board, script(board.directory))
            state = parse_state(r.out)
            state.update(reachable=r.ok, error=None if r.ok else r.error)
            state["clean"] = r.ok and not state["processes"] and not state["ports"]
            out[name] = state
        return out

    # ------------------------------------------------------------ actions --

    def on(self) -> dict:
        """Start A's stream and B's bridge, then the PC pipeline.  Returns ``state()``:
        ``power`` is "on" only when the pipeline is running."""
        with self._lock:
            if self._pipe is not None:
                return {**self.state(), "detail": "已经在运行"}
            self._busy, self._detail = True, "正在开机…"
            pipe = None
            try:
                if self._make_pipeline is None:
                    self._detail = "开机失败：没有给电源管理提供流水线的构造函数"
                elif not self._records or not self._control:
                    self._detail = "开机失败：没有配置 b_records 和 b_control（流水线订阅的地址、B 的控制信道）"
                else:
                    problem = self._start_boards()
                    if problem:
                        self._detail = f"开机失败：{problem}"
                    else:
                        pipe = self._make_pipeline()
                        try:
                            pipe.start(self._records, self._control)
                        except Exception:
                            self._stop_pipeline(pipe)
                            pipe = None
                            raise
                        self._pipe = pipe
                        self._detail = "已开机：流水线已订阅 " + str(self._records)
            except Exception as e:             # anything unexpected: say so, leave nothing running
                logger.exception("power on failed")
                self._detail = f"开机失败：{type(e).__name__}: {e}"
                if pipe is not None:
                    self._stop_pipeline(pipe)
                self._detail += self._aborted()
            finally:
                self._busy = False
            return self.state()

    def off(self) -> dict:
        """Stop the PC pipeline (it writes the history), then B's bridge, then A's stream."""
        with self._lock:
            self._busy = True
            try:
                pipe, self._pipe = self._pipe, None
                if pipe is not None:
                    self._stop_pipeline(pipe)
                boards = self._stop_boards()
                self._detail = "已关机" + (f"（{boards}）" if boards else "")
            except Exception as e:
                logger.exception("power off failed")
                self._detail = f"关机出错：{type(e).__name__}: {e}"
            finally:
                self._busy = False
            return self.state()

    @staticmethod
    def _stop_pipeline(pipe) -> None:
        """End the pipeline's threads and write the history (``Pipeline.close``)."""
        try:
            pipe.close()
        except Exception:
            logger.exception("pipeline did not close cleanly")
            pipe.stop()

    # ---------------------------------------------------------- the boards --

    def _ssh(self, board: "Board", cmd: str) -> SshResult:
        """One script on one board through the runner.  A connection that could not be
        set up is tried again (the boards are on Wi-Fi: measured 2026-12-22, one
        ``connect to host … Connection timed out`` between two calls a second apart);
        a script that ran -- anything printed, any other exit status -- is not run twice."""
        for attempt in range(SSH_ATTEMPTS):
            try:
                r = self._runner(board, cmd)
            except Exception as e:           # the runner itself broke: the board counts as unreachable
                logger.exception("ssh %s failed", board.target)
                return SshResult(None, "", f"{type(e).__name__}: {e}")
            if r.ok or not connect_failure(r) or attempt == SSH_ATTEMPTS - 1:
                return r
            logger.warning("ssh %s: %s; trying again (%d of %d)", board.target, r.error, attempt + 2, SSH_ATTEMPTS)
            time.sleep(SSH_RETRY_S)
        return r

    def _start_boards(self) -> str | None:
        """Start A's stream and B's bridge over SSH and wait for B to be up.  None when
        both are up, else why not -- with nothing left running either way."""
        boards = Boards.from_config(self._setting)
        if boards.missing:
            return NOT_CONFIGURED.format(keys=", ".join(boards.missing))       # nothing was started
        assert boards.pi is not None and boards.x3 is not None      # a missing key is in `missing`
        pi, x3 = boards.pi, boards.x3
        left = self._stop_boards(boards)     # 1. leftovers, each board in its own ssh call
        if left:
            return f"板子没有清理干净，没有启动：{left}"
        # 2. A
        problem = self._start_one(pi, "A 的推流（树莓派）", "streamer",
                                  start_a_script(pi.directory, boards.pi_python, self._a_args))
        # 3. B
        if problem is None:
            problem = self._start_one(x3, "B 的桥接程序（X3）", "bridge",
                                      start_b_script(x3.directory, boards.pi_stream, self._b_args))
        # 4. B's status
        if problem is None:
            problem = self._wait_for_b()
        if problem is None:
            return None
        return problem + self._aborted()     # 5. whatever was started is stopped again

    def _start_one(self, board: "Board", title: str, key: str, script: str) -> str | None:
        """Run a start script; None when the process is up, else why not (with the end
        of its log).  An ssh that did not come back cleanly is not a verdict: the
        board is asked what runs there."""
        r = self._ssh(board, script)
        if f"{key}=RUNNING" in r.out:
            return None
        if not r.ok:
            state = parse_state(self._ssh(board, _state_script(board)(board.directory)).out)
            if state["processes"]:
                return None
        tail = log_tail(r.out, key)
        return f"{title}没有起来：{tail or r.error}"

    def _wait_for_b(self) -> str | None:
        """Poll B's ``status`` until it lacks nothing (``status_missing``) or
        ``startup_timeout_s`` is over; None or the last thing it lacked.  While
        waiting, what is still missing is logged every ``WAIT_PROGRESS_S``."""
        from pc.pipeline import ControlClient, ControlError       # local import: pc.app imports this module
        client = ControlClient(self._control, timeout_s=1.0)
        started = time.monotonic()
        deadline = started + self.startup_timeout_s
        next_progress = started + WAIT_PROGRESS_S
        while True:
            try:
                lacking = status_missing(client.status(1.0))
            except (TimeoutError, ControlError, zmq.ZMQError, OSError, ValueError) as e:
                lacking = f"B 的控制信道没有应答（{type(e).__name__}）"
            if lacking is None:
                return None
            now = time.monotonic()
            if now >= deadline:
                return f"{lacking}（等了 {self.startup_timeout_s:.0f} 秒）"
            if now >= next_progress:
                logger.info("还在等 B 就绪（%.0f 秒）：%s", now - started, lacking)
                next_progress = now + WAIT_PROGRESS_S
            time.sleep(0.5)

    def _aborted(self) -> str:
        """After a failed start: stop both boards; text for the detail line."""
        left = self._stop_boards()
        if left is None:
            return "（两块板子上已启动的进程都停掉了）"
        return f"（停掉已启动的进程时没有停干净：{left}）"

    def _stop_boards(self, boards: "Boards | None" = None) -> str | None:
        """Stop B's bridge, then A's stream, and ask each board what is left.  None when
        both boards are clean; else what is still running, held or unreachable."""
        boards = boards if boards is not None else Boards.from_config(self._setting)
        problems = []
        for title, board, script, wanted in (
                ("X3", boards.x3, stop_b_script, {"bridge": "STOPPED", "bpu_server": "NONE"}),
                ("树莓派", boards.pi, stop_a_script, {"streamer": "STOPPED"})):
            if board is None:
                problems.append(f"{title} 没有配置，没法去停")
                continue
            r = self._ssh(board, script(board.directory))
            if not r.ok:
                problems.append(f"{title} 的 ssh 没有成功（{r.error}）")
                continue
            got = key_values(r.out)
            for key, value in wanted.items():
                if got.get(key) != value:
                    problems.append(f"{title} 上 {key} 还在运行")
            ports = got.get("ports", "").split()
            if ports:
                problems.append(f"{title} 的端口 {','.join(ports)} 还被占着")
        return "；".join(problems) or None


def _state_script(board: "Board"):
    return state_a_script if board.name == "pi" else state_b_script


# -------------------------------------------------------------------- CLI --

def hold(power: PowerManager, duration_s: float | None = None) -> str:
    """``python -m pc.power on`` after a successful power-on: stay with the system while
    it runs -- the pipeline lives in this process (its subscriber, its control
    thread, the history it writes), so this process cannot just leave -- until
    Ctrl+C, SIGTERM, SIGHUP or ``duration_s`` seconds; returns why it ended.
    (Review 2026-12-23: ``on`` used to return at once, close the history under the
    running pipeline and leave the boards on with nobody minding them.)"""
    stop = threading.Event()

    def on_signal(signum, frame):            # noqa: ARG001 - signal handler signature
        stop.set()

    saved = {}
    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        sig = getattr(signal, name, None)
        if sig is None:
            continue
        try:
            saved[sig] = signal.signal(sig, on_signal)
        except (ValueError, OSError):        # not the main thread / not on this platform
            pass
    try:
        deadline = time.monotonic() + duration_s if duration_s else None
        reason = "signal"
        while not stop.wait(0.5):
            pipe = power.pipeline()
            if pipe is None:
                reason = "pipeline gone"
                break
            if pipe.error is not None:
                reason = f"pipeline died: {pipe.error!r}"
                logger.error("the pipeline stopped: %r", pipe.error)
                break
            if deadline is not None and time.monotonic() >= deadline:
                reason = "duration"
                break
        return reason
    except KeyboardInterrupt:
        return "interrupted"
    finally:
        for sig, handler in saved.items():
            try:
                signal.signal(sig, handler)
            except (ValueError, OSError):
                pass


def main(argv=None) -> int:
    """``python -m pc.power status | on [--duration S] | off`` with the dashboard's own
    wiring (module docstring, "Command line").  Exit 0 when the asked state was
    reached: for ``on``, when the system came on and -- after it was stopped again
    from here -- both boards are off; ``status`` always exits 0."""
    from pc.app import default_power          # local import: pc.app imports this module
    ap = argparse.ArgumentParser(description="start / stop the system from the PC")
    ap.add_argument("cmd", choices=["status", "on", "off"])
    ap.add_argument("--duration", type=float, default=None, metavar="SECONDS",
                    help="with on: run this long, then power off (default: until Ctrl+C or SIGTERM)")
    args = ap.parse_args(argv)
    if args.cmd != "on" and args.duration is not None:
        ap.error("--duration goes with on")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s %(levelname)s %(message)s")
    wiring = default_power()
    code = 1
    try:
        if args.cmd == "status":
            # a fresh process has no pipeline of its own: the boards say what is running
            result = {**wiring.power.state(), "boards": wiring.power.board_state()}
            code = 0
        elif args.cmd == "off":
            result = wiring.power.off()
            code = 0 if result.get("power") == "off" else 1
        else:
            result = wiring.power.on()
            if result.get("power") == "on":
                print(json.dumps(result, ensure_ascii=False, indent=1), flush=True)
                logger.info("system on; Ctrl+C (or SIGTERM) switches it off")
                reason = hold(wiring.power, args.duration)
                result = {**result, "ran_until": reason, "off": wiring.power.off()}
                code = 0 if result["off"].get("power") == "off" and not reason.startswith("pipeline died") else 1
            else:
                code = 1
    finally:
        wiring.history.close()                # the pipeline, if any, was closed by off() above
    print(json.dumps(result, ensure_ascii=False, indent=1))
    return code


if __name__ == "__main__":
    raise SystemExit(main())
