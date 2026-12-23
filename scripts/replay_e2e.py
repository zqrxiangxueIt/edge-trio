"""Replay a recorded clip through the whole chain, the PC standing in for A
(design.md 7: a clip of room 1 goes through ``a_edge.edge_main --source file``).

    python scripts/replay_e2e.py --clip desk_walk [--sit-min 60] [--set person.lost_s=3.0]

What runs, in this order:

  1. X3: ``b_edge.bridge_main --pi-stream <pc_stream> --no-room2``, started over ssh the
     way ``pc/power.py`` starts it (pid file, log, detached).  The board must be clean
     first -- no bridge, no ``bpu_server``, ports 5557 / 5558 free -- or nothing is
     started: what is running there is somebody else's.
  2. PC: ``scripts/record_obs.py`` (every message with its arrival time) and
     ``python -m pc.pipeline --connect <b_records> --control <b_control> --set sit.min_s=<sit-min>
     --db <out>/history.db``; this script also asks B for its ``status`` every
     ``--status-every`` seconds and files the replies.
  3. ``--settle`` seconds later (the subscribers must be connected before A publishes):
     ``python -m a_edge.edge_main --source file --video data/clips/room1/<clip>.mjpg --mode raw
     --bind tcp://0.0.0.0:<port of pc_stream> --sample-every <a-sample-every>``, paced by the capture
     timestamps in the ``.ts`` next to the clip (``a_edge/sources.py``; OpenCV's 25 fps for a raw ``.mjpg``
     would stretch a 30 fps clip by 1.2), each frame stamped (``ts_capture``) with its planned time from
     them (``--a-handout-ts``: with the time it is handed out, as every replay did until 2026-12-23).
     ``--a-sample-every`` defaults to 2, what the Raspberry Pi sends since 2026-12-23 (``pc/power.py``):
     every other frame, 15 a second, which is B's ``target_fps``; A's ``seq`` then counts the frames
     sent, so a gap of 2 between two records' ``a_seq`` means one *sent* frame was skipped.
  4. When A has handed out its last frame and the subscribers' duration is over: the
     bridge is stopped on the X3 (SIGTERM, its ``bpu_server`` children with it) and the
     board is checked clean again.

**The PC is A here, not the Raspberry Pi**: ``a_proc_ms`` in the records is a PC number
and the A -> B hop is PC -> X3 over Wi-Fi, not Pi -> X3.  ``pc_stream`` in
config.local.json (``tcp://<this PC's address>:5555``, the address the X3 reaches this
PC on) is where the bridge subscribes; A binds ``0.0.0.0`` on that port.  The bridge
runs with its defaults (``--throttle-tol`` overrides B's throttle tolerance); what
was given is in ``summary.json``.

Outputs, under ``<out>/<clip>_<time>/`` (default ``data/e2e_replay/``, not committed):
``obs.jsonl`` (record_obs.py), ``history.db`` (the pipeline's segments and events),
``pipeline.log``, ``edge.log``, ``record.log``, ``status.jsonl`` (B's status replies),
``bridge.log`` (the last 400 lines of the bridge's log, fetched from the board) and
``summary.json``.

Exit status: 0 = the replay ran and the board is clean again; 1 = a step failed
(everything this script started is stopped first, the bridge included); 2 = bad
arguments, a machine not configured for it, or no such clip.
"""

from __future__ import annotations

import argparse
import json
import logging
import subprocess
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common import config  # noqa: E402
from a_edge.sources import read_capture_stamps  # noqa: E402
from b_edge.bridge_main import THROTTLE_TOL_S  # noqa: E402
from pc import power  # noqa: E402

log = logging.getLogger("replay")
PYTHON = sys.executable
DEFAULT_A_SAMPLE_EVERY = 2      # what pc/power.py starts the Raspberry Pi with since 2026-12-23 (A_START_ARGS)


class ReplayError(RuntimeError):
    """A step of the replay did not do what it was meant to; ``str`` says which."""


def clip_length_s(ts_path: Path) -> float:
    """Seconds of capture time the clip spans (first to last kernel timestamp)."""
    stamps = read_capture_stamps(ts_path)
    return stamps[-1] - stamps[0]


def port_of(endpoint: str) -> str:
    """The port of ``tcp://host:port``."""
    try:
        return str(int(endpoint.rsplit(":", 1)[1]))
    except (ValueError, IndexError):
        raise ValueError(f"{endpoint!r} is not tcp://host:port") from None


def board_is_clean(state: dict) -> bool:
    return not state.get("processes") and not state.get("ports")


def poll_status(control: str, path: Path, every_s: float, stop: threading.Event, client_factory=None) -> int:
    """Ask B for its ``status`` every ``every_s`` seconds until ``stop``; one JSON line
    each (``{"t_rx": …, "status": {…}}`` or ``{"t_rx": …, "error": "…"}``).  Returns the
    number of lines written."""
    from pc.pipeline import ControlClient
    client = (client_factory or ControlClient)(control, 1.5)
    n = 0
    with open(path, "a", encoding="utf-8", newline="\n") as f:
        while not stop.is_set():
            t_rx = time.time()
            try:
                line = {"t_rx": t_rx, "status": client.status().to_json()}
            except Exception as e:                      # TimeoutError, ControlError, a malformed reply
                line = {"t_rx": t_rx, "error": f"{type(e).__name__}: {e}"}
            f.write(json.dumps(line, separators=(",", ":")) + "\n")
            f.flush()
            n += 1
            stop.wait(every_s)
    return n


def launch_local(argv, log_path: Path, cwd=ROOT):
    """Start ``argv`` with its output appended to ``log_path``; a Popen."""
    with open(log_path, "a", encoding="utf-8") as log_file:
        kw = {}
        if sys.platform == "win32":
            kw["creationflags"] = subprocess.CREATE_NO_WINDOW
        return subprocess.Popen(argv, stdout=log_file, stderr=subprocess.STDOUT, cwd=str(cwd), **kw)


class Replay:
    """The steps above, with the board calls (``runner``: ``power.run_ssh``) and the
    process starts (``launch``) injectable; ``sleep`` / ``now`` too, for the tests.
    ``exit_code`` is what ``main`` returns: 0, 1 or 2."""

    def __init__(self, clip: str, clips: Path, out: Path, *, sit_min: float, extra_set=(), settle_s: float,
                 tail_s: float, status_every_s: float, duration_s: float, setting=config.setting,
                 runner=power.run_ssh, launch=launch_local, sleep=time.sleep, now=time.time,
                 a_sample_every: int = DEFAULT_A_SAMPLE_EVERY, a_handout_ts: bool = False,
                 throttle_tol: float | None = None) -> None:
        self.clip, self.clips, self.out = clip, Path(clips), Path(out)
        self.sit_min, self.extra_set, self.settle_s = float(sit_min), list(extra_set), float(settle_s)
        self.tail_s, self.status_every_s, self.duration_s = float(tail_s), float(status_every_s), float(duration_s)
        self.a_sample_every, self.a_handout_ts, self.throttle_tol = int(a_sample_every), bool(a_handout_ts), throttle_tol
        self._setting, self._runner, self._launch, self._sleep, self._now = setting, runner, launch, sleep, now
        self.boards = None
        self.dir: Path | None = None
        self.procs: list = []                # [(name, Popen)] started on this PC, in order
        self.bridge_started = False            # the start script was sent (then the stop script must follow)
        self.exit_code = 2
        self.summary: dict = {"clip": clip}

    # ------------------------------------------------------------- board --

    def _ssh(self, script: str, what: str) -> str:
        r = self._runner(self.boards.x3, script)
        if not r.ok:
            raise ReplayError(f"X3, {what}: {r.error}")
        return r.out

    def _board_state(self) -> dict:
        return power.parse_state(self._ssh(power.state_b_script(self.boards.x3.directory), "state"))

    # --------------------------------------------------------------- run --

    def run(self) -> int:
        boards = power.Boards.from_config(self._setting)
        if boards.x3 is None:
            raise ReplayError("X3 is not configured (config.local.json: x3_user, x3_host, x3_key)")
        self.boards = boards
        pc_stream = self._setting("pc_stream")
        b_records, b_control = self._setting("b_records"), self._setting("b_control")
        if not (pc_stream and b_records and b_control):
            raise ReplayError("config.local.json needs pc_stream (tcp://<this PC's address>:5555), b_records "
                              "and b_control")
        try:
            port = port_of(pc_stream)
        except ValueError as e:
            raise ReplayError(f"pc_stream: {e}") from None
        video = self.clips / "room1" / f"{self.clip}.mjpg"
        ts = video.with_suffix(".ts")
        if not video.is_file() or not ts.is_file():
            raise ReplayError(f"no clip {video} with {ts}")
        length = clip_length_s(ts)
        duration = self.duration_s if self.duration_s > 0 else length + self.tail_s
        self.dir = self.out / f"{self.clip}_{time.strftime('%Y%m%d_%H%M%S', time.localtime(self._now()))}"
        self.dir.mkdir(parents=True, exist_ok=False)
        self.summary.update({"dir": str(self.dir), "clip_length_s": round(length, 3), "duration_s": round(duration, 1),
                             "sit_min_s": self.sit_min, "extra_set": self.extra_set, "settle_s": self.settle_s,
                             "a_is": "the PC (python -m a_edge.edge_main --source file), not the Raspberry Pi",
                             "a_sample_every": self.a_sample_every,
                             "a_ts_capture": ("the time each frame is handed out (--a-handout-ts)" if self.a_handout_ts
                                              else "each frame's planned time from the .ts (a_edge/sources.py)"),
                             "b_throttle_tol": self.throttle_tol if self.throttle_tol is not None else "bridge default"})
        self._write_summary()
        log.info("outputs in %s", self.dir)
        self.exit_code = 1                   # from here on, a failure is a failure of the run

        stop = threading.Event()
        threads = []
        try:
            state = self._board_state()
            self.summary["board_before"] = state
            if not board_is_clean(state):
                raise ReplayError(f"the X3 is busy ({state}); not this script's to stop")

            self.bridge_started = True              # the start goes out: the stop must follow whatever it says
            b_extra = ["--no-room2"]
            if self.throttle_tol is not None:
                b_extra += ["--throttle-tol", repr(float(self.throttle_tol))]
            out = self._ssh(power.start_b_script(self.boards.x3.directory, pc_stream, extra=b_extra),
                            "start the bridge")
            self.summary["bridge_start"] = power.key_values(out).get("bridge")
            if self.summary["bridge_start"] != "RUNNING":
                raise ReplayError("the bridge did not come up on the X3:\n" + out[-1500:])

            self._start("record", [PYTHON, "scripts/record_obs.py", "--connect", b_records,
                                   "--out", str(self.dir / "obs.jsonl"), "--duration", f"{duration:.1f}", "--check"])
            sets = ["--set", f"sit.min_s={self.sit_min:g}"] + [x for pair in self.extra_set for x in ("--set", pair)]
            self._start("pipeline", [PYTHON, "-m", "pc.pipeline", "--connect", b_records, "--control", b_control, *sets,
                                     "--db", str(self.dir / "history.db"), "--print-every", "30",
                                     "--duration", f"{duration:.1f}"])
            t = threading.Thread(target=poll_status,
                                 args=(b_control, self.dir / "status.jsonl", self.status_every_s, stop),
                                 name="status", daemon=True)
            t.start()
            threads.append(t)
            self._sleep(self.settle_s)                # the subscribers are connected before A publishes
            self.summary["t_a_start"] = self._now()
            a = self._start("edge", [PYTHON, "-m", "a_edge.edge_main", "--source", "file", "--video", str(video),
                                     "--mode", "raw", "--bind", f"tcp://0.0.0.0:{port}",
                                     "--sample-every", str(self.a_sample_every)]
                            + (["--handout-ts"] if self.a_handout_ts else []))
            a.wait()                                   # the clip runs for its length
            self.summary["t_a_end"] = self._now()
            self.summary["a_exit"] = a.returncode
            for _name, p in self.procs:
                p.wait()
            self.summary["exit_codes"] = {name: p.returncode for name, p in self.procs}
            if a.returncode != 0:
                raise ReplayError(f"A exited with {a.returncode}; see edge.log")
            self.exit_code = 0
        except (ReplayError, OSError) as e:
            log.error("%s", e)
            self.summary["error"] = str(e)
            self.exit_code = 1
            for _name, p in self.procs:
                if p.poll() is None:
                    p.terminate()
            for _name, p in self.procs:
                try:
                    p.wait(10)
                except Exception:                      # noqa: BLE001 - one that will not go is reported, not fatal
                    log.warning("%s did not end after terminate()", _name)
        finally:
            stop.set()
            for t in threads:
                t.join(5)
            if self.bridge_started:
                try:
                    (self.dir / "bridge.log").write_text(
                        self._ssh(f"tail -n 400 {power.q_dir(self.boards.x3.directory)}/{power.B_LOG}", "bridge.log"),
                        encoding="utf-8")
                except ReplayError as e:
                    log.warning("%s", e)
                try:
                    self.summary["board_stop"] = power.key_values(self._stop_bridge())
                except ReplayError as e:
                    self.summary["stop_error"] = str(e)
            try:
                self.summary["board_after"] = self._board_state()
            except ReplayError as e:
                self.summary["board_after_error"] = str(e)
            self._write_summary()
        if "board_after" in self.summary and not board_is_clean(self.summary["board_after"]):
            log.error("the X3 is not clean after the replay: %s", self.summary["board_after"])
            self.exit_code = 1
        return self.exit_code

    def _stop_bridge(self) -> str:
        return self._ssh(power.stop_b_script(self.boards.x3.directory), "stop the bridge")

    # ------------------------------------------------------------ helpers --

    def _start(self, name: str, argv: list):
        p = self._launch(argv, self.dir / f"{name}.log")
        self.procs.append((name, p))
        log.info("%s started (pid %s)", name, getattr(p, "pid", "?"))
        return p

    def _write_summary(self):
        (self.dir / "summary.json").write_text(json.dumps(self.summary, indent=1, ensure_ascii=False) + "\n",
                                               encoding="utf-8")


def parse_set(text: str) -> str:
    key, sep, value = text.partition("=")
    if not sep or not key.strip():
        raise argparse.ArgumentTypeError(f"--set expects KEY=VALUE, got {text!r}")
    return f"{key.strip()}={value.strip()}"


def build_arg_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="replay a recorded clip through the whole chain, the PC standing in for A")
    ap.add_argument("--clip", default="desk_walk")
    ap.add_argument("--clips", type=Path, default=ROOT / "data" / "clips", help="data/clips (default)")
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "e2e_replay", help="default: data/e2e_replay")
    ap.add_argument("--sit-min", type=float, default=60.0, help="sit.min_s for the run (default 60)")
    ap.add_argument("--set", action="append", type=parse_set, default=[], metavar="KEY=VALUE",
                    help="another config key for the pipeline (repeatable), e.g. --set person.lost_s=3.0")
    ap.add_argument("--settle", type=float, default=3.0, help="seconds between the subscribers and A (default 3)")
    ap.add_argument("--tail", type=float, default=12.0,
                    help="seconds to keep recording after the clip's last frame (default 12)")
    ap.add_argument("--duration", type=float, default=0.0, help="recording length (0: the clip's length + --tail)")
    ap.add_argument("--status-every", type=float, default=5.0, help="ask B for its status this often (default 5)")
    ap.add_argument("--a-sample-every", type=int, default=DEFAULT_A_SAMPLE_EVERY, metavar="N",
                    help="A sends every Nth frame of the clip (default 2: what the Raspberry Pi sends, "
                         "pc/power.py; 1 = all 30 a second, what the replays before 2026-12-23 did)")
    ap.add_argument("--a-handout-ts", action="store_true",
                    help="A stamps each frame with the time it is handed out instead of its planned time from "
                         "the .ts (what every replay did before 2026-12-23; a_edge/edge_main.py --handout-ts)")
    ap.add_argument("--throttle-tol", type=float, default=None, metavar="SECONDS",
                    help="start B with --throttle-tol SECONDS (design.md 4.1; default: the bridge's own, "
                         "%.3f)" % THROTTLE_TOL_S)
    ap.add_argument("--log-level", default="INFO")
    return ap


def main(argv=None) -> int:
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(level=getattr(logging, args.log_level.upper(), logging.INFO),
                        format="%(asctime)s %(levelname)s %(message)s", datefmt="%H:%M:%S")
    if args.settle < 0 or args.tail < 0 or args.status_every <= 0 or args.duration < 0 or args.sit_min < 0:
        print("--settle, --tail, --duration and --sit-min must be >= 0, --status-every > 0", file=sys.stderr)
        return 2
    if args.a_sample_every < 1 or (args.throttle_tol is not None and args.throttle_tol <= 0):
        print("--a-sample-every must be >= 1 and --throttle-tol > 0", file=sys.stderr)
        return 2
    replay = Replay(args.clip, args.clips, args.out, sit_min=args.sit_min, extra_set=args.set, settle_s=args.settle,
                    tail_s=args.tail, status_every_s=args.status_every, duration_s=args.duration,
                    a_sample_every=args.a_sample_every, a_handout_ts=args.a_handout_ts, throttle_tol=args.throttle_tol)
    try:
        return replay.run()
    except ReplayError as e:
        print(f"replay_e2e: {e}", file=sys.stderr)
        if replay.dir is not None:                     # the run had begun: its record says what went wrong
            replay.summary["error"] = str(e)
            replay._write_summary()
        return replay.exit_code


if __name__ == "__main__":
    sys.exit(main())
