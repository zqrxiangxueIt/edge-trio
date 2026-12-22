"""BPU models for the bridge (design.md 4.1-4.3).

- ``BpuServer``: the body-keypoint model through ``bpu_server``, a C++ child
  process that owns one BPU core and answers one request at a time over stdio
  (design.md 4.2).  One core, one process: the core is a per-call parameter in
  the vendor stack, and a one-question-one-answer child can only run one
  inference at a time, so each core gets its own process and its own copy of
  the model.  Every request has a timeout: a child that is alive but silent
  (vendor library stuck, SIGSTOP) is killed and reported, never waited for.
- ``SsdModel``: ssd_mobilenetv1 through hobot_dnn's Python binding.  The
  whole process should have exactly one of these, called from one thread
  (design.md 4.1): only two *processes* running SSD side by side have been
  measured, not two threads inside one process.
- ``BpuSupervisor``: starts and watches the two ``BpuServer`` processes from
  one long-lived thread (design.md 4.3); a server that dies or fails to come
  up is relaunched every ``restart_delay_s`` until it does.

Model paths come from the config key ``x3_models`` (``body_kps``, ``ssd``,
design.md 10) with the board's installed paths as fallbacks, so this works on
the board, where there is no config.local.json.

Python 3.10 on the board.  ``bpu_server`` is built by
``b_edge/bpu_server/build.sh`` (run by ``scripts/deploy_x3.sh``), never at
start-up.
"""

from __future__ import annotations

import atexit
import io
import json
import os
import queue
import select
import subprocess
import sys
import threading
import time
from typing import Optional

import numpy as np

try:
    from common import config                     # sibling package at the repo root
except ImportError:                               # imported with only b_edge/ on sys.path
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    from common import config

from . import decoders
from . import nv12

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DEFAULT_EXE = os.path.join(HERE, "bpu_server", "bpu_server")
BUILD_HINT = "bash scripts/deploy_x3.sh   (from the PC: syncs and runs b_edge/bpu_server/build.sh on the board)"
# What the board image ships; config.local.json's x3_models (or X3_MODELS_*) wins.
BOARD_BODY_MODEL = "/opt/tros/humble/lib/dnn_benchmark_example/config/X3/multitask_body_kps_960x544.hbm"
BOARD_SSD_MODEL = "/opt/hobot/model/x3/basic/ssd_mobilenetv1_300x300_nv12.bin"
# Output indices of the 3-output body model (vendor benchmark: box 1, kps 2).
BODY_BOX_OUTPUT = 1
BODY_KPS_OUTPUT = 2
# One 960x544 NV12 frame is 783360 bytes; the default pipe (64 KB) makes the
# write block on every chunk, so ask for a pipe that swallows a whole frame.
PIPE_SIZE = 1 << 20
LOAD_TIMEOUT_S = 10.0      # measured 126-137 ms on the X3; the margin is for a cold cache
INFER_TIMEOUT_S = 5.0      # the server itself gives up on hbDNNWaitTaskDone after 2 s

DTYPES = {"int16": np.int16, "int32": np.int32, "uint8": np.uint8, "int8": np.int8,
          "float32": np.float32, "uint16": np.uint16, "uint32": np.uint32}


class BpuError(RuntimeError):
    """bpu_server could not be started, loaded, or answered with an error."""


def model_path(key: str, fallback: str) -> str:
    """Path of a board model: ``x3_models.<key>`` from the config, else ``fallback``."""
    path = config.subsetting("x3_models", key, fallback)
    if not isinstance(path, str) or not path:
        raise BpuError(f"x3_models.{key} must be a path, got {path!r}")
    return path


def body_model_path() -> str:
    return model_path("body_kps", BOARD_BODY_MODEL)


def ssd_model_path() -> str:
    return model_path("ssd", BOARD_SSD_MODEL)


def _read_exact(stream, n: int) -> bytes:
    chunks = []
    left = n
    while left > 0:
        chunk = stream.read(left)
        if not chunk:
            raise BpuError("bpu_server closed its output in the middle of a reply")
        chunks.append(chunk)
        left -= len(chunk)
    return b"".join(chunks)


def _wait_writable(fd: int, timeout: float) -> bool:
    """True when ``fd`` accepts a write within ``timeout`` seconds."""
    try:
        poller = select.poll()
    except AttributeError:              # Windows cannot poll pipes: block instead
        return True
    poller.register(fd, select.POLLOUT)
    return bool(poller.poll(max(0.0, timeout) * 1000.0))


def _write_all(fd: int, data, deadline: float) -> None:
    """Write all of ``data`` to ``fd`` before ``deadline`` (time.monotonic())."""
    view = memoryview(data)
    while view:
        if not _wait_writable(fd, deadline - time.monotonic()):
            raise TimeoutError("pipe stayed full")
        n = os.write(fd, view)
        view = view[n:]


class _ReplyReader(threading.Thread):
    """bpu_server's stdout, read in the background so that a request can wait
    with a timeout: a plain read() blocks forever when the child hangs.  Puts
    ``("reply", dict)`` per JSON line (with ``_blobs`` for raw tensors) and
    ``("eof", None)`` when the pipe closes or the read fails."""

    def __init__(self, stream):
        super().__init__(daemon=True, name="bpu_server-reader")
        self._stream = stream
        self.queue: "queue.Queue" = queue.Queue()
        self.error: Optional[BaseException] = None
        self.start()

    def run(self) -> None:
        # FileIO.readline() reads one byte per syscall (several ms for a 4 KB
        # reply on the X3); a buffered reader fixes that.
        buf = io.BufferedReader(self._stream, buffer_size=1 << 16)
        try:
            while True:
                line = buf.readline()
                if not line:
                    self.queue.put(("eof", None))
                    return
                reply = json.loads(line)
                if not isinstance(reply, dict):
                    raise ValueError(f"not a JSON object: {line[:80]!r}")
                if reply.get("bytes") is not None:
                    data = _read_exact(buf, int(sum(reply["bytes"])))
                    blobs, off = [], 0
                    for n in reply["bytes"]:
                        blobs.append(data[off:off + int(n)])
                        off += int(n)
                    reply["_blobs"] = blobs
                self.queue.put(("reply", reply))
        except BaseException as e:        # a failed read after close() lands here too
            self.error = e
            self.queue.put(("eof", None))


class BpuServer:
    """One bpu_server process: one model, one BPU core, one request at a time.

    ``start()`` must be called from the thread that will keep the process
    alive: the child asks the kernel for SIGTERM when *that thread* exits
    (PR_SET_PDEATHSIG binds to the creating thread, design.md 4.3), which is
    what the supervisor's caretaker thread is for.  Requests are serialised
    with a lock, so a call from a second thread waits rather than interleaving;
    the lock is never held longer than the request timeout.
    """

    def __init__(self, core: int, model: Optional[str] = None, exe: str = DEFAULT_EXE,
                 box_output: int = BODY_BOX_OUTPUT, kps_output: int = BODY_KPS_OUTPUT,
                 stderr=None, pipe_size: int = PIPE_SIZE,
                 load_timeout_s: float = LOAD_TIMEOUT_S, infer_timeout_s: float = INFER_TIMEOUT_S):
        if core not in (0, 1):
            raise ValueError(f"core must be 0 or 1, got {core}")
        self.core = core
        self.model = model or body_model_path()
        self.exe = exe
        self.box_output = box_output
        self.kps_output = kps_output
        self.stderr = stderr          # None: inherit the bridge's stderr
        self.pipe_size = pipe_size
        self.load_timeout_s = load_timeout_s
        self.infer_timeout_s = infer_timeout_s
        self.info: Optional[dict] = None
        self.last_stats: dict = {}
        self.last_reply: Optional[dict] = None     # the last INFER reply, as parsed
        self._proc: Optional[subprocess.Popen] = None
        self._reader: Optional[_ReplyReader] = None
        self._lock = threading.Lock()
        self.input_w = self.input_h = 0
        self.load_ms = 0.0
        self.last_error: Optional[str] = None

    # -- lifecycle -----------------------------------------------------------

    @property
    def alive(self) -> bool:
        return self._proc is not None and self._proc.poll() is None

    def start(self) -> dict:
        """Spawn the process and LOAD the model; returns the LOAD reply.
        Raises ``BpuError`` when the child exits, answers with an error or
        stays silent for ``load_timeout_s``; the child is reaped either way."""
        if self.alive:
            return self.info
        if self._proc is not None:
            self.close()                               # a child left over from a failed start
        if not os.path.isfile(self.exe):
            raise BpuError(f"bpu_server not found: {self.exe}. Build it with: {BUILD_HINT}")
        if not os.path.isfile(self.model):
            raise BpuError(f"model not found: {self.model}")
        self.last_error = None
        try:
            self._proc = subprocess.Popen([self.exe], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                          stderr=self.stderr, bufsize=0, close_fds=True)
            self._reader = _ReplyReader(self._proc.stdout)
            if self.pipe_size:
                try:
                    import fcntl
                    fcntl.fcntl(self._proc.stdin.fileno(), 1031, self.pipe_size)   # F_SETPIPE_SZ
                except (OSError, ImportError):
                    pass     # the default pipe works, just slower
            t0 = time.perf_counter()
            reply = self._request(f"LOAD {self.model} {self.core} {self.box_output} {self.kps_output}",
                                  timeout=self.load_timeout_s)
            self.load_ms = (time.perf_counter() - t0) * 1000.0
        except BaseException as e:
            self.last_error = f"{type(e).__name__}: {e}"
            self.close()                               # never leave a child or its pipes behind
            raise
        if not reply.get("ok"):
            self.close()
            raise BpuError(f"LOAD {self.model} on core {self.core} failed: {reply}")
        self.info = reply
        in_shape = reply["input"]["shape"]
        self.input_h, self.input_w = int(in_shape[2]), int(in_shape[3])
        return reply

    def info_reply(self) -> dict:
        """The ``INFO`` reply (tensor properties)."""
        reply = self._request("INFO", timeout=self.infer_timeout_s)
        if not reply.get("ok"):
            raise BpuError(f"INFO failed: {reply}")
        return reply

    def close(self, timeout: float = 2.0, graceful: bool = True) -> None:
        """End the child and reap it.  ``graceful``: ask it to quit first
        (``QUIT``), waiting ``timeout`` seconds; otherwise kill at once, which
        is what a hung child deserves.  Safe to call more than once."""
        proc, reader, self._proc, self._reader = self._proc, self._reader, None, None
        if proc is None:
            return
        try:
            if graceful and proc.stdin is not None:
                try:
                    os.write(proc.stdin.fileno(), b"QUIT\n")
                except OSError:
                    pass
            else:
                proc.kill()                       # a hung or failed child gets no say
            try:
                proc.wait(timeout=timeout)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=timeout)
        except Exception:
            try:
                proc.kill()
                proc.wait(timeout=timeout)
            except Exception:
                pass
        # The child is gone, so its stdout is at EOF and the reader thread ends
        # on its own; wait for it before touching the pipe it may still hold.
        if reader is not None:
            reader.join(timeout=timeout)
        for stream in (proc.stdin, proc.stdout, proc.stderr):
            if stream is not None:
                try:
                    stream.close()
                except OSError:
                    pass

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self.close()

    # --protocol -------------------------------------------------------------

    def _fail(self, message: str):
        """A reply that cannot be trusted any more (timeout, EOF, I/O error):
        kill the child so the supervisor sees it as dead, then report."""
        self.last_error = message
        self.close(graceful=False)
        raise BpuError(message)

    def _request(self, command: str, timeout: float, payload=None):
        """One command line (ASCII), optionally ``payload`` bytes right after
        it, then one JSON reply line.  The whole exchange must finish within
        ``timeout`` seconds.  An ``{"error"}`` reply is raised as ``BpuError``
        but leaves the server running: the protocol stays aligned."""
        proc = self._proc
        if proc is None or proc.poll() is not None:
            raise BpuError("bpu_server is not running")
        deadline = time.monotonic() + timeout
        try:
            _write_all(proc.stdin.fileno(), command.encode("ascii") + b"\n", deadline)
            if payload is not None and payload.nbytes:
                _write_all(proc.stdin.fileno(), payload, deadline)
            kind, item = self._reader.queue.get(timeout=max(0.0, deadline - time.monotonic()))
        except queue.Empty:
            return self._fail(f"bpu_server did not answer {command.split()[0]} within {timeout:.1f} s")
        except (TimeoutError, BrokenPipeError, OSError, ValueError) as e:
            return self._fail(f"bpu_server I/O failed: {e}")
        if kind != "reply":
            detail = f" ({self._reader.error})" if self._reader and self._reader.error else ""
            return self._fail("bpu_server exited (stdout closed)" + detail)
        if "error" in item:
            raise BpuError(f"bpu_server error: {item['error']}")
        return item

    # --inference ------------------------------------------------------------

    def _infer(self, frame: np.ndarray, raw: bool):
        if not self.alive:
            raise BpuError("bpu_server is not running")
        h, stride = frame.shape
        if frame.dtype != np.uint8 or frame.ndim != 2 or h % 3:
            raise ValueError(f"expected a uint8 NV12 block (h*3/2, stride), got {frame.shape} {frame.dtype}")
        if h // 3 * 2 != self.input_h or stride < self.input_w or stride % 16:
            raise ValueError(f"frame {frame.shape} does not fit the model input {self.input_w}x{self.input_h}")
        if not frame.flags["C_CONTIGUOUS"]:
            frame = np.ascontiguousarray(frame)
        data = memoryview(frame).cast("B")        # written straight from the array, no copy
        command = f"INFER {self.input_w} {self.input_h} {stride} {data.nbytes}" + (" raw" if raw else "")
        with self._lock:
            reply = self._request(command, timeout=self.infer_timeout_s, payload=data)
        stats = {k: reply[k] for k in ("ms", "prep_ms", "decode_ms", "read_ms", "since_cmd_ms") if k in reply}
        self.last_reply = reply                # the decode as the C++ side reported it (self-test)
        return reply, stats

    def infer_body(self, frame: np.ndarray):
        """Run the model on one NV12 frame (``nv12.to_nv12`` output, shape
        ``(h * 3 / 2, stride)``); returns ``(boxes, kps)`` in model-input
        pixels: ``boxes`` (N, 5) ``[l, t, r, b, score]``, ``kps`` (N, 19, 3)
        ``[x, y, score]`` in the model's own point order.  The server's
        timings end up in ``last_stats`` (``ms``, ``prep_ms``, ``decode_ms``,
        ``read_ms``, ``since_cmd_ms``)."""
        reply, stats = self._infer(frame, raw=False)
        self.last_stats = stats
        boxes = np.asarray(reply["boxes"], np.float32).reshape(-1, 5)
        kps = np.asarray(reply["kps"], np.float32).reshape(len(boxes), decoders.KPS19_POINTS, 3)
        return boxes, kps

    def infer_raw(self, frame: np.ndarray):
        """``INFER ... raw``: the raw output tensors for the self-test.
        Returns ``(stats, tensors)`` with each tensor reshaped to its valid shape."""
        reply, stats = self._infer(frame, raw=True)
        tensors = []
        for meta, blob in zip(self.info["outputs"], reply["_blobs"]):
            arr = np.frombuffer(blob, dtype=DTYPES[meta["dtype"]]).reshape(meta["shape"])
            tensors.append(arr.copy())
        return stats, tensors


class SsdModel:
    """ssd_mobilenetv1 through hobot_dnn.pyeasy_dnn, one model object.

    The NV12 rows are padded to 304 bytes (board-notes.md 1.1); without that the
    model runs but answers nonsense.  ``detect(bgr)`` returns
    ``(objects, stats)``: objects ``[(class name, [l, t, r, b], score)]`` on
    the source image, stats in ms (``prep``, ``infer``, ``decode``).
    """

    def __init__(self, model: Optional[str] = None, score_thr: float = 0.25, nms_thr: float = 0.45,
                 max_det: int = 100):
        self.model = model or ssd_model_path()
        self.score_thr = score_thr
        self.nms_thr = nms_thr
        self.max_det = max_det
        self._m = None
        self._buf = None
        self._lock = threading.Lock()
        self.width = self.height = 0

    def load(self) -> None:
        from hobot_dnn import pyeasy_dnn as dnn      # board only
        self._m = dnn.load(self.model)[0]
        _, _, h, w = tuple(self._m.inputs[0].properties.shape)
        self.height, self.width = int(h), int(w)

    def prepare(self, bgr: np.ndarray):
        """Letterbox + convert one frame for the latency benchmarks: returns
        ``(frame, scale, pad_x, pad_y)`` like ``nv12.to_nv12``."""
        return nv12.to_nv12(bgr, self.width, self.height)

    def forward(self, frame: np.ndarray):
        """Run the model on a prepared frame (``prepare`` output); the raw
        output tensor list of ``pyeasy_dnn``.  Padded to 3*h*w bytes because
        the binding may read past the frame (board-notes.md 1.1)."""
        if self._m is None:
            self.load()
        flat = frame.reshape(-1)
        if self._buf is None or self._buf.size < max(flat.size, 3 * self.width * self.height):
            self._buf = np.zeros(max(flat.size, 3 * self.width * self.height), np.uint8)
        self._buf[:flat.size] = flat
        with self._lock:
            return self._m.forward(self._buf)

    def detect(self, bgr: np.ndarray):
        """``bgr`` source frame -> ``([(class name, [l, t, r, b], score)], stats)``
        with boxes in source pixels (design.md 4.4: the only place that maps
        model coordinates back is ``decoders``)."""
        if self._m is None:
            self.load()
        src_h, src_w = bgr.shape[:2]
        t0 = time.perf_counter()
        frame, scale, pad_x, pad_y = self.prepare(bgr)
        t1 = time.perf_counter()
        out = self.forward(frame)
        t2 = time.perf_counter()
        dets = decoders.decode_ssd(out, self.score_thr, self.nms_thr, self.max_det)
        objects = []
        for cls, box, score in dets:
            src_box = decoders.box_to_source(box, scale, pad_x, pad_y, (src_w, src_h))
            if src_box[2] > src_box[0] and src_box[3] > src_box[1]:
                objects.append((cls, [float(v) for v in src_box[:4]], score))
        t3 = time.perf_counter()
        stats = {"prep_ms": (t1 - t0) * 1000.0, "infer_ms": (t2 - t1) * 1000.0,
                 "decode_ms": (t3 - t2) * 1000.0, "total_ms": (t3 - t0) * 1000.0}
        return objects, stats


# ---------------------------------------------------------------- supervisor --

RESTART_DELAY_S = 1.0        # design.md 4.3: a dead bpu_server comes back after 1 s
_POLL_S = 0.2


def list_servers() -> list:
    """PIDs of every ``bpu_server`` process on the board, whoever started it.
    Empty where there is no /proc (the PC)."""
    pids = []
    try:
        names = os.listdir("/proc")
    except OSError:
        return pids
    for pid in names:
        if not pid.isdigit():
            continue
        try:
            if os.path.basename(os.readlink(f"/proc/{pid}/exe")) == "bpu_server":
                pids.append(int(pid))
        except OSError:
            continue
    return pids


def check_no_stray_servers() -> None:
    """Refuse to run next to any ``bpu_server`` already on the board: it may
    belong to another collaborator, or to another supervisor in this process
    (the board has two cores and one process per core).  Call it before the
    first server is started (design.md 4.3 and 10).  Nothing is killed."""
    pids = list_servers()
    if pids:
        raise BpuError(
            f"bpu_server is already running (pid {', '.join(map(str, pids))}); it may belong to someone else "
            f"using the board. Stop it by hand if it is a leftover: pkill -x bpu_server")


class BpuSupervisor:
    """Starts and watches one ``BpuServer`` per BPU core (design.md 4.3).

    All spawning and respawning happens in one long-lived caretaker thread:
    the children ask the kernel for SIGTERM when *the thread that forked them*
    exits (PR_SET_PDEATHSIG binds to a thread), so a server must never be
    started from a worker or the control thread, or it would outlive the
    bridge and keep the BPU.  Working threads get the current server with
    ``server(core)`` on every frame: the object is replaced after a restart,
    and while a core has no server ``server(core)`` raises ``BpuError`` (the
    bridge counts that frame as dropped).  A server that dies, or that does
    not come up, is relaunched every ``restart_delay_s`` until it does;
    ``restarts`` counts the relaunches and is ``bpu.restarts``; ``last_error``
    says why a core is down.  ``start()`` may be called again after a failure
    or after ``stop()``.  ``stop()`` is also registered with ``atexit``.
    """

    def __init__(self, model: Optional[str] = None, exe: str = DEFAULT_EXE, cores=(0, 1),
                 stderr=None, restart_delay_s: float = RESTART_DELAY_S,
                 load_timeout_s: float = LOAD_TIMEOUT_S, infer_timeout_s: float = INFER_TIMEOUT_S):
        self.model = model or body_model_path()
        self.exe = exe
        self.cores = tuple(cores)
        self.stderr = stderr
        self.restart_delay_s = restart_delay_s
        self.load_timeout_s = load_timeout_s
        self.infer_timeout_s = infer_timeout_s
        self.restarts = 0
        self.last_error: Optional[str] = None
        self._servers: dict = {}
        self._all: list = []                # every BpuServer made here, running or not
        self._lock = threading.Lock()
        self._thread: Optional[threading.Thread] = None
        self._stopping = threading.Event()
        self._ready = threading.Event()
        self._start_error: Optional[str] = None
        atexit.register(self.stop)

    @property
    def running(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def start(self, timeout_s: Optional[float] = None) -> "BpuSupervisor":
        """Load a model on every core; the bridge may receive frames once this
        returns.  Raises ``BpuError`` when a server fails to come up within
        ``timeout_s`` (default: the LOAD timeout plus a margin); everything
        started so far is stopped first."""
        if self.running and self._ready.is_set() and self._start_error is None:
            return self                             # healthy and running
        self.stop()                                 # clear the remains of an earlier attempt
        if not os.path.isfile(self.exe):
            raise BpuError(f"bpu_server not found: {self.exe}. Build it with: {BUILD_HINT}")
        if not os.path.isfile(self.model):
            raise BpuError(f"model not found: {self.model}")
        check_no_stray_servers()
        if timeout_s is None:
            timeout_s = self.load_timeout_s + 5.0 + 2.0 * len(self.cores)
        self._stopping.clear()
        self._ready.clear()
        self._start_error = None
        self._thread = threading.Thread(target=self._caretaker, name="bpu-caretaker", daemon=True)
        self._thread.start()
        if not self._ready.wait(timeout=timeout_s):
            self.stop()
            raise BpuError(self._start_error or f"bpu_server did not load within {timeout_s:.0f} s")
        if self._start_error:
            self.stop()
            raise BpuError(self._start_error)
        return self

    def _caretaker(self) -> None:
        try:
            for core in self.cores:
                self._spawn(core)
        except Exception as e:            # a start-up LOAD failed: report it
            self._start_error = f"{type(e).__name__}: {e}"
            self._ready.set()
            return
        self._ready.set()
        down_since: dict = {}
        while not self._stopping.wait(_POLL_S):
            now = time.monotonic()
            for core in self.cores:
                srv = self._servers.get(core)
                if srv is not None and srv.alive:
                    continue
                if srv is not None:
                    # just died (stdout EOF: crashed or killed, or a timed-out
                    # request killed it).  Reap it and start counting.
                    srv.close(graceful=False)
                    with self._lock:
                        self._servers[core] = None
                    down_since[core] = now
                    self.last_error = f"core {core}: bpu_server exited" + (
                        f" ({srv.last_error})" if srv.last_error else "")
                if now - down_since.setdefault(core, now) >= self.restart_delay_s:
                    down_since[core] = now       # a failed relaunch is retried after another delay
                    self._respawn(core)

    def _spawn(self, core: int) -> None:
        srv = BpuServer(core, self.model, self.exe, stderr=self.stderr,
                        load_timeout_s=self.load_timeout_s, infer_timeout_s=self.infer_timeout_s)
        with self._lock:
            self._all.append(srv)
        srv.start()                                  # raises BpuError when it fails
        with self._lock:
            self._servers[core] = srv

    def _respawn(self, core: int) -> None:
        self.restarts += 1
        try:
            self._spawn(core)
            self.last_error = None
        except Exception as e:            # reported in status; tried again after the delay
            self.last_error = f"core {core}: {type(e).__name__}: {e}"

    def server(self, core: int) -> BpuServer:
        """The current server for ``core``; ``BpuError`` while it is down."""
        srv = self._servers.get(core)
        if srv is None:
            raise BpuError(f"bpu_server for core {core} is not running")
        return srv

    def alive(self, core: int) -> bool:
        srv = self._servers.get(core)
        return srv is not None and srv.alive

    def stop(self) -> None:
        """Stop the caretaker and end every server it ever started."""
        self._stopping.set()
        thread, self._thread = self._thread, None
        if thread is not None:
            thread.join(timeout=5.0)
        with self._lock:
            servers, self._all = self._all, []
            self._servers.clear()
        for srv in servers:
            srv.close(graceful=thread is None or not thread.is_alive())

    def __enter__(self):
        return self.start()

    def __exit__(self, *exc):
        self.stop()
