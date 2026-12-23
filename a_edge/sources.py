"""Frame sources with a common interface: video file (paced like a camera)
and USB camera (arrives with the hardware, M3).
"""

from __future__ import annotations

import time
from abc import ABC, abstractmethod
from pathlib import Path

import cv2


class Source(ABC):
    """Yields (frame_bgr, t_capture); t_capture is this host's clock."""

    @property
    @abstractmethod
    def fps(self) -> float: ...

    @abstractmethod
    def read(self) -> tuple | None:
        """Next frame as (frame, t_capture), or None when exhausted/failed."""

    def close(self) -> None: ...


class VideoFileSource(Source):
    """Replays a file at its native FPS (real-time pacing, like a camera).

    Set realtime=False to drain the file as fast as possible (useful for
    offline benchmarking of the A-side preprocessing only).

    ``fps`` overrides the frame rate the file's metadata reports, and ``stamps``
    (the capture time of every frame, any clock -- a clip's ``.ts``, see
    ``read_capture_stamps``) replaces the fixed rate by the recorded one:
    frame n is handed out ``(stamps[n] - stamps[0])`` seconds after frame 0.
    Both exist because OpenCV reports 25 fps for a raw ``.mjpg`` that the
    camera wrote at 30 (design.md 7): replayed at the metadata rate the clip
    is stretched by 1.2 and every duration measured downstream with it.

    ``t_capture`` of a frame: its *planned* time on this host's wall clock when
    the replay is paced by ``stamps`` (``planned_ts``, the default since
    2026-12-23): the wall time frame 0 went out plus ``(stamps[n] - stamps[0])``
    -- the moment the camera captured that frame, as far as the ``.ts`` knows.
    Until then, and with ``planned_ts=False``, it was the moment the frame was
    handed out, which is that plus the replay's own lateness (on desk_walk
    -10.9 to +14.1 ms, standard deviation 4.55 ms; research-传输.md).  B's
    throttle (design.md 4.1) reads these stamps, and that jitter alone took
    the replay from 15 to 13.6 fps; the end-to-end latency of a replay now
    includes the lateness instead of hiding it.  A fixed-rate replay has no
    plan and always stamps the hand-out.
    """

    def __init__(self, path: str | Path, realtime: bool = True, fps: float | None = None,
                 stamps=None, planned_ts: bool = True) -> None:
        self.cap = cv2.VideoCapture(str(path))
        if not self.cap.isOpened():
            raise FileNotFoundError(f"cannot open video {path}")
        self._file_fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.fps_override = float(fps) if fps else None
        self._last_step = None
        self.stamps = [float(s) for s in stamps] if stamps is not None else None
        self.planned_ts = bool(planned_ts)
        if self.stamps is not None:
            if len(self.stamps) < 2:
                raise ValueError("stamps needs the capture time of at least two frames")
            steps = [b - a for a, b in zip(self.stamps, self.stamps[1:])]
            if min(steps) <= 0.0:
                raise ValueError("stamps must increase with the frame number")
            self._last_step = steps[-1]
        self.realtime = realtime
        self._t0 = None               # monotonic time at which frame 0 went out
        self._t0_wall = None          # wall time frame 0 stands for (planned_ts): frame n's is t0_wall + due_in(n)
        self._next_t = 0.0             # fixed rate: the scheduled time of the next frame
        self._n = 0

    @property
    def fps(self) -> float:
        """The pace of a real-time replay: the override, else the metadata rate."""
        return self.fps_override or self._file_fps

    @property
    def metadata_fps(self) -> float:
        """What the file's metadata says (what OpenCV makes of it)."""
        return self._file_fps

    def due_in(self, n: int) -> float | None:
        """Seconds after frame 0 at which frame ``n`` is due (None at a fixed
        rate).  Past the last stamp the frames keep the last recorded step."""
        if self.stamps is None:
            return None
        last = len(self.stamps) - 1
        if n <= last:
            return self.stamps[n] - self.stamps[0]
        return self.stamps[last] - self.stamps[0] + (n - last) * self._last_step

    def planned_capture(self, n: int) -> float | None:
        """The wall-clock time frame ``n`` stands for (``t_capture`` under
        ``planned_ts``), or None when there is no plan: no ``stamps``, the
        switch off, or frame 0 not out yet."""
        if self.stamps is None or not self.planned_ts or self._t0_wall is None:
            return None
        rel = self.due_in(n)
        return None if rel is None else self._t0_wall + rel

    def read(self):
        if self.realtime:
            now = time.monotonic()
            rel = self.due_in(self._n)
            if self._t0 is None:
                # frame 0 goes out at once; a real camera would not wait either
                self._t0 = now
                self._t0_wall = time.time()
                self._next_t = now + 1.0 / self.fps
            elif rel is not None:
                due = self._t0 + rel
                if now < due:
                    time.sleep(due - now)
                elif now > due + 1.0 / self.fps:
                    # stalled behind schedule (GC, overload): a real camera would
                    # jump to "now", not fast-forward through the backlog --
                    # re-anchor so we never burst (S2)
                    self._t0_wall += now - rel - self._t0      # the plan moves with the pacing
                    self._t0 = now - rel
            else:
                if now < self._next_t:
                    time.sleep(self._next_t - now)
                elif now > self._next_t + 1.0 / self.fps:
                    self._next_t = now                  # the same re-anchor, at a fixed rate
                self._next_t += 1.0 / self.fps
        ok, frame = self.cap.read()
        if not ok:
            return None
        planned = self.planned_capture(self._n)
        self._n += 1
        return frame, time.time() if planned is None else planned

    def close(self) -> None:
        self.cap.release()


def read_capture_stamps(path: str | Path) -> list[float]:
    """The capture timestamps of a clip's ``.ts`` (scripts/record_clip.sh): a
    ``# mono_offset <wall - monotonic>`` header, then one CLOCK_MONOTONIC
    capture time per frame.  Only their differences matter to the pacing."""
    stamps = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                stamps.append(float(line))
    if len(stamps) < 2:
        raise ValueError(f"{path}: {len(stamps)} capture timestamps, need at least two")
    return stamps


class CameraSource(Source):
    """USB webcam via V4L2/OpenCV.

    MJPG is requested explicitly: OpenCV may otherwise negotiate uncompressed
    YUY2, which at 720p30 (~44 MB/s) saturates the USB 2.0 link and drops
    frames.  Compressed MJPG leaves plenty of headroom.
    """

    def __init__(self, index: int = 0, width: int = 1280, height: int = 720,
                 fps: int = 30) -> None:
        self.cap = cv2.VideoCapture(index)
        if not self.cap.isOpened():
            raise RuntimeError(f"cannot open camera {index}")
        self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        self.cap.set(cv2.CAP_PROP_FPS, fps)
        # NOT CAP_PROP_BUFFERSIZE = 1 (what this did until 2026-12-22): with a
        # single V4L2 buffer the camera has nothing to fill between a frame
        # being read and the buffer being handed back, so a reader that takes
        # longer than a frame period sees every other frame.  Measured on the
        # Pi 5 with the Global Shutter Camera at 1280x720 MJPG: 15.6 fps raw /
        # 15.0 converted with BUFFERSIZE = 1, 30.0 fps with the driver default
        # (the same on the RDK X3 camera, b_edge/bridge_main.py).  A stale
        # backlog is prevented by the grabber thread reading as soon as a frame
        # is there -- which is what the comment below always said was the real fix.
        self._fps = fps
        self._index = index
        self._warned = False
        # verify what the driver actually negotiated (N5): a silent YUY2
        # fallback would saturate the USB 2.0 link and drop frames
        got_w = int(self.cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        got_h = int(self.cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fourcc = int(self.cap.get(cv2.CAP_PROP_FOURCC))
        got_fmt = "".join(chr((fourcc >> 8 * i) & 0xFF) for i in range(4))
        if (got_w, got_h) != (width, height) or "MJPG" not in got_fmt:
            print(f"[camera] WARNING: negotiated {got_w}x{got_h} {got_fmt}, "
                  f"requested {width}x{height} MJPG", flush=True)

    @property
    def fps(self) -> float:
        return self._fps

    def read(self):
        """Retry transient V4L2 failures (USB reset), with one full reopen
        before giving up -- a dead handle must not stop the stream for good."""
        for attempt in range(20):
            if attempt == 10:   # half the budget gone: try a fresh handle
                print("[camera] reopening device ...", flush=True)
                self.cap.release()
                self.cap.open(self._index)
                self.cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
            ok, frame = self.cap.read()
            if ok:
                if self._warned:
                    print("[camera] recovered", flush=True)
                    self._warned = False
                return frame, time.time()
            if not self._warned:
                print("[camera] WARNING: read failed, retrying ...", flush=True)
                self._warned = True
            time.sleep(0.05)
        return None

    def close(self) -> None:
        self.cap.release()
