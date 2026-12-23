"""Device A (room 1, Raspberry Pi 5): capture -> preprocess -> publish over ZMQ.

The subscriber is device B (the RDK X3, see b_edge/), never the PC.

    # loopback on the PC, for testing: the X3-side bridge subscribes on :5555
    python -m a_edge.edge_main --bind tcp://127.0.0.1:5555 --video videos/curl_a.mp4

    # a recorded clip (design.md 7): paced by the capture timestamps in the .ts next to it, each frame
    # stamped with its planned time from them (a_edge/sources.py; --handout-ts: the hand-out time).
    # OpenCV would replay a raw .mjpg at its reported 25 fps, stretched 1.2x; --no-ts or --fps to pace it otherwise
    python -m a_edge.edge_main --source file --video data/clips/room1/desk_walk.mjpg --mode raw \
        --bind tcp://0.0.0.0:5555

    # on the Pi (deployed by scripts/deploy_pi.sh): B connects to tcp://<pi>:5555; --sample-every 2 sends
    # every other camera frame (15 of 30 a second), which is all B's target_fps of 15 uses
    .venv/bin/python -m a_edge.edge_main --bind tcp://0.0.0.0:5555 --source camera --mode raw --sample-every 2

    # zone detection in cascade mode: the detector looks at each --zone on its own
    .venv/bin/python -m a_edge.edge_main --bind tcp://0.0.0.0:5555 --source camera \
        --mode cascade --zone 480,220,800,640 --zone 0,0,320,720
"""

from __future__ import annotations

import argparse
import sys
import threading
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import zmq

from common.protocol import VALID_MODES, FrameHeader, encode_frame
from a_edge.cascade import parse_zone
from a_edge.preprocess import (CascadePreprocessor, EventPreprocessor,
                             PrivacyPreprocessor, RawPreprocessor)
from a_edge.sources import CameraSource, VideoFileSource, read_capture_stamps


class FrameGrabber(threading.Thread):
    """Continuously drains the source into a latest-only slot.

    Two wins: (a) the V4L2/driver queue never backfills, killing the
    60-150ms camera-buffer latency; (b) slow preprocessing (cascade/privacy
    20-30ms) no longer blocks capture -- it just drops stale frames.
    """

    def __init__(self, make_source, loop: bool):
        super().__init__(daemon=True)
        self._make_source = make_source
        self._loop = loop
        self._src = make_source()
        self._lock = threading.Lock()
        self._slot = None          # (count, frame, t_capture)
        self._count = 0
        self.exhausted = threading.Event()
        self.error: Exception | None = None

    def run(self):
        try:
            while True:
                item = self._src.read()
                if item is None:
                    if self._loop:
                        self._src.close()
                        self._src = self._make_source()
                        continue
                    self.exhausted.set()
                    return
                with self._lock:
                    self._count += 1
                    self._slot = (self._count, *item)
        except Exception as e:      # camera unplugged etc: surface and stop
            self.error = e
            self.exhausted.set()

    def latest(self, last_count: int):
        """Returns (new_count, frame, t) if a NEWER frame exists, else None."""
        with self._lock:
            if self._slot is not None and self._slot[0] != last_count:
                return self._slot
            return None

    def close(self):
        try:
            self._src.close()
        except Exception:
            pass

_DETECTOR = None


def get_detector(path: str):
    """Lazily build the person detector once; mode switches reuse the model."""
    global _DETECTOR
    if _DETECTOR is None:
        from a_edge.cascade import PersonDetector
        print(f"[edge] loading person detector: {path}", flush=True)
        _DETECTOR = PersonDetector(path)
    return _DETECTOR


def build_preprocessor(args):
    if args.mode == "raw":
        return RawPreprocessor(args.sample_every, args.max_width, args.jpeg_quality)
    if args.mode == "event":
        return EventPreprocessor(args.max_width, args.q_min, args.q_max,
                                 keepalive_every=args.keepalive)
    if args.mode == "cascade":
        return CascadePreprocessor(get_detector(args.det_model),
                                   args.max_width, args.jpeg_quality,
                                   keepalive_every=args.keepalive,
                                   zones=getattr(args, "zones", None))
    if args.mode == "privacy":
        return PrivacyPreprocessor(get_detector(args.det_model),
                                   args.max_width, keepalive_every=args.keepalive)
    raise ValueError(f"mode {args.mode!r} not implemented")


def ts_path_for(args) -> Path | None:
    """``--ts PATH`` as given; ``--ts auto`` (the default): ``<video>.ts`` or
    ``<video stem>.ts`` next to the video, whichever exists; None for a camera
    or with ``--no-ts``."""
    if args.source != "file" or args.ts is None:
        return None
    if args.ts != "auto":
        return Path(args.ts)
    video = Path(args.video)
    for cand in (video.with_suffix(".ts"), video.with_name(video.name + ".ts")):
        if cand.is_file():
            return cand
    return None


def build_source(args):
    if args.source == "file":
        ts = ts_path_for(args)
        if ts is not None and not ts.is_file():
            raise FileNotFoundError(f"--ts {ts}: no such file")
        src = VideoFileSource(args.video, realtime=True, fps=args.fps,
                              stamps=read_capture_stamps(ts) if ts is not None else None,
                              planned_ts=not args.handout_ts)
        if src.stamps is not None:
            how = (f"paced by the capture timestamps in {ts}; each frame is stamped with its planned time"
                   f" from them" if src.planned_ts else
                   f"paced by the capture timestamps in {ts}; each frame is stamped with the time it is handed out (--handout-ts)")
        else:
            how = f"paced at {src.fps:g} fps" + (" (the file's metadata)" if args.fps is None else " (--fps)")
        print(f"[edge] file source {args.video}: {how}; the metadata says {src.metadata_fps:g} fps", flush=True)
        return src
    return CameraSource(args.camera, args.width, args.height, args.fps or 30)


def zone_argument(text: str) -> list[int]:
    """argparse type for --zone: parse_zone, with its ValueError shown as a
    usage error (exit status 2) instead of a traceback."""
    try:
        return parse_zone(text)
    except ValueError as e:
        raise argparse.ArgumentTypeError(str(e)) from None


def build_arg_parser():
    ap = argparse.ArgumentParser(description="edge device A streamer")
    ap.add_argument("--mode", default="cascade", choices=["raw", "event", "cascade", "privacy"])
    ap.add_argument("--source", default="file", choices=["file", "camera"])
    ap.add_argument("--video", default="videos/curl_a.mp4")
    ap.add_argument("--camera", type=int, default=0)
    ap.add_argument("--width", type=int, default=1280)
    ap.add_argument("--height", type=int, default=720)
    ap.add_argument("--fps", type=float, default=None,
                    help="source frame rate. Camera: what to request (default 30). File: the replay pace instead "
                         "of the file's metadata -- OpenCV reports 25 fps for a raw .mjpg the camera wrote at 30 "
                         "(design.md 7); not used when a .ts sets the pace")
    ap.add_argument("--ts", default="auto", metavar="PATH",
                    help="file source: pace the replay by the capture timestamps of a clip's .ts (the kernel's, "
                         "more exact than any frame rate). 'auto' (default): <video>.ts next to the video if "
                         "there is one")
    ap.add_argument("--no-ts", dest="ts", action="store_const", const=None,
                    help="file source: never look for a .ts; the file's rate or --fps sets the pace")
    ap.add_argument("--handout-ts", action="store_true",
                    help="file source paced by a .ts: stamp each frame (ts_capture) with the time it is handed "
                         "out, as every replay did until 2026-12-23, instead of its planned time from the .ts "
                         "(the default).  The hand-out time carries the replay's own lateness (standard "
                         "deviation about 4.5 ms), which B's throttle on the capture time is sensitive to")
    ap.add_argument("--bind", default="tcp://0.0.0.0:5555")
    ap.add_argument("--sample-every", type=int, default=1)
    ap.add_argument("--max-width", type=int, default=960)
    ap.add_argument("--jpeg-quality", type=int, default=75,
                    help="raw/cascade JPEG quality (privacy is fixed at 82: the "
                         "ROI crop is the zoom target and deserves the bits)")
    ap.add_argument("--q-min", type=int, default=55, help="event mode: idle-ish quality")
    ap.add_argument("--q-max", type=int, default=85, help="event mode: strong-motion quality")
    ap.add_argument("--keepalive", type=int, default=0,
                    help="event/cascade/privacy: resend every N idle frames (0=never)")
    ap.add_argument("--det-model", default="models/detect.tflite",
                    help="cascade/privacy: LiteRT person detector model")
    ap.add_argument("--zone", action="append", type=zone_argument, metavar="X1,Y1,X2,Y2", default=None,
                    help="cascade mode: a region of the source frame (pixels, e.g. "
                         "480,220,800,640) the detector looks at on its own; repeat "
                         "for several regions. Without --zone the whole frame is one look")
    ap.add_argument("--loop", action="store_true", help="loop file source forever")
    ap.add_argument("--duration", type=float, default=0.0, help="stop after N seconds (0=never)")
    return ap


def parse_args(argv=None):
    """The parsed command line; ``args.zones`` is the list of ``--zone``
    rectangles (None without --zone)."""
    args = build_arg_parser().parse_args(argv)
    args.zones = args.zone
    return args


def main() -> None:
    args = parse_args()
    if args.zones and args.mode != "cascade":
        # kept: a later set_mode to cascade (control channel) picks them up
        print(f"[edge] note: --zone only applies to cascade mode, ignored in {args.mode}", flush=True)

    pre = build_preprocessor(args)
    try:
        grabber = FrameGrabber(lambda: build_source(args), args.loop)
    except (OSError, ValueError, RuntimeError) as e:      # no such video or .ts, camera busy: say it, no traceback
        print(f"[edge] cannot start: {e}", file=sys.stderr, flush=True)
        sys.exit(2)
    grabber.start()
    last_count = 0

    ctx = zmq.Context()
    sock = ctx.socket(zmq.PUB)
    sock.setsockopt(zmq.SNDHWM, 10)       # real-time: never queue stale frames
    sock.bind(args.bind)
    # control REP socket (one port up): answers NTP-style pings for clock
    # offset estimation; mode-switch commands ride the same socket from M3 on.
    ctrl = ctx.socket(zmq.REP)
    ctrl.bind(f"tcp://*:{int(args.bind.split(':')[-1]) + 1}")
    zone_txt = f" zones={args.zones}" if args.zones and args.mode == "cascade" else ""
    print(f"[edge] mode={args.mode} source={args.source} bind={args.bind} "
          f"({args.max_width}px, q{args.jpeg_quality}, sample_every={args.sample_every}){zone_txt}",
          flush=True)

    seq = 0
    t_start = time.time()
    t_stat, n_stat, b_stat = time.time(), 0, 0
    # optional uplink budget (set_rate_limit, KB/s; 0 = unlimited): frames
    # that do not fit the token bucket are never sent -- the closed-loop
    # seed for link-adaptive streaming (AccMPEG-style, see docs/benchmarks)
    rate_kbps = 0.0
    tokens = 0.0
    last_token_t = time.time()
    rate_dropped = 0
    try:
        while True:
            if grabber.error is not None:
                print(f"[edge] capture thread error: {grabber.error}", flush=True)
                break
            if grabber.exhausted.is_set():
                break
            if args.duration and time.time() - t_start > args.duration:
                break
            # serve control BEFORE waiting on frames: a low-fps or stalled
            # source (or an idle event stream) must not starve clock pings /
            # mode switches. Malformed input must NOT kill the streamer, and
            # REP requires a recv->send pair even on error or it wedges.
            if ctrl.poll(0):
                switched = False
                try:
                    req = ctrl.recv_json()
                    reply = {"t_reply": time.time(), "mode": args.mode,
                             "seq": seq, "echo": req}
                    cmd = req.get("cmd") if isinstance(req, dict) else None
                    if cmd == "set_mode":
                        new_mode = (req.get("arg") or {}).get("mode")
                        if new_mode == args.mode:
                            reply["result"] = "ok (already)"
                        elif new_mode in VALID_MODES:
                            old_mode = args.mode
                            args.mode = new_mode
                            try:
                                new_pre = build_preprocessor(args)
                            except Exception as e:   # missing model/litert, bad
                                args.mode = old_mode  # model: reply, never die
                                reply["result"] = (f"error: cannot switch to "
                                                   f"{new_mode}: {e}")
                            else:
                                pre = new_pre
                                switched = True
                                reply["mode"] = new_mode
                                reply["result"] = "ok"
                                print(f"[edge] mode switched -> {new_mode}",
                                      flush=True)
                        else:
                            reply["result"] = f"error: unknown mode {new_mode!r}"
                    elif cmd == "set_rate_limit":
                        kbps = (req.get("arg") or {}).get("kbps", 0.0)
                        try:
                            rate_kbps = max(0.0, float(kbps))
                            tokens = min(tokens, rate_kbps * 1024.0)
                            reply["result"] = f"ok (rate={rate_kbps} KB/s)"
                            print(f"[edge] rate limit -> {rate_kbps} KB/s",
                                  flush=True)
                        except (TypeError, ValueError):
                            reply["result"] = "error: bad kbps"
                    # else: ping (and unknown cmds) keep the plain echo reply
                except (ValueError, zmq.ZMQError) as e:
                    reply = {"t_reply": time.time(), "mode": args.mode,
                             "seq": seq, "error": f"bad request: {e}"}
                try:
                    ctrl.send_json(reply)
                except zmq.ZMQError:
                    pass
                if switched:
                    continue    # old-mode frame dropped rather than mislabeled
            item = grabber.latest(last_count)
            if item is None:
                time.sleep(0.002)      # no newer frame yet
                continue
            last_count, frame, t_capture = item
            pf = pre.process(frame)
            if pf is None:
                continue
            # uplink budget: drop frames the (simulated) link cannot carry
            now_t = time.time()
            if rate_kbps > 0:
                tokens = min(rate_kbps * 1024.0,
                             tokens + (now_t - last_token_t) * rate_kbps * 1024.0)
            last_token_t = now_t
            if rate_kbps > 0 and len(pf.jpeg) > tokens:
                rate_dropped += 1
                continue
            if rate_kbps > 0:
                tokens -= len(pf.jpeg)
            seq += 1
            header = FrameHeader(seq=seq, ts_capture=t_capture, mode=args.mode,
                                 w=pf.w, h=pf.h, jpeg_q=pf.jpeg_q,
                                 motion=pf.motion, a_proc_ms=pf.a_proc_ms,
                                 extra=pf.extra)
            msg = encode_frame(header, pf.jpeg)
            sock.send_multipart(msg)
            n_stat += 1
            b_stat += len(pf.jpeg)

            now = time.time()
            if now - t_stat >= 5.0:
                dt = now - t_stat
                rate_txt = f"  budget-dropped {rate_dropped}" if rate_kbps > 0 else ""
                print(f"[edge] sent {n_stat/dt:5.1f} fps  {b_stat/dt/1024:7.1f} KB/s  "
                      f"a_proc {pf.a_proc_ms:.1f} ms  seq={seq}{rate_txt}",
                      flush=True)
                t_stat, n_stat, b_stat = now, 0, 0
                rate_dropped = 0
    except KeyboardInterrupt:
        print("\n[edge] interrupted")
    finally:
        grabber.close()
        sock.close(0)
        ctrl.close(0)
        ctx.term()
        print(f"[edge] done, {seq} frames in {time.time()-t_start:.1f}s")


if __name__ == "__main__":
    main()
