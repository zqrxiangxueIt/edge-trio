"""Replay a recording at its original pace, onto a local PUB socket (docs/design.md 3.6).

    python scripts/replay_obs.py --file data/obs_smoke/smoke.jsonl --info
    python scripts/replay_obs.py --file data/obs_smoke/smoke_raw_01.jsonl --bind tcp://127.0.0.1:5557
    python -m pc.pipeline --connect tcp://127.0.0.1:5557          # another terminal, within the lead-in

Every message goes out exactly as recorded -- the topic and the parts, byte
for byte -- spaced by the receive times the recorder wrote:
``t_start + (rx_i - rx_0) / speed``.  Not by ``t_cap``: room1's can be null
(design 3.6).  So the PC end runs without a board: over ZMQ with this script,
or straight from the file with ``python -m pc.pipeline --file <recording>``.

A PUB socket drops what it sends before a subscriber's subscription has
arrived (the slow joiner), so the script waits --lead-in seconds (default 2)
after binding before the first message.  For a local replay start THIS script
first and the pipeline within the lead-in: a SUB that connects to a port
nobody listens on retries with a growing delay (100 ms doubling to 2 s), so a
pipeline started before the replay binds can sit out the first messages --
measured: 217 of 218 received when the pipeline had a 2 s head start, 218 of
218 when the replay bound first.  With B itself (always up) the order does not
matter.

--info describes a recording (topics, duration, per-room record rate, seq
gaps, records without t_cap) and exits.

The timing is as exact as sleep allows (sleep, then a short spin for the last
2 ms); what went out late is counted in the summary ("late", "max_late_ms").
"""

from __future__ import annotations

import argparse
import json
import sys
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import zmq  # noqa: E402

from pc.records import Recording  # noqa: E402


def wait_until(due: float) -> None:
    """Sleep until perf_counter() reaches `due`; the last 2 ms are spun, which
    is what keeps Windows' 15 ms sleep granularity out of the pacing."""
    while True:
        left = due - time.perf_counter()
        if left <= 0.0015:
            return
        time.sleep(min(left - 0.0015, 0.5))


def replay(rec: Recording, bind: str, speed: float = 1.0, lead_in: float = 1.0, tail: float = 0.5,
           loop: bool = False, stop: threading.Event | None = None, topics=None,
           progress: float = 0.0) -> dict:
    """Publish the recording on `bind` at `speed` times its original pace.
    ``topics`` (a set of names) filters what is sent.  Returns a summary:
    messages sent, wall time, how many went out late and by how much at most."""
    if speed <= 0:
        raise ValueError("speed must be > 0")
    msgs = [m for m in rec.messages
            if topics is None or bytes(m[0][0]).decode("utf-8", "replace") in topics]
    out = {"messages": len(msgs), "sent": 0, "rounds": 0, "late": 0, "max_late_ms": 0.0, "wall_s": 0.0}
    if not msgs:
        return out
    ctx = zmq.Context.instance()
    pub = ctx.socket(zmq.PUB)
    pub.setsockopt(zmq.SNDHWM, 1_000_000)        # never drop on a slow local subscriber
    pub.setsockopt(zmq.LINGER, int(max(tail, 0.0) * 1000))
    pub.bind(bind)
    try:
        time.sleep(max(lead_in, 0.0))
        start = time.perf_counter()
        rx0 = msgs[0][1]
        next_progress = start + progress if progress > 0 else None
        while True:
            out["rounds"] += 1
            for parts, rx in msgs:
                if stop is not None and stop.is_set():
                    return out
                due = start + (rx - rx0) / speed
                wait_until(due)
                pub.send_multipart(parts)
                late = (time.perf_counter() - due) * 1000.0
                out["sent"] += 1
                if late > 5.0:
                    out["late"] += 1
                    out["max_late_ms"] = max(out["max_late_ms"], late)
                if next_progress is not None and time.perf_counter() >= next_progress:
                    print(f"replay: {out['sent']}/{len(msgs)} sent, recording time "
                          f"{(rx - rx0) / speed:.1f} s", file=sys.stderr, flush=True)
                    next_progress += progress
            out["wall_s"] = time.perf_counter() - start
            if not loop or (stop is not None and stop.is_set()):
                break
            start = time.perf_counter()
    finally:
        if tail > 0:
            time.sleep(tail)                     # let what was sent be delivered before the socket goes
        pub.close(linger=0)
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="Republish a recorded jsonl at its original pace (design 3.6)")
    ap.add_argument("--file", required=True, help="recording made by scripts/record_obs.py")
    ap.add_argument("--bind", default="tcp://127.0.0.1:5557", help="PUB endpoint to publish on")
    ap.add_argument("--speed", type=float, default=1.0, help="1.0 = the recorded pace")
    ap.add_argument("--lead-in", type=float, default=2.0,
                    help="seconds to wait after bind, for subscribers to connect (start the pipeline in that time)")
    ap.add_argument("--tail", type=float, default=0.5, help="seconds to keep the socket after the last message")
    ap.add_argument("--loop", action="store_true", help="start over at the end, until Ctrl+C")
    ap.add_argument("--topics", default=None, help="only these topics, comma separated (default: all)")
    ap.add_argument("--info", action="store_true", help="describe the recording and exit")
    ap.add_argument("--strict", action="store_true", help="abort on a malformed line instead of skipping it")
    ap.add_argument("--progress", type=float, default=0.0, help="print progress every N seconds (0: never)")
    args = ap.parse_args(argv)
    try:
        rec = Recording(args.file, strict=args.strict)
    except (OSError, ValueError) as e:
        print(f"replay_obs: {e}", file=sys.stderr)
        return 2
    if args.info:
        print(json.dumps(rec.describe(), indent=1, ensure_ascii=False))
        return 0
    topics = None if not args.topics else {t.strip() for t in args.topics.split(",") if t.strip()}
    try:
        summary = replay(rec, args.bind, args.speed, args.lead_in, args.tail, args.loop, None, topics,
                         args.progress)
    except KeyboardInterrupt:
        summary = None
    except (zmq.ZMQError, OSError, ValueError) as e:
        print(f"replay_obs: {e}", file=sys.stderr)
        return 2
    if summary:
        print(json.dumps({"file": args.file, "bind": args.bind, "speed": args.speed, **summary}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
