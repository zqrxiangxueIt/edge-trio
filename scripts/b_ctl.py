"""Send one control request to the bridge and print its answer (design.md 3.4).

    python scripts/b_ctl.py ping                       # B's clock against the PC's: off_bp = t_B - t_PC
    python scripts/b_ctl.py status                     # pretty-printed status
    python scripts/b_ctl.py set-config '{"target_fps": {"room1": 10}}'
    python scripts/b_ctl.py set-a-mode raw
    python scripts/b_ctl.py set-rate-limit 500         # KB/s
    python scripts/b_ctl.py capture room2 [--out data/captures/room2.jpg]
    python scripts/b_ctl.py raw '{"cmd":"reboot","v":1}'   # anything else: what B answers

The bridge's control socket comes from --b or config.local.json (b_control).
Exit status: 0 when the reply is ok, 1 when it is an error reply or nobody
answered within --timeout seconds, 2 for a bad command line.  A capture written
with --out goes where you put it: data/ (not committed), never the repo.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import config, protocol as P  # noqa: E402


SUB = {"ping": "ping", "status": "status", "set-config": "set_config", "set-a-mode": "set_a_mode",
       "set-rate-limit": "set_rate_limit", "capture": "capture"}     # subcommand -> cmd on the wire


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="one control request to the bridge")
    ap.add_argument("--b", default=None, help="tcp://<x3>:5558 (config b_control)")
    ap.add_argument("--timeout", type=float, default=5.0)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ping")
    sub.add_parser("status")
    c = sub.add_parser("set-config")
    c.add_argument("patch", help="JSON: the keys to change, e.g. '{\"thumbs\": true}'")
    c = sub.add_parser("set-a-mode")
    c.add_argument("mode", choices=P.A_MODES_ALLOWED)
    c = sub.add_parser("set-rate-limit")
    c.add_argument("kb_per_s", type=float)
    c = sub.add_parser("capture")
    c.add_argument("room", choices=P.ROOMS)
    c.add_argument("--out", default=None, help="write the JPEG here (data/, never the repo)")
    c = sub.add_parser("raw")
    c.add_argument("request", help="the JSON to send as is")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    args = parse_args(argv)
    endpoint = args.b or config.setting("b_control")
    if not endpoint:
        print("--b or config b_control is needed", file=sys.stderr)
        return 2
    try:
        if args.cmd == "ping":
            request = P.PingRequest(t0=time.time())
        elif args.cmd == "status":
            request = P.StatusRequest()
        elif args.cmd == "set-config":
            request = P.SetConfigRequest(config=P.ConfigPatch.from_json(json.loads(args.patch)))
        elif args.cmd == "set-a-mode":
            request = P.SetAModeRequest(mode=args.mode)
        elif args.cmd == "set-rate-limit":
            request = P.SetRateLimitRequest(kb_per_s=args.kb_per_s)
        elif args.cmd == "capture":
            request = P.CaptureRequest(room=args.room)
        else:
            request = None
    except ValueError as e:
        print(f"bad request: {e}", file=sys.stderr)
        return 2
    raw = P.encode_ctrl_request(request) if request is not None else args.request.encode("utf-8")

    ctx = zmq.Context()
    sock = ctx.socket(zmq.REQ)
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(endpoint)
    try:
        sock.send(raw)
        if not sock.poll(int(args.timeout * 1000)):
            print(f"{endpoint} did not answer {args.cmd} within {args.timeout:.0f} s", file=sys.stderr)
            return 1
        reply_raw = sock.recv()
    finally:
        sock.close(0)
        ctx.term()

    try:
        if args.cmd == "raw":                         # no command to decode against: show the JSON
            reply = json.loads(reply_raw)
            ok = isinstance(reply, dict) and reply.get("ok") is True
        else:
            reply = P.decode_ctrl_reply(reply_raw, SUB[args.cmd])
            ok = not isinstance(reply, P.ErrorReply)
    except ValueError as e:
        print(f"reply does not decode: {e}\n{reply_raw[:500]!r}", file=sys.stderr)
        return 1
    if args.cmd == "capture" and isinstance(reply, P.CaptureReply) and args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_bytes(reply.jpeg)
        print(f"capture {reply.room} {reply.w}x{reply.h} t_cap={reply.t_cap}: {len(reply.jpeg)} bytes -> {args.out}")
    elif args.cmd == "ping" and isinstance(reply, P.PongReply):
        t3 = time.time()
        rtt = (t3 - request.t0) * 1000.0
        print(f"rtt {rtt:.1f} ms, off_bp = t_B - t_PC = {reply.t_reply - (request.t0 + t3) / 2:+.4f} s "
              f"(+-{rtt / 2:.1f} ms)")
    else:
        text = reply.to_json() if hasattr(reply, "to_json") else reply
        print(json.dumps(text, indent=1, ensure_ascii=False))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
