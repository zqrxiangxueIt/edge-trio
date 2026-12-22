"""Record what the bridge publishes (design.md 3.6): every message on B's
record socket, with the time it arrived at the PC.

    python scripts/record_obs.py --connect tcp://<x3>:5557 --out data/obs_smoke/run.jsonl [--duration 10]

One JSON line per message, written as soon as it arrives (a recording that is
cut short keeps what it got):

    {"topic": "obs", "t_rx": 1797945123.761, "parts": ["b2Jz", "eyJ2Ijox...", "..."]}

``topic``   the decoded topic ("obs", "thumb", "crop"), for filtering;
``t_rx``     the PC's wall clock (time.time()) right after recv, seconds;
``parts``    base64 of EVERY part of the ZMQ message, in order, the topic part
             included.  Replay is ``send_multipart([b64decode(p) for p in parts])``
             paced by the differences of ``t_rx`` -- which is why the pacing
             is on t_rx and not on t_cap (room1's t_cap can be null).

``--check`` decodes every obs with protocol.decode_obs_message (thumb and crop
with their decoders) and prints a summary per room at the end: records, frame
rate by arrival time and by t_cap, gaps in seq and a_seq, how many carry a
person, p50 / p95 of every b_ms stage, and the latency t_proc - t_cap where
t_cap is known.  Exit status: 0 = recorded, no decode error; 1 = a message
that did not decode; 2 = nothing received.
"""

from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np
import zmq

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from common import config, protocol as P  # noqa: E402

STAGES = P.B_MS_STAGES + ("total",)


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="record the obs stream of the bridge")
    ap.add_argument("--connect", default=None, help="tcp://<x3>:5557 (config b_records)")
    ap.add_argument("--out", required=True, help="output .jsonl (created with its directory)")
    ap.add_argument("--duration", type=float, default=10.0, help="seconds to record (0 = until Ctrl-C)")
    ap.add_argument("--topics", default="", help="subscribe only to this topic (default: everything)")
    ap.add_argument("--check", action="store_true", help="decode every obs and print a summary")
    ap.add_argument("--progress", type=float, default=0.0, help="print a count every N seconds")
    return ap.parse_args(argv)


def pct(values, q):
    """The q-th percentile rounded to 0.1, or None when there is nothing to take it of."""
    return round(float(np.percentile(values, q)), 1) if values else None


def summarize(records, errors, first_rx, last_rx):
    """The --check summary for ``records`` = [(ObsRecord, t_rx), ...]: a dict
    per room plus the totals."""
    span = max(last_rx - first_rx, 1e-9)
    by_room = defaultdict(list)
    for rec, t_rx in records:
        by_room[rec.room].append((rec, t_rx))
    out = {"messages": len(records) + len(errors), "decoded_ok": len(records), "decode_errors": len(errors),
           "span_s": round(span, 3), "rooms": {}}
    for room in ("room1", "room2"):
        pairs = by_room.get(room, [])
        if not pairs:
            out["rooms"][room] = {"records": 0}
            continue
        recs = [r for r, _ in pairs]
        rx_span = pairs[-1][1] - pairs[0][1]
        seqs = [r.seq for r in recs]
        with_person = [r for r in recs if r.persons]
        tcaps = [r.t_cap for r in recs if r.t_cap is not None]
        lat = [(r.t_proc - r.t_cap) * 1000.0 for r in recs if r.t_cap is not None]
        tcap_span = (max(tcaps) - min(tcaps)) if len(tcaps) > 1 else 0.0
        stages = {k: [r.b_ms[k] for r in recs if r.b_ms.get(k) is not None] for k in STAGES}
        visible = [sum(1 for k in p.kps if k[2] > 0) for r in with_person for p in r.persons if p.kps]
        info = {
            "records": len(recs),
            "fps_by_rx": round((len(recs) - 1) / rx_span, 2) if rx_span > 0 else None,
            "fps_by_tcap": round((len(tcaps) - 1) / tcap_span, 2) if tcap_span > 0 else None,
            "seq": [seqs[0], seqs[-1]],
            "seq_gaps": sum(max(0, b - a - 1) for a, b in zip(seqs, seqs[1:])),
            "records_with_person": len(with_person),
            "persons_max": max((len(r.persons) for r in recs), default=0),
            "ids_seen": sorted({p.id for r in recs for p in r.persons}),
            "kps_visible_median": float(np.median(visible)) if visible else None,
            "t_cap_null": sum(1 for r in recs if r.t_cap is None),
            "w_h": sorted({(r.w, r.h) for r in recs}),
            "bytes_per_record": round(sum(len(P.encode_obs(r)) for r in recs) / len(recs), 1),
            "ms_p50": {k: pct(v, 50) for k, v in stages.items()},
            "ms_p95": {k: pct(v, 95) for k, v in stages.items()},
            "latency_ms_p50": pct(lat, 50),
            "latency_ms_p95": pct(lat, 95),
        }
        if room == "room1":
            aseqs = [r.a_seq for r in recs if r.a_seq is not None]
            info["a_seq_gaps"] = sum(max(0, b - a - 1) for a, b in zip(aseqs, aseqs[1:]))
            info["a_modes"] = sorted({r.a_mode for r in recs if r.a_mode is not None})
            info["a_gate_true"] = sum(1 for r in recs if r.a_gate is True)
            info["a_gate_person_missed"] = sum(1 for r in recs if r.a_gate is False and r.persons)
        out["rooms"][room] = info
    return out


def main(argv=None) -> int:
    args = parse_args(argv)
    endpoint = args.connect or config.setting("b_records")
    if not endpoint:
        print("--connect or config b_records is needed", file=sys.stderr)
        return 2
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    ctx = zmq.Context()
    sock = ctx.socket(zmq.SUB)
    sock.setsockopt(zmq.SUBSCRIBE, args.topics.encode("utf-8"))
    sock.setsockopt(zmq.RCVHWM, 100000)          # a recording must not drop: no high-water mark in practice
    sock.setsockopt(zmq.LINGER, 0)
    sock.connect(endpoint)
    records, errors, topics = [], [], defaultdict(int)
    first_rx = last_rx = None
    n_msg = 0
    t_start = time.monotonic()
    next_progress = t_start + args.progress if args.progress else None
    print(f"recording {endpoint} -> {out_path} for {args.duration or '...'} s", file=sys.stderr, flush=True)
    with out_path.open("w", encoding="utf-8", newline="\n") as out:
        try:
            while True:
                if args.duration and time.monotonic() - t_start >= args.duration:
                    break
                if not sock.poll(200):
                    continue
                parts = sock.recv_multipart()
                t_rx = time.time()
                topic = bytes(parts[0]).decode("utf-8", "replace")
                topics[topic] += 1
                n_msg += 1
                first_rx = t_rx if first_rx is None else first_rx
                last_rx = t_rx
                out.write(json.dumps({"topic": topic, "t_rx": t_rx,
                                      "parts": [base64.b64encode(bytes(p)).decode("ascii") for p in parts]},
                                     separators=(",", ":")) + "\n")
                out.flush()
                if args.check and topic == P.TOPIC_OBS:
                    try:
                        rec = P.decode_obs_message(parts)
                    except ValueError as e:
                        errors.append(f"{e}")
                        continue
                    records.append((rec, t_rx))
                if next_progress is not None and time.monotonic() >= next_progress:
                    print(f"  {n_msg} messages", file=sys.stderr, flush=True)
                    next_progress += args.progress
        except KeyboardInterrupt:
            print("interrupted", file=sys.stderr)
    sock.close(0)
    ctx.term()
    print(f"recorded {n_msg} messages to {out_path}: " + ", ".join(f"{k} {v}" for k, v in sorted(topics.items())),
          file=sys.stderr)
    if args.check:
        summary = summarize(records, errors, first_rx or 0.0, last_rx or 0.0)
        print(json.dumps(summary, indent=1, ensure_ascii=False))
        for e in errors[:10]:
            print("decode error:", e, file=sys.stderr)
    if n_msg == 0:
        return 2
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
