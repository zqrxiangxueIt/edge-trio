"""The latency of a recorded run, hop by hop, in the terms the transport survey used
(docs/optimization/research-传输.md, 建议 4 and 7; the baseline numbers of
docs/benchmarks.md section 7 were computed this way):

    python scripts/replay_latency.py --run data/e2e_replay/desk_walk_<time> [--offset -1.268]
    python scripts/replay_latency.py --recording data/obs_smoke/<file>.jsonl --offset -1.271

Reads the ``obs.jsonl`` of a replay (scripts/replay_e2e.py: every message with the
time it reached the PC) or any recording in that format (scripts/record_obs.py,
``scripts/smoke_e2e.py --save``), and ``pipeline.log`` of the run for the clock
offset ``off_bp`` (``t_B - t_PC``, design.md 6; ``--offset`` overrides it).  Writes
``latency.json`` next to the recording and prints the table.  Room1 only by default
(``--room room2`` for B's own camera), since the A -> B hop exists for room1 only.

The three figures, per record, in milliseconds:

* **A -> B transport** (``slack``): ``t_proc - t_cap - b_ms.total``, the time between
  the frame's capture and B's worker starting on it: A's preprocessing and JPEG
  encoding, the send, the network, the arrival in B's slot.  Counted only for records
  whose frame arrived while the worker was free -- the previous record's ``t_proc``
  is earlier than this frame's ``t_cap`` -- because a frame that arrived while the
  worker was busy waits in the slot and that wait is not transport.  With a replay
  that stamps each frame with its planned time (since 2026-12-23,
  a_edge/sources.py) the figure includes the replay's own lateness on top; with the
  Raspberry Pi, or a replay with ``--a-handout-ts``, ``t_cap`` is the moment the
  frame was handed out.
* **B -> PC hop**: ``t_rx - (t_proc - off_bp)``: the record's way from B's socket to
  this PC's, the time in the publisher's queue included.
* **to the PC** (``t_rx - (t_cap - off_bp)``): capture to the PC's socket, the sum of
  the two plus B's own processing time (``b_ms.total``, also given, with every
  stage).

Also counted, per room: the ``a_seq`` gaps between consecutive records with a
person (B's throttle at work: 2 on a 30 fps source, 1 when A sends every other
frame itself, 3 or more when a frame that was due got away), the share of records
with a person, the visible keypoints, and -- from ``status.jsonl`` when the run has
one -- B's own account: processed frame rate, dropped and due-dropped frames, input
rate, CPU and BPU load.

A check counts only what was measured; nothing here is estimated.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from common.protocol import decode_obs_message  # noqa: E402
from pc.records import Recording  # noqa: E402

OFF_BP_RE = re.compile(r"off_bp ([+-]\d+\.\d+) s")
STAGES = ("dec", "pipe", "body", "post", "total")
QUANTILES = (50, 95, 99, 99.9)


def pct(values_ms, q):
    """The q-th percentile in ms, rounded to 0.1; None when there is nothing to take it of."""
    return round(float(np.percentile(values_ms, q)), 1) if len(values_ms) else None


def dist(values_ms) -> dict:
    """p50 / p95 / p99 / p99.9 / max and the count; the count over 60 ms of the transport survey."""
    v = np.asarray(values_ms, dtype=np.float64)
    if not len(v):
        return {"n": 0, "p50": None, "p95": None, "p99": None, "p999": None, "max": None, "over_60_ms": None}
    return {"n": int(len(v)), **{f"p{str(q).replace('.', '')}": pct(v, q) for q in QUANTILES}, "max": pct(v, 100),
            "over_60_ms": int((v > 60.0).sum())}


def offset_from_log(path: Path) -> float | None:
    """The ``off_bp`` the pipeline held: the last probe it *adopted* (design.md 6: a new
    value replaces the old one only when they differ by ``update_step_s``, so the
    later probes logged without "adopted" were measured and not taken); the last
    value logged when none says."""
    text = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    adopted = [float(m.group(1)) for m in OFF_BP_RE.finditer(text) if "adopted" in text[m.end():m.end() + 80]]
    found = OFF_BP_RE.findall(text)
    return (adopted[-1] if adopted else float(found[-1])) if found else None


def room_records(recording: Recording, room: str) -> list:
    """``[(ObsRecord, t_rx)]`` of ``room`` in arrival order."""
    out = []
    for parts, t_rx in recording.messages:
        if bytes(parts[0]) == b"obs":
            rec = decode_obs_message(parts)
            if rec.room == room:
                out.append((rec, t_rx))
    return out


def latency(records, off_bp: float, sample_every: int = 1) -> dict:
    """The three figures and the rest for one room's records (see the module docstring)."""
    slack, hop, to_pc = [], [], []
    e2e = []                                  # t_proc - t_cap on B's own clock
    stages = {k: [] for k in STAGES}
    with_person = [r for r, _ in records if r.persons]
    prev_proc = None
    for rec, t_rx in records:
        for k in STAGES:
            if rec.b_ms.get(k) is not None:
                stages[k].append(rec.b_ms[k])
        if rec.t_cap is None:
            prev_proc = rec.t_proc                            # an unclocked record: the next one is not judged
            continue
        e2e.append((rec.t_proc - rec.t_cap) * 1000.0)
        hop.append((t_rx - (rec.t_proc - off_bp)) * 1000.0)
        to_pc.append((t_rx - (rec.t_cap - off_bp)) * 1000.0)
        if prev_proc is not None and prev_proc < rec.t_cap:    # the worker was free when this frame was captured
            slack.append((rec.t_proc - rec.t_cap) * 1000.0 - (rec.b_ms.get("total") or 0.0))
        prev_proc = rec.t_proc
    aseqs = [r.a_seq for r in with_person if r.a_seq is not None]
    gaps = Counter(b - a for a, b in zip(aseqs, aseqs[1:]) if b > a)
    all_aseqs = [r.a_seq for r, _ in records if r.a_seq is not None]
    all_gaps = Counter(b - a for a, b in zip(all_aseqs, all_aseqs[1:]) if b > a)
    visible = [sum(1 for k in p.kps if k[2] > 0) for r in with_person for p in r.persons if p.kps]
    return {
        "records": len(records), "records_with_person": len(with_person),
        "t_cap_null": sum(1 for r, _ in records if r.t_cap is None),
        "sessions": sorted({r.session for r, _ in records}),
        "a_to_b_transport_ms": dist(slack),
        "b_to_pc_hop_ms": dist(hop),
        "to_pc_ms": dist(to_pc),
        "b_clock_e2e_ms": dist(e2e),
        "b_ms": {k: dist(v) for k, v in stages.items()},
        "a_seq_gaps_person_pairs": {str(k): v for k, v in sorted(gaps.items())},
        "a_seq_gaps_all_pairs": {str(k): v for k, v in sorted(all_gaps.items())},
        "a_sample_every": sample_every,
        "kps_visible_median": float(np.median(visible)) if visible else None,
        "persons_total": sum(len(r.persons) for r, _ in records),
    }


def gap_share(gaps: dict, gap: int) -> float | None:
    """The share (0..1) of ``gap`` among the gaps, in frames *sent*; None with no gaps."""
    total = sum(gaps.values())
    return round(gaps.get(str(gap), 0) / total, 4) if total else None


def status_summary(path: Path, room: str, skip_s: float = 15.0) -> dict:
    """B's own account from status.jsonl (replay_e2e.py polls it): the room's processed
    frame rate, dropped / due-dropped, input rate, the board's CPU and BPU load.  The
    first ``skip_s`` seconds after the first reply are left out: the window fills up."""
    if not path.is_file():
        return {}
    rows, errors = [], 0
    first = None
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        d = json.loads(line)
        if "error" in d:
            errors += 1
            continue
        first = d["t_rx"] if first is None else first
        if d["t_rx"] - first < skip_s:
            continue
        rows.append(d["status"])
    if not rows:
        return {"replies": 0, "errors": errors}
    r = [s["rooms"][room] for s in rows]
    out = {
        "replies": len(rows), "errors": errors, "skipped_first_s": skip_s,
        "fps": {q: pct([x["fps"] for x in r], p) for q, p in (("p5", 5), ("p50", 50), ("p95", 95))},
        "rx_kb_per_s": {"min": round(min(x["rx_kb_per_s"] for x in r), 1), "p50": pct([x["rx_kb_per_s"] for x in r], 50),
                        "max": round(max(x["rx_kb_per_s"] for x in r), 1)},
        "dropped_last": r[-1]["dropped"], "dropped_due_last": r[-1].get("dropped_due"),
        "dropped_due_max": max((x.get("dropped_due") or 0) for x in r),
        "frames_with_person_share": (round(sum(x["frames_with_person"] for x in r) / max(1, sum(x["frames"] for x in r)), 4)
                                     if all(x.get("frames") is not None for x in r) else None),
        "cpu_pct": {"min": round(min(s["cpu_pct"] for s in rows), 1), "p50": pct([s["cpu_pct"] for s in rows], 50),
                    "max": round(max(s["cpu_pct"] for s in rows), 1)},
        "bpu_core_ratio": [{"min": round(min(s["bpu"]["core_ratio"][i] for s in rows), 3),
                            "max": round(max(s["bpu"]["core_ratio"][i] for s in rows), 3)}
                           for i in (0, 1)] if all(s["bpu"]["core_ratio"][0] is not None for s in rows) else None,
        "restarts_max": max(s["bpu"]["restarts"] for s in rows),
        "a_reachable_all": all(s["a_reachable"] for s in rows),
        "off_ab": sorted({round(s["off_ab"], 4) for s in rows if s["off_ab"] is not None}),
        "kps_conf_min": sorted({s["config"]["kps_conf_min"] for s in rows}),
        "uptime_s_last": round(rows[-1]["uptime_s"], 1),
    }
    for k in STAGES:                          # the window medians B reported, over the run
        vals = [x["ms_p50"][k] for x in r if x["ms_p50"].get(k) is not None]
        out[f"ms_p50_{k}"] = {"min": round(min(vals), 1), "max": round(max(vals), 1)} if vals else {"min": None, "max": None}
    return out


def fmt(d: dict, name: str) -> str:
    def row(label, v):
        if not v or not v.get("n"):
            return f"  {label:<34s} -"
        over = f", over 60 ms: {v['over_60_ms']}" if v.get("over_60_ms") is not None else ""
        return (f"  {label:<34s} n {v['n']:5d}  p50 {v['p50']:7.1f}  p95 {v['p95']:7.1f}  p99 {v['p99']:7.1f}  "
                f"p99.9 {v['p999']:7.1f}  max {v['max']:7.1f}{over}")
    lines = [f"{name}: {d['records']} records, {d['records_with_person']} with a person, {d['t_cap_null']} without t_cap"]
    lines.append(row("A -> B transport (slack), ms", d["a_to_b_transport_ms"]))
    lines.append(row("B -> PC hop, ms", d["b_to_pc_hop_ms"]))
    lines.append(row("to the PC (t_rx - t_cap), ms", d["to_pc_ms"]))
    lines.append(row("B's clock: t_proc - t_cap, ms", d["b_clock_e2e_ms"]))
    lines.append("  b_ms p50 / p95 / p99 / max: " + ", ".join(
        f"{k} {d['b_ms'][k]['p50']} / {d['b_ms'][k]['p95']} / {d['b_ms'][k]['p99']} / {d['b_ms'][k]['max']}"
        for k in STAGES))
    lines.append(f"  a_seq gaps, consecutive records with a person: {d['a_seq_gaps_person_pairs']}"
                 f" (A sends every {d['a_sample_every']} frame(s)); all consecutive records: {d['a_seq_gaps_all_pairs']}")
    lines.append(f"  visible keypoints per person, median: {d['kps_visible_median']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="the latency of a recorded run, hop by hop")
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--run", type=Path, help="a run directory of scripts/replay_e2e.py (obs.jsonl, pipeline.log, status.jsonl)")
    src.add_argument("--recording", type=Path, help="a recording in the format of scripts/record_obs.py")
    ap.add_argument("--room", default="room1", choices=["room1", "room2"])
    ap.add_argument("--offset", type=float, default=None, help="off_bp in seconds (default: pipeline.log's last value)")
    ap.add_argument("--skip", type=float, default=15.0, help="leave the first N seconds of status.jsonl out (default 15)")
    ap.add_argument("--no-write", action="store_true", help="print only; do not write latency.json")
    args = ap.parse_args(argv)
    run = args.run if args.run is not None else args.recording.parent
    obs = args.run / "obs.jsonl" if args.run is not None else args.recording
    try:
        off_bp = args.offset if args.offset is not None else offset_from_log(run / "pipeline.log")
        if off_bp is None:
            raise ValueError("no off_bp: none in pipeline.log and no --offset")
        records = room_records(Recording(str(obs)), args.room)
        if not records:
            raise ValueError(f"no {args.room} record in {obs}")
    except (OSError, ValueError) as e:
        print(f"cannot read the inputs: {e}", file=sys.stderr)
        return 2
    summary = run / "summary.json"
    sample_every = 1
    if summary.is_file():
        sample_every = int(json.loads(summary.read_text(encoding="utf-8")).get("a_sample_every", 1) or 1)
    out = {"source": str(obs), "room": args.room, "off_bp_s": off_bp,
           "latency": latency(records, off_bp, sample_every),
           "status": status_summary(run / "status.jsonl", args.room, args.skip)}
    print(f"{obs} ({args.room}), off_bp {off_bp:+.4f} s")
    print(fmt(out["latency"], "latency"))
    st = out["status"]
    if st.get("replies"):
        print(f"B's status over {st['replies']} replies (after the first {st['skipped_first_s']:g} s, {st['errors']} errors): "
              f"fps p5 / p50 / p95 {st['fps']['p5']} / {st['fps']['p50']} / {st['fps']['p95']}, "
              f"rx_kb_per_s {st['rx_kb_per_s']['min']}-{st['rx_kb_per_s']['max']} (p50 {st['rx_kb_per_s']['p50']}), "
              f"dropped {st['dropped_last']} (due {st['dropped_due_last']}), "
              f"frames with a person {st['frames_with_person_share']}, CPU {st['cpu_pct']['min']}-{st['cpu_pct']['max']} %, "
              f"BPU cores {st['bpu_core_ratio']}, restarts {st['restarts_max']}, A reachable {st['a_reachable_all']}, "
              f"off_ab {st['off_ab']}, kps_conf_min {st['kps_conf_min']}")
    else:
        print("B's status: no status.jsonl beside the recording")
    if not args.no_write:
        path = run / f"latency_{args.room}.json"
        path.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"written: {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
