"""What the pipeline made of a replayed clip (scripts/replay_e2e.py), on the clip's
own time axis, against the clip's annotation -- and why it differs where it does.

    python scripts/replay_timeline.py --run data/e2e_replay/desk_walk_<time> [--offset -1.268]

Reads the run directory: ``summary.json``, ``obs.jsonl`` (record_obs.py), ``history.db``
(the pipeline's ``segments`` and ``events``), ``pipeline.log`` (the clock offset
``off_bp`` the pipeline measured; ``--offset`` overrides it).  The records are also fed
through a fresh ``pc.pipeline.Pipeline`` offline, with the same config and offset, to
follow every record: the output ``trace.csv`` has, per room1 record, the clip time,
the room's occupancy, the confirmed and the raw posture, whether the person is held,
the sit timer and the alert.  The segments that offline pass produces are compared with
the ones the live run wrote; they should be the same.

Clip time: A (the PC) hands frame n out ``(ts[n] - ts[0])`` seconds after frame 0
(``a_edge/sources.py``, by the clip's ``.ts``), and every record carries A's ``a_seq``,
so a record's clip time is ``ts[a_seq - 1] - ts[0]`` whatever the clocks did -- with
``--a-sample-every k`` (summary.json; 1 before 2026-12-23, 2 since, as the Raspberry
Pi sends) A sends every kth frame and ``a_seq`` counts the frames sent, so it is
``ts[(a_seq - 1) k] - ts[0]``.  That holds only while A's main loop sees every frame
of the clip: A numbers the frames it processes, not the frames the source produced
(``a_edge/preprocess.py``), so one frame skipped because the loop was busy shifts
every later record by k frames, and this tool cannot tell.  Nothing in the replays of
2026-12-23 points that way (the pace error is tens of milliseconds), but it is not
proved either; the source frame number in the frame header would make it exact.
``ts[(a_seq - 1) k] - ts[0]``.  The pipeline's times are the PC's wall clock; the
origin ``T0`` (the PC time of clip time 0) is the median of ``t_cap - off_bp -
clip_time(a_seq)`` over the records, and the spread of that difference says how well
the replay kept the recorded pace end to end (A's sleeps, the A -> B hop, the clock
offset).  Since 2026-12-23 a replay stamps ``t_cap`` with the frame's planned time
(``a_edge/sources.py``), so that spread is the steadiness of the clock offset and of
A's start, no longer the jitter of handing frames out (``--a-handout-ts`` keeps the
old meaning).

The annotation is a draft (design.md 7, ``docs/dataset/annotations/<clip>_room1.csv``);
per row this prints what the pipeline saw inside it: the share of records with a person
(or a held one), nobody, no signal; the share of each confirmed posture; and how the sit
timer ran.  Writes ``timeline.json`` and ``trace.csv`` next to the recording.

Runs on the PC.
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sqlite3
import statistics
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from a_edge.sources import read_capture_stamps  # noqa: E402
from common.protocol import decode_obs_message  # noqa: E402
from pc.pipeline import Pipeline  # noqa: E402
from pc.records import Recording  # noqa: E402

OUT_OF_VIEW = "out_of_view"
OFF_BP_RE = re.compile(r"off_bp ([+-]\d+\.\d+) s")
TRACE_FIELDS = ["clip_t", "t_pc", "a_seq", "seq", "occupancy", "n_persons", "person_id", "posture", "posture_raw",
                "held", "sit_s", "sit_break_s", "sit_alert", "n_kps_visible", "score"]


def pct(values, q):
    return round(float(np.percentile(np.asarray(values, np.float64), q)), 1) if len(values) else None


def read_annotation(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(l for l in f if l.strip() and not l.lstrip().startswith("#")))
    for r in rows:
        r["t_start"], r["t_end"] = float(r["t_start"]), float(r["t_end"])
    return rows


def offset_from_log(path: Path) -> float | None:
    """The last ``off_bp`` the pipeline logged (its clock probe, design.md 6)."""
    found = OFF_BP_RE.findall(path.read_text(encoding="utf-8", errors="replace")) if path.is_file() else []
    return float(found[-1]) if found else None


def db_rows(path: Path) -> tuple[list[dict], list[dict], dict]:
    """``(segments, events, session)`` of the one session in a history.db."""
    con = sqlite3.connect(f"file:{path.as_posix()}?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    try:
        sessions = [dict(r) for r in con.execute("SELECT * FROM sessions ORDER BY id")]
        segs = [dict(r) for r in con.execute("SELECT * FROM segments ORDER BY room, t_start, id")]
        events = [dict(r) for r in con.execute("SELECT * FROM events ORDER BY t_start, id")]
    finally:
        con.close()
    if len(sessions) != 1:
        raise ValueError(f"{path}: {len(sessions)} sessions, expected exactly one")
    for e in events:
        e["data"] = json.loads(e["data"]) if e.get("data") else {}
    return segs, events, sessions[0]


def room1_records(recording: Recording):
    """``[(ObsRecord, t_rx)]`` of room1 in arrival order; other rooms and topics skipped."""
    out = []
    for parts, t_rx in recording.messages:
        if bytes(parts[0]) == b"obs":
            rec = decode_obs_message(parts)
            if rec.room == "room1":
                out.append((rec, t_rx))
    return out


def source_index(a_seq: int, sample_every: int = 1) -> int | None:
    """The clip's frame a record's ``a_seq`` stands for (0-based): A numbers the
    frames it sends, and sends every ``sample_every``-th frame of the clip."""
    if a_seq is None or a_seq < 1:
        return None
    return (a_seq - 1) * int(sample_every)


def time_base(records, stamps: list[float], off_bp: float, sample_every: int = 1) -> dict:
    """The origin ``T0`` (PC wall clock of clip time 0) and how tightly the records sit
    on the recorded pace."""
    rel = [s - stamps[0] for s in stamps]
    diffs, t_caps = [], []
    for rec, _t_rx in records:
        i = source_index(rec.a_seq, sample_every)
        if i is None or i >= len(stamps) or rec.t_cap is None:
            continue
        diffs.append((rec.t_cap - off_bp) - rel[i])
    if not diffs:
        raise ValueError("no room1 record with a_seq and t_cap: nothing to place the clip by")
    t0 = statistics.median(diffs)
    err = [(d - t0) * 1000.0 for d in diffs]
    return {"t0": t0, "records_placed": len(diffs), "pace_error_ms": {"p50": pct(np.abs(err), 50),
                                                                     "p95": pct(np.abs(err), 95),
                                                                     "max": round(float(max(np.abs(err))), 1)}}


def clip_time(a_seq, stamps: list[float], sample_every: int = 1) -> float | None:
    i = source_index(a_seq, sample_every)
    if i is None or i >= len(stamps):
        return None
    return stamps[i] - stamps[0]


def offline_trace(recording: Recording, stamps: list[float], config: dict, off_bp: float, t0: float,
                  sample_every: int = 1) -> tuple[list, list, list, int]:
    """``(trace, segments, events, n_records)``: the recording through a fresh pipeline.
    ``trace``: one dict per room1 obs (TRACE_FIELDS); ``segments``: the timeline's
    closed segments in clip time; ``events``: the prolonged-sit alerts in clip time."""
    pipe = Pipeline(config, clock_offset=off_bp)
    trace = []
    rx0 = recording.messages[0][1]
    n = 0
    last_tick = float("-inf")
    for parts, wall in recording.messages:
        # the live loop looks for a silent room every link.tick_s (0.25 s); the same here, on the
        # recorded receive times, so a room goes unknown (and its segments close) as it did live
        if wall - rx0 - last_tick >= 0.25:
            pipe.tick(wall - rx0, wall)
            last_tick = wall - rx0
        rec = pipe.feed_parts(parts, rx=wall - rx0, wall=wall)
        if rec is None or rec.room != "room1":
            continue
        n += 1
        snap = pipe.snapshot(now=wall - rx0, wall=wall)["rooms"]["room1"]
        ctime = clip_time(rec.a_seq, stamps, sample_every)
        persons = snap["persons"]
        p = persons[0] if persons else None
        trace.append({
            "clip_t": None if ctime is None else round(ctime, 4), "t_pc": round(rec.t - t0, 4), "a_seq": rec.a_seq,
            "seq": rec.seq, "occupancy": snap["occupancy"], "n_persons": len(persons),
            "person_id": p["id"] if p else None, "posture": p["posture"] if p else None,
            "posture_raw": p["posture_raw"] if p else None, "held": p["held"] if p else None,
            "sit_s": round(p["sit_s"], 3) if p else None, "sit_break_s": p["sit_break_s"] if p else None,
            "sit_alert": bool(p["sit_alert"]) if p else None,
            "n_kps_visible": sum(1 for k in p["kps"] if k[2] > 0) if p else 0,
            "score": round(max((q.score for q in rec.persons), default=0.0), 3)})
    last_wall = recording.messages[-1][1]
    pipe.tick(last_wall - rx0 + 5.0, last_wall + 5.0)       # after the recording: a silent room is unknown by now
    events = [{"t_fired": round(e["t"] - t0, 2), "t_start": round(e["t_start"] - t0, 2),
               "sit_s_at_fire": round(e["data"].get("sit_s", 0.0), 1), "person_id": e["person_id"]}
              for e in pipe.snapshot()["events"] if e["type"] == "prolonged_sit"]
    segments = sorted([{"person_id": s.person_id, "t_start": round(s.t_start - t0, 2), "t_end": round(s.t_end - t0, 2),
                        "posture": s.posture, "motion": s.motion, "location": s.location,
                        "duration": round(s.duration, 2)} for s in pipe._timeline.segments],   # noqa: SLF001 - the analysis reads the timeline
                      key=lambda s: (s["person_id"], s["t_start"]))
    pipe.close()
    return trace, segments, events, n


def label_runs(segments: list[dict]) -> list[dict]:
    """Segments of one person with all three labels unchanged, joined -- a split at
    identical labels (the pipeline cuts one when its time base steps back, as it does
    when the first clocked record follows unclocked ones) is no other timeline."""
    out = []
    for s in sorted(segments, key=lambda s: (s["person_id"], s["t_start"])):
        labels = (s["posture"], s["motion"], s["location"])
        if out and out[-1]["person_id"] == s["person_id"] and out[-1]["labels"] == labels \
                and s["t_start"] - out[-1]["t_end"] < 0.5:
            out[-1]["t_end"] = s["t_end"]
        else:
            out.append({"person_id": s["person_id"], "labels": labels, "t_start": s["t_start"], "t_end": s["t_end"]})
    return out


def segments_agree(offline: list[dict], live: list[dict]) -> bool:
    """Whether the offline pass closed the same label runs the live run wrote to its
    history (same person, labels and ends within 0.02 s), order aside."""
    live = [dict(person_id=s["person_id"], t_start=s["clip_start"], t_end=s["clip_end"], posture=s["posture"],
                 motion=s["motion"], location=s["location"]) for s in live]
    a, b = label_runs(offline), label_runs(live)
    if len(a) != len(b):
        return False
    return all(x["person_id"] == y["person_id"] and x["labels"] == y["labels"]
               and abs(x["t_start"] - y["t_start"]) < 0.02 and abs(x["t_end"] - y["t_end"]) < 0.02 for x, y in zip(a, b))


def posture_runs(segments: list[dict]) -> list[dict]:
    """Consecutive segments of one person with one posture, merged (the pipeline also
    splits on motion and location)."""
    runs = []
    for s in segments:
        if s["posture"] == "empty":                       # the timeline has no such label; kept for clarity
            continue
        if runs and runs[-1]["person_id"] == s["person_id"] and runs[-1]["posture"] == s["posture"] \
                and s["t_start"] - runs[-1]["t_end"] < 0.5:
            runs[-1]["t_end"], runs[-1]["segments"] = s["t_end"], runs[-1]["segments"] + 1
        else:
            runs.append({"person_id": s["person_id"], "posture": s["posture"], "t_start": s["t_start"],
                         "t_end": s["t_end"], "segments": 1})
    return runs


def share(n: int, total: int) -> float | None:
    return round(100.0 * n / total, 1) if total else None


def per_annotation_row(rows: list[dict], trace: list[dict]) -> list[dict]:
    """What the trace shows inside every annotation row."""
    out = []
    for r in rows:
        inside = [x for x in trace if x["clip_t"] is not None and r["t_start"] <= x["clip_t"] < r["t_end"]]
        n = len(inside)
        occ = Counter(x["occupancy"] for x in inside)
        post = Counter(x["posture"] for x in inside if x["occupancy"] in ("present", "hold"))
        sits = [x["sit_s"] for x in inside if x["sit_s"]]
        out.append({"annotation": r["posture"], "t_start": r["t_start"], "t_end": r["t_end"], "records": n,
                    "present_pct": share(occ.get("present", 0), n), "hold_pct": share(occ.get("hold", 0), n),
                    "empty_pct": share(occ.get("empty", 0), n), "unknown_pct": share(occ.get("unknown", 0), n),
                    "posture_pct": {k: share(v, sum(post.values())) for k, v in post.most_common()},
                    "sit_s_max": round(max(sits), 1) if sits else 0.0,
                    "sit_s_end": round(sits[-1], 1) if sits else 0.0,
                    "alerts": sum(1 for x in inside if x["sit_alert"] and not any(
                        y["sit_alert"] for y in inside[:inside.index(x)])),
                    "first_present_t": next((x["clip_t"] for x in inside if x["occupancy"] == "present"), None),
                    "last_present_t": next((x["clip_t"] for x in reversed(inside) if x["occupancy"] == "present"), None),
                    "first_empty_t": next((x["clip_t"] for x in inside if x["occupancy"] == "empty"), None)})
    return out


def sit_episodes(trace: list[dict]) -> list[dict]:
    """Every run of the sit timer: when the sit began (trace time minus timer), how far
    it got, when the alert fired, when it ended and why (stood, gone, no signal)."""
    episodes, cur = [], None
    for x in trace:
        if x["clip_t"] is None:
            continue
        if x["sit_s"] and x["sit_s"] > 0:
            if cur is None:
                cur = {"t_first_counted": round(x["clip_t"], 2), "t_sit_began": round(x["clip_t"] - x["sit_s"], 2),
                       "person_id": x["person_id"], "sit_s_max": x["sit_s"], "t_fired": None, "breaks": []}
                episodes.append(cur)
            cur["person_id"] = x["person_id"]
            cur["sit_s_max"] = max(cur["sit_s_max"], x["sit_s"])
            if x["sit_alert"] and cur["t_fired"] is None:
                cur["t_fired"] = round(x["clip_t"], 2)
            if x["sit_break_s"] is not None:
                if not cur["breaks"] or cur["breaks"][-1][1] is not None:
                    cur["breaks"].append([round(x["clip_t"], 2), None])
            elif cur["breaks"] and cur["breaks"][-1][1] is None:
                cur["breaks"][-1][1] = round(x["clip_t"], 2)
            cur["t_last_counted"] = round(x["clip_t"], 2)
            cur["last_state"] = x["posture"]
        elif cur is not None:
            cur["t_ended"] = round(x["clip_t"], 2)
            cur["ended_as"] = f"{x['occupancy']}/{x['posture']}"
            cur["sit_s_max"] = round(cur["sit_s_max"], 1)
            cur = None
    if cur is not None:                                   # still counting at the end of the recording
        cur["t_ended"], cur["ended_as"] = None, "still counting when the recording ended"
        cur["sit_s_max"] = round(cur["sit_s_max"], 1)
    return episodes


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="a replayed clip's timeline against its annotation")
    ap.add_argument("--run", type=Path, required=True, help="the run directory of scripts/replay_e2e.py")
    ap.add_argument("--clip", default=None, help="default: summary.json's clip")
    ap.add_argument("--clips", type=Path, default=ROOT / "data" / "clips")
    ap.add_argument("--annotations", type=Path, default=ROOT / "docs" / "dataset" / "annotations")
    ap.add_argument("--offset", type=float, default=None, help="off_bp in seconds (default: pipeline.log's last value)")
    ap.add_argument("--no-trace", action="store_true", help="skip the offline pass through a fresh pipeline")
    args = ap.parse_args(argv)

    summary = json.loads((args.run / "summary.json").read_text(encoding="utf-8"))
    clip = args.clip or summary["clip"]
    try:
        stamps = read_capture_stamps(args.clips / "room1" / f"{clip}.ts")
        rows = read_annotation(args.annotations / f"{clip}_room1.csv")
        recording = Recording(args.run / "obs.jsonl")
    except (OSError, ValueError) as e:
        print(f"cannot read the inputs: {e}", file=sys.stderr)
        return 2
    records = room1_records(recording)
    if not records:
        print(f"no room1 record in {args.run / 'obs.jsonl'}", file=sys.stderr)
        return 1
    sample_every = int(summary.get("a_sample_every", 1) or 1)     # the replays before 2026-12-23 sent every frame
    if sample_every < 1:
        print(f"summary.json: a_sample_every {sample_every} is not a frame stride", file=sys.stderr)
        return 2
    off_bp = args.offset if args.offset is not None else offset_from_log(args.run / "pipeline.log")
    if off_bp is None:
        print("no off_bp: none in pipeline.log and no --offset", file=sys.stderr)
        return 2
    tb = time_base(records, stamps, off_bp, sample_every)
    t0 = tb["t0"]
    segs_db, events_db, session = db_rows(args.run / "history.db")
    for s in segs_db:
        s["clip_start"], s["clip_end"] = round(s["t_start"] - t0, 2), round(s["t_end"] - t0, 2)
    for e in events_db:
        e["clip_start"] = round(e["t_start"] - t0, 2)
        e["clip_fired"] = round(e["t_start"] + e["data"].get("sit_s", 0.0) - t0, 2)   # t = t_start + sit_s
        e["clip_end"] = None if e["t_end"] is None else round(e["t_end"] - t0, 2)

    report = {"run": str(args.run), "clip": clip, "off_bp_s": off_bp, "time_base": tb, "a_sample_every": sample_every,
              "records_room1": len(records),
              "records_with_person": sum(1 for r, _ in records if r.persons),
              "a_seq_span": [min(r.a_seq for r, _ in records if r.a_seq), max(r.a_seq for r, _ in records if r.a_seq)],
              "t_cap_null": sum(1 for r, _ in records if r.t_cap is None),
              "db_segments": [{k: s[k] for k in ("room", "person_id", "clip_start", "clip_end", "posture", "motion",
                                                 "location")} for s in segs_db],
              "db_posture_runs": posture_runs([dict(person_id=s["person_id"], posture=s["posture"], t_start=s["clip_start"],
                                                    t_end=s["clip_end"]) for s in segs_db
                                               if s["posture"] != "unknown"]),
              "db_events": [{k: e[k] for k in ("type", "person_id", "clip_start", "clip_fired", "clip_end", "data")}
                            for e in events_db],
              "session": {k: session[k] for k in ("session_b", "started_at", "ended_at") if k in session}}

    if not args.no_trace:
        config = {"sit.min_s": summary["sit_min_s"]}
        for pair in summary.get("extra_set", []):
            key, value = pair.split("=", 1)
            try:
                value = json.loads(value)
            except ValueError:
                pass
            config[key] = value
        trace, segs_off, events_off, n = offline_trace(recording, stamps, config, off_bp, t0, sample_every)
        with open(args.run / "trace.csv", "w", encoding="utf-8", newline="") as f:
            w = csv.DictWriter(f, fieldnames=TRACE_FIELDS)
            w.writeheader()
            w.writerows(trace)
        report["offline"] = {
            "records": n, "posture_runs": posture_runs(segs_off),
            "events": events_off,
            "same_as_live_segments": segments_agree(segs_off, segs_db),
            "per_annotation_row": per_annotation_row(rows, trace),
            "sit_episodes": sit_episodes(trace),
        }
    (args.run / "timeline.json").write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"clip {clip}: {len(stamps)} frames, {stamps[-1] - stamps[0]:.2f} s; {len(records)} room1 records, "
          f"{report['records_with_person']} with a person; off_bp {off_bp:+.4f} s")
    e = tb["pace_error_ms"]
    print(f"pace: {tb['records_placed']} records placed on the clip's time axis, |error| p50 {e['p50']} ms, "
          f"p95 {e['p95']} ms, max {e['max']} ms")
    print("\nposture runs the live pipeline wrote (clip seconds):")
    for r in report["db_posture_runs"]:
        print(f"  {r['t_start']:7.2f} - {r['t_end']:7.2f}  {r['posture']:8s} person {r['person_id']} ({r['segments']} segments)")
    print("\nprolonged-sit events the live pipeline wrote:")
    for ev in report["db_events"]:
        print(f"  sit began {ev['clip_start']:.2f}, fired {ev['clip_fired']:.2f} (sat {ev['data'].get('sit_s')} s), "
              f"ended {ev['clip_end']}")
    if not report["db_events"]:
        print("  none")
    if "offline" in report:
        o = report["offline"]
        print(f"\noffline pass: {o['records']} records, segments the same as live: {o['same_as_live_segments']}")
        print("\nper annotation row:")
        for r in o["per_annotation_row"]:
            print(f"  {r['t_start']:7.2f} - {r['t_end']:7.2f} {r['annotation']:12s} records {r['records']:4d}  "
                  f"present {r['present_pct']}%  hold {r['hold_pct']}%  empty {r['empty_pct']}%  "
                  f"unknown {r['unknown_pct']}%  posture {r['posture_pct']}  sit max {r['sit_s_max']}  "
                  f"first present {r['first_present_t']}  last present {r['last_present_t']}  "
                  f"first empty {r['first_empty_t']}")
        print("\nsit episodes:")
        for s in o["sit_episodes"]:
            print(f"  began {s['t_sit_began']:.2f}, counted to {s['sit_s_max']} s, fired {s['t_fired']}, "
                  f"ended {s.get('t_ended')} as {s.get('ended_as')}, breaks {s['breaks']}")
    print(f"\nwritten: {args.run / 'timeline.json'}" + ("" if args.no_trace else f", {args.run / 'trace.csv'}"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
