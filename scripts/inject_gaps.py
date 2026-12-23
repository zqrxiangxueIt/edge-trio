"""Missed detections and outages injected into a recorded replay, offline, on the PC.

    python scripts/inject_gaps.py --run data/e2e_replay/desk_walk_<time>
    python scripts/inject_gaps.py --run data/e2e_replay/desk_walk_<time> --empty 170:3 --empty 170:5
    python scripts/inject_gaps.py --run data/e2e_replay/desk_walk_<time> --outage 170:10.7 --out data/gap_170_10.7.jsonl

The checks of docs/optimization-plan.md (items 4 and 6) on the desk_walk replay, without a board:
the same recording, the same clock offset and the same config as the run, once as it was recorded
and once with a gap put in.  Without --empty / --outage it only prints the reference numbers.

Gaps, on the clip's time axis (a record's clip time is the capture stamp of A's frame ``a_seq``
less the first one's, as scripts/replay_timeline.py places it):

* ``--empty T:G``  a missed detection of G seconds from T.  Inside [T, T+G) the model sees nobody,
  so B sends what it sends then: an explicit empty record at once, then one every 1 / empty_fps.
  Every record inside the window gives way to that cadence.
* ``--outage T:G``  no record at all for G seconds from T (the X3 off the Wi-Fi: nothing reaches
  the PC and B gets no frame either).  Every record inside [T, T+G) is removed.

In both, B's tracker sees no detection from the last person record before the window to the first
one after it: shorter than its max_age (2 s, common/tracker.py) and the person keeps their id,
longer and they are back under a NEW id (``id + id_offset``, 1005 for 5).  Kept records are not
touched: their ``seq`` and ``a_seq`` keep the numbering B gave them, so the gaps show in the loss
counts.

What is printed (and written with --json): the prolonged-sit alerts; the sit timer on each side of
every injected gap; the time usage; the label runs; where each person's segments end against their
last sighting; how far the sit timer ran while the posture was not sitting; what each annotation
row saw; and the three numbers of the plan's item 4 -- "vigorous" in the still sit, the standing
stretch that is not still, the walking stretch that is walking -- plus the keypoint jitter and the
frame-by-frame agreement with the draft annotation.

The offline pass follows the live loop: the watchdog runs every link.tick_s (0.25 s), through the
silent stretches too, so a room is "unknown" after offline_s without records as it is live.

Runs on the PC; nothing here touches a device.  The recording and the clip's .ts are not in the repo.
"""

from __future__ import annotations

import argparse
import csv
import dataclasses
import importlib.util
import json
import math
import statistics
import sys
import tempfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from a_edge.sources import read_capture_stamps  # noqa: E402
from common.protocol import decode_obs_message, encode_obs_message  # noqa: E402
from common.tracker import PERSON_LOST_S  # noqa: E402
from pc.history import HistoryStore  # noqa: E402
from pc.pipeline import Pipeline, parse_key_values  # noqa: E402
from pc.records import Recording, encode_recording_line  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RT = _load("replay_timeline")          # the clock offset from the log, the annotation, the label runs

TICK_S = 0.25                          # link.tick_s: the live loop's watch on silent rooms
TORSO = (5, 6, 11, 12)                 # shoulders and hips: their centre is what jitter is measured against
# Clip seconds in desk_walk, named by docs/optimization-plan.md (item 4) and research-PC端 (建议 4, 7).
PLAN_WINDOWS = {
    "still_sit_160_228": (160.0, 228.0),       # annotated sitting, still: "vigorous" should be rare
    "standing_94_125": (94.0, 125.0),          # annotated standing, active at the desk: mostly not still
    "walk_in_155.5_159.5": (155.5, 159.5),     # walking in: walking
}
JITTER_WINDOW = (160.5, 228.0)         # the still sit, for the keypoint jitter
TRACE_FIELDS = ["clip_t", "seq", "a_seq", "occupancy", "n_persons", "person_id", "posture", "posture_raw",
                "motion", "held", "sit_s", "sit_break_s", "sit_alert", "last_seen_t"]


class ClipAxis:
    """A record's clip time from its ``a_seq``.  A numbers the frames it sends and sends every
    ``sample_every``-th frame of the clip (1 before 2026-12-23, 2 with A's ``--sample-every 2``),
    so ``a_seq`` k is clip frame ``(k - 1) * sample_every`` and its clip time that frame's capture
    stamp less the first one's."""

    def __init__(self, stamps, sample_every: int = 1) -> None:
        self.stamps = [float(s) for s in stamps]
        self.sample_every = int(sample_every)
        if len(self.stamps) < 2:
            raise ValueError("a clip needs at least two capture timestamps")
        if self.sample_every < 1:
            raise ValueError(f"a_sample_every {sample_every} is not a frame stride")

    def at(self, a_seq) -> float | None:
        """The clip time of A's frame ``a_seq`` (1-based), None past the clip or without one."""
        if a_seq is None or int(a_seq) < 1:
            return None
        i = (int(a_seq) - 1) * self.sample_every
        return None if i >= len(self.stamps) else self.stamps[i] - self.stamps[0]

    def time_base(self, records, off_bp: float) -> float:
        """The origin T0, the PC wall clock of clip time 0: the median over the records that
        have both an ``a_seq`` and a ``t_cap``."""
        diffs = [(rec.t_cap - off_bp) - t for rec, _ in records
                 if rec.t_cap is not None and (t := self.at(rec.a_seq)) is not None]
        if not diffs:
            raise ValueError("no room1 record with a_seq and t_cap: nothing to place the clip by")
        return statistics.median(diffs)


# ------------------------------------------------------------------ injection --

def parse_gap(text: str) -> tuple[float, float]:
    """``"170:10.7"`` -> ``(170.0, 10.7)``: the clip time a gap starts and how long it lasts."""
    head, sep, tail = str(text).partition(":")
    try:
        t0, gap = float(head), float(tail)
    except ValueError as e:
        raise ValueError(f"a gap is T:G in clip seconds, got {text!r}") from e
    if not sep or not (math.isfinite(t0) and math.isfinite(gap)) or t0 < 0.0 or gap <= 0.0:
        raise ValueError(f"a gap is T:G in clip seconds with T >= 0 and G > 0, got {text!r}")
    return t0, gap


def empty_like(rec):
    """The same frame as B sends it when its model finds nobody: an explicit empty record."""
    return dataclasses.replace(rec, persons=())


def _renumber(rec, seen_before: set, alias: dict, id_offset: int):
    """The record as B's tracker hands it out after it forgot the old tracks: every person it
    knew before gets a new id (``id + id_offset``), the same one from record to record."""
    persons = []
    for p in rec.persons:
        if p.id in seen_before:
            p = dataclasses.replace(p, id=alias.setdefault(p.id, p.id + id_offset))
        persons.append(p)
    return dataclasses.replace(rec, persons=tuple(persons))


def _silence(records, axis: ClipAxis, t0: float, gap_s: float) -> tuple:
    """``(t_last_before, t_first_after)``: the clip times of the last person record before the
    window and of the first one from its end on.  B's tracker sees no detection in between."""
    before = after = None
    for rec, _ in records:
        t = axis.at(rec.a_seq)
        if t is None or not rec.persons:
            continue
        if t < t0:
            before = t
        elif t >= t0 + gap_s:
            after = t
            break
    return before, after


def _renumbered(silence_s, tracker_max_age: float) -> bool:
    """Whether B's tracker has forgotten the person: it keeps a track for ``tracker_max_age_s``
    after its last detection (common/tracker.py), so a silence longer than that means a new id."""
    return silence_s is not None and silence_s > tracker_max_age


def inject_empty(records, axis: ClipAxis, t0: float, gap_s: float, *,
                 tracker_max_age: float = PERSON_LOST_S, empty_fps: float = 1.0,
                 id_offset: int = 1000) -> list:
    """A missed detection from clip time ``t0`` for ``gap_s`` seconds.

    ``records``: ``[(ObsRecord, rx_wall)]`` of one room in arrival order.  Returns the new list:
    inside the window only the empty records B would send (the first at once, then one every
    ``1 / empty_fps`` s by receive time); from the end of the window on, a person the tracker
    still knows keeps their id, one it has forgotten comes back under a new one -- the tracker
    forgets after ``tracker_max_age`` without a detection, counted from the last person record
    before the window to the first one after it.
    """
    if empty_fps <= 0:
        raise ValueError("empty_fps must be > 0")
    before, after = _silence(records, axis, t0, gap_s)
    renumber = _renumbered(None if before is None or after is None else after - before, tracker_max_age)
    out, next_empty, seen_before, alias = [], None, set(), {}
    for rec, wall in records:
        t = axis.at(rec.a_seq)
        if t is not None and t < t0:
            seen_before.update(p.id for p in rec.persons)
        if t is not None and t0 <= t < t0 + gap_s:
            if next_empty is None or wall - next_empty >= 1.0 / empty_fps - 1e-9:
                out.append((empty_like(rec), wall))
                next_empty = wall
            continue
        if renumber and t is not None and t >= t0 + gap_s and rec.persons:
            rec = _renumber(rec, seen_before, alias, id_offset)
        out.append((rec, wall))
    return out


def inject_outage(records, axis: ClipAxis, t0: float, gap_s: float, *,
                  tracker_max_age: float = PERSON_LOST_S, id_offset: int = 1000) -> list:
    """No record at all from clip time ``t0`` for ``gap_s`` seconds (the link is down); a person
    back after more than ``tracker_max_age`` without a detection comes under a new id."""
    before, after = _silence(records, axis, t0, gap_s)
    renumber = _renumbered(None if before is None or after is None else after - before, tracker_max_age)
    out, seen_before, alias = [], set(), {}
    for rec, wall in records:
        t = axis.at(rec.a_seq)
        if t is not None and t0 <= t < t0 + gap_s:
            continue
        if t is not None and t < t0:
            seen_before.update(p.id for p in rec.persons)
        if renumber and t is not None and t >= t0 + gap_s and rec.persons:
            rec = _renumber(rec, seen_before, alias, id_offset)
        out.append((rec, wall))
    return out


def _inside(records, axis: ClipAxis, t0: float, gap_s: float) -> int:
    return sum(1 for r, _ in records if (t := axis.at(r.a_seq)) is not None and t0 <= t < t0 + gap_s)


def apply_gaps(records, axis: ClipAxis, gaps, **kw) -> tuple[list, list]:
    """``gaps``: ``[("empty" | "outage", t0, gap_s)]``, applied in order.  Returns the records and
    a description of each gap: the records inside the window before and after."""
    done = []
    for kind, t0, gap_s in gaps:
        inside = _inside(records, axis, t0, gap_s)
        common = {"tracker_max_age": kw.get("tracker_max_age", PERSON_LOST_S), "id_offset": kw.get("id_offset", 1000)}
        if kind == "empty":
            records = inject_empty(records, axis, t0, gap_s, empty_fps=kw.get("empty_fps", 1.0), **common)
        elif kind == "outage":
            records = inject_outage(records, axis, t0, gap_s, **common)
        else:
            raise ValueError(f"unknown gap kind {kind!r}")
        done.append({"kind": kind, "t0": t0, "gap_s": gap_s, "records_before": inside,
                     "records_after": _inside(records, axis, t0, gap_s)})
    return records, done


def encode(records) -> list:
    """``[(parts, rx_wall)]`` of records, as ``Recording.messages`` gives them."""
    return [(encode_obs_message(rec), wall) for rec, wall in records]


def write_recording(path: Path, messages) -> int:
    """The messages as a recording (record_obs.py's format); returns how many were written."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for parts, wall in messages:
            f.write(encode_recording_line("obs", wall, parts[1:]) + "\n")   # the topic part excluded
    return len(messages)


# -------------------------------------------------------------------- replay --

def replay(messages, config: dict, off_bp: float, t0: float, axis: ClipAxis) -> dict:
    """The messages through a fresh Pipeline, as the live loop would see them.

    Returns ``trace`` (one dict per room1 record: TRACE_FIELDS plus ``persons``, the room's persons
    as the snapshot has them, smoothed keypoints included), the ``segments`` in clip time, the
    prolonged-sit ``events`` in clip time, the live ``usage`` and the one the history stored.
    """
    tmp = tempfile.TemporaryDirectory()        # not pytest's tmp_path: not writable on this machine
    try:
        store = HistoryStore(Path(tmp.name) / "history.db")
        pipe = Pipeline(config, clock_offset=off_bp, history=store)
        rx0 = messages[0][1]
        trace, last_tick = [], None
        for parts, wall in messages:
            rx = wall - rx0
            while last_tick is None or rx - last_tick >= TICK_S:      # the watchdog, also through a silence
                last_tick = rx if last_tick is None else last_tick + TICK_S
                pipe.tick(last_tick, last_tick + rx0)
            rec = pipe.feed_parts(parts, rx=rx, wall=wall)
            if rec is None or rec.room != "room1":
                continue
            room = pipe.snapshot(now=rx, wall=wall)["rooms"]["room1"]
            persons = room["persons"]
            p = persons[0] if persons else None
            trace.append({
                "clip_t": axis.at(rec.a_seq), "seq": rec.seq, "a_seq": rec.a_seq,
                "occupancy": room["occupancy"], "n_persons": len(persons),
                "person_id": p["id"] if p else None, "posture": p["posture"] if p else None,
                "posture_raw": p["posture_raw"] if p else None, "motion": p["motion"] if p else None,
                "held": p["held"] if p else None, "sit_s": p["sit_s"] if p else None,
                "sit_break_s": p["sit_break_s"] if p else None, "sit_alert": bool(p["sit_alert"]) if p else None,
                "last_seen_t": p["last_seen_t"] if p else None, "persons": persons})
        last_rx = messages[-1][1] - rx0
        pipe.tick(last_rx + 5.0, messages[-1][1] + 5.0)                # after the recording the room is silent
        pipe.close()                                                   # files the history as at the end of a session
        (session_row,) = store.sessions()
        stored = store.usage(session_row["id"])
        store.close()
        snap = pipe.snapshot()
    finally:
        tmp.cleanup()
    return {"trace": trace,
            "segments": sorted([{"person_id": s.person_id, "t_start": s.t_start - t0, "t_end": s.t_end - t0,
                                 "posture": s.posture, "motion": s.motion, "location": s.location,
                                 "duration": s.duration} for s in pipe._timeline.segments],   # noqa: SLF001 - the analysis reads the timeline
                                key=lambda s: (s["person_id"], s["t_start"])),
            "events": [{"t_fired": e["t"] - t0, "t_start": e["t_start"] - t0,
                        "t_end": None if e["t_end"] is None else e["t_end"] - t0,
                        "person_id": e["person_id"], "sit_s_at_fire": e["data"].get("sit_s", 0.0)}
                       for e in snap["events"] if e["type"] == "prolonged_sit"],
            "usage": snap["usage"], "usage_stored": stored}


# ------------------------------------------------------------------- metrics --

def _round(v, n=3):
    return None if v is None else round(float(v), n)


def pct(values, q) -> float | None:
    return None if not len(values) else float(np.percentile(np.asarray(values, np.float64), q))


def seen(x: dict):
    """The main person of a trace row when the record itself showed them (not held)."""
    p = x["persons"][0] if x["persons"] else None
    return p if p is not None and not p["held"] and x["clip_t"] is not None else None


def sit_counter_while_not_sitting(trace) -> list:
    """Every stretch of the main person with a sit timer above zero while the confirmed posture
    is not sitting: when it began and ended, and how far the timer ran in between."""
    eps, cur = [], None
    for x in trace:
        p = x["persons"][0] if x["persons"] else None
        if x["clip_t"] is None or p is None or p["posture"] == "sitting" or not p["sit_s"]:
            cur = None
            continue
        if cur is None:
            cur = {"person_id": p["id"], "t_start": round(x["clip_t"], 2), "sit_s_first": p["sit_s"],
                   "sit_s_max": p["sit_s"], "posture": p["posture"]}
            eps.append(cur)
        cur["t_end"], cur["sit_s_max"] = round(x["clip_t"], 2), max(cur["sit_s_max"], p["sit_s"])
    for e in eps:
        e["sit_s_first"], e["sit_s_max"] = _round(e["sit_s_first"], 2), _round(e["sit_s_max"], 2)
    return eps


def departures(trace, segments) -> list:
    """Per person: when they were last seen and where their last segment ends -- the trailing
    hold, if any, is time they were shown without being seen."""
    last = {}
    for x in trace:
        if x["clip_t"] is None:
            continue
        for p in x["persons"]:
            if not p["held"]:
                last[p["id"]] = max(last.get(p["id"], -math.inf), x["clip_t"])
    out = []
    for pid, t_seen in sorted(last.items()):
        end = max((s["t_end"] for s in segments if s["person_id"] == pid), default=None)
        out.append({"person_id": pid, "last_seen": _round(t_seen, 2), "segment_end": _round(end, 2),
                    "after_last_sighting": None if end is None else _round(end - t_seen, 2)})
    return out


def window_labels(trace, lo: float, hi: float) -> dict:
    """Confirmed motion labels of the main person seen inside [lo, hi): the share of records and
    the share of counted time (each record: the interval to the next one)."""
    rows = [x for x in trace if seen(x) is not None and lo <= x["clip_t"] < hi]
    if not rows:
        return {"records": 0}
    n, seconds = Counter(), Counter()
    for a, b in zip(rows, rows[1:] + [None]):
        n[a["persons"][0]["motion"]] += 1
        seconds[a["persons"][0]["motion"]] += 0.0 if b is None else max(0.0, b["clip_t"] - a["clip_t"])
    total = sum(seconds.values())
    return {"records": len(rows),
            "by_record_pct": {k: _round(100.0 * v / len(rows), 1) for k, v in n.most_common()},
            "by_time_pct": {k: _round(100.0 * v / total, 1) for k, v in seconds.most_common()}}


def kps_jitter(trace, lo: float, hi: float, max_dt: float = 0.2) -> dict:
    """Frame-to-frame displacement of every visible joint relative to the torso centre, between
    two sightings of the same person at most ``max_dt`` apart, in pixels."""
    ser = [x for x in trace if seen(x) is not None and lo <= x["clip_t"] <= hi]
    disp = []
    for a, b in zip(ser, ser[1:]):
        ka, kb = (np.asarray(x["persons"][0]["kps"], np.float64) for x in (a, b))
        if a["persons"][0]["id"] != b["persons"][0]["id"] or b["clip_t"] - a["clip_t"] > max_dt:
            continue
        ca, cb = ka[TORSO, :2].mean(axis=0), kb[TORSO, :2].mean(axis=0)
        vis = (ka[:, 2] > 0) & (kb[:, 2] > 0)
        disp.extend(np.linalg.norm(kb[:, :2] - cb - (ka[:, :2] - ca), axis=1)[vis])
    if not disp:
        return {"pairs": 0}
    return {"pairs": len(ser) - 1, "p50": _round(pct(disp, 50), 2), "p90": _round(pct(disp, 90), 2),
            "p99": _round(pct(disp, 99), 2)}


def agreement(trace, rows) -> dict:
    """Frame by frame against the draft annotation, where it says sitting or standing and the
    person was seen: how often the confirmed label is that, how often it is unknown."""
    n = ok = unknown = 0
    for x in trace:
        p = seen(x)
        if p is None:
            continue
        want = next((r["posture"] for r in rows if r["t_start"] <= x["clip_t"] < r["t_end"]), None)
        if want not in ("sitting", "standing"):
            continue
        n += 1
        ok += p["posture"] == want
        unknown += p["posture"] == "unknown"
    return {"records": n, "agree": _round(ok / n, 4) if n else None, "unknown": _round(unknown / n, 4) if n else None}


def gap_sides(trace, gaps) -> list:
    """The sit timer of the main person at their last sighting before each gap and at their first
    one after it, and what the room showed inside the gap."""
    out = []
    for kind, t0, gap_s in gaps:
        before = [x for x in trace if seen(x) is not None and x["clip_t"] < t0]
        inside = [x for x in trace if x["clip_t"] is not None and t0 <= x["clip_t"] < t0 + gap_s]
        after = [x for x in trace if seen(x) is not None and x["clip_t"] >= t0 + gap_s]
        b = before[-1]["persons"][0] if before else None
        a = after[0]["persons"][0] if after else None
        out.append({"kind": kind, "t0": t0, "gap_s": gap_s, "records_inside": len(inside),
                    "occupancy_inside": dict(Counter(x["occupancy"] for x in inside)),
                    "t_before": _round(before[-1]["clip_t"]) if before else None,
                    "sit_s_before": _round(b["sit_s"], 2) if b else None,
                    "id_before": b["id"] if b else None,
                    "t_after": _round(after[0]["clip_t"]) if after else None,
                    "sit_s_after": _round(a["sit_s"], 2) if a else None,
                    "id_after": a["id"] if a else None, "posture_after": a["posture"] if a else None,
                    "max_sit_next_60_s": _round(max((x["persons"][0]["sit_s"] for x in after
                                                     if x["clip_t"] < t0 + gap_s + 60.0), default=None), 2)})
    return out


def metrics(result: dict, gaps=(), rows=()) -> dict:
    """The numbers the plan's items 4 and 6 are checked against, from one replay."""
    trace, segs, usage = result["trace"], result["segments"], result["usage"]
    rounded = lambda rs: [{k: (_round(v, 2) if isinstance(v, float) else v) for k, v in r.items()} for r in rs]  # noqa: E731
    m = {"records": len(trace), "events": result["events"], "usage": usage, "usage_stored": result["usage_stored"],
         "posture_runs": rounded(RT.posture_runs(segs)), "label_runs": rounded(RT.label_runs(segs)),
         "ids": sorted({s["person_id"] for s in segs}),
         "departures": departures(trace, segs), "sit_counter_while_not_sitting": sit_counter_while_not_sitting(trace),
         "sit_episodes": RT.sit_episodes([{**x, "sit_s": x["sit_s"] or 0.0} for x in trace if x["clip_t"] is not None]),
         "per_annotation_row": RT.per_annotation_row(rows, trace) if rows else [],
         "plan_windows": {name: window_labels(trace, lo, hi) for name, (lo, hi) in PLAN_WINDOWS.items()},
         "kps_jitter_px": kps_jitter(trace, *JITTER_WINDOW)}
    m["after_last_sighting_s"] = _round(sum(d["after_last_sighting"] or 0.0 for d in m["departures"]), 2)
    m["gap_sides"] = gap_sides(trace, gaps)
    if rows:
        m["agreement"] = agreement(trace, rows)
    return m


# ---------------------------------------------------------------------- CLI --

def load_run(run: Path, clips: Path, annotations: Path, clip: str | None = None):
    """``(messages, records, axis, rows, config)`` of a run directory: the recording's messages,
    its room1 records in arrival order, the clip's time axis, the draft annotation and the
    run's config."""
    summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
    clip = clip or summary["clip"]
    axis = ClipAxis(read_capture_stamps(clips / "room1" / f"{clip}.ts"), int(summary.get("a_sample_every", 1) or 1))
    annot = annotations / f"{clip}_room1.csv"
    rows = RT.read_annotation(annot) if annot.is_file() else []
    messages = Recording(run / "obs.jsonl").messages
    if not messages:
        raise ValueError(f"no message in {run / 'obs.jsonl'}")
    records = []
    for parts, wall in messages:
        if bytes(parts[0]) == b"obs":
            rec = decode_obs_message(parts)
            if rec.room == "room1":
                records.append((rec, wall))
    if not records:
        raise ValueError(f"no room1 record in {run / 'obs.jsonl'}")
    config = {"sit.min_s": summary["sit_min_s"]}
    for pair in summary.get("extra_set", []):
        key, value = pair.split("=", 1)
        try:
            value = json.loads(value)
        except ValueError:
            pass
        config[key] = value
    return messages, records, axis, rows, config


def fmt(x, n=2) -> str:
    return "-" if x is None else f"{x:.{n}f}"


def print_report(m: dict, title: str) -> None:
    u = m["usage"]
    print(f"\n== {title}: {m['records']} room1 records; persons {m['ids']}")
    print("prolonged-sit alerts: " + (", ".join(f"person {e['person_id']} sat from {e['t_start']:.2f}, fired {e['t_fired']:.2f} "
                                                f"at {e['sit_s_at_fire']:.2f} s" for e in m["events"]) or "none"))
    print(f"usage (live): sit {u['sit_s']:.2f}  stand {u['stand_s']:.2f}  other {u['other_s']:.2f}  unknown {u['unknown_s']:.2f}  "
          f"person {u['person_s']:.2f}  dwell {u['dwell_s']}")
    s = m.get("usage_stored")
    if s:
        print(f"usage (stored in the history): sit {s['sit_s']:.2f}  stand {s['stand_s']:.2f}  other {s['other_s']:.2f}  "
              f"unknown {s['unknown_s']:.2f}  dwell {s['dwell_s']}")
    print("label runs (clip s): person, posture / motion / location, start - end")
    for r in m["label_runs"]:
        print(f"  {r['person_id']}  {r['labels'][0]:13s} {r['labels'][1]:8s} {r['labels'][2]:6s} {r['t_start']:7.2f} - {r['t_end']:7.2f}")
    print("departures: person, last seen, last segment ends, shown after the last sighting")
    for d in m["departures"]:
        print(f"  {d['person_id']}  last seen {fmt(d['last_seen'])}  segment ends {fmt(d['segment_end'])}  "
              f"+{fmt(d['after_last_sighting'])} s")
    print(f"  shown after the last sighting, all persons: {fmt(m['after_last_sighting_s'])} s")
    print("sit timer while the posture is not sitting: person, posture, from - to, timer at start -> max")
    for e in m["sit_counter_while_not_sitting"]:
        print(f"  {e['person_id']}  {e['posture']:13s} {e['t_start']:7.2f} - {e['t_end']:7.2f}  {e['sit_s_first']:.2f} -> {e['sit_s_max']:.2f}")
    if not m["sit_counter_while_not_sitting"]:
        print("  none")
    for r in m["per_annotation_row"]:
        print(f"  {r['t_start']:7.2f} - {r['t_end']:7.2f} {r['annotation']:12s} present {r['present_pct']}%  hold {r['hold_pct']}%  "
              f"empty {r['empty_pct']}%  unknown {r['unknown_pct']}%  posture {r['posture_pct']}  sit max {r['sit_s_max']}")
    print("plan windows: motion label of the person seen, by record / by time")
    for name, w in m["plan_windows"].items():
        print(f"  {name:22s} {w}")
    print(f"keypoint jitter 160.5-228 s (px, joint vs torso centre): {m['kps_jitter_px']}")
    if "agreement" in m:
        print(f"against the draft annotation: {m['agreement']}")
    for g in m["gap_sides"]:
        print(f"gap {g['kind']} {g['t0']} +{g['gap_s']} s: {g['records_inside']} records inside, occupancy {g['occupancy_inside']}; "
              f"sit timer {fmt(g['sit_s_before'])} at {fmt(g['t_before'], 3)} (person {g['id_before']}) -> "
              f"{fmt(g['sit_s_after'])} at {fmt(g['t_after'], 3)} (person {g['id_after']}, {g['posture_after']}); "
              f"max in the next 60 s {fmt(g['max_sit_next_60_s'])}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="missed detections and outages injected into a recorded replay, and "
                                             "the numbers of optimization-plan items 4 and 6")
    ap.add_argument("--run", type=Path, required=True, help="the run directory of scripts/replay_e2e.py")
    ap.add_argument("--clip", default=None, help="default: summary.json's clip")
    ap.add_argument("--clips", type=Path, default=ROOT / "data" / "clips")
    ap.add_argument("--annotations", type=Path, default=ROOT / "docs" / "dataset" / "annotations")
    ap.add_argument("--offset", type=float, default=None, help="off_bp in seconds (default: pipeline.log's last value)")
    ap.add_argument("--empty", action="append", default=[], metavar="T:G",
                    help="a missed detection of G s from clip time T (repeatable)")
    ap.add_argument("--outage", action="append", default=[], metavar="T:G",
                    help="no record for G s from clip time T (repeatable)")
    ap.add_argument("--tracker-max-age", type=float, default=PERSON_LOST_S,
                    help="B's tracker max_age_s: a person back after longer than this has a new id")
    ap.add_argument("--empty-fps", type=float, default=1.0, help="B's empty_fps inside a missed detection")
    ap.add_argument("--id-offset", type=int, default=1000, help="a re-numbered person gets id + this")
    ap.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                    help="one config key on top of the run's own (repeatable), e.g. --set motion.active_speed=0.6")
    ap.add_argument("--out", type=Path, default=None,
                    help="write the injected recording here (jsonl; keep it out of the repo)")
    ap.add_argument("--json", type=Path, default=None, help="write the numbers here")
    ap.add_argument("--trace", type=Path, default=None, help="write the per-record trace of the injected run here (csv)")
    ap.add_argument("--no-reference", action="store_true", help="with gaps given, skip the run without them")
    args = ap.parse_args(argv)
    try:
        messages, records, axis, rows, config = load_run(args.run, args.clips, args.annotations, args.clip)
        gaps = [("empty", *parse_gap(g)) for g in args.empty] + [("outage", *parse_gap(g)) for g in args.outage]
        config.update(parse_key_values(args.set))
        off_bp = args.offset if args.offset is not None else RT.offset_from_log(args.run / "pipeline.log")
        if off_bp is None:
            raise ValueError("no off_bp: none in pipeline.log and no --offset")
        t0 = axis.time_base(records, off_bp)
    except (OSError, ValueError) as e:
        print(f"cannot read the inputs: {e}", file=sys.stderr)
        return 2
    print(f"run {args.run}: clip time 0 = PC {t0:.3f}; off_bp {off_bp:+.4f} s; config {config}")

    report = {"run": str(args.run), "config": config, "off_bp_s": off_bp}
    if not gaps or not args.no_reference:
        ref = metrics(replay(messages, config, off_bp, t0, axis), (), rows)
        print_report(ref, "as recorded")
        report["as_recorded"] = ref
    if gaps:
        injected, done = apply_gaps(records, axis, gaps, tracker_max_age=args.tracker_max_age,
                                    empty_fps=args.empty_fps, id_offset=args.id_offset)
        msg = encode(injected)
        print("\ninjecting: " + "; ".join(
            f"{d['kind']} {d['t0']} +{d['gap_s']} s ({d['records_before']} records before, {d['records_after']} after)"
            for d in done) + f" -> {len(msg)} records")
        res = replay(msg, config, off_bp, t0, axis)
        inj = metrics(res, gaps, rows)
        print_report(inj, "with the gap(s)")
        report["injected"] = {"gaps": done, "records": len(msg), **inj}
        if args.trace is not None:
            args.trace.parent.mkdir(parents=True, exist_ok=True)
            with open(args.trace, "w", encoding="utf-8", newline="") as f:
                w = csv.DictWriter(f, fieldnames=TRACE_FIELDS, extrasaction="ignore")
                w.writeheader()
                for x in res["trace"]:
                    w.writerow({**x, "clip_t": None if x["clip_t"] is None else round(x["clip_t"], 4)})
            print(f"trace written: {args.trace}")
        if args.out is not None:
            print(f"{write_recording(args.out, msg)} messages written: {args.out}")
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"numbers written: {args.json}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
