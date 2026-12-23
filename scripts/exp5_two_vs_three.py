"""Experiment 5 of design.md section 9: the three-device chain against the two-device one
of the previous project -- the Raspberry Pi's raw frames (960 wide, JPEG q75) straight to
the PC, where the GPU pose model (YOLO11n-pose, the reference of the BPU gates) and the
same pipeline do what B and the PC do here.  PC only, nothing touches a device.

    python scripts/exp5_two_vs_three.py
    python scripts/exp5_two_vs_three.py --run data/e2e_replay/desk_walk_<time> [--json out.json]

Three parts:

A. **Detection on the frames A sends** (the stills of data/selftest_clips/room1_full: the
   desk_walk clip's 1280x720 camera JPEGs, every 5th frame).  Every still the annotation
   says holds a person, and every still both the annotation and the GPU timeline say is
   empty, goes through A's raw preprocessing (``a_edge.preprocess.RawPreprocessor``:
   INTER_AREA to 960 wide, JPEG q75), is decoded again (what B, or the PC of the
   two-device chain, decodes) and is given to the GPU model.  Counted at score >= 0.5
   (the rule of docs/benchmarks.md section 0) and at >= 0.35 (the engine's own floor,
   ``PoseEngine.conf_thres``: the most favourable row the GPU can be given), by facing,
   with the false alarms on the empty frames and the bytes a frame carries.  The same
   model on the originals (``gpu_ref.jsonl``) is printed alongside.
B. **The two-device pipeline**: the clip at 15 frames/s (every second frame by the
   baseline's beat rule on the kernel stamps), each frame through A's preprocessing and
   the GPU model once; the detections as ``obs`` records (``producer`` ``gpu_ref``,
   keypoints below 0.25 invisible, ``common.tracker`` for the ids, a fixed 75 ms
   transport delay, no empty-record throttle -- every frame is fed, which favours this
   chain) through the same ``pc.pipeline.Pipeline`` the PC runs, with ``sit.min_s`` 60,
   once per threshold.  What it saw inside each annotation row, the alerts, the label
   runs and the usage are set against the recorded three-device run(s) (``timeline.json``,
   ``trace.csv``, ``obs.jsonl`` of ``scripts/replay_e2e.py`` / ``replay_timeline.py``).
C. **What reaches the PC**: the JPEGs of part B against the recorded ``obs`` of the
   three-device chain, bytes per record and per second.

This is a simulation of the previous project, not that project on its devices: the GPU
ran on re-encoded frames on this PC, with no network and a fixed delay.  The three-device
side is the recorded replay, in which A was the PC, not the Raspberry Pi (docs/benchmarks.md
section 7).  Reads only; writes the JSON given with ``--json``.  Runs on the PC.
"""

from __future__ import annotations

import argparse
import base64
import csv
import importlib.util
import json
import sys
import time
from collections import Counter, OrderedDict
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from a_edge.preprocess import RawPreprocessor  # noqa: E402
from a_edge.sources import read_capture_stamps  # noqa: E402
from common.protocol import KPS_UNSEEN, ObsRecord, Person, decode_obs_message, encode_obs_message  # noqa: E402
from common.tracker import Tracker  # noqa: E402
from pc.pipeline import Pipeline  # noqa: E402
from pc.records import Recording  # noqa: E402
from pc.reference_pose.pose_engine import PoseEngine  # noqa: E402


def _load(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


RT = _load("replay_timeline")      # the annotation rows, the label runs, the per-row table

OUT_OF_VIEW = "out_of_view"
FACINGS = ("front", "back", "side-left", "side-right")
NO_FACING = "no_facing"            # a person frame the GPU timeline gave no facing (it saw nobody)
THRESHOLDS = (0.5, 0.35)           # the detection rule of docs/benchmarks.md section 0; the GPU engine's own floor
KPS_VISIBLE = 0.25                 # keypoints below this are invisible in the GPU records (kps_conf_min_gpu, design.md 3.2)
FPS_A = 15                         # the two-device chain sends every second frame of the 30 fps clip
THROTTLE_TOL_S = 0.007             # the beat rule of the baseline run (docs/benchmarks.md section 7)
RX_DELAY_S = 0.075                 # the PC gets a record 75 ms after capture: the p50 of the B -> PC hop, measured
TICK_S = 0.25                      # link.tick_s, the live loop's watch on silent rooms
SIT_MIN_S = 60.0                   # as the recorded replays ran
SESSION = "0a7b1c2d"               # any session id: the records never leave this process


def pct(hit, total):
    return round(100.0 * hit / total, 1) if total else None


def mean(values):
    return round(float(np.mean(values)), 2) if values else None


# ---------------------------------------------------------------- A. the frames A sends --

def stills_table(stills: Path, engine: PoseEngine, thresholds=THRESHOLDS) -> dict:
    """The GPU model on A's raw version of the stills against the same model on the originals."""
    manifest = json.loads((stills / "manifest.json").read_text(encoding="utf-8"))
    ref = {}
    with open(stills / "gpu_ref.jsonl", encoding="utf-8") as f:
        for line in f:
            e = json.loads(line)
            if not e["key"].endswith("#flip"):
                ref[e["key"]] = e["persons"]
    person = [e for e in manifest if e["posture"] != OUT_OF_VIEW]
    empty = [e for e in manifest if e["posture"] == OUT_OF_VIEW and not e.get("gpu_present")]
    unannotated = [e for e in manifest if e["posture"] == OUT_OF_VIEW and e.get("gpu_present")]
    raw = RawPreprocessor(max_width=960, jpeg_q=75)
    score, nbytes = {}, {}
    t_prep = t_infer = 0.0
    for e in person + empty + unannotated:
        img = cv2.imread(str(stills / e["file"]), cv2.IMREAD_COLOR)
        if img is None:
            raise OSError(f"cannot read {stills / e['file']}")
        t0 = time.perf_counter()
        pf = raw.process(img)
        back = cv2.imdecode(np.frombuffer(pf.jpeg, np.uint8), cv2.IMREAD_COLOR)
        t1 = time.perf_counter()
        found = engine.detect(back)
        t2 = time.perf_counter()
        t_prep += t1 - t0
        t_infer += t2 - t1
        score[e["file"]] = max((r.score for r in found), default=0.0)
        nbytes[e["file"]] = len(pf.jpeg)

    def count(frames, best):
        out = OrderedDict()
        for thr in thresholds:
            by = OrderedDict((fc, [0, 0]) for fc in FACINGS + (NO_FACING,))
            for e in frames:
                fc = e.get("facing") or NO_FACING
                if fc in by:
                    by[fc][1] += 1
                    by[fc][0] += best(e) >= thr
            hit = sum(best(e) >= thr for e in frames)
            out[f"{thr:g}"] = {"detected": hit, "frames": len(frames), "pct": pct(hit, len(frames)),
                               "by_facing": {fc: f"{a}/{n}" for fc, (a, n) in by.items() if n}}
        return out

    on_a = lambda e: score[e["file"]]                                # noqa: E731 - the model on A's frame
    on_orig = lambda e: max((p["score"] for p in ref[e["file"]]), default=0.0)   # noqa: E731 - on the original
    return {
        "set": stills.name,
        "frames": {"person": len(person), "empty": len(empty), "unannotated_person": len(unannotated)},
        "on_a_frames": {
            "rule": "1280x720 camera JPEG -> 960 wide (INTER_AREA), JPEG q75, decoded again -> YOLO11n-pose",
            "person_frames": count(person, on_a),
            "false_alarms_on_empty": {f"{thr:g}": f"{sum(on_a(e) >= thr for e in empty)}/{len(empty)}" for thr in thresholds},
            "detected_on_unannotated_person_frames": {f"{thr:g}": f"{sum(on_a(e) >= thr for e in unannotated)}/{len(unannotated)}"
                                                      for thr in thresholds}},
        "on_originals": {
            "rule": "the GPU reference on the 1280x720 originals (gpu_ref.jsonl)",
            "person_frames": count(person, on_orig),
            "false_alarms_on_empty": {f"{thr:g}": f"{sum(on_orig(e) >= thr for e in empty)}/{len(empty)}" for thr in thresholds}},
        "bytes_per_frame_kb": {"person": mean([nbytes[e["file"]] / 1024 for e in person]),
                               "empty": mean([nbytes[e["file"]] / 1024 for e in empty]),
                               "person_and_empty": mean([nbytes[e["file"]] / 1024 for e in person + empty])},
        "ms_per_frame": {"a_preprocess_and_decode": round(1000 * t_prep / (len(person) + len(empty) + len(unannotated)), 2),
                         "gpu_detect": round(1000 * t_infer / (len(person) + len(empty) + len(unannotated)), 2)},
    }


# ------------------------------------------------------- B. the two-device pipeline --

def kept_frames(stamps, fps=FPS_A, tol_s=THROTTLE_TOL_S) -> list[int]:
    """The frames a 15 frames/s sampling takes by the baseline's beat rule on the kernel stamps."""
    keep, last = [], None
    for n, s in enumerate(stamps):
        if last is None or s - last >= 1.0 / fps - tol_s:
            keep.append(n)
            last = s
    return keep


def gpu_frames(clip: Path, keep: list[int], engine: PoseEngine, floor: float) -> list[dict]:
    """One GPU pass over the kept frames: ``[{n, t (clip s), dets [(score, box, kps)], bytes}]``,
    every detection from ``floor`` up kept so that several thresholds share the pass."""
    cap = cv2.VideoCapture(str(clip))
    if not cap.isOpened():
        raise OSError(f"cannot open {clip}")
    raw = RawPreprocessor(max_width=960, jpeg_q=75)
    keep_set, t0_stamp = set(keep), None
    stamps = read_capture_stamps(clip.with_suffix(".ts"))
    t0_stamp = stamps[0]
    out, n = [], 0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n in keep_set:
            pf = raw.process(frame)
            back = cv2.imdecode(np.frombuffer(pf.jpeg, np.uint8), cv2.IMREAD_COLOR)
            dets = [(r.score, r.box, r.keypoints) for r in engine.detect(back) if r.score >= floor]
            out.append({"n": n, "t": stamps[n] - t0_stamp, "dets": dets, "bytes": len(pf.jpeg)})
        n += 1
    cap.release()
    return out


def feed_two_device(frames: list[dict], stamps, wall0: float, thr: float, sit_min_s=SIT_MIN_S) -> dict:
    """The GPU detections at ``thr`` as obs records through the PC's pipeline; what it saw, in clip seconds."""
    t0 = wall0 + stamps[0]                       # PC wall clock of clip time 0
    tracker = Tracker()
    pipe = Pipeline({"sit.min_s": sit_min_s}, clock_offset=0.0)
    seq = n_person = 0
    last_tick = float("-inf")
    trace = []
    for fr in frames:
        dets = sorted((d for d in fr["dets"] if d[0] >= thr), key=lambda d: -d[0])[:6]
        n, t_cap = fr["n"], wall0 + stamps[fr["n"]]
        ids = tracker.update([tuple(float(v) for v in d[1]) for d in dets], t_cap) if dets else []
        persons = []
        for (score, box, kps), (tid, _t) in zip(dets, ids):
            b = [float(min(max(v, 0.0), 960.0 if i % 2 == 0 else 540.0)) for i, v in enumerate(box)]
            pts = [KPS_UNSEEN if c < KPS_VISIBLE else (round(float(min(max(x, 0.0), 960.0)), 1),
                                                        round(float(min(max(y, 0.0), 540.0)), 1), round(float(c), 3))
                   for x, y, c in kps]
            persons.append(Person(id=tid, box=tuple(round(v, 1) for v in b), score=round(float(score), 2), kps=tuple(pts)))
        seq += 1
        n_person += bool(persons)
        rec = ObsRecord(session=SESSION, room="room1", seq=seq, a_seq=n + 1, t_cap=t_cap, t_proc=t_cap + 0.02,
                        w=960, h=540, producer="gpu_ref", a_mode="raw", a_gate=None,
                        b_ms={"dec": None, "pipe": None, "body": None, "post": None, "total": 0.0}, persons=tuple(persons))
        now = (t_cap + RX_DELAY_S) - t0
        if now - last_tick >= TICK_S:
            pipe.tick(now, t0 + now)
            last_tick = now
        pipe.feed_parts(encode_obs_message(rec), rx=now, wall=t0 + now)
        room = pipe.snapshot(now=now, wall=t0 + now)["rooms"]["room1"]
        p = room["persons"][0] if room["persons"] else None
        trace.append({"clip_t": round(fr["t"], 4), "a_seq": n + 1, "seq": seq, "occupancy": room["occupancy"],
                      "seen": bool(persons), "posture": p["posture"] if p else None, "held": p["held"] if p else None,
                      "sit_s": p["sit_s"] if p else None, "sit_alert": bool(p["sit_alert"]) if p else None})
    end = (wall0 + stamps[-1]) - t0 + 5.0
    pipe.tick(end, t0 + end)
    snap = pipe.snapshot()
    segments = sorted([{"person_id": s.person_id, "t_start": s.t_start - t0, "t_end": s.t_end - t0, "posture": s.posture,
                        "motion": s.motion, "location": s.location} for s in pipe._timeline.segments],   # noqa: SLF001 - the analysis
                      key=lambda s: (s["person_id"], s["t_start"]))
    events = [{"t_fired": round(e["t"] - t0, 2), "t_start": round(e["t_start"] - t0, 2),
               "sit_s_at_fire": round(e["data"].get("sit_s", 0.0), 1), "person_id": e["person_id"]}
              for e in snap["events"] if e["type"] == "prolonged_sit"]
    usage = snap["usage"]
    pipe.close()
    runs = RT.posture_runs(segments)
    return {"frames_fed": len(frames), "frames_with_person": n_person, "frames_with_person_pct": pct(n_person, len(frames)),
            "events": events, "posture_runs": runs, "label_runs": len(RT.label_runs(segments)),
            "usage_s": {k: round(float(v), 2) for k, v in usage.items() if k.endswith("_s") and not isinstance(v, dict)},
            "dwell_s": {room: round(float(v), 2) for room, v in usage.get("dwell_s", {}).items()}, "trace": trace}


def two_device_table(clip: Path, stamps, wall0: float, engine: PoseEngine, rows: list[dict], thresholds=THRESHOLDS) -> dict:
    keep = kept_frames(stamps)
    frames = gpu_frames(clip, keep, engine, min(thresholds))
    span = stamps[-1] - stamps[0]
    out = {"frames_kept": len(keep), "clip_frames": len(stamps), "clip_s": round(span, 3),
           "a_to_pc_kb_per_s": round(sum(f["bytes"] for f in frames) / span / 1024, 1),
           "a_to_pc_kb_per_frame": mean([f["bytes"] / 1024 for f in frames]), "by_threshold": OrderedDict()}
    for thr in thresholds:
        fed = feed_two_device(frames, stamps, wall0, thr)
        trace = fed.pop("trace")
        fed["per_annotation_row"] = RT.per_annotation_row(rows, trace)
        out["by_threshold"][f"{thr:g}"] = fed
    return out


# ------------------------------------------------------ C. the recorded three-device run --

def recorded_run(run: Path, rows: list[dict]) -> dict:
    """What the recorded three-device chain did: detection share inside the annotation's person
    rows (trace.csv), the timeline (timeline.json, the offline pass with the PC code of the day),
    the bytes that reached the PC (obs.jsonl, the topic part included)."""
    out = OrderedDict([("run", run.name)])
    with open(run / "trace.csv", encoding="utf-8", newline="") as f:
        trace = [r for r in csv.DictReader(f) if r.get("room", "room1") == "room1" and r["clip_t"]]
    inside = [r for r in trace if any(w["posture"] != OUT_OF_VIEW and w["t_start"] <= float(r["clip_t"]) < w["t_end"]
                                      for w in rows)]
    seen = [r for r in inside if float(r["score"]) > 0]
    out["detection"] = {"rule": "room1 records of the replay inside the annotation's person rows; a record counts as "
                                "seeing the person when it carries one (score > 0)",
                        "records": len(inside), "with_person": len(seen), "pct": pct(len(seen), len(inside))}
    tl = json.loads((run / "timeline.json").read_text(encoding="utf-8"))
    off = tl.get("offline", {})
    out["timeline"] = {"events": off.get("events", tl.get("db_events")),
                       "posture_runs": off.get("posture_runs", tl.get("db_posture_runs")),
                       "per_annotation_row": off.get("per_annotation_row"), "offline_pass": "offline" in tl}
    rec = Recording(run / "obs.jsonl")
    rx0, rx1 = rec.messages[0][1], rec.messages[-1][1]
    per = {"room1": Counter(), "room2": Counter()}
    for parts, _t_rx in rec.messages:
        raw_parts = [bytes(p) for p in parts]           # Recording decodes the base64 of the file
        if bytes(raw_parts[0]) != b"obs":
            continue
        r = decode_obs_message(raw_parts)
        c, nb, key = per[r.room], sum(len(p) for p in raw_parts), bool(r.persons)
        c[("n", key)] += 1
        c[("bytes", key)] += nb
    out["bytes_to_pc"] = {
        "rule": "recorded obs messages, the topic part included; per second over the recording's span",
        "recording_s": round(rx1 - rx0, 1),
        **{room: {"records_with_person": c[("n", True)], "bytes_per_record_with_person": mean([c[("bytes", True)] / c[("n", True)]])
                                                             if c[("n", True)] else None,
            "records_without_person": c[("n", False)],
            "bytes_per_record_without_person": mean([c[("bytes", False)] / c[("n", False)]]) if c[("n", False)] else None,
            "kb_per_s": round((c[("bytes", True)] + c[("bytes", False)]) / (rx1 - rx0) / 1024, 2)}
           for room, c in per.items() if c[("n", True)] + c[("n", False)]}}
    return out


# ------------------------------------------------------------------------ report --

def print_report(res: dict) -> None:
    s = res["stills"]
    fr = s["frames"]
    print(f"A. the GPU model on the frames A sends ({s['set']}: {fr['person']} person frames, {fr['empty']} empty, "
          f"{fr['unannotated_person']} the annotation lacks)")
    print(f"   {s['on_a_frames']['rule']}; {s['ms_per_frame']['a_preprocess_and_decode']} ms + GPU {s['ms_per_frame']['gpu_detect']} ms a frame")
    for thr, t in s["on_a_frames"]["person_frames"].items():
        print(f"   score >= {thr}: A's frames {t['detected']}/{t['frames']} = {t['pct']} %  by facing {t['by_facing']}")
    o = s["on_originals"]["person_frames"]
    for thr, t in o.items():
        print(f"   score >= {thr}: originals {t['detected']}/{t['frames']} = {t['pct']} %  by facing {t['by_facing']}")
    print(f"   false alarms on empty frames: A's frames {s['on_a_frames']['false_alarms_on_empty']}, "
          f"originals {s['on_originals']['false_alarms_on_empty']}")
    b = s["bytes_per_frame_kb"]
    print(f"   KB a frame: person {b['person']}, empty {b['empty']}, both {b['person_and_empty']} "
          f"(x {FPS_A} frames/s = {round(b['person_and_empty'] * FPS_A, 1)} KB/s, x 30 = {round(b['person_and_empty'] * 30, 1)})")
    if "two_device" not in res:
        print("\nB. the two-device pipeline: skipped (--no-pipeline)")
    else:
        d = res["two_device"]
        print(f"\nB. the two-device pipeline: {d['frames_kept']} of {d['clip_frames']} clip frames ({d['clip_s']} s), "
              f"A -> PC {d['a_to_pc_kb_per_s']} KB/s ({d['a_to_pc_kb_per_frame']} KB a frame)")
        for thr, t in d["by_threshold"].items():
            print(f"   score >= {thr}: {t['frames_with_person']}/{t['frames_fed']} frames with a person ({t['frames_with_person_pct']} %); "
                  f"sit alerts {[(e['t_fired'], e['sit_s_at_fire']) for e in t['events']]}; "
                  f"usage {t['usage_s']}; label runs {t['label_runs']}")
            for r in t["posture_runs"]:
                print(f"      {r['t_start']:7.2f} - {r['t_end']:7.2f} {r['posture']:14s} person {r['person_id']}")
            for r in t["per_annotation_row"]:
                print(f"      row {r['t_start']:7.2f} - {r['t_end']:7.2f} {r['annotation']:12s} records {r['records']:4d} present {r['present_pct']} % "
                      f"hold {r['hold_pct']} % first present {r['first_present_t']} last present {r['last_present_t']} sit max {r['sit_s_max']}")
    print("\nC. the recorded three-device runs")
    for r in res["three_device"]:
        print(f"   {r['run']}: records inside the person rows with a person {r['detection']['with_person']}/{r['detection']['records']} "
              f"= {r['detection']['pct']} %; alerts {[(e['t_fired'], e['sit_s_at_fire']) for e in r['timeline']['events'] or []]}")
        for room, v in r["bytes_to_pc"].items():
            if not isinstance(v, dict):
                continue
            print(f"      -> PC {room}: {v['kb_per_s']} KB/s over {r['bytes_to_pc']['recording_s']} s; a record with a person "
                  f"{v['bytes_per_record_with_person']} B, without {v['bytes_per_record_without_person']} B")
        for run_ in r["timeline"]["posture_runs"] or []:
            print(f"      {run_['t_start']:7.2f} - {run_['t_end']:7.2f} {run_['posture']:14s} person {run_['person_id']}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="experiment 5: the two-device chain of the previous project against the recorded three-device one")
    ap.add_argument("--clip", default="desk_walk")
    ap.add_argument("--clips", type=Path, default=ROOT / "data" / "clips")
    ap.add_argument("--stills", type=Path, default=ROOT / "data" / "selftest_clips" / "room1_full")
    ap.add_argument("--annotations", type=Path, default=ROOT / "docs" / "dataset" / "annotations")
    ap.add_argument("--run", type=Path, action="append", default=[],
                    help="a run directory of scripts/replay_e2e.py with timeline.json and trace.csv (repeatable)")
    ap.add_argument("--model", default=str(ROOT / "models" / "yolo11n-pose.onnx"))
    ap.add_argument("--no-pipeline", action="store_true", help="skip part B (the GPU pass over the clip)")
    ap.add_argument("--json", type=Path, default=None, help="write everything here")
    args = ap.parse_args(argv)
    t_start = time.time()
    engine = PoseEngine(args.model, "dml")
    rows = RT.read_annotation(args.annotations / f"{args.clip}_room1.csv")
    res = OrderedDict()
    res["stills"] = stills_table(args.stills, engine)
    if not args.no_pipeline:
        clip = args.clips / "room1" / f"{args.clip}.mjpg"
        stamps = read_capture_stamps(clip.with_suffix(".ts"))
        with open(clip.with_suffix(".ts"), encoding="utf-8") as f:
            wall0 = float(f.readline().split("mono_offset")[1])        # wall - monotonic, the clip's header
        res["two_device"] = two_device_table(clip, stamps, wall0, engine, rows)
    res["three_device"] = [recorded_run(run, rows) for run in args.run]
    print_report(res)
    if args.json is not None:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(res, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"\nwritten: {args.json}")
    print(f"({time.time() - t_start:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
