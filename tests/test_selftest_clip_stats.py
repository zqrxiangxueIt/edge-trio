"""scripts/selftest_clip_stats.py: how a recorded BPU self-test is counted against
the annotation and the GPU reference -- the groups (person by annotation with a
facing, person the GPU missed, person the annotation lacks, empty), detection by
facing / posture / interval, the keypoint and posture tallies, the stage times in
the bridge's terms, and the full-frame-versus-zone table."""

import importlib.util
import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

import synth_pose as sp
from b_edge import selftest_bpu as st
from test_b_edge_selftest import person, ref_entry, result_record

REPO = Path(__file__).resolve().parents[1]


def load():
    spec = importlib.util.spec_from_file_location("selftest_clip_stats", REPO / "scripts" / "selftest_clip_stats.py")
    mod = importlib.util.module_from_spec(spec)
    sys.modules["selftest_clip_stats"] = mod
    spec.loader.exec_module(mod)
    return mod


X = load()

# six frames: (file, t_s, annotation posture, facing, GPU saw one, BPU persons: pose names or none, GPU persons)
FRAMES = [
    ("f00000.jpg", 0.0, "sitting", "front", 1, ["sit"], ["sit"]),
    ("f00005.jpg", 0.1667, "sitting", "", 0, ["sit"], []),             # the GPU missed a seated person (back turned)
    ("f00010.jpg", 0.3333, "sitting", "side-left", 1, [], ["sit"]),    # the BPU missed one
    ("f00015.jpg", 0.5, "out_of_view", "", 0, ["sit"], []),            # empty for both references: a false alarm
    ("f00020.jpg", 0.6667, "out_of_view", "back", 1, [], ["sit"]),     # a person the annotation lacks
    ("f00025.jpg", 0.8333, "standing", "front", 1, ["stand"], ["stand"]),
]
POSES = {"sit": sp.sitting_front(), "stand": sp.standing_front()}


def manifest():
    return [{"file": f, "t_s": t, "posture": p, "facing": facing, "gpu_present": g} for f, t, p, facing, g, _b, _g in FRAMES]


def bpu_records(bpu_of):
    recs = []
    for f, _t, p, _facing, _g, bpu, _gpu in FRAMES:
        poses = bpu_of[f]
        rec = {"key": f, "file": f, "w": 960, "h": 540, "scale": 1.0, "pad": [0, 2], "posture": p,
               "timing": {"dec_ms": 8.0, "conv_ms": 3.0, "pipe_ms": 20.0, "server_ms": 15.0, "post_ms": 1.0},
               "persons": [], "ssd": []}
        for name in poses:
            bpu_p, _k17, kps19 = person(POSES[name])
            rec["persons"].append(dict(bpu_p, nvis=17, kps19=kps19.tolist()))
        recs.append(rec)
        recs.append({**rec, "key": f + "#flip", "timing": None})         # the flipped twin, as the self-test records it
    return recs


def gpu_refs():
    return {f: ref_entry(f, POSES[gpu[0]]) if gpu else {"key": f, "w": 960, "h": 540, "persons": []}
            for f, _t, _p, _facing, _g, _b, gpu in FRAMES}


def test_detection_against_the_annotation():
    bpu_by_file = {f: (len(b) * [1]) for f, _t, _p, _facing, _g, b, _gpu in FRAMES}
    refs = gpu_refs()
    refs["f00000.jpg"]["persons"][0]["score"] = 0.45                     # the GPU's own miss: below 0.5 is nobody
    refs["f00015.jpg"]["persons"] = []                                   # was: nobody; the tally needs the frame
    d = X.detection_tables(manifest(), bpu_by_file, refs)
    assert d["overall_person_frames"]["gpu"] == 2                        # frames 10 and 25, not frame 0
    d = X.detection_tables(manifest(), bpu_by_file, gpu_refs())
    assert d["frames_compared"] == 6
    assert d["overall_person_frames"] == {"frames": 3, "bpu": 2, "gpu": 3, "bpu_pct": 66.7, "gpu_pct": 100.0}
    assert d["by_group"] == {
        "person": {"frames": 3, "bpu": 2, "gpu": 3, "bpu_pct": 66.7, "gpu_pct": 100.0},
        "gpu_missed": {"frames": 1, "bpu": 1, "gpu": 0, "bpu_pct": 100.0, "gpu_pct": 0.0},
        "empty": {"frames": 1, "bpu": 1, "gpu": 0, "bpu_pct": 100.0, "gpu_pct": 0.0},      # the BPU's false alarm
        "unannotated_person": {"frames": 1, "bpu": 0, "gpu": 1, "bpu_pct": 0.0, "gpu_pct": 100.0}}
    assert d["person_frames_by_facing"] == {"front": {"frames": 2, "bpu": 2, "gpu": 2, "bpu_pct": 100.0, "gpu_pct": 100.0},
                                            "side-left": {"frames": 1, "bpu": 0, "gpu": 1, "bpu_pct": 0.0, "gpu_pct": 100.0}}
    assert d["person_frames_by_posture"]["sitting"] == {"frames": 2, "bpu": 1, "gpu": 2, "bpu_pct": 50.0, "gpu_pct": 100.0}
    assert d["person_frames_by_posture"]["standing"]["bpu"] == 1
    sitting, standing = d["person_frames_by_interval"]
    assert (sitting["posture"], sitting["t_start"], sitting["t_end"]) == ("sitting", 0.0, 0.3333)
    assert (sitting["frames"], sitting["bpu"], sitting["gpu"]) == (3, 2, 2)   # the GPU-missed frame is in its interval
    assert (standing["frames"], standing["bpu"]) == (1, 1)


def test_keypoints_and_posture_against_the_gpu_reference():
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "bpu_results.jsonl"
        with open(path, "w", encoding="utf-8") as f:
            for rec in bpu_records({fr[0]: fr[5] for fr in FRAMES}):
                f.write(json.dumps(rec) + "\n")
        rebuilt = {r["file"]: res for r, res in st.recorded_results(path) if not r["key"].endswith("#flip")}
        c = X.compare_set(manifest(), [], gpu_refs(), rebuilt)
    k = c["keypoints"]
    # pairs: frames 0 and 25 (both sides see the same person); frame 10 has no BPU person, frame 5 no GPU
    # person, frame 20 a person the annotation lacks; 4 GPU persons in all
    assert (k["pairs"], k["gpu_persons"], k["matched"]) == (2, 4, 2)
    assert (k["shoulders_hips_knees"], k["all17"], k["bpu_points_invisible"]) == ("12/12", "34/34", 0)
    assert k["per_point"]["nose"] == "2/2"
    assert c["keypoints_by_facing"]["front"]["all17"] == "34/34"
    assert c["keypoints_by_facing"]["gpu_missed"]["pairs"] == 0
    assert k["posture_gpu_rows_bpu_cols"] == {"sitting": {"sitting": 1}, "standing": {"standing": 1}}
    assert k["posture_agreement"] == {"sitting": {"agree": 1, "n": 1}, "standing": {"agree": 1, "n": 1}}
    # each side alone against the annotation: frame 5 counts for the BPU only, frame 10 for the GPU only
    assert c["posture_vs_annotation"] == {
        "gpu": {"sitting": {"sitting": 2}, "standing": {"standing": 1}},
        "bpu": {"sitting": {"sitting": 2}, "standing": {"standing": 1}}}


def test_timing_in_the_bridge_terms():
    t = X.timing_table(bpu_records({f: ["sit"] for f, *_ in FRAMES}))
    assert t["frames"] == 6                                   # the flipped twins carry no timing
    assert t["dec"]["p50"] == 8.0 and t["pipe"]["p50"] == 8.0     # 3 ms conversion + (20 round trip - 15 inference)
    assert t["body"]["p50"] == 15.0 and t["post"]["p50"] == 1.0 and t["total"]["p50"] == 32.0
    assert X.timing_table([{"key": "a.jpg"}]) == {"frames": 0}


def test_paired_full_frame_versus_zone():
    a = bpu_records({"f00000.jpg": ["sit"], "f00005.jpg": ["sit"], "f00010.jpg": [], "f00015.jpg": ["sit"],
                     "f00020.jpg": [], "f00025.jpg": ["stand"]})
    b = bpu_records({"f00000.jpg": ["sit"], "f00005.jpg": [], "f00010.jpg": ["sit"], "f00015.jpg": [],
                     "f00020.jpg": [], "f00025.jpg": ["stand"]})
    p = X.paired_table(manifest(), a, manifest(), b, "room1_full", "room1_zone")
    assert (p["person_frames"], p["both"], p["only_room1_full"], p["only_room1_zone"], p["neither"]) == (4, 2, 1, 1, 0)
    assert p["by_posture"]["sitting"] == {"both": 1, "only_room1_full": 1, "only_room1_zone": 1, "neither": 0}
    assert p["score_p50"]["room1_full"] == pytest.approx(0.9) and p["box_height_px_p50"]["room1_full"] > 50


def test_main_writes_stats_json(capsys):
    with tempfile.TemporaryDirectory() as d:
        for name, bpu in (("room1_full", {fr[0]: fr[5] for fr in FRAMES}),
                          ("room1_zone", {"f00000.jpg": ["sit"], "f00005.jpg": [], "f00010.jpg": ["sit"],
                                          "f00015.jpg": [], "f00020.jpg": [], "f00025.jpg": ["stand"]})):
            s = Path(d) / name
            s.mkdir()
            (s / "manifest.json").write_text(json.dumps(manifest()), encoding="utf-8")
            with open(s / "gpu_ref.jsonl", "w", encoding="utf-8") as f:
                for e in gpu_refs().values():
                    f.write(json.dumps(e) + "\n")
            with open(s / "bpu_results.jsonl", "w", encoding="utf-8") as f:
                for rec in bpu_records(bpu):
                    f.write(json.dumps(rec) + "\n")
        assert X.main(["--set", str(Path(d) / "room1_full")]) == 0
        stats = json.loads((Path(d) / "room1_full" / "stats.json").read_text(encoding="utf-8"))
        assert stats["set"] == "room1_full" and stats["detection"]["frames_compared"] == 6
        assert stats["gpu_reference"]["keypoints"]["all17"] == "34/34" and stats["timing_ms"]["total"]["p50"] == 32.0
        capsys.readouterr()
        assert X.main(["--paired", str(Path(d) / "room1_full"), str(Path(d) / "room1_zone")]) == 0
        paired = json.loads((Path(d) / "paired_room1_full_room1_zone.json").read_text(encoding="utf-8"))
        assert (paired["person_frames"], paired["both"], paired["only_room1_zone"]) == (4, 2, 1)
        with pytest.raises(SystemExit):
            X.main([])
