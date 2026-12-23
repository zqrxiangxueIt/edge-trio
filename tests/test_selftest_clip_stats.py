"""scripts/selftest_clip_stats.py: how a recorded BPU self-test is counted against
the annotation and the GPU reference -- the groups (person by annotation with a
facing, person the GPU missed, person the annotation lacks, empty), detection by
facing / posture / interval, the keypoint and posture tallies, the stage times in
the bridge's terms, the full-frame-versus-zone table, and the agreement tables that
put the gates' one number in context (each side against its own flipped twin, the
PCK curves, recall and precision of the keypoint rule, the angles the posture rules
read, Cohen's kappa)."""

import importlib.util
import json
import math
import sys
import tempfile
from collections import Counter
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
        # the agreement tables: the four person frames, no flipped GPU twins in this fixture
        assert stats["kps_conf_min"] == st.KPS_CONF_MIN == st.KPS_CONF_MIN_DEFAULT
        assert stats["agreement"]["frames"] == 4 and stats["agreement"]["kps_conf_min"] == st.KPS_CONF_MIN
        assert stats["agreement"]["flip_self_consistency"]["detection"]["gpu"] == {
            "frames": 0, "same_answer": 0, "same_pct": None, "orig_only": 0, "flip_only": 0, "kappa": None}
        assert stats["agreement"]["bpu_vs_gpu"]["posture"]["agree"] == 2          # the two pairs of frames 0 and 25
        capsys.readouterr()
        # another confidence limit than the module's: the BPU points are rebuilt at it, the module is left as it was
        s25 = Path(d) / "s25.json"
        assert X.main(["--set", str(Path(d) / "room1_full"), "--kps-conf-min", "0.25", "--out", str(s25)]) == 0
        stats25 = json.loads(s25.read_text(encoding="utf-8"))
        assert stats25["kps_conf_min"] == 0.25 and stats25["agreement"]["kps_conf_min"] == 0.25
        assert st.KPS_CONF_MIN == st.KPS_CONF_MIN_DEFAULT
        capsys.readouterr()
        assert X.main(["--set", str(Path(d) / "room1_full"), "--out", str(Path(d) / "s_noagree.json"), "--no-agreement"]) == 0
        assert "agreement" not in json.loads((Path(d) / "s_noagree.json").read_text(encoding="utf-8"))
        capsys.readouterr()
        assert X.main(["--paired", str(Path(d) / "room1_full"), str(Path(d) / "room1_zone")]) == 0
        paired = json.loads((Path(d) / "paired_room1_full_room1_zone.json").read_text(encoding="utf-8"))
        assert (paired["person_frames"], paired["both"], paired["only_room1_zone"]) == (4, 2, 1)
        with pytest.raises(SystemExit):
            X.main([])


# ------------------------------------------- the agreement tables: the gates' numbers in context

W, H = 960, 540


def side_entry(kps17, score=0.9, w=W, h=H):
    """What either side's entry for a frame holds: one person, its points as a (17, 3) list."""
    k = np.asarray(kps17, np.float64)
    return {"w": w, "h": h, "persons": [{"box": sp.box_of(k), "score": score, "kps17": k.tolist()}]}


def twin_of(kps17, w=W, move=None):
    """The keypoints of a frame's flipped twin: x mirrored about the picture (x' = w - 1 - x) and
    left and right exchanged, made with tests/synth_pose.mirror, not with the code under test;
    ``move``: ``(joint, dx, dy)`` displaces one point of the twin."""
    k = sp.mirror(np.asarray(kps17, np.float64), axis=(w - 1) / 2.0)
    if move is not None:
        j, dx, dy = move
        k[j, 0] += dx
        k[j, 1] += dy
    return k


def test_kappa_is_the_agreement_beyond_chance():
    table = Counter({("a", "a"): 50, ("a", "b"): 10, ("b", "a"): 5, ("b", "b"): 35})
    assert X.kappa(table) == pytest.approx((0.85 - 0.51) / 0.49, abs=5e-4)      # marginals 60/55 and 40/45
    assert X.kappa(Counter({("a", "a"): 25, ("a", "b"): 25, ("b", "a"): 25, ("b", "b"): 25})) == 0.0
    assert X.kappa(Counter({("a", "a"): 7})) is None                          # one label: no room for chance
    assert X.kappa(Counter()) is None
    la = X.label_agreement(Counter({("standing", "standing"): 3, ("sitting", "sitting"): 7, ("sitting", "standing"): 1}))
    assert (la["n"], la["agree"], la["agree_pct"]) == (11, 10, 90.9)
    assert list(la["rows"]) == ["sitting", "standing"] and la["rows"]["sitting"] == {"sitting": 7, "standing": 1}
    d = X.detection_agreement(Counter({(True, True): 8, (False, False): 1, (True, False): 1}))
    assert (d["frames"], d["same_answer"], d["same_pct"], d["orig_only"], d["flip_only"]) == (10, 9, 90.0, 1, 0)


def test_normalised_distances_and_the_pck_curve():
    p = side_entry(sp.sitting_front())["persons"][0]
    h = p["box"][3] - p["box"][1]
    k = sp.sitting_front().copy()
    k[13, 0] += 0.25 * h                          # the left knee a quarter of a box height off
    k[15] = (-1.0, -1.0, 0.0)                     # the left ankle invisible
    q = {"kps17": k.tolist()}
    d = X.norm_dists(p, q, h, 0.5, 1e-6)
    assert np.isclose(d[13], 0.25) and np.isinf(d[15]) and np.all(d[[0, 5, 11, 14, 16]] == 0.0)
    assert np.isnan(d[[1, 2, 3, 4]]).all()       # the eyes and ears: invisible on the GPU, not compared
    assert np.isnan(X.norm_dists(p, q, h, 0.5, 1e-6, invisible_is_miss=False)[15])    # a side against itself: dropped
    curve = X.PckCurve()
    curve.add(d)
    assert curve.at((13, 14), 0.1) == (50.0, 2) and curve.at((13, 14), 0.3) == (100.0, 2)
    assert curve.at((15, 16), 0.1) == (50.0, 2)                                 # the invisible ankle misses at any threshold
    assert curve.at((7, 8), 0.1) == (100.0, 2)
    assert X.PckCurve().at((13, 14), 0.1) == (None, 0)
    as_dict = curve.as_dict()
    assert list(as_dict) == ["shoulders", "hips", "knees", "ankles", "shoulders_hips_knees", "all17"]
    assert as_dict["knees"] == {"n": 2, "pck_pct": {"0.02": 50.0, "0.03": 50.0, "0.05": 50.0, "0.075": 50.0, "0.1": 50.0,
                                                    "0.15": 50.0, "0.2": 50.0, "0.3": 100.0}}
    assert as_dict["ankles"]["n"] == 2 and as_dict["all17"]["n"] == 13 and as_dict["all17"]["pck_pct"]["0.1"] == pytest.approx(100 * 11 / 13, abs=0.1)


def test_the_angles_the_posture_rules_read():
    def skeleton(hip_dx=0.0, ankle=(60.0, 0.0)):
        """Shoulders level, hips at the same x or shifted, one complete left leg: knee straight
        below the hip, the ankle at ``ankle`` (dx, dy) from the knee.  Everything else blank."""
        k = np.full((17, 3), -1.0)
        k[5], k[6] = (290.0, 200.0, 0.9), (310.0, 200.0, 0.9)
        k[11], k[12] = (290.0 + hip_dx, 260.0, 0.9), (310.0 + hip_dx, 260.0, 0.9)
        k[13] = (290.0 + hip_dx, 320.0, 0.9)
        k[15] = (290.0 + hip_dx + ankle[0], 320.0 + ankle[1], 0.9)
        return k

    upright, lean = skeleton(), skeleton(hip_dx=20.0, ankle=(30.0, -60.0))
    assert X.torso_tilt(upright, 0.5) == 0.0
    assert X.torso_tilt(lean, 0.5) == pytest.approx(math.degrees(math.atan2(20.0, 60.0)))
    assert X.torso_tilt(np.full((17, 3), -1.0), 0.5) is None
    assert X.knee_angles(upright, 0.5) == {13: pytest.approx(90.0)}                # a right angle; the right leg is blank
    assert X.knee_angles(skeleton(ankle=(0.0, 60.0)), 0.5) == {13: pytest.approx(180.0)}    # straight down: a straight leg
    assert X.knee_angles(lean, 0.5) == {13: pytest.approx(math.degrees(math.acos(3600.0 / (60.0 * math.hypot(30.0, 60.0)))))}
    diff = X.AngleDiff()
    diff.add(upright, lean, 0.5, 0.5)
    diff.add(upright, upright, 0.5, 0.5)
    d = diff.as_dict()
    assert d["torso_tilt_deg"] == {"n": 2, "p50": pytest.approx(9.22, abs=0.01), "p90": pytest.approx(16.59, abs=0.01),
                                   "le10_pct": 50.0, "le20_pct": 100.0, "gt45_pct": 0.0}
    assert d["knee_angle_deg"]["n"] == 2 and d["knee_angle_deg"]["le10_pct"] == 50.0 and d["knee_angle_deg"]["gt45_pct"] == 50.0
    assert X.AngleDiff().as_dict() == {"torso_tilt_deg": {"n": 0}, "knee_angle_deg": {"n": 0}}


def test_a_flipped_twin_mapped_back_is_the_original():
    k = sp.sitting_front()
    m = X.mirrored(side_entry(twin_of(k)))["persons"][0]
    assert np.allclose(m["kps17"], k)
    assert np.allclose(X.mirrored(X.mirrored(side_entry(k)))["persons"][0]["kps17"], side_entry(k)["persons"][0]["kps17"])
    assert X.main_pair(side_entry(k), X.mirrored(side_entry(twin_of(k)))) is not None
    assert X.main_pair(side_entry(k), side_entry(sp.standing_front(hip=(600.0, 300.0)))) is None    # IoU below 0.5
    assert X.main_pair(side_entry(k, score=0.45), side_entry(k)) is None                          # below BOX_SCORE_MIN
    assert X.detected(side_entry(k, score=0.45)) is False and X.detected(side_entry(k)) is True


def test_agreement_tables_noise_floor_recall_and_precision():
    sit, stand = sp.sitting_front(), sp.standing_front()
    frames = [("f00000.jpg", "sitting", sit), ("f00005.jpg", "sitting", sit), ("f00010.jpg", "standing", stand)]
    manifest = [{"file": f, "t_s": 0.5 * i, "posture": post, "facing": "front", "gpu_present": 1}
                for i, (f, post, _k) in enumerate(frames)]
    manifest.append({"file": "f00015.jpg", "t_s": 1.5, "posture": "out_of_view", "facing": "", "gpu_present": 0})
    gpu_ref, rebuilt = {}, {}
    for f, _post, k in frames:
        h = sp.box_of(k)[3] - sp.box_of(k)[1]
        # the GPU's own twin has one wrist a quarter of a box height off: the reference is not perfectly still
        gpu_ref[f], gpu_ref[f + "#flip"] = side_entry(k), side_entry(twin_of(k, move=(9, 0.25 * h, 0.0)))
        # the BPU: an exact mirror for its twin; on the original the GPU's points with the left ankle blanked
        # (hide() works in place: a copy, the pose is shared between frames)
        rebuilt[f + "#flip"], rebuilt[f] = side_entry(twin_of(k)), side_entry(sp.hide(k.copy(), [15]))
    a = X.agreement_tables(manifest, gpu_ref, rebuilt, kps_conf_min=0.25)
    assert (a["frames"], a["kps_conf_min"]) == (3, 0.25)                           # the empty frame is not counted
    fs = a["flip_self_consistency"]
    assert fs["detection"]["gpu"]["same_answer"] == 3 and fs["detection"]["bpu"]["same_pct"] == 100.0
    assert fs["keypoints_pck_pct"]["gpu"]["all17"] == {"n": 39, "pck_pct": {"0.02": 92.3, "0.03": 92.3, "0.05": 92.3,
                                                                           "0.075": 92.3, "0.1": 92.3, "0.15": 92.3,
                                                                           "0.2": 92.3, "0.3": 100.0}}
    assert fs["keypoints_pck_pct"]["gpu"]["knees"]["pck_pct"]["0.02"] == 100.0
    # the BPU agrees with its own mirror; 36 not 39: the blanked ankle is on the original only
    assert fs["keypoints_pck_pct"]["bpu"]["all17"] == {"n": 36, "pck_pct": {f"{thr:g}": 100.0 for thr in X.PCK_THRESHOLDS}}
    for side in ("gpu", "bpu"):
        assert fs["angles_deg"][side]["knee_angle_deg"]["le10_pct"] == 100.0
        assert fs["posture"][side]["agree"] == 3 and fs["posture"][side]["agree_pct"] == 100.0 and fs["posture"][side]["kappa"] == 1.0
    kf = fs["bpu_knee_under_flip"]                     # the original's left ankle is blanked here: one complete leg a frame
    assert (kf["knee_angles_compared"], kf["moved_over_20_deg"], kf["explained_pct"], kf["ankles_within_0p1h"]) == (3, 0, None, "3/3")
    vs = a["bpu_vs_gpu"]
    assert vs["pairs"] == 3
    assert vs["keypoints_pck_pct"]["knees"]["pck_pct"]["0.02"] == 100.0           # the same knee points on the original
    assert vs["keypoints_pck_pct"]["ankles"] == {"n": 6, "pck_pct": {"0.02": 50.0, "0.03": 50.0, "0.05": 50.0, "0.075": 50.0,
                                                                     "0.1": 50.0, "0.15": 50.0, "0.2": 50.0, "0.3": 50.0}}
    # the gate's rule: a blanked BPU ankle lowers the recall (it is a miss), not the precision (the point it did give is right)
    assert vs["gate_rule"]["ankles"] == {"recall_pct": 50.0, "precision_pct": 100.0, "gpu_visible": 6, "both_visible": 3, "bpu_invisible": 3}
    assert vs["gate_rule"]["all17"] == {"recall_pct": 92.3, "precision_pct": 100.0, "gpu_visible": 39, "both_visible": 36, "bpu_invisible": 3}
    assert vs["angles_deg"]["torso_tilt_deg"]["le10_pct"] == 100.0 and vs["angles_deg"]["knee_angle_deg"]["le10_pct"] == 100.0
    assert vs["posture"]["agree"] == 3 and vs["posture"]["kappa"] == 1.0 and list(vs["posture"]["rows"]) == ["sitting", "standing"]
    assert a["posture_agreement_over_noise_floor"] == {"over_gpu_flip": 1.0, "over_bpu_flip": 1.0}
    # nothing to compare: empty tables, None rates, not a crash and not a zero
    empty = X.agreement_tables(manifest, {}, {})
    assert empty["bpu_vs_gpu"]["pairs"] == 0 and empty["bpu_vs_gpu"]["gate_rule"]["all17"] == {
        "recall_pct": None, "precision_pct": None, "gpu_visible": 0, "both_visible": 0, "bpu_invisible": 0}
    assert empty["flip_self_consistency"]["detection"]["bpu"]["frames"] == 0
    assert empty["posture_agreement_over_noise_floor"] == {"over_gpu_flip": None, "over_bpu_flip": None}
