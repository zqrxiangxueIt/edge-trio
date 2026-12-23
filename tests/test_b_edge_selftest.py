"""b_edge/selftest_bpu.py: the gates of design.md 4.7 as pure functions -- the
offline evaluation of a recorded run (--results), the record format (exit code
first), that the board loop and the offline path add up the same totals, and
every gate threshold pinned so that none is loosened by accident, and the board
loop itself run end to end on the PC against a stand-in model (a refactor of
that loop once passed py_compile and would have crashed on the first frame and
written no results).  Nothing here needs the board; two tests near the end
compare an offline evaluation with the records of real board runs when those
(gitignored) files are on this machine."""

import json
import re
import tempfile
from pathlib import Path

import numpy as np
import pytest

import synth_pose as sp
from b_edge import selftest_bpu as st

ROOT = Path(__file__).resolve().parents[1]


def person(kps17, box=None, score=0.9):
    """A person seen identically by both sides: the 17 COCO points as the GPU
    reference has them, and the 19 model points (17 plus two spares) as the
    BPU results file has them.  The dolls leave the eyes and ears blank; the
    real models see them, so here every point is visible."""
    kps17 = np.array(kps17, np.float64)
    for n, i in enumerate(np.where(kps17[:, 2] <= 0)[0]):
        kps17[i] = (kps17[0, 0] + 3 * (n + 1), kps17[0, 1], 0.9)
    kps19 = np.concatenate([kps17, [[0.0, 0.0, 0.0]] * 2]).astype(np.float32)
    return {"box": box or sp.box_of(kps17), "score": score}, kps17, kps19


def result_record(key, kps17, posture, **extra):
    bpu, _k17, kps19 = person(kps17)
    p = dict(bpu, nvis=17, kps19=kps19.tolist())
    p.update(extra.pop("person", {}))
    return dict({"key": key, "file": key, "w": 960, "h": 540, "scale": 1.0, "pad": [0, 2], "posture": posture,
                 "persons": [p], "ssd": []}, **extra)


def ref_entry(key, kps17, posture=None, **extra):
    gpu, k17, _k19 = person(kps17)
    return dict({"key": key, "w": 960, "h": 540, "persons": [dict(gpu, kps17=k17.tolist())]},
                **({"posture": posture} if posture else {}), **extra)


def write_jsonl(dirpath, name, entries):
    path = Path(dirpath) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for e in entries:
            f.write(json.dumps(e) + "\n")
    return path


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


# ------------------------------------------------------------ --results

def test_recorded_results_rebuilds_the_wire_keypoints():
    k = sp.standing_front()
    rec = result_record("a.jpg", k, "standing")
    rec["persons"][0]["kps19"][15][2] = st.KPS_CONF_MIN    # at the limit: not above KPS_CONF_MIN -> invisible
    with tempfile.TemporaryDirectory() as d:
        path = write_jsonl(d, "out/bpu_results.jsonl", [rec, rec])
        with open(path, "a", encoding="utf-8") as f:
            f.write("\n \n")                           # blank lines are skipped
        recs = st.recorded_results(path)
        assert [r["key"] for r, _ in recs] == ["a.jpg", "a.jpg"]
        p = recs[0][1]["persons"][0]
        assert p["nvis"] == 16 and p["kps17"][15] == [-1.0, -1.0, 0.0]
        assert p["kps17"][0] == pytest.approx(k[0].tolist(), abs=1e-4)
        bad = Path(d) / "bad.jsonl"
        bad.write_text(json.dumps({"key": "x.jpg", "w": 960, "h": 540, "persons": [
            {"box": [0, 0, 1], "score": 0.9, "kps19": []}]}) + "\n", encoding="utf-8")
        with pytest.raises(ValueError):
            st.recorded_results(bad)
        bad.write_text("not json", encoding="utf-8")
        with pytest.raises(ValueError):
            st.recorded_results(bad)
        with pytest.raises(OSError):
            st.recorded_results(Path(d) / "missing.jsonl")


def test_unusable_results_file_is_exit_setup():
    with tempfile.TemporaryDirectory() as d:
        empty = write_jsonl(d, "empty/bpu_results.jsonl", [])
        assert st.main(["--results", str(empty)]) == st.EXIT_SETUP
        bad = Path(d) / "bad.jsonl"
        bad.write_text('{"key": "x.jpg"}\n', encoding="utf-8")
        assert st.main(["--results", str(bad)]) == st.EXIT_SETUP
        assert st.main(["--results", str(Path(d) / "missing.jsonl")]) == st.EXIT_SETUP


def test_offline_evaluation_writes_a_record_that_says_not_passed():
    poses = (("a.jpg", sp.standing_front(), "standing"), ("b.jpg", sp.side_view(), "standing"),
             ("c.jpg", sp.sitting_front(), "sitting"), ("d.jpg", sp.sitting_side(), "sitting"))
    recs = [result_record(k, p, tag) for k, p, tag in poses]
    recs.append(result_record("a.jpg#flip", sp.standing_front(), "standing"))
    refs = [ref_entry(k, p, tag) for k, p, tag in poses]          # no reference for the flipped frame
    with tempfile.TemporaryDirectory() as d:
        results = write_jsonl(d, "out/bpu_results.jsonl", recs)
        write_jsonl(d, "gpu_ref.jsonl", refs)
        assert st.main(["--results", str(results), "--data", d]) == st.EXIT_INCOMPLETE
        rec = read_json(Path(d) / "out" / "gates_offline.json")
        results_sha = st.sha256_of(results)
    assert list(rec)[0] == "exit_code" and rec["exit_code"] == 3
    assert rec["evaluated"].startswith("offline") and "5 results" in rec["evaluated"]
    assert rec["results_sha256"] == results_sha
    assert rec["recorded_at_conf_limit"] == "none"
    g = rec["gates"]
    assert list(g) == list(st.GATE_NAMES)
    assert g["关键点对 GPU"]["status"] == "PASS" and "4/4" in g["检出对 GPU"]["detail"]
    for name in ("解码自洽", "19->17 顺序"):
        assert g[name]["status"] == "NOT RUN" and g[name]["detail"] == st.OFFLINE_NOT_RUN[name]
    assert g["基本可用"]["status"] == "NOT RUN"
    assert "only 4 of the 4 GPU reference persons" in g["基本可用"]["detail"]
    assert "crop" not in g["基本可用"]["detail"]            # no cause is claimed that was not observed
    assert g["检出对 GPU"]["status"] == "NOT RUN" and "lying" in g["检出对 GPU"]["detail"]
    posture = g["姿态一致"]
    assert posture["status"] == "NOT RUN" and "standing 2/2, sitting 2/2, lying 0/0" in posture["detail"]
    assert "compared images: sitting 2, standing 2" in posture["detail"]
    assert "standing frames only" not in posture["detail"]  # that was true of one test set only


def test_offline_record_counts_the_points_recorded_at_the_confidence_limit():
    k = sp.standing_front()
    rec, ref = result_record("a.jpg", k, "standing"), ref_entry("a.jpg", k, "standing")
    rec["persons"][0]["kps19"][9][2] = st.KPS_CONF_MIN       # GPU sees the left wrist (0.9); the record says: at the limit
    rec["persons"][0]["kps19"][15][2] = 0.2               # below the limit on both sides of the rounding
    with tempfile.TemporaryDirectory() as d:
        results = write_jsonl(d, "bpu_results.jsonl", [rec])
        write_jsonl(d, "gpu_ref.jsonl", [ref])
        # 17 GPU-visible points are fewer than MIN_DECODE_POINTS: by the rule
        # "nothing to compare is not a pass" the keypoint gate FAILs
        assert st.main(["--results", str(results), "--data", d]) == st.EXIT_FAIL
        rec_out = read_json(Path(d) / "gates_offline.json")     # default --out: next to the results
        assert not (Path(d) / "gates.json").exists()             # never the name of a board record
    limit = f"{st.KPS_CONF_MIN_DEFAULT:g}"
    assert rec_out["recorded_at_conf_limit"].startswith("1 GPU-visible points are recorded with a score of "
                                                         f"exactly {limit}")
    assert rec_out["kps_conf_min"] == st.KPS_CONF_MIN_DEFAULT   # the record says which threshold it used
    assert "(2 of 17)" in rec_out["gates"]["关键点对 GPU"]["detail"]     # the wrist at the limit, the ankle at 0.2
    assert "left_wrist 0/1" in rec_out["gates"]["关键点对 GPU"]["detail"]


def test_the_confidence_limit_can_be_set_and_the_default_is_the_protocols():
    """design.md 4.7: kps_conf_min is chosen by the posture agreement, and the same
    recorded results are evaluated at several values.  ``--kps-conf-min`` is that
    knob; the module's default is the protocol's, also outside of main()."""
    k = sp.sitting_side()
    rec, ref = result_record("a.jpg", k, "sitting"), ref_entry("a.jpg", k, "sitting")
    rec["persons"][0]["kps19"][13][2] = 0.30           # a left knee the GPU sees (0.9) and 0.40 hides, 0.25 keeps
    with tempfile.TemporaryDirectory() as d:
        results = write_jsonl(d, "bpu_results.jsonl", [rec])
        write_jsonl(d, "gpu_ref.jsonl", [ref])
        gates = {}
        for conf in (None, 0.25):
            argv = ["--results", str(results), "--data", d, "--out", d] + ([] if conf is None else ["--kps-conf-min", str(conf)])
            assert st.main(argv) == st.EXIT_FAIL       # 17 points compared: fewer than MIN_DECODE_POINTS
            out = read_json(Path(d) / "gates_offline.json")
            gates[conf] = out["gates"]["关键点对 GPU"]["detail"]
            assert out["kps_conf_min"] == (st.KPS_CONF_MIN_DEFAULT if conf is None else 0.25)
            assert st.KPS_CONF_MIN == st.KPS_CONF_MIN_DEFAULT    # put back after every run
        assert "left_knee 0/1" in gates[None] and "left_knee 1/1" in gates[0.25]     # 0.30: hidden at 0.40, kept at 0.25
        assert st.KPS_CONF_MIN_DEFAULT == 0.40 and "BPU points below 0.4 counted as misses" in gates[None]
        with pytest.raises(SystemExit):
            st.main(["--results", str(results), "--data", d, "--kps-conf-min", "1.2"])
        assert st.KPS_CONF_MIN == st.KPS_CONF_MIN_DEFAULT


def test_a_board_record_is_never_overwritten_by_an_offline_one():
    with tempfile.TemporaryDirectory() as d:
        board = Path(d) / "gates.json"
        board.write_text('{"解码自洽": {"status": "PASS", "detail": "from the board"}}', encoding="utf-8")
        results = write_jsonl(d, "bpu_results.jsonl", [result_record("a.jpg", sp.standing_front(), "standing")])
        st.main(["--results", str(results), "--data", d])
        assert read_json(board) == {"解码自洽": {"status": "PASS", "detail": "from the board"}}
        assert (Path(d) / "gates_offline.json").is_file()


def test_live_totals_and_offline_totals_are_the_same_thing():
    """The board loop folds its live results with gpu_add; --results folds the
    same persons rebuilt from the results file.  Both must add up identically."""
    poses = (("a.jpg", sp.sitting_front(), "sitting"), ("a.jpg#flip", sp.standing_front(), "lying"))
    live, off = st.totals_new(), st.totals_new()
    recs, refs = [], []
    for key, k, tag in poses:
        bpu, k17, kps19 = person(k)
        kps19[15, 2] = 0.2                                      # ours loses the left ankle, the GPU sees it
        recs.append(result_record(key, k, tag, person={"kps19": kps19.tolist()}))
        refs.append(ref_entry(key, k))                           # the tag comes from the record
        kps17 = st.decoders.kps19_to_coco17(kps19, st.KPS_CONF_MIN)
        res_live = {"w": 960, "h": 540, "persons": [
            dict(bpu, kps19=kps19.tolist(), kps17=kps17.tolist(), nvis=int((kps17[:, 2] > 0).sum()))]}
        st.gpu_add(live["gpu"], refs[-1], res_live, tag)
        if not key.endswith(st.FLIP_SUFFIX):
            st.indicator_add(live["indicator"], res_live["persons"])
    with tempfile.TemporaryDirectory() as d:
        for r, res in st.recorded_results(write_jsonl(d, "bpu_results.jsonl", recs)):
            st.gpu_add(off["gpu"], refs[[x["key"] for x in refs].index(r["key"])], res, r.get("posture"))
            if not r["key"].endswith(st.FLIP_SUFFIX):
                st.indicator_add(off["indicator"], res["persons"])
    for field in ("k_total", "k_hit", "k_invisible"):
        assert np.array_equal(live["gpu"][field], off["gpu"][field])
    assert off["gpu"]["k_total"].sum() == 34 and off["gpu"]["k_invisible"][15] == 2 and off["gpu"]["k_hit"].sum() == 32
    for field in ("det_total", "det_hit", "det_lying_total", "det_lying_hit", "usable_samples", "usable_hits",
                  "images", "post", "tags"):
        assert live["gpu"][field] == off["gpu"][field]
    assert off["gpu"]["tags"] == {"sitting": 1, "lying": 1}         # the tag of the flipped frame: lying
    assert off["gpu"]["post"] == {"standing": [1, 1], "sitting": [1, 1], "lying": [0, 0]}   # labels: keypoints
    assert off["gpu"]["det_lying_total"] == 1 and off["gpu"]["usable_samples"] == 2
    assert off["gpu"]["usable_hits"] == 0                            # ours lacks the ankle each time
    assert live["indicator"] == off["indicator"] == {
        "frames": 1, "persons": 1, "frames_person": 1, "ge12": 1, "all17": 0, "nvis": [16]}


# ------------------------------------------------------------- records

def test_finish_puts_the_exit_code_first_in_the_record():
    with tempfile.TemporaryDirectory() as d:
        g = st.new_gates()
        for x in g.values():
            x.set(True, "ok")
        results = Path(d) / "bpu_results.jsonl"
        results.write_text("{}\n", encoding="utf-8")
        assert st.finish(g, Path(d), "gates.json", results_path=results, where="board") == st.EXIT_OK
        rec = read_json(Path(d) / "gates.json")
        assert list(rec) == ["exit_code", "where", "results_sha256", "gates"]
        assert rec["exit_code"] == 0 and rec["results_sha256"] == st.sha256_of(results)
        assert list(rec["gates"]) == list(st.GATE_NAMES)
        assert all(v == {"status": "PASS", "detail": "ok"} for v in rec["gates"].values())
        g["姿态一致"].skip("not enough samples")
        assert st.finish(g, Path(d), "gates.json") == st.EXIT_INCOMPLETE
        g["基本可用"].set(False, "too few")
        assert st.finish(g, Path(d), "gates.json") == st.EXIT_FAIL     # a failure outranks the unevaluated
        g["基本可用"].set(True, "ok")
        g["解码自洽"].set(False, "off by a pixel")
        assert st.finish(g, Path(d), "gates.json") == st.EXIT_FAIL


# ------------------------------------------------------------- thresholds

def totals(images=100):
    """Totals of a hypothetical perfect run: every gate evaluable and passing
    at exactly its threshold.  Tweak one figure at a time to cross it."""
    t = st.totals_new()
    t["decode"] = {"diff": st.DECODE_TOL_PX, "points": st.MIN_DECODE_POINTS}
    t["flip"] = {"hits": 75, "total": 100, "chits": 40, "frames": st.FLIP_MIN_FRAMES}
    t["indicator"] = {"frames": images, "persons": images, "frames_person": images, "ge12": images,
                      "all17": images, "nvis": [17] * images}
    g = t["gpu"]
    g["k_total"][:] = images
    g["k_hit"][:] = images
    g["k_hit"][st.KPS_6] = int(images * st.KPS_RATE_6)             # 85 %: shoulders/hips/knees
    g["k_hit"][0] = int(images * 0.80)                             # 17 points altogether: 88 % here
    g.update(det_total=100, det_hit=90, det_lying_total=10, det_lying_hit=8,
             usable_samples=st.MIN_IMAGES, usable_hits=int(st.MIN_IMAGES * st.USABLE_RATE), images=images)
    g["post"] = {"standing": [9, 10], "sitting": [9, 10], "lying": [8, 10]}
    g["tags"] = {"standing": images // 2, "sitting": images // 2}
    t["vendor"] = {"total": 100, "hit": 80, "frames": 20}
    return t


def review(tmp, n_back=st.MIN_BACK_VIEW):
    """A recorded eye check that covers `n_back` back-view overlays."""
    overlays = {f"back_{i}_idx.jpg": f"sha{i}" for i in range(n_back)}
    back = list(overlays)
    path = Path(tmp) / "kps19_review.json"
    path.write_text(json.dumps({"reviewed_by": "someone", "conclusion": "confirmed", "overlays": overlays}),
                    encoding="utf-8")
    return path, overlays, back


@pytest.fixture(name="board_run")
def fixture_board_run():
    """set_gates of the hypothetical run, plus one-figure variations."""
    with tempfile.TemporaryDirectory() as d:
        rev, overlays, back = review(d)

        def run(t=None, **refs):
            gates = st.new_gates()
            st.set_gates(gates, t or totals(), refs.get("gpu_ref", {"a.jpg": {}}),
                         refs.get("vendor_ref", {"a.jpg": {}}), rev, overlays, back,
                         offline=refs.get("offline", False))
            return {g.name: g for g in gates.values()}
        yield run


def test_every_gate_passes_at_exactly_its_threshold(board_run):
    got = board_run()
    assert {k: g.status for k, g in got.items()} == {k: "PASS" for k in st.GATE_NAMES}
    assert "need 10 of each" not in got["姿态一致"].detail and "standing 9/10 = 90.0 %" in got["姿态一致"].detail


@pytest.mark.parametrize("gate, tweak, status", [
    ("解码自洽", lambda t: t["decode"].update(diff=st.DECODE_TOL_PX + 1e-3), "FAIL"),
    ("解码自洽", lambda t: t["decode"].update(points=st.MIN_DECODE_POINTS - 1), "FAIL"),   # nothing to compare
    ("解码对厂商", lambda t: t["vendor"].update(hit=79), "FAIL"),
    ("解码对厂商", lambda t: t["vendor"].update(frames=0), "FAIL"),                       # nothing matched
    ("19->17 顺序", lambda t: t["flip"].update(frames=st.FLIP_MIN_FRAMES - 1), "FAIL"),
    ("19->17 顺序", lambda t: t["flip"].update(hits=74), "FAIL"),
    ("基本可用", lambda t: t["gpu"].update(usable_samples=st.MIN_IMAGES - 1), "NOT RUN"),
    ("基本可用", lambda t: t["gpu"].update(usable_hits=st.MIN_IMAGES * st.USABLE_RATE - 1), "FAIL"),
    ("关键点对 GPU", lambda t: t["gpu"]["k_hit"].__setitem__(st.KPS_6, 84), "FAIL"),
    ("关键点对 GPU", lambda t: t["gpu"]["k_hit"].__setitem__(slice(None), 79), "FAIL"),
    ("检出对 GPU", lambda t: t["gpu"].update(det_hit=89), "FAIL"),
    ("检出对 GPU", lambda t: t["gpu"].update(det_lying_hit=7), "FAIL"),
    ("检出对 GPU", lambda t: t["gpu"].update(det_lying_total=0, det_lying_hit=0), "NOT RUN"),
    ("姿态一致", lambda t: t["gpu"]["post"].update(standing=[8, 10]), "FAIL"),
    ("姿态一致", lambda t: t["gpu"]["post"].update(sitting=[8, 10]), "FAIL"),
    ("姿态一致", lambda t: t["gpu"]["post"].update(lying=[7, 10]), "FAIL"),
    ("姿态一致", lambda t: t["gpu"]["post"].update(lying=[8, 9]), "NOT RUN"),
])
def test_a_figure_across_its_threshold_flips_the_gate(board_run, gate, tweak, status):
    t = totals()
    tweak(t)
    got = board_run(t)
    assert got[gate].status == status, got[gate].detail
    assert all(g.status == "PASS" for name, g in got.items() if name != gate)


def test_gates_without_their_reference_are_not_run_not_passed(board_run):
    got = board_run(gpu_ref={})
    for name in ("基本可用", "关键点对 GPU", "检出对 GPU", "姿态一致"):
        assert got[name].status == "NOT RUN" and "no GPU reference" in got[name].detail
    got = board_run(vendor_ref={})
    assert got["解码对厂商"].status == "NOT RUN" and "no vendor reference" in got["解码对厂商"].detail


def test_eye_check_needs_every_overlay_and_five_back_views():
    with tempfile.TemporaryDirectory() as d:
        t = totals()
        overlays = {f"side_{i}_idx.jpg": f"s{i}" for i in range(10)}
        back = [f"back_{i}_idx.jpg" for i in range(5)]
        overlays.update({name: "b" + name for name in back})

        def statuses(path, seen_back=back):
            gates = st.new_gates()
            st.set_gates(gates, t, {"a.jpg": {}}, {}, path, overlays, seen_back)
            return gates["19->17 顺序"]

        gate = statuses(Path(d) / "none.json")
        assert gate.status == "NOT RUN" and "no record" in gate.detail
        rev = Path(d) / "kps19_review.json"
        good = {"reviewed_by": "someone", "conclusion": "confirmed", "overlays": overlays}
        rev.write_text(json.dumps(good), encoding="utf-8")
        assert statuses(rev).status == "PASS"
        assert statuses(rev, seen_back=back[:4]).status == "NOT RUN"          # four back views are not five
        assert "only 4 back-view overlays reviewed, need 5" in statuses(rev, seen_back=back[:4]).detail
        partial = dict(good, overlays={k: v for k, v in list(overlays.items())[:-1]})
        rev.write_text(json.dumps(partial), encoding="utf-8")
        assert "overlays not reviewed" in statuses(rev).detail               # one overlay missing
        changed = dict(good, overlays=dict(overlays, **{back[0]: "another hash"}))
        rev.write_text(json.dumps(changed), encoding="utf-8")
        assert "overlays changed since the review" in statuses(rev).detail   # re-rendered since the review
        rev.write_text(json.dumps(dict(good, conclusion="refuted")), encoding="utf-8")
        assert "not 'confirmed'" in statuses(rev).detail
        rev.write_text(json.dumps(dict(good, reviewed_by=" ")), encoding="utf-8")
        assert "reviewed_by is empty" in statuses(rev).detail
        rev.write_text("{", encoding="utf-8")
        assert "is not JSON" in statuses(rev).detail


def test_offline_never_evaluates_the_two_board_only_gates(board_run):
    got = board_run(offline=True)
    for name in ("解码自洽", "19->17 顺序"):
        assert got[name].status == "NOT RUN" and got[name].detail == st.OFFLINE_NOT_RUN[name]
    assert all(g.status == "PASS" for name, g in got.items() if name not in st.OFFLINE_NOT_RUN)
    with tempfile.TemporaryDirectory() as d:
        gates = st.new_gates()
        st.set_gates(gates, totals(), {"a.jpg": {}}, {}, None, offline=True)
        assert st.finish(gates, Path(d), "gates_offline.json") == st.EXIT_INCOMPLETE   # never 0 offline


# ------------------------ against the records of real board runs (gitignored)

STILLS = ROOT / "b_edge" / "selftest_out"
DESK = ROOT / "b_edge" / "selftest_out_desk"
DESK_DATA = ROOT / "data" / "room_scale" / "pi_desk_20261222" / "frames"
have_stills = all(p.is_file() for p in (STILLS / "bpu_results.jsonl", STILLS / "gates.json",
                                        ROOT / "b_edge" / "selftest_data" / "gpu_ref.jsonl"))
have_desk = all(p.is_file() for p in (DESK / "bpu_results.jsonl", DESK / "gates.json",
                                      DESK_DATA / "gpu_ref.jsonl"))


@pytest.mark.skipif(not have_stills, reason="the record of the board run is not on this machine")
def test_offline_evaluation_matches_the_board_record_of_the_25_stills():
    """2026-12-22 18:22 on the board.  Every figure that does not depend on the
    posture classifier or on the board must come out again from the recorded
    results; keypoint hits may differ by the points recorded at exactly the
    confidence limit (the record says how many).  The run was made with
    kps_conf_min 0.25 (the default until 2026-12-23), so the record is evaluated
    at that value, not at today's default."""
    board = read_json(STILLS / "gates.json")
    bg = board.get("gates", board)                 # records before the exit code was written: flat
    with tempfile.TemporaryDirectory() as d:
        assert st.main(["--results", str(STILLS / "bpu_results.jsonl"),
                        "--data", str(ROOT / "b_edge" / "selftest_data"), "--out", d,
                        "--kps-conf-min", "0.25"]) == st.EXIT_INCOMPLETE
        off = read_json(Path(d) / "gates_offline.json")
    og = off["gates"]
    assert off["kps_conf_min"] == 0.25

    def figure(detail, pattern):
        m = re.search(pattern, detail)
        return (int(m.group(1)), int(m.group(2))) if m else None

    assert og["解码对厂商"]["status"] == bg["解码对厂商"]["status"] == "PASS"
    assert figure(og["解码对厂商"]["detail"], r"(\d+)/(\d+) = ") == figure(bg["解码对厂商"]["detail"], r"(\d+)/(\d+) = ")
    for name in ("基本可用", "检出对 GPU", "姿态一致"):
        assert og[name]["status"] == bg[name]["status"] == "NOT RUN", name
    assert re.search(r"Gate: \d+/\d+", og["基本可用"]["detail"]).group() == \
        re.search(r"Gate: \d+/\d+", bg["基本可用"]["detail"]).group()
    assert figure(og["检出对 GPU"]["detail"], r"IoU >= 0\.5: (\d+)/(\d+)") == \
        figure(bg["检出对 GPU"]["detail"], r"IoU >= 0\.5: (\d+)/(\d+)")
    a, b = og["关键点对 GPU"], bg["关键点对 GPU"]
    assert a["status"] == b["status"] == "PASS"
    for pattern in (r"shoulders/hips/knees (\d+)/(\d+)", r"all 17 (\d+)/(\d+)"):
        (ha, na), (hb, nb) = figure(a["detail"], pattern), figure(b["detail"], pattern)
        assert na == nb and 0 <= hb - ha <= 3                 # 1224 -> 1223 on this record: rounding at 0.25
    m = re.match(r"(\d+) GPU-visible points", off["recorded_at_conf_limit"])
    assert m and int(m.group(1)) == 3


@pytest.mark.skipif(not have_desk, reason="the record of the board run is not on this machine")
def test_offline_evaluation_matches_the_board_record_of_the_desk_stills():
    """2026-12-22 on the board, the 6 desk stills (data/room_scale).  No point
    sits at the confidence limit there, so the keypoint and detection figures
    are identical; 姿态一致 depends on pc/activity/posture.py and is only
    checked for its status.  Evaluated at the run's kps_conf_min, 0.25."""
    bg = read_json(DESK / "gates.json")
    bg = bg.get("gates", bg)
    with tempfile.TemporaryDirectory() as d:
        assert st.main(["--results", str(DESK / "bpu_results.jsonl"), "--data", str(DESK_DATA),
                        "--out", d, "--kps-conf-min", "0.25"]) == st.EXIT_INCOMPLETE
        off = read_json(Path(d) / "gates_offline.json")
    og = off["gates"]
    assert off["recorded_at_conf_limit"] == "none"
    assert og["关键点对 GPU"]["detail"] == bg["关键点对 GPU"]["detail"]
    assert "66/72 = 91.7 %" in og["关键点对 GPU"]["detail"] and "161/168 = 95.8 %" in og["关键点对 GPU"]["detail"]
    for name in ("解码对厂商", "19->17 顺序", "基本可用", "检出对 GPU", "姿态一致"):
        assert og[name]["status"] == bg[name]["status"] == "NOT RUN", name
    assert "IoU >= 0.5: 12/12" in og["检出对 GPU"]["detail"]
    assert re.search(r"Gate: \d+/\d+", og["基本可用"]["detail"]).group() == \
        re.search(r"Gate: \d+/\d+", bg["基本可用"]["detail"]).group()
    assert "compared images: sitting 12" in og["姿态一致"]["detail"]


# ------------------------- the board loop itself, against a stand-in model

class StandIn:
    """What main() and run_model() need from bpu.BpuServer, the body model
    replaced by given skeletons.  infer_body builds raw output tensors that
    decode_body_kps decodes to exactly those skeletons and answers with its own
    decode, so the decode-consistency check (解码自洽) runs for real."""

    input_w, input_h = 960, 544
    box_output, kps_output = 1, 2
    model, load_ms = "stand-in", 1.0
    shifts = [8] * 57                    # fixed point, 1/256 of a unit, like the real tensors

    def __init__(self, core, model=None):
        self.core = core
        self.queue = []                    # (kps19, box) of each inference in call order
        self.last = None
        self.last_stats = {"ms": 1.0, "decode_ms": 0.1, "read_ms": 0.1, "since_cmd_ms": 1.5}
        self.info = self.last_reply = self.last_raw = None

    def start(self):
        self.info = {"outputs": [
            {"dtype": "int16", "shape": [1, 1, 31, 5], "aligned_shape": [1, 1, 4096, 8]},
            {"dtype": "float32", "shape": [1, 1, 31, 6], "aligned_shape": [1, 1, 31, 8]},
            {"dtype": "int32", "shape": [30, 16, 16, 57], "aligned_shape": [30, 16, 16, 64],
             "shift": list(self.shifts)}]}
        return self.info

    @staticmethod
    def raw(kps19, box):
        """The tensors for one person: kps19 (19, 3) and box [x1, y1, x2, y2] in
        source pixels.  A 960x540 frame is padded by 2 rows (nv12.to_nv12)."""
        x1, y1, x2, y2 = (float(v) for v in box[:4])
        box_t = np.zeros((1, 1, 31, 6), np.float32)
        box_t[0, 0, 0] = 24                                     # byte size of the records: one
        box_t[0, 0, 1] = (x1, y1 + 2.0, x2, y2 + 2.0, 0.9, 1)
        kps_t = np.zeros((30, 16, 16, 57), np.int32)
        kps_t[:, :, :, :19] = -500                             # no score anywhere until a cell is set
        # (-500 / 256 is a sigmoid of 0.12: below KPS_CONF_MIN, and no overflow in exp)
        w, h = x2 - x1 + 1.0, y2 - y1 + 1.0
        for k, (x, y, c) in enumerate(np.asarray(kps19, float)):
            fx, fy = (x - x1) * 16.0 / w, (y - y1) * 16.0 / h    # cell coordinates of the 16x16 heatmap
            bw, bh = int(np.clip(round(fx), 0, 15)), int(np.clip(round(fy), 0, 15))
            if 0.0 < c < 1.0:
                kps_t[0, bh, bw, k] = int(round(np.log(c / (1.0 - c)) * 256))     # sigmoid(score) = c
                kps_t[0, bh, bw, 19 + 2 * k] = int(round((fx - bw) / 1.6 * 256))   # offset x: 0.1 * 16 px a unit
                kps_t[0, bh, bw, 20 + 2 * k] = int(round((fy - bh) / 1.6 * 256))
        return box_t, kps_t

    def infer_body(self, frame):
        kps19, box = self.queue.pop(0) if self.queue else self.last
        self.last = (kps19, box)
        box_t, kps_t = self.raw(kps19, box)
        boxes, kps = st.decoders.decode_body_kps(box_t, kps_t, self.shifts)
        self.last_reply = {"boxes": boxes.tolist(), "kps": kps.tolist()}
        self.last_raw = [None, box_t, kps_t]
        return [list(b) for b in boxes.tolist()], kps

    def infer_raw(self, frame):
        return {"ms": 0.2, "bytes": []}, self.last_raw

    def close(self):
        pass


class StandInSsd:
    """What main() needs from bpu.SsdModel: one person box per frame."""

    def __init__(self, model=None):
        pass

    def load(self):
        pass

    def prepare(self, img):
        return np.zeros((300, 304, 2), np.uint8), 1.0, 0.0, 0.0

    def forward(self, buf):
        return []

    def detect(self, img):
        objects = [("person", [100.0, 100.0, 200.0, 400.0], 0.9), ("chair", [0.0, 300.0, 80.0, 500.0], 0.6)]
        return objects, {"prep_ms": 1.0, "infer_ms": 1.0, "decode_ms": 1.0}


def flipped(kps17, box, w=960):
    """The skeleton a model that labels by the image's side gives on the
    horizontally flipped frame: each point's twin where the point was."""
    out = np.empty_like(kps17)
    for i in range(17):
        j = st.LR_SWAP.get(i, i)
        out[i] = (w - 1.0 - kps17[j, 0], kps17[j, 1], kps17[j, 2])
    return out, [w - box[2], box[1], w - box[0], box[3]]


def test_the_board_loop_runs_end_to_end_against_a_stand_in_model(monkeypatch):
    """The loop as it runs on the board -- infer, decode check, flip pairing,
    GPU comparison, posture, renders, results, gates, latency table, record --
    with the model replaced.  5 frames of each posture so that every gate that
    counts samples can be evaluated; then --results on what it recorded must
    give the same figures for every gate it can evaluate."""
    import cv2
    poses = [("standing", sp.standing_front()), ("sitting", sp.sitting_side()), ("lying", sp.lying_side())]
    stand_in = StandIn(0)
    monkeypatch.setattr(st.bpu, "BpuServer", lambda core, model=None: stand_in)   # main() builds its own
    monkeypatch.setattr(st.bpu, "check_no_stray_servers", lambda: None)
    monkeypatch.setattr(st.bpu, "SsdModel", StandInSsd)          # both cores and the SSD rows stay on
    with tempfile.TemporaryDirectory() as d:
        data, out = Path(d) / "data", Path(d) / "out"
        data.mkdir()
        manifest, refs = [], []
        img = np.zeros((540, 960, 3), np.uint8)
        cv2.rectangle(img, (300, 180), (360, 420), (200, 200, 200), -1)
        for n in range(15):
            tag, k = poses[n % 3]
            name = f"p{n:02d}.jpg"
            cv2.imwrite(str(data / name), img)
            _, k17, kps19 = person(k)
            box = sp.box_of(k17)
            kf, boxf = flipped(k17, box)
            stand_in.queue += [(kps19.tolist(), box), (np.concatenate([kf, [[0.0, 0.0, 0.0]] * 2]).tolist(), boxf)]
            manifest.append({"file": name, "posture": tag, "view": "side"})
            refs += [ref_entry(name, k17, tag), ref_entry(name + "#flip", kf, tag)]
        (data / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        write_jsonl(data, "gpu_ref.jsonl", refs)
        code = st.main(["--data", str(data), "--out", str(out), "--repeats", "2"])
        live = read_json(out / "gates.json")
        results = [json.loads(line) for line in (out / "bpu_results.jsonl").read_text(encoding="utf-8").splitlines()]
        assert (out / "kps19_overlays.json").is_file() and (out / "p00_skel.jpg").is_file()
        assert (out / "p00_flip_idx.jpg").is_file()
        assert st.main(["--results", str(out / "bpu_results.jsonl"), "--data", str(data),
                        "--out", str(Path(d) / "offline")]) == st.EXIT_INCOMPLETE
        offline = read_json(Path(d) / "offline" / "gates_offline.json")
        results_sha = st.sha256_of(out / "bpu_results.jsonl")
    assert code == live["exit_code"] == st.EXIT_INCOMPLETE          # two gates lack their reference
    assert list(live) == ["exit_code", "kps_conf_min", "evaluated", "results_sha256", "gates"]
    assert live["kps_conf_min"] == st.KPS_CONF_MIN_DEFAULT    # the record says which threshold it was evaluated with
    assert live["evaluated"].startswith("on the board: 15 frames")
    assert {k: v["status"] for k, v in live["gates"].items()} == {
        "解码自洽": "PASS", "解码对厂商": "NOT RUN", "19->17 顺序": "NOT RUN", "基本可用": "PASS",
        "关键点对 GPU": "PASS", "检出对 GPU": "PASS", "姿态一致": "PASS"}
    assert "0.0000 px over 285 points in 15 frames" in live["gates"]["解码自洽"]["detail"]
    assert "15/15 frames have a person" in live["gates"]["基本可用"]["detail"]
    assert "Gate: 30/30" in live["gates"]["基本可用"]["detail"]        # 15 frames, original and flipped
    assert "over 30 images" in live["gates"]["关键点对 GPU"]["detail"]
    assert "30/30 = 100.0 %" in live["gates"]["检出对 GPU"]["detail"]
    assert "lying frames 10/10" in live["gates"]["检出对 GPU"]["detail"]
    assert "standing 10/10 = 100.0 %" in live["gates"]["姿态一致"]["detail"]
    assert "镜像配对: 255/255 = 100.0 %" in live["gates"]["19->17 顺序"]["detail"]   # 15 frames x 17 points
    assert [r["key"] for r in results][:2] == ["p00.jpg", "p00.jpg#flip"] and len(results) == 30
    assert results[0]["persons"][0]["nvis"] == 17 and len(results[0]["persons"][0]["kps19"]) == 19
    assert [o["cls"] for o in results[0]["ssd"]] == ["person", "chair"]    # the SSD row of the original frame
    assert results[1]["ssd"] == []                                        # none for the flipped frame
    assert live["results_sha256"] == results_sha
    # what the loop recorded evaluates to the same figures without the board
    assert offline["exit_code"] == st.EXIT_INCOMPLETE and offline["recorded_at_conf_limit"] == "none"
    for name in ("基本可用", "关键点对 GPU", "检出对 GPU", "姿态一致"):
        assert offline["gates"][name] == live["gates"][name], name
    for name in ("解码自洽", "19->17 顺序"):
        assert offline["gates"][name]["detail"] == st.OFFLINE_NOT_RUN[name]
