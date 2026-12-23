"""What a recorded BPU self-test (b_edge/selftest_bpu.py on the board, its
``bpu_results.jsonl`` pulled back) saw on the still-frame sets of
scripts/extract_clip_frames.py: detection against the annotation, keypoints and
posture against the GPU reference, the stage times -- and, for two sets of the
same frames (a full frame and a zone crop), what each saw where the other did not.

    python scripts/selftest_clip_stats.py --set data/selftest_clips/room1_full [--out <set>/stats.json]
    python scripts/selftest_clip_stats.py --paired data/selftest_clips/room1_full data/selftest_clips/room1_zone

Reads in a set directory: ``manifest.json`` (the annotation's posture and the
GPU timeline's ``facing`` per frame), ``gpu_ref.jsonl`` (scripts/selftest_gpu_ref.py)
and ``bpu_results.jsonl`` (``--results`` names another file).  Prints tables and
writes the same numbers as JSON next to the results (``stats.json``, or
``--out``); nothing is committed.

How things are counted:

* **A person is in the frame** when the annotation says so (``posture`` not
  ``out_of_view``).  The annotation is a draft (design.md 7), so the frames where
  it says ``out_of_view`` but the GPU saw somebody are counted apart
  (``unannotated_person``), never as empty frames nor as person frames.
* **Detected**: at least one person in the record (the self-test keeps score >= 0.5).
* **Facing** is the GPU timeline's ``facing`` for that frame; frames with a person
  where the GPU saw none have no facing and form the group ``gpu_missed``.
* **Keypoints**: the self-test's own rule (``selftest_bpu.gpu_compare``): over
  GPU persons matched to a BPU person by IoU >= 0.5, a GPU-visible point
  (c >= 0.5) is hit when the BPU point is within 0.1 x box height; a BPU point
  below kps_conf_min (``selftest_bpu.KPS_CONF_MIN``: B's default from the
  protocol, 0.40 since 2026-12-23; 0.25 in the records made before) is a miss.
* **Posture**: ``pc/activity/posture.py`` frame by frame (no hysteresis, as the
  self-test's gate does it) on the GPU keypoints and on the BPU keypoints of a
  matched pair; and each side against the annotation's posture.

Next to those tables (``agreement`` in stats.json; the gates in gates.json are not
touched) the same numbers with their context, over the frames the annotation says
hold a person (docs/benchmarks.md section 13):

* **Noise floor**: each side against itself with the picture mirrored -- its
  detection answer, a PCK curve of its keypoints and its posture labels on the
  original and on the flipped twin (mapped back into the original frame) -- with
  Cohen's kappa of the labels.  An agreement between the two sides is only the
  BPU's error where the reference agrees with itself.
* **BPU against the GPU reference**: a PCK curve per joint group (shoulders, hips,
  knees, ankles), the keypoint gate's rule split into recall (hits over the
  GPU-visible points, an invisible BPU point a miss -- the gate's number) and
  precision (hits over the points visible on both sides), the differences of the
  angles the posture rules read (torso tilt, knee angle), kappa of the labels.

``--kps-conf-min`` rebuilds the BPU keypoints at another confidence limit than B's
default (0.25 for the records made before 2026-12-23).

Runs on the PC.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, OrderedDict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from b_edge import selftest_bpu as st  # noqa: E402
from b_edge.decoders import COCO17_NAMES  # noqa: E402

OUT_OF_VIEW = "out_of_view"
LEG_POINTS = (13, 14, 15, 16)             # COCO knees and ankles
POSTURES = ("sitting", "standing", "squat_or_bend", "lying", "unknown")
TIMING_STAGES = ("dec", "conv", "pipe", "server", "post")


def pct(values, q):
    return round(float(np.percentile(np.asarray(values, np.float64), q)), 2) if len(values) else None


def rate(hit, total):
    return round(100.0 * hit / total, 1) if total else None


def load_jsonl(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def group_of(entry: dict) -> str:
    """``person`` (the annotation has a person and the GPU gave a facing),
    ``gpu_missed`` (a person, the GPU saw none), ``unannotated_person`` (no
    person by the annotation, the GPU saw one) or ``empty``."""
    person = entry.get("posture") != OUT_OF_VIEW
    gpu = bool(entry.get("gpu_present"))
    if person:
        return "person" if entry.get("facing") else "gpu_missed"
    return "unannotated_person" if gpu else "empty"


class Tally:
    """``n`` frames and how many of them were detected, by side."""

    def __init__(self):
        self.n = 0
        self.sides = {"bpu": 0, "gpu": 0}

    def add(self, bpu: bool, gpu: bool):
        self.n += 1
        self.sides["bpu"] += bool(bpu)
        self.sides["gpu"] += bool(gpu)

    def as_dict(self):
        return {"frames": self.n, "bpu": self.sides["bpu"], "gpu": self.sides["gpu"],
                "bpu_pct": rate(self.sides["bpu"], self.n), "gpu_pct": rate(self.sides["gpu"], self.n)}


def detection_tables(manifest: list[dict], bpu_by_file: dict, gpu_ref: dict) -> dict:
    """Detection against the annotation: overall, by facing, by posture, by group
    and by annotated interval (consecutive compared frames with one posture).  The
    GPU's detection is its reference on this set (score >= 0.5); the *groups* come
    from the clip's GPU timeline (``facing``, ``gpu_present`` in the manifest), which
    was made on the full frame and is not the same count."""
    overall, by_facing, by_posture, by_group, intervals = Tally(), OrderedDict(), OrderedDict(), OrderedDict(), []
    previous = None                    # (posture, t_s) of the last compared frame
    for e in manifest:
        name = e["file"]
        if name not in bpu_by_file or name not in gpu_ref:
            continue
        bpu = len(bpu_by_file[name]) > 0
        gpu = any(p["score"] >= st.BOX_SCORE_MIN for p in gpu_ref[name]["persons"])
        group = group_of(e)
        overall.add(bpu, gpu)
        by_group.setdefault(group, Tally()).add(bpu, gpu)
        if group in ("person", "gpu_missed"):
            contiguous = (previous is not None and previous[0] == e["posture"]
                          and 0 < e["t_s"] - previous[1] < 0.5)
            if not contiguous:
                intervals.append({"posture": e["posture"], "t_start": e["t_s"], "t_end": e["t_s"], "tally": Tally()})
            intervals[-1]["tally"].add(bpu, gpu)
            intervals[-1]["t_end"] = e["t_s"]
            previous = (e["posture"], e["t_s"])
        else:
            previous = None
        if group != "person":
            continue
        by_facing.setdefault(e["facing"], Tally()).add(bpu, gpu)
        by_posture.setdefault(e["posture"], Tally()).add(bpu, gpu)
    return {
        "frames_compared": overall.n,
        "overall_person_frames": by_group.get("person", Tally()).as_dict(),
        "by_group": {k: v.as_dict() for k, v in by_group.items()},
        "person_frames_by_facing": {k: v.as_dict() for k, v in sorted(by_facing.items())},
        "person_frames_by_posture": {k: v.as_dict() for k, v in sorted(by_posture.items())},
        "person_frames_by_interval": [dict(posture=i["posture"], t_start=i["t_start"], t_end=i["t_end"],
                                           **i["tally"].as_dict()) for i in intervals],
    }


class KeypointTotals:
    """The self-test's keypoint rule, folded over any number of matched pairs."""

    def __init__(self):
        self.total = np.zeros(17, int)
        self.hit = np.zeros(17, int)
        self.invisible = np.zeros(17, int)
        self.pairs = 0
        self.conf = Counter()            # (gpu label, bpu label) -> pairs
        self.gpu_ref_persons = 0
        self.matched = 0
        self.leg_visible = 0             # GPU-visible knee / ankle points of the matched pairs ...
        self.leg_below_box = 0           # ... lying below the BPU box (outside the body it drew)

    def add(self, c: dict, pairs_boxes=None):
        self.pairs += len(c["pairs"])
        self.gpu_ref_persons += c["n_ref"]
        self.matched += c["n_matched"]
        self.total += c["k_total"]
        self.hit += c["k_hit"]
        self.invisible += c["k_invisible"]
        for ref_p, bpu_p in pairs_boxes or ():
            rk = np.asarray(ref_p["kps17"], np.float64)
            for k in LEG_POINTS:
                if rk[k, 2] >= st.GPU_VIS_CONF:
                    self.leg_visible += 1
                    self.leg_below_box += rk[k, 1] > bpu_p["box"][3]

    def add_posture(self, gpu_label, bpu_label):
        self.conf[(gpu_label, bpu_label)] += 1

    def as_dict(self):
        k6 = st.KPS_6
        return {"pairs": self.pairs, "gpu_persons": self.gpu_ref_persons, "matched": self.matched,
                "shoulders_hips_knees": f"{int(self.hit[k6].sum())}/{int(self.total[k6].sum())}",
                "shoulders_hips_knees_pct": rate(int(self.hit[k6].sum()), int(self.total[k6].sum())),
                "all17": f"{int(self.hit.sum())}/{int(self.total.sum())}",
                "all17_pct": rate(int(self.hit.sum()), int(self.total.sum())),
                "bpu_points_invisible": int(self.invisible.sum()),
                "gpu_leg_points_below_bpu_box": f"{self.leg_below_box}/{self.leg_visible}",
                "per_point": {COCO17_NAMES[k]: f"{int(self.hit[k])}/{int(self.total[k])}" for k in range(17)},
                "posture_gpu_rows_bpu_cols": {
                    g: {b: n for (gg, b), n in sorted(self.conf.items(), key=lambda kv: str(kv[0])) if gg == g}
                    for g in POSTURES if any(k[0] == g for k in self.conf)},
                "posture_agreement": {g: {"agree": sum(n for (gg, b), n in self.conf.items() if gg == g and b == g),
                                          "n": sum(n for (gg, _b), n in self.conf.items() if gg == g)}
                                      for g in POSTURES if any(k[0] == g for k in self.conf)}}


def compare_set(manifest: list[dict], records: list[dict], gpu_ref: dict, rebuilt: dict) -> dict:
    """Keypoints and posture against the GPU reference, over the original frames
    (the self-test also records the flipped ones; those are for its own gates).
    ``rebuilt``: {file: what ``selftest_bpu.recorded_results`` makes of the record}."""
    overall = KeypointTotals()
    by_facing, by_posture = OrderedDict(), OrderedDict()
    vs_annot = {"gpu": Counter(), "bpu": Counter()}       # (annotated posture, label) -> frames
    for e in manifest:
        ref, res = gpu_ref.get(e["file"]), rebuilt.get(e["file"])
        if ref is None or res is None:
            continue
        c = st.gpu_compare(ref["persons"], res)
        ref_kept = [r for r in ref["persons"] if r["score"] >= st.BOX_SCORE_MIN]
        pair_boxes = [(ref_kept[i], res["persons"][j]) for i, j in c["pairs"]]
        overall.add(c, pair_boxes)
        buckets = [by_facing.setdefault(e.get("facing") or "gpu_missed", KeypointTotals()),
                   by_posture.setdefault(e["posture"], KeypointTotals())]
        for b in buckets:
            b.add(c)
        for j, lab in c["post_gpu"].items():
            blab = st.classify(np.asarray(res["persons"][j]["kps17"], np.float64), res["persons"][j]["box"], res["h"])
            overall.add_posture(lab, blab)
            for b in buckets:
                b.add_posture(lab, blab)
        # each side on its own against the annotation (exactly one person on that side)
        if e["posture"] != OUT_OF_VIEW:
            if len(ref["persons"]) == 1:
                gpu_lab = st.classify(np.asarray(ref["persons"][0]["kps17"], np.float64), ref["persons"][0]["box"],
                                      ref["h"])
                vs_annot["gpu"][(e["posture"], gpu_lab)] += gpu_lab is not None
            if len(res["persons"]) == 1:
                bpu_lab = st.classify(np.asarray(res["persons"][0]["kps17"], np.float64), res["persons"][0]["box"],
                                      res["h"])
                vs_annot["bpu"][(e["posture"], bpu_lab)] += bpu_lab is not None
    return {
        "keypoints": overall.as_dict(),
        "keypoints_by_facing": {k: v.as_dict() for k, v in by_facing.items()},
        "keypoints_by_posture": {k: v.as_dict() for k, v in by_posture.items()},
        "posture_vs_annotation": {
            side: {a: {b: n for (aa, b), n in sorted(counter.items(), key=lambda kv: str(kv[0])) if aa == a and n}
                   for a in POSTURES if any(k[0] == a and n for k, n in counter.items())}
            for side, counter in vs_annot.items()},
    }


def timing_table(records: list[dict]) -> dict:
    """p50 / p95 / max of every stage over the original frames, in the bridge's
    terms (design.md 3.2 ``b_ms``): ``pipe`` = NV12 conversion + the round trip
    minus the inference, ``body`` = the inference bpu_server reports."""
    rows = [r["timing"] for r in records if r.get("timing")]
    if not rows:
        return {"frames": 0}
    out = {"frames": len(rows)}
    stages = {
        "dec": [t["dec_ms"] for t in rows],
        "pipe": [t["conv_ms"] + t["pipe_ms"] - t["server_ms"] for t in rows],
        "body": [t["server_ms"] for t in rows],
        "post": [t["post_ms"] for t in rows],
        "total": [t["dec_ms"] + t["conv_ms"] + t["pipe_ms"] + t["post_ms"] for t in rows],
    }
    for name, v in stages.items():
        out[name] = {"p50": pct(v, 50), "p95": pct(v, 95), "max": round(float(max(v)), 2)}
    return out


def top_persons(records: list[dict]) -> dict:
    """{file: the best-scoring person of the original frame, or None}."""
    out = {}
    for r in records:
        if not r["key"].endswith(st.FLIP_SUFFIX):
            out[r["file"]] = max(r["persons"], key=lambda p: p["score"], default=None)
    return out


def paired_table(manifest_a: list[dict], records_a: list[dict], manifest_b: list[dict], records_b: list[dict],
                 name_a: str, name_b: str) -> dict:
    """Two sets of the same frames (``f00000.jpg`` is frame 0 in both): who saw
    the person where."""
    top_a, top_b = top_persons(records_a), top_persons(records_b)
    table, by_posture = Counter(), OrderedDict()
    score_a, score_b, height_a, height_b = [], [], [], []
    for ea, eb in zip(manifest_a, manifest_b):
        name = ea["file"]
        if name not in top_a or name not in top_b or ea["posture"] == OUT_OF_VIEW:
            continue
        a, b = top_a[name] is not None, top_b[name] is not None
        table[(a, b)] += 1
        by_posture.setdefault(ea["posture"], Counter())[(a, b)] += 1
        for p, scores, heights in ((top_a[name], score_a, height_a), (top_b[name], score_b, height_b)):
            if p is not None:
                scores.append(p["score"])
                heights.append(p["box"][3] - p["box"][1])
    keys = {(True, True): "both", (True, False): f"only_{name_a}", (False, True): f"only_{name_b}", (False, False): "neither"}
    return {"person_frames": sum(table.values()),
            **{label: table[k] for k, label in keys.items()},
            "by_posture": {p: {label: c[k] for k, label in keys.items()} for p, c in by_posture.items()},
            "score_p50": {name_a: pct(score_a, 50), name_b: pct(score_b, 50)},
            "score_p10": {name_a: pct(score_a, 10), name_b: pct(score_b, 10)},
            "box_height_px_p50": {name_a: pct(height_a, 50), name_b: pct(height_b, 50)},
            "note": "box heights are in each set's own pixels (different pictures), scores are the model's"}


def cross_scale_table(set_a: dict, set_b: dict, name_a: str, name_b: str) -> dict:
    """The same model on the full frame (``set_a``) and on the zone crop (``set_b``, its
    keypoints and box mapped back to the full frame with the crop and the scale of its
    manifest): do its points land in the same place?  One person on each side of each
    picture; a point counts when it is visible in both; a hit is within 0.1 x the full
    frame's box height.  Says whether a model is consistent with itself across the
    scale change, which the GPU-versus-BPU tables alone do not."""
    out = {}
    for side in ("gpu", "bpu"):
        total = np.zeros(17, int)
        hit = np.zeros(17, int)
        frames = 0
        for name, ea in set_a["manifest"].items():
            eb, pa, pb = set_b["manifest"].get(name), set_a[side].get(name), set_b[side].get(name)
            if eb is None or ea["posture"] == OUT_OF_VIEW or pa is None or pb is None:
                continue
            if len(pa) != 1 or len(pb) != 1:
                continue
            x1, y1 = eb["crop"][0], eb["crop"][1]
            s = eb["scale"]
            ka, kb = np.asarray(pa[0]["kps17"], np.float64), np.asarray(pb[0]["kps17"], np.float64).copy()
            kb[:, 0] = x1 + kb[:, 0] / s
            kb[:, 1] = y1 + kb[:, 1] / s
            vis = st.GPU_VIS_CONF if side == "gpu" else st.KPS_CONF_MIN      # "visible" as each side's rule has it
            h = max(pa[0]["box"][3] - pa[0]["box"][1], 1.0)
            frames += 1
            for k in range(17):
                if ka[k, 2] >= vis and kb[k, 2] >= vis:
                    total[k] += 1
                    hit[k] += np.hypot(kb[k, 0] - ka[k, 0], kb[k, 1] - ka[k, 1]) <= 0.1 * h
        k6 = st.KPS_6
        out[side] = {"frames": frames,
                     "shoulders_hips_knees": f"{int(hit[k6].sum())}/{int(total[k6].sum())}",
                     "shoulders_hips_knees_pct": rate(int(hit[k6].sum()), int(total[k6].sum())),
                     "all17": f"{int(hit.sum())}/{int(total.sum())}", "all17_pct": rate(int(hit.sum()), int(total.sum())),
                     "per_point": {COCO17_NAMES[k]: f"{int(hit[k])}/{int(total[k])}" for k in range(17)}}
    return {"full": name_a, "zone": name_b, "rule": "a point visible on both pictures, within 0.1 x the full frame's box height",
            **out}


# ---- beyond the gates' one number (docs/benchmarks.md section 13) --------------
# Nothing here changes a gate (b_edge/selftest_bpu.py, gates.json): these tables go
# next to them in stats.json.
PCK_THRESHOLDS = (0.02, 0.03, 0.05, 0.075, 0.10, 0.15, 0.20, 0.30)      # in box heights
JOINT_GROUPS = OrderedDict([("shoulders", (5, 6)), ("hips", (11, 12)), ("knees", (13, 14)), ("ankles", (15, 16)),
                            ("shoulders_hips_knees", tuple(st.KPS_6)), ("all17", tuple(range(17)))])
KNEE_OF = {13: (11, 15), 14: (12, 16)}          # knee -> (hip, ankle)
KNEE_MOVED_DEG = 20.0                           # a knee angle that moved this much under a flip is looked at


def vis_conf(side: str) -> float:
    """The confidence a point needs to count as visible on a side: the GPU reference's
    ``c >= GPU_VIS_CONF``; for the BPU ``c > 0`` (points at or below kps_conf_min are
    already [-1, -1, 0] in ``recorded_results``)."""
    return st.GPU_VIS_CONF if side == "gpu" else 1e-6


def mirrored(entry: dict) -> dict:
    """A flipped frame's entry with its persons mapped back into the original frame:
    x -> w - 1 - x, the left/right twins exchanged, the box mirrored.  Both sides
    number the points by the person's own left and right, so after this the point k
    of the twin is the person's point k of the original."""
    w = float(entry["w"])
    out = []
    for p in entry["persons"]:
        k = np.asarray(p["kps17"], np.float64).copy()
        vis = k[:, 2] > 0
        k[:, 0] = np.where(vis, w - 1.0 - k[:, 0], k[:, 0])
        sw = k.copy()
        for a, b in st.LR_SWAP.items():
            sw[a] = k[b]
        out.append({"box": [w - p["box"][2], p["box"][1], w - p["box"][0], p["box"][3]],
                    "score": p["score"], "kps17": sw})
    return {"w": entry["w"], "h": entry["h"], "persons": out}


def detected(entry: dict) -> bool:
    """At least one person of the entry clears BOX_SCORE_MIN."""
    return any(p["score"] >= st.BOX_SCORE_MIN for p in entry["persons"])


def main_pair(a: dict, b: dict):
    """The best-scoring person of ``a`` (score >= BOX_SCORE_MIN) and the person of ``b``
    whose box overlaps it most, when that IoU is at least 0.5: ``(p, q, h)`` with h the
    height of p's box; else None."""
    pa = [p for p in a["persons"] if p["score"] >= st.BOX_SCORE_MIN]
    if not pa or not b["persons"]:
        return None
    p = max(pa, key=lambda z: z["score"])
    q = max(b["persons"], key=lambda z: st.iou(p["box"], z["box"]))
    if st.iou(p["box"], q["box"]) < 0.5:
        return None
    return p, q, max(p["box"][3] - p["box"][1], 1.0)


def norm_dists(p, q, h, vis_p, vis_q, invisible_is_miss=True) -> np.ndarray:
    """Per joint the distance between p's point and q's in box heights: nan where p's
    point is not visible; inf where p's is and q's is not (``invisible_is_miss``, the
    keypoint gate's rule) or nan there too (a side against itself)."""
    ka, kb = np.asarray(p["kps17"], np.float64), np.asarray(q["kps17"], np.float64)
    pv, qv = ka[:, 2] >= vis_p, kb[:, 2] >= vis_q
    d = np.full(17, np.nan)
    both = pv & qv
    d[both] = np.hypot(kb[both, 0] - ka[both, 0], kb[both, 1] - ka[both, 1]) / h
    if invisible_is_miss:
        d[pv & ~qv] = np.inf
    return d


class PckCurve:
    """Per joint group the share of normalised distances within each threshold (PCK)."""

    def __init__(self):
        self.rows = []

    def add(self, d):
        self.rows.append(np.asarray(d, np.float64))

    def at(self, idx, thr) -> tuple[float | None, int]:
        """``(PCK %, points compared)`` of the joints ``idx`` at ``thr`` box heights."""
        v = np.concatenate([r[list(idx)] for r in self.rows]) if self.rows else np.asarray([])
        v = v[~np.isnan(v)]
        return (round(100.0 * float((v <= thr).mean()), 1) if v.size else None), int(v.size)

    def as_dict(self) -> OrderedDict:
        out = OrderedDict()
        for name, idx in JOINT_GROUPS.items():
            _first, n = self.at(idx, PCK_THRESHOLDS[0])
            out[name] = {"n": n, "pck_pct": {f"{thr:g}": self.at(idx, thr)[0] for thr in PCK_THRESHOLDS}}
        return out


def torso_tilt(k: np.ndarray, vis: float) -> float | None:
    """The torso's tilt from the vertical in degrees (pc/activity/posture.py: 0
    upright, 90 horizontal) from the visible shoulders and hips; None without one of
    each."""
    sh = [i for i in (5, 6) if k[i, 2] >= vis]
    hp = [i for i in (11, 12) if k[i, 2] >= vis]
    if not sh or not hp:
        return None
    v = k[hp, :2].mean(axis=0) - k[sh, :2].mean(axis=0)
    return float(np.degrees(np.arctan2(abs(float(v[0])), max(float(v[1]), 1e-9))))


def knee_angles(k: np.ndarray, vis: float) -> dict:
    """The interior angle (degrees, as ``geometry.joint_angle`` gives the posture rules)
    at each knee whose hip, knee and ankle are all visible: ``{knee: angle}``."""
    out = {}
    for knee, (hip, ankle) in KNEE_OF.items():
        if k[hip, 2] >= vis and k[knee, 2] >= vis and k[ankle, 2] >= vis:
            a, b = k[hip, :2] - k[knee, :2], k[ankle, :2] - k[knee, :2]
            cosang = float(np.dot(a, b) / max(float(np.linalg.norm(a) * np.linalg.norm(b)), 1e-9))
            out[knee] = float(np.degrees(np.arccos(np.clip(cosang, -1.0, 1.0))))
    return out


class AngleDiff:
    """|differences|, between two sets of keypoints, of the angles the posture rules read."""

    def __init__(self):
        self.tilt, self.knee = [], []

    def add(self, ka: np.ndarray, kb: np.ndarray, vis_a: float, vis_b: float):
        ta, tb = torso_tilt(ka, vis_a), torso_tilt(kb, vis_b)
        if ta is not None and tb is not None:
            self.tilt.append(abs(ta - tb))
        aa, ab = knee_angles(ka, vis_a), knee_angles(kb, vis_b)
        self.knee.extend(abs(aa[k] - ab[k]) for k in aa if k in ab)

    @staticmethod
    def _summary(values) -> dict:
        if not values:
            return {"n": 0}
        v = np.asarray(values, np.float64)
        return {"n": int(v.size), "p50": pct(v, 50), "p90": pct(v, 90),
                "le10_pct": rate(int((v <= 10.0).sum()), int(v.size)),
                "le20_pct": rate(int((v <= 20.0).sum()), int(v.size)),
                "gt45_pct": rate(int((v > 45.0).sum()), int(v.size))}

    def as_dict(self) -> dict:
        return {"torso_tilt_deg": self._summary(self.tilt), "knee_angle_deg": self._summary(self.knee)}


def kappa(table: Counter) -> float | None:
    """Cohen's kappa of a ``{(label_a, label_b): n}`` table: the agreement beyond what
    the two label marginals make likely (1 perfect, 0 chance).  None with no rows, or
    when the marginals leave no room for chance agreement."""
    n = sum(table.values())
    if n == 0:
        return None
    labels = {a for a, _b in table} | {b for _a, b in table}
    po = sum(v for (a, b), v in table.items() if a == b) / n
    pe = sum(sum(v for (a, _b), v in table.items() if a == l) * sum(v for (_a, b), v in table.items() if b == l)
             for l in labels) / (n * n)
    return round((po - pe) / (1 - pe), 3) if pe < 1 else None


def _label_order(x):
    return (POSTURES.index(x), "") if x in POSTURES else (len(POSTURES), str(x))


def label_agreement(table: Counter) -> dict:
    """``{label_a: {label_b: n}}`` of a label table with its agreement and kappa."""
    n = sum(table.values())
    agree = sum(v for (a, b), v in table.items() if a == b)
    rows = OrderedDict()
    for a in sorted({a for a, _b in table}, key=_label_order):
        rows[a] = OrderedDict((b, table[(a, b)]) for b in sorted({b for aa, b in table if aa == a}, key=_label_order))
    return {"n": n, "agree": agree, "agree_pct": rate(agree, n), "kappa": kappa(table), "rows": rows}


def detection_agreement(table: Counter) -> dict:
    """Of ``{(seen on the original, seen on the flip): n}``: how often the answer held."""
    n = sum(table.values())
    same = table[(True, True)] + table[(False, False)]
    return {"frames": n, "same_answer": same, "same_pct": rate(same, n),
            "orig_only": table[(True, False)], "flip_only": table[(False, True)], "kappa": kappa(table)}


def ratio(a, b):
    return round(a / b, 3) if a is not None and b else None


def agreement_tables(manifest: list[dict], gpu_ref: dict, rebuilt: dict, kps_conf_min: float | None = None) -> dict:
    """The gates' numbers with their context, over the frames the annotation says hold
    a person (``rebuilt``: by record key, the flipped twins included, rebuilt at
    ``kps_conf_min`` -- default: the module's ``KPS_CONF_MIN``).

    * **flip_self_consistency**, per side: detection, PCK, the angles and the posture
      labels on the original against its flipped twin -- the side's own noise floor.
      For the BPU also whether a knee angle that moved under the flip is the legs
      having swapped, and whether the ankles stayed put.
    * **bpu_vs_gpu**, the self-test's own pairing on the original frame: a PCK curve
      per joint group; the keypoint gate's rule as recall (hits / GPU-visible points,
      an invisible BPU point a miss) and precision (hits / points visible on both
      sides); the angle differences; the posture labels with kappa.
    """
    flip_det = {"gpu": Counter(), "bpu": Counter()}
    flip_pck = {"gpu": PckCurve(), "bpu": PckCurve()}
    flip_ang = {"gpu": AngleDiff(), "bpu": AngleDiff()}
    flip_post = {"gpu": Counter(), "bpu": Counter()}
    bpu_flip = Counter()
    vs_pck, vs_ang, vs_post = PckCurve(), AngleDiff(), Counter()
    rule = OrderedDict((g, Counter()) for g in JOINT_GROUPS)
    pairs = frames = 0
    for e in manifest:
        if e["posture"] == OUT_OF_VIEW:
            continue
        name = e["file"]
        frames += 1
        g0, b0 = gpu_ref.get(name), rebuilt.get(name)
        for side, orig, flipped in (("gpu", g0, gpu_ref.get(name + st.FLIP_SUFFIX)),
                                    ("bpu", b0, rebuilt.get(name + st.FLIP_SUFFIX))):
            if orig is None or flipped is None:
                continue
            vis = vis_conf(side)
            flip_det[side][(detected(orig), detected(flipped))] += 1
            if orig["persons"] and flipped["persons"]:            # each side's first person, as the flip saw itself
                p0, p1 = orig["persons"][0], flipped["persons"][0]
                la = st.classify(np.asarray(p0["kps17"], np.float64), p0["box"], orig["h"])
                lb = st.classify(np.asarray(p1["kps17"], np.float64), p1["box"], flipped["h"])
                if la is not None and lb is not None:
                    flip_post[side][(la, lb)] += 1
            pr = main_pair(orig, mirrored(flipped))
            if pr is None:
                continue
            p, q, h = pr
            flip_pck[side].add(norm_dists(p, q, h, vis, vis, invisible_is_miss=False))
            ka, kb = np.asarray(p["kps17"], np.float64), np.asarray(q["kps17"], np.float64)
            flip_ang[side].add(ka, kb, vis, vis)
            if side != "bpu":
                continue
            for k in (15, 16):                                   # the ankles: do they stay put under the flip?
                if ka[k, 2] > 0 and kb[k, 2] > 0:
                    bpu_flip["ankles"] += 1
                    bpu_flip["ankles_hit"] += bool(np.hypot(kb[k, 0] - ka[k, 0], kb[k, 1] - ka[k, 1]) <= st.KPS_TOL * h)
            a0, a1 = knee_angles(ka, vis), knee_angles(kb, vis)
            for knee in a0:                                      # a knee angle that moved: the legs swapped?
                if knee not in a1:
                    continue
                bpu_flip["knees"] += 1
                if abs(a0[knee] - a1[knee]) > KNEE_MOVED_DEG:
                    bpu_flip["knees_moved"] += 1
                    other = a1.get(14 if knee == 13 else 13)
                    bpu_flip["knees_moved_swapped"] += other is not None and abs(a0[knee] - other) <= KNEE_MOVED_DEG
        if g0 is None or b0 is None:
            continue
        ref = [r for r in g0["persons"] if r["score"] >= st.BOX_SCORE_MIN]
        for i, j in st.match_pairs(ref, [{"box": p["box"]} for p in b0["persons"]]):
            r, p = ref[i], b0["persons"][j]
            pairs += 1
            h = max(r["box"][3] - r["box"][1], 1.0)
            rk, bk = np.asarray(r["kps17"], np.float64), np.asarray(p["kps17"], np.float64)
            vs_pck.add(norm_dists(r, p, h, st.GPU_VIS_CONF, vis_conf("bpu")))
            vs_ang.add(rk, bk, st.GPU_VIS_CONF, vis_conf("bpu"))
            for g, idx in JOINT_GROUPS.items():
                for k in idx:
                    if rk[k, 2] < st.GPU_VIS_CONF:
                        continue
                    rule[g]["gpu_visible"] += 1
                    if bk[k, 2] <= 0:
                        rule[g]["bpu_invisible"] += 1
                        continue
                    rule[g]["both_visible"] += 1
                    rule[g]["hit"] += bool(np.hypot(bk[k, 0] - rk[k, 0], bk[k, 1] - rk[k, 1]) <= st.KPS_TOL * h)
            la = st.classify(rk, r["box"], b0["h"])
            lb = st.classify(bk, p["box"], b0["h"])
            if la is not None and lb is not None:
                vs_post[(la, lb)] += 1
    vs = label_agreement(vs_post)
    gf, bf = label_agreement(flip_post["gpu"]), label_agreement(flip_post["bpu"])
    return {
        "kps_conf_min": st.KPS_CONF_MIN if kps_conf_min is None else kps_conf_min,
        "frames": frames,
        "rule": "the frames the annotation says hold a person, original images; a flip maps the twin back into the "
                "original frame with left and right exchanged; distances in box heights of the GPU person's box; the "
                "keypoint gate's rule: a GPU-visible point (c >= 0.5) is hit within 0.1 box heights, an invisible "
                "BPU point is a miss",
        "flip_self_consistency": {
            "detection": {s: detection_agreement(c) for s, c in flip_det.items()},
            "keypoints_pck_pct": {s: c.as_dict() for s, c in flip_pck.items()},
            "angles_deg": {s: c.as_dict() for s, c in flip_ang.items()},
            "posture": {"gpu": gf, "bpu": bf},
            "bpu_knee_under_flip": {
                "knee_angles_compared": bpu_flip["knees"], "moved_over_20_deg": bpu_flip["knees_moved"],
                "moved_pct": rate(bpu_flip["knees_moved"], bpu_flip["knees"]),
                "explained_by_leg_swap": bpu_flip["knees_moved_swapped"],
                "explained_pct": rate(bpu_flip["knees_moved_swapped"], bpu_flip["knees_moved"]),
                "ankles_within_0p1h": f"{bpu_flip['ankles_hit']}/{bpu_flip['ankles']}",
                "ankles_pct": rate(bpu_flip["ankles_hit"], bpu_flip["ankles"])},
        },
        "bpu_vs_gpu": {
            "pairs": pairs,
            "keypoints_pck_pct": vs_pck.as_dict(),
            "gate_rule": {g: {"recall_pct": rate(c["hit"], c["gpu_visible"]),
                              "precision_pct": rate(c["hit"], c["both_visible"]),
                              "gpu_visible": c["gpu_visible"], "both_visible": c["both_visible"],
                              "bpu_invisible": c["bpu_invisible"]} for g, c in rule.items()},
            "angles_deg": vs_ang.as_dict(),
            "posture": vs,
        },
        "posture_agreement_over_noise_floor": {
            "over_gpu_flip": ratio(vs["agree_pct"], gf["agree_pct"]),
            "over_bpu_flip": ratio(vs["agree_pct"], bf["agree_pct"])},
    }


def recorded_results(path: Path, kps_conf_min: float | None = None):
    """``selftest_bpu.recorded_results`` with the BPU keypoints rebuilt at ``kps_conf_min``
    (default: the module's ``KPS_CONF_MIN``, B's protocol default)."""
    if kps_conf_min is None or kps_conf_min == st.KPS_CONF_MIN:
        return st.recorded_results(path)
    saved = st.KPS_CONF_MIN
    st.KPS_CONF_MIN = float(kps_conf_min)      # noqa: SLF001 - recorded_results reads the module's limit
    try:
        return st.recorded_results(path)
    finally:
        st.KPS_CONF_MIN = saved                # noqa: SLF001


def load_set(set_dir: Path, results: Path | None = None,
             kps_conf_min: float | None = None) -> tuple[list[dict], list[dict], dict, dict, dict, dict]:
    """``(manifest, records, gpu_ref, bpu_persons_by_file, rebuilt_by_file, rebuilt_by_key)`` of a
    set; ``rebuilt_by_file`` is the original frames only, ``rebuilt_by_key`` includes the
    flipped twins (key ``<file>#flip``)."""
    manifest = json.loads((set_dir / "manifest.json").read_text(encoding="utf-8"))
    results = results or (set_dir / "bpu_results.jsonl")
    records = load_jsonl(results)
    gpu_ref = {e["key"]: e for e in load_jsonl(set_dir / "gpu_ref.jsonl")}
    bpu_by_file = {r["file"]: r["persons"] for r in records if not r["key"].endswith(st.FLIP_SUFFIX)}
    rebuilt_all = {r["key"]: res for r, res in recorded_results(results, kps_conf_min)}
    rebuilt = {k: v for k, v in rebuilt_all.items() if not k.endswith(st.FLIP_SUFFIX)}
    return manifest, records, gpu_ref, bpu_by_file, rebuilt, rebuilt_all


def show(d: dict, indent=0):
    print(json.dumps(d, indent=1, ensure_ascii=False))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="detection, keypoints and posture of a recorded BPU self-test on a still set")
    ap.add_argument("--set", type=Path, nargs="*", default=[], help="a set directory (data/selftest_clips/<set>)")
    ap.add_argument("--results", type=Path, default=None, help="default: <set>/bpu_results.jsonl")
    ap.add_argument("--paired", type=Path, nargs=2, default=None, metavar=("SET_A", "SET_B"),
                    help="two sets of the same frames (full frame, zone crop): who saw the person where")
    ap.add_argument("--cross", type=Path, nargs=2, default=None, metavar=("SET_FULL", "SET_ZONE"),
                    help="the same frames as a full frame and as a zone crop: is each model (GPU, BPU) consistent "
                         "with itself across the two pictures")
    ap.add_argument("--out", type=Path, default=None, help="JSON with all the numbers (default: <set>/stats.json)")
    ap.add_argument("--kps-conf-min", type=float, default=None,
                    help="rebuild the BPU keypoints at this confidence limit (default: B's, selftest_bpu.KPS_CONF_MIN; "
                         "0.25 for the records made before 2026-12-23)")
    ap.add_argument("--no-agreement", action="store_true",
                    help="skip the agreement tables (noise floor, PCK curves, angles, kappa)")
    args = ap.parse_args(argv)
    if not args.set and not args.paired and not args.cross:
        ap.error("give --set <dir>, --paired <dir A> <dir B> or --cross <dir full> <dir zone>")
    written = []
    for set_dir in args.set:
        kcm = st.KPS_CONF_MIN if args.kps_conf_min is None else args.kps_conf_min
        manifest, records, gpu_ref, bpu_by_file, rebuilt, rebuilt_all = load_set(set_dir, args.results, kcm)
        stats = {"set": set_dir.name, "kps_conf_min": kcm,
                 "detection": detection_tables(manifest, bpu_by_file, gpu_ref),
                 "gpu_reference": compare_set(manifest, records, gpu_ref, rebuilt), "timing_ms": timing_table(records)}
        if not args.no_agreement:
            stats["agreement"] = agreement_tables(manifest, gpu_ref, rebuilt_all, kcm)
        out = args.out or set_dir / "stats.json"
        out.write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        show(stats)
        written.append(str(out))
    if args.paired:
        a, b = args.paired
        stats = paired_table(load_set(a)[0], load_set(a)[1], load_set(b)[0], load_set(b)[1], a.name, b.name)
        out = args.out or b.parent / f"paired_{a.name}_{b.name}.json"
        out.write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        show(stats)
        written.append(str(out))
    if args.cross:
        a, b = args.cross

        def side_view(set_dir):
            manifest, _records, gpu_ref, _bpu, rebuilt, _twins = load_set(set_dir)
            return {"manifest": {e["file"]: e for e in manifest},
                    "gpu": {name: e["persons"] for name, e in gpu_ref.items() if not name.endswith(st.FLIP_SUFFIX)},
                    "bpu": {name: res["persons"] for name, res in rebuilt.items()}}
        stats = cross_scale_table(side_view(a), side_view(b), a.name, b.name)
        out = args.out or a.parent / f"cross_{a.name}_{b.name}.json"
        out.write_text(json.dumps(stats, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        show(stats)
        written.append(str(out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
