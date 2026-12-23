"""BPU self-test on the board (design.md 4.7).

    python3 b_edge/selftest_bpu.py [--data DIR] [--out DIR] [--gpu-ref FILE] [--vendor-ref FILE]
        [--review FILE] [--model PATH] [--ssd PATH] [--repeats 200] [--no-dual] [--no-ssd]
        [--kps-conf-min CONF]
        (on the board; needs the BPU to itself)
    python3 b_edge/selftest_bpu.py --results FILE [--data DIR] [--out DIR] [--gpu-ref FILE]
        [--vendor-ref FILE] [--kps-conf-min CONF]
        (anywhere, no BPU: the gates that need only keypoints, evaluated from a
        recorded <out>/bpu_results.jsonl; writes <out>/gates_offline.json)

``--kps-conf-min``: the B config value kps_conf_min (design.md 3.2) the gates
take, BPU points not above it being invisible.  The default is the protocol's
(``common.protocol.KPS_CONF_MIN_DEFAULT``, 0.40 since 2026-12-23, design.md
4.7); a record made on the board with another value is reproduced by giving
that value.  The record written (``gates.json`` / ``gates_offline.json``) says
which value it was evaluated with (``kps_conf_min``).

Exit codes -- 0 means every gate below was evaluated on this run and passed:
  0  all gates PASS
  1  at least one gate FAIL
  3  no gate failed, but at least one gate could not be evaluated (NOT RUN):
     the test set or the references are incomplete, or the gate needs the board
  2  the test could not run at all (no frames, server or model missing; with
     --results: the file is missing or is not a bpu_results.jsonl)
A gate that was not evaluated never counts as passed.  ``scripts/deploy_x3.sh
--selftest`` returns the same code.  ``--results`` never returns 0: 解码自洽 and
19->17 顺序 (its 镜像配对 half) need the model's output and are NOT RUN offline.

Gates of design.md 4.7 that this script owns, and what each needs:

  解码自洽     board only.  bpu_server's in-process decode against
               decoders.decode_body_kps on the raw tensors of a second inference
               on the same input; every coordinate within DECODE_TOL_PX, over at
               least MIN_DECODE_POINTS points (nothing to compare is not a pass).
  解码对厂商   --vendor-ref: body_kps of the vendor's mono2d_body_detection node
               on the same frames (scripts/x3_probe/vendor_body_kps.py writes it).
               Shoulders and hips within 0.1 x box height for >= 80 %.
  19->17 顺序  two parts, both required:
               (a) automatic, board only -- 镜像配对: the model's output on the
                   horizontally flipped frame must put each point's left/right
                   twin (index swapped) where the original point was, within
                   FLIP_TOL x box height.  Checks the index pairing and the
                   coordinate handling without any reference.
               (b) --review: a recorded eye check (design.md 4.7 "人眼确认左右
                   没反、索引没错位") that covers exactly the overlays rendered by
                   this run, and that includes MIN_BACK_VIEW back-view frames.
                   Only a back view tells "the person's left" from "the image's
                   left": seen from the front, or in profile facing either way,
                   the person's left side is on the image right and the two
                   hypotheses predict the same picture -- flipping a frame does
                   not change that.
  基本可用     --gpu-ref: over the reference persons that show all 17 points
               (c >= GPU_VIS_CONF, i.e. the whole body is in the picture), at
               least MIN_IMAGES persons and >= USABLE_RATE of them with all 17
               BPU points visible (c > KPS_CONF_MIN).  Frames that crop the
               person cannot show 17 points and are not counted either way.
  关键点对 GPU --gpu-ref.  For every GPU-visible point (c >= GPU_VIS_CONF) the
               BPU point within 0.1 x box height; a BPU point below KPS_CONF_MIN
               counts as a miss.  Shoulders/hips/knees >= 85 %, all 17 >= 75 %.
  检出对 GPU   --gpu-ref.  GPU persons (score >= 0.5) with a BPU box of IoU >=
               0.5: >= 90 % overall and >= 80 % on frames the manifest tags
               ``posture: lying`` (needs such frames).
  姿态一致     --gpu-ref and pc/activity/posture.py (the deploy script syncs
               it; it runs on the board's Python 3.10).  The classifier on GPU
               keypoints and on BPU keypoints must agree on standing >= 90 %,
               sitting >= 85 %, lying >= 80 % (needs MIN_POSTURE_SAMPLES of each).

Evaluated elsewhere, never here, and listed in every run: 两房间同跑 (the
bridge's 30-minute soak), ``gpu`` 路线 and ``gpu_frame`` 路线 (the PC side of
the fallback routes).

The latency table covers the body model alone on BPU core 0, alone on core 1,
both cores at once (one process per core, fed from two threads), SSD through
hobot_dnn's Python binding, and the per-frame stages.  Per-frame results go to
<out>/bpu_results.jsonl, the numbered overlays (original and flipped) and the
COCO-order skeletons to <out>/*.jpg, and the overlay hashes for the review
file to <out>/kps19_overlays.json.

Records.  <out>/gates.json is the record of a run on the board and
<out>/gates_offline.json that of a ``--results`` evaluation.  Both start with
``exit_code``, then say what was evaluated, then ``gates``: {name: {status,
detail}}, status PASS, FAIL or NOT RUN.  A record with exit code 3 says "not
passed" whatever else the run showed: a gate left unevaluated never counts as
passed.  An offline record can never say 0 (two gates need the model's output).
The gates are the same code path on the board and offline, so the numbers of a
record can be recomputed from its bpu_results.jsonl without the board, e.g.
after pc/activity/posture.py changed.

With existing material exit code 0 is out of reach, and that is reported, not
worked around: the test set needs whole-body reference persons (基本可用),
frames tagged ``lying`` (检出对 GPU, 姿态一致), ten samples of each posture class
(姿态一致), and back-view frames with a recorded eye check (19->17 顺序).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
sys.path.insert(0, str(ROOT))

from b_edge import bpu, decoders, nv12  # noqa: E402
from common.protocol import KPS_CONF_MIN_DEFAULT  # noqa: E402

# ---- gates (design.md 4.7, the "暂定" values as written there) -----------------
MIN_IMAGES = 20              # 基本可用: at least 20 (full-body) samples
USABLE_RATE = 0.80           # ... at least 80 % of them with 17 visible points
BOX_SCORE_MIN = 0.5
GPU_VIS_CONF = 0.5           # "GPU 可见的点（c ≥ 0.5）"
KPS_CONF_MIN = KPS_CONF_MIN_DEFAULT   # B: kps_conf_min (design.md 3.2, 3.4; 0.40 since 2026-12-23, chosen by
                                      # posture agreement, design.md 4.7).  --kps-conf-min evaluates a recorded
                                      # bpu_results.jsonl at another value, e.g. the 0.25 a board run used
KPS_CONF_MIN_GPU = 0.25      # PC: kps_conf_min_gpu, 暂定
DECODE_TOL_PX = 0.5
MIN_DECODE_POINTS = 57       # three persons: a decode check with nothing to compare is no pass
VENDOR_POINTS = (5, 6, 11, 12)   # 躯干和髋: shoulders and hips
VENDOR_RATE, VENDOR_TOL = 0.80, 0.10
FLIP_MIN_FRAMES, FLIP_MIN_RATE, FLIP_TOL = 5, 0.75, 0.10
MIN_BACK_VIEW = 5            # "至少 5 张不同姿态的图"
KPS_TOL, KPS_RATE_6, KPS_RATE_17 = 0.10, 0.85, 0.75
DET_RATE, DET_RATE_LYING = 0.90, 0.80
POSTURE_RATE = {"standing": 0.90, "sitting": 0.85, "lying": 0.80}
MIN_POSTURE_SAMPLES = 10
KPS_6 = [5, 6, 11, 12, 13, 14]   # shoulders, hips, knees

# COCO skeleton edges (index pairs into decoders.COCO17_NAMES)
EDGES_LEFT = [(5, 7), (7, 9), (5, 11), (11, 13), (13, 15), (1, 3)]
EDGES_RIGHT = [(6, 8), (8, 10), (6, 12), (12, 14), (14, 16), (2, 4)]
EDGES_MID = [(5, 6), (11, 12), (0, 1), (0, 2), (1, 2), (3, 4)]
# index -> index of the left/right twin (nose has none)
LR_SWAP = {1: 2, 2: 1, 3: 4, 4: 3, 5: 6, 6: 5, 7: 8, 8: 7, 9: 10, 10: 9,
           11: 12, 12: 11, 13: 14, 14: 13, 15: 16, 16: 15}

ELSEWHERE = {
    "两房间同跑": "the bridge's 30-minute two-room soak (bridge_main.py), not this script",
    "gpu 路线": "the PC half of the fallback (pc/gpu_producer.py), not this script",
    "gpu_frame 路线": "the PC half of the fallback (pc/gpu_producer.py), not this script",
}

EXIT_OK, EXIT_FAIL, EXIT_SETUP, EXIT_INCOMPLETE = 0, 1, 2, 3


class Gate:
    def __init__(self, name):
        self.name = name
        self.status = "NOT RUN"
        self.detail = ""

    def set(self, ok: bool, detail: str):
        self.status = "PASS" if ok else "FAIL"
        self.detail = detail

    def skip(self, why: str):
        self.status = "NOT RUN"
        self.detail = why

    @property
    def passed(self):
        return self.status == "PASS"


def pct(values, q):
    return float(np.percentile(np.asarray(values, np.float64), q)) if len(values) else float("nan")


def stats(values):
    v = np.asarray(values, np.float64)
    if v.size == 0:
        return "n/a"
    return f"p50 {np.median(v):6.2f} p95 {pct(v, 95):6.2f} max {v.max():6.2f}"


def iou(a, b) -> float:
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_pairs(ref, cand, min_iou=0.5):
    """Greedy IoU matching: [(ref index, cand index)], each used once, IoU >= min_iou."""
    pairs = sorted(((iou(r["box"], c["box"]), i, j) for i, r in enumerate(ref) for j, c in enumerate(cand)),
                   reverse=True)
    out, used_r, used_c = [], set(), set()
    for v, i, j in pairs:
        if v < min_iou:
            break
        if i in used_r or j in used_c:
            continue
        out.append((i, j))
        used_r.add(i)
        used_c.add(j)
    return out


def read_bpu_ratio():
    out = []
    for core in (0, 1):
        try:
            out.append(int(Path(f"/sys/devices/system/bpu/bpu{core}/ratio").read_text().strip() or 0))
        except (OSError, ValueError):
            out.append(-1)
    return out


class RatioSampler(threading.Thread):
    """Samples /sys/devices/system/bpu/bpu{0,1}/ratio while a benchmark runs."""

    def __init__(self, period=0.1):
        super().__init__(daemon=True)
        self.period = period
        self.samples = []
        self._halt = threading.Event()      # not _stop: threading.Thread owns that name

    def run(self):
        while not self._halt.is_set():
            self.samples.append(read_bpu_ratio())
            time.sleep(self.period)

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *exc):
        self._halt.set()
        self.join()

    def summary(self):
        s = np.asarray(self.samples, np.int64)
        s = s[(s[:, 0] >= 0) & (s[:, 1] >= 0)] if s.size else s
        if s.size == 0:
            return "ratio n/a"
        return (f"bpu0 ratio max {s[:, 0].max()} last {s[-1, 0]}, "
                f"bpu1 ratio max {s[:, 1].max()} last {s[-1, 1]}")


# ------------------------------------------------------------------ frames --

def load_frames(data_dir: Path):
    manifest = data_dir / "manifest.json"
    if manifest.is_file():
        entries = json.loads(manifest.read_text(encoding="utf-8"))
    else:
        entries = [{"file": p.name} for p in sorted(data_dir.glob("*.jpg"))]
    frames = [dict(e) for e in entries if (data_dir / e["file"]).is_file()]
    if not frames:
        raise SystemExit(f"no frames in {data_dir}; run scripts/extract_selftest_frames.py")
    return frames


def load_ref(path: Path):
    """GPU or vendor reference: {key: entry}."""
    ref = {}
    if path is not None and path.is_file():
        with open(path, encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    e = json.loads(line)
                    ref[e["key"]] = e
    return ref


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def draw_skeleton(img, kps17, box, score):
    """COCO-order skeleton on a BGR image; invisible points (c <= 0) are skipped."""
    x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 0), 2)
    cv2.putText(img, f"{score:.2f}", (x1, max(y1 - 6, 14)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
    kps17 = np.asarray(kps17, np.float64)
    vis = kps17[:, 2] > 0
    for edges, color in ((EDGES_LEFT, (255, 120, 0)), (EDGES_RIGHT, (0, 120, 255)), (EDGES_MID, (200, 200, 0))):
        for a, b in edges:
            if vis[a] and vis[b]:
                cv2.line(img, (int(kps17[a, 0]), int(kps17[a, 1])), (int(kps17[b, 0]), int(kps17[b, 1])),
                         color, 2, cv2.LINE_AA)
    for i in range(17):
        if vis[i]:
            cv2.circle(img, (int(kps17[i, 0]), int(kps17[i, 1])), 4, (0, 0, 255), -1, cv2.LINE_AA)
    return img


def draw_numbered(img, kps19, box):
    """All 19 model points with their indices, for the eye check."""
    x1, y1, x2, y2 = [int(round(float(v))) for v in box[:4]]
    cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
    for i, (x, y, _c) in enumerate(np.asarray(kps19, np.float64)):
        cv2.circle(img, (int(x), int(y)), 4, (0, 0, 255), -1)
        cv2.putText(img, str(i), (int(x) + 5, int(y) - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    return img


# ------------------------------------------------------------------- main --

def run_model(srv, img):
    """The body model on one BGR image: persons in source pixels + timings."""
    src_h, src_w = img.shape[:2]
    t = time.perf_counter()
    frame, scale, pad_x, pad_y = nv12.to_nv12(img, srv.input_w, srv.input_h)
    t_conv = (time.perf_counter() - t) * 1000
    t = time.perf_counter()
    boxes, kps = srv.infer_body(frame)
    t_pipe = (time.perf_counter() - t) * 1000
    st = dict(srv.last_stats)
    t = time.perf_counter()
    src_boxes = [decoders.box_to_source(b, scale, pad_x, pad_y, (src_w, src_h)) for b in boxes]
    persons = []
    if len(boxes):
        kps19 = decoders.to_source(np.stack(kps), scale, pad_x, pad_y, (src_w, src_h))
        kps17 = decoders.kps19_to_coco17(kps19, KPS_CONF_MIN)
        for i, b in enumerate(src_boxes):
            if b[4] >= BOX_SCORE_MIN and b[2] > b[0] and b[3] > b[1]:
                persons.append({"box": [float(v) for v in b[:4]], "score": float(b[4]),
                                "kps19": kps19[i].astype(np.float32).tolist(),
                                "kps17": kps17[i].tolist(),
                                "nvis": int((kps17[i, :, 2] > 0).sum())})
    t_post = (time.perf_counter() - t) * 1000
    persons.sort(key=lambda p: -p["score"])
    return {"w": src_w, "h": src_h, "scale": scale, "pad": [pad_x, pad_y], "frame": frame,
            "persons": persons, "timing": {"conv_ms": t_conv, "pipe_ms": t_pipe, "post_ms": t_post, **st}}


def decode_consistency(srv, frame_nv12):
    """Gate 解码自洽 for one frame: bpu_server's decode (its last infer_body
    reply, every box it reported) against the Python decode of the raw tensors
    of a second inference on the same input.  Returns the largest coordinate
    difference (pixels) and the number of points compared."""
    cpp = srv.last_reply
    if cpp is None:
        return float("inf"), 0
    _, tensors = srv.infer_raw(frame_nv12)
    py_boxes, py_kps = decoders.decode_body_kps(tensors[srv.box_output], tensors[srv.kps_output],
                                                srv.info["outputs"][srv.kps_output]["shift"])
    boxes = np.asarray(cpp["boxes"], np.float64).reshape(-1, 5)
    kps = np.asarray(cpp["kps"], np.float64).reshape(len(boxes), 19, 3)
    if len(py_boxes) != len(boxes):
        return float("inf"), 0
    if len(boxes) == 0:
        return 0.0, 0
    d_box = float(np.abs(py_boxes[:, :4] - boxes[:, :4]).max())
    d_kps = float(np.abs(py_kps[:, :, :2] - kps[:, :, :2]).max())
    d_conf = float(np.abs(py_kps[:, :, 2] - kps[:, :, 2]).max())
    return max(d_box, d_kps, d_conf), int(kps.shape[0] * kps.shape[1])


def flip_pairing(orig, flipped):
    """镜像配对 for one frame: the main person of the original against its
    counterpart in the flipped image.  Returns (hits, total, control_hits,
    control_total, matched)."""
    if not orig["persons"] or not flipped["persons"]:
        return 0, 0, 0, 0, False
    w = orig["w"]
    p = orig["persons"][0]
    mirror_box = [w - p["box"][2], p["box"][1], w - p["box"][0], p["box"][3]]
    best = max(flipped["persons"], key=lambda q: iou(mirror_box, q["box"]))
    if iou(mirror_box, best["box"]) < 0.5:
        return 0, 0, 0, 0, False
    h = max(p["box"][3] - p["box"][1], 1.0)
    a = np.asarray(p["kps19"], np.float64)
    b = np.asarray(best["kps19"], np.float64)
    b[:, 0] = w - 1.0 - b[:, 0]                  # back into original coordinates
    hits = total = chits = 0
    for i in range(17):
        j = LR_SWAP.get(i, i)
        if a[i, 2] > KPS_CONF_MIN and b[j, 2] > KPS_CONF_MIN:
            total += 1
            hits += np.hypot(b[j, 0] - a[i, 0], b[j, 1] - a[i, 1]) <= FLIP_TOL * h
        if i in LR_SWAP and a[i, 2] > KPS_CONF_MIN and b[i, 2] > KPS_CONF_MIN:
            chits += np.hypot(b[i, 0] - a[i, 0], b[i, 1] - a[i, 1]) <= FLIP_TOL * h
    return hits, total, chits, total, True


def gpu_compare(ref_persons, res):
    """Everything the GPU gates need for one image: (pairs, per-point hits)."""
    ref = [r for r in ref_persons if r["score"] >= BOX_SCORE_MIN]
    cand = [{"box": p["box"]} for p in res["persons"]]
    pairs = match_pairs(ref, cand)
    k_total = np.zeros(17, int)
    k_hit = np.zeros(17, int)
    k_invisible = np.zeros(17, int)
    post = {}
    usable_samples = usable_hits = 0
    for i, j in pairs:
        r, p = ref[i], res["persons"][j]
        h = max(r["box"][3] - r["box"][1], 1.0)
        rk = np.asarray(r["kps17"], np.float64)
        bk = np.asarray(p["kps17"], np.float64)
        for k in range(17):
            if rk[k, 2] >= GPU_VIS_CONF:
                k_total[k] += 1
                if bk[k, 2] <= 0:
                    k_invisible[k] += 1
                elif np.hypot(bk[k, 0] - rk[k, 0], bk[k, 1] - rk[k, 1]) <= KPS_TOL * h:
                    k_hit[k] += 1
        if all(c >= GPU_VIS_CONF for _x, _y, c in r["kps17"]):
            usable_samples += 1
            usable_hits += p["nvis"] == 17
        post[j] = classify(rk, r["box"], res["h"])
    return {"n_ref": len(ref), "n_matched": len(pairs), "pairs": pairs, "k_total": k_total,
            "k_hit": k_hit, "k_invisible": k_invisible, "post_gpu": post,
            "usable_samples": usable_samples, "usable_hits": usable_hits}


_POSTURE = None


def classify(kps17, box, frame_h):
    """pc/activity/posture.py on COCO-17 keypoints (invisible points are [-1,-1,0])."""
    global _POSTURE
    if _POSTURE is None:
        try:
            from pc.activity.posture import classify_frame
            _POSTURE = classify_frame
        except Exception as e:          # ImportError or anything the module needs
            _POSTURE = e
    if isinstance(_POSTURE, Exception):
        return None
    kps = np.asarray(kps17, np.float64).copy()
    kps[kps[:, 2] <= KPS_CONF_MIN_GPU] = (-1.0, -1.0, 0.0)
    try:
        return _POSTURE(kps, box, frame_h=frame_h).label
    except ValueError:
        return None


# ------------------------------------------------------- totals and gates --

GATE_NAMES = ("解码自洽", "解码对厂商", "19->17 顺序", "基本可用", "关键点对 GPU", "检出对 GPU", "姿态一致")
FLIP_SUFFIX = "#flip"       # the key of a flipped frame in bpu_results.jsonl and the GPU reference


def new_gates():
    return {k: Gate(k) for k in GATE_NAMES}


def gpu_new():
    """Running totals behind the four GPU-reference gates."""
    return {"k_total": np.zeros(17, int), "k_hit": np.zeros(17, int), "k_invisible": np.zeros(17, int),
            "det_total": 0, "det_hit": 0, "det_lying_total": 0, "det_lying_hit": 0,
            "usable_samples": 0, "usable_hits": 0,
            "post": {k: [0, 0] for k in POSTURE_RATE}, "images": 0, "tags": {}}


def totals_new():
    """What the per-frame loop adds up on the board, or what a recorded
    bpu_results.jsonl is folded into (--results).  `set_gates` reads it."""
    return {"decode": {"diff": 0.0, "points": 0},
            "flip": {"hits": 0, "total": 0, "chits": 0, "frames": 0},
            "gpu": gpu_new(), "vendor": {"total": 0, "hit": 0, "frames": 0},
            "indicator": {"frames": 0, "persons": 0, "frames_person": 0, "ge12": 0, "all17": 0, "nvis": []}}


def indicator_add(indicator, persons):
    """Indicator counts (not a gate) of one original frame."""
    indicator["frames"] += 1
    indicator["persons"] += len(persons)
    indicator["frames_person"] += bool(persons)
    indicator["ge12"] += any(p["nvis"] >= 12 for p in persons)
    indicator["all17"] += any(p["nvis"] == 17 for p in persons)
    indicator["nvis"] += [p["nvis"] for p in persons]


def gpu_add(gpu, ref, res, posture_tag):
    """Fold one image into `gpu` and return what `gpu_compare` found for it:
    `res` holds this side's persons (box, score, nvis, kps17) on an image
    `res["h"]` px high -- the live result of a frame, or one rebuilt from
    bpu_results.jsonl -- and `ref` the GPU reference entry of that image."""
    gpu["images"] += 1
    tag = ref.get("posture") or posture_tag or "untagged"
    gpu["tags"][tag] = gpu["tags"].get(tag, 0) + 1
    c = gpu_compare(ref["persons"], res)
    gpu["k_total"] += c["k_total"]
    gpu["k_hit"] += c["k_hit"]
    gpu["k_invisible"] += c["k_invisible"]
    gpu["det_total"] += c["n_ref"]
    gpu["det_hit"] += c["n_matched"]
    if tag == "lying":
        gpu["det_lying_total"] += c["n_ref"]
        gpu["det_lying_hit"] += c["n_matched"]
    gpu["usable_samples"] += c["usable_samples"]
    gpu["usable_hits"] += c["usable_hits"]
    for j, lab in c["post_gpu"].items():
        if lab in gpu["post"]:
            blab = classify(np.asarray(res["persons"][j]["kps17"], np.float64), res["persons"][j]["box"],
                            res["h"])
            if blab == lab:
                gpu["post"][lab][0] += 1
            gpu["post"][lab][1] += 1
    return c


def vendor_add(vendor, ref, persons):
    """Fold one image into `vendor`: the vendor node's body_kps against ours,
    both as kps19 in source pixels."""
    vr = [r for r in ref["persons"] if r.get("type", "body") == "body"]
    pairs = match_pairs(vr, [{"box": p["box"]} for p in persons])
    for i, j in pairs:
        vk = np.asarray(vr[i]["kps19"], np.float64)
        bk = np.asarray(persons[j]["kps19"], np.float64)
        h = max(vr[i]["box"][3] - vr[i]["box"][1], 1.0)
        for k in VENDOR_POINTS:
            vendor["total"] += 1
            vendor["hit"] += np.hypot(bk[k, 0] - vk[k, 0], bk[k, 1] - vk[k, 1]) <= VENDOR_TOL * h
    vendor["frames"] += bool(pairs)


def review_status(review_path: Path, overlays: dict, back_view_overlays):
    """(ok, why_not): the recorded eye check covers exactly these overlays and
    includes MIN_BACK_VIEW back-view frames."""
    if review_path is None or not review_path.is_file():
        return False, (f"no record {review_path}; the names and hashes of this run's overlays are in "
                       f"kps19_overlays.json in the output directory")
    try:
        rev = json.loads(review_path.read_text(encoding="utf-8"))
    except ValueError as e:
        return False, f"the record {review_path} is not JSON: {e}"
    problems = []
    if not str(rev.get("reviewed_by", "")).strip():
        problems.append("reviewed_by is empty")
    if rev.get("conclusion") != "confirmed":
        problems.append(f"conclusion is {rev.get('conclusion')!r}, not 'confirmed'")
    seen = rev.get("overlays", {})
    missing = sorted(set(overlays) - set(seen))
    changed = sorted(k for k in overlays if k in seen and seen[k] != overlays[k])
    if missing:
        problems.append(f"{len(missing)} overlays not reviewed, e.g. {missing[:3]}")
    if changed:
        problems.append(f"{len(changed)} overlays changed since the review, e.g. {changed[:3]}")
    n_back = sum(1 for k in back_view_overlays if k in seen and seen.get(k) == overlays.get(k))
    if n_back < MIN_BACK_VIEW:
        problems.append(f"only {n_back} back-view overlays reviewed, need {MIN_BACK_VIEW} "
                        f"(the test set has {len(back_view_overlays)}; left/right cannot be "
                        f"told apart on front or profile views)")
    return not problems, "; ".join(problems) or "ok"


# The two gates that need the model's output, so a --results evaluation cannot
# evaluate them whatever the recorded results hold.
OFFLINE_NOT_RUN = {
    "解码自洽": ("not evaluated offline: it compares bpu_server's in-process decode with a Python decode "
                 "of the raw tensors of a second inference on the same input; only a run on the board "
                 "makes both"),
    "19->17 顺序": ("not evaluated offline: 镜像配对 needs the model's output on the flipped frame, and "
                    "the eye check is recorded against the overlays a run on the board renders"),
}


def set_gates(gates, t, gpu_ref, vendor_ref, review_path, overlays=(), back_view_overlays=(),
              offline=False):
    """Evaluate the seven gates from the totals `t` (`totals_new`).  `offline`: a
    --results evaluation, where the two board-only gates are NOT RUN.  The
    thresholds are the constants above in both cases."""
    decode, flip, gpu, vendor, ind = t["decode"], t["flip"], t["gpu"], t["vendor"], t["indicator"]
    n = ind["frames"]
    if offline:
        gates["解码自洽"].skip(OFFLINE_NOT_RUN["解码自洽"])
    elif decode["points"] < MIN_DECODE_POINTS:
        gates["解码自洽"].set(False, f"only {decode['points']} points compared in {n} frames, need at least "
                                  f"{MIN_DECODE_POINTS}: nothing to compare is not a pass (largest "
                                  f"difference {decode['diff']:.4f} px)")
    else:
        gates["解码自洽"].set(decode["diff"] <= DECODE_TOL_PX,
                              f"largest difference, C++ decode vs Python decode of the raw tensors: "
                              f"{decode['diff']:.4f} px over {decode['points']} points in {n} frames "
                              f"(tolerance {DECODE_TOL_PX} px, minimum {MIN_DECODE_POINTS} points)")

    if not vendor_ref:
        gates["解码对厂商"].skip("no vendor reference: run scripts/x3_probe/vendor_body_kps.py on the "
                               "board and pass --vendor-ref")
    elif vendor["frames"] == 0:
        gates["解码对厂商"].set(False, "vendor reference matched no detection of ours")
    else:
        rate = vendor["hit"] / max(vendor["total"], 1)
        gates["解码对厂商"].set(rate >= VENDOR_RATE,
                               f"shoulders and hips within {VENDOR_TOL} x box height of the vendor node's: "
                               f"{vendor['hit']}/{vendor['total']} = {rate * 100:.1f} % over "
                               f"{vendor['frames']} frames (need >= {VENDOR_RATE * 100:.0f} %)")

    rate = flip["hits"] / flip["total"] if flip["total"] else 0.0
    control = flip["chits"] / flip["total"] if flip["total"] else 0.0
    part_a = (f"镜像配对: {flip['hits']}/{flip['total']} = {rate * 100:.1f} % of the paired points land "
              f"within {FLIP_TOL} x box height of their left/right twin's mirrored position over "
              f"{flip['frames']} frames (need >= {FLIP_MIN_RATE * 100:.0f} % on >= {FLIP_MIN_FRAMES} "
              f"frames); unswapped control {control * 100:.1f} %")
    a_ok = flip["frames"] >= FLIP_MIN_FRAMES and flip["total"] > 0 and rate >= FLIP_MIN_RATE
    b_ok, b_why = review_status(review_path, overlays, back_view_overlays)
    if offline:
        gates["19->17 顺序"].skip(OFFLINE_NOT_RUN["19->17 顺序"])
    elif not a_ok:
        gates["19->17 顺序"].set(False, part_a + " | eye check: " + b_why)
    elif not b_ok:
        gates["19->17 顺序"].skip(part_a + " | eye check not recorded: " + b_why)
    else:
        gates["19->17 顺序"].set(True, part_a + " | eye check recorded: " + b_why)

    ge12, full17 = ind["ge12"], ind["all17"]
    info_line = (f"indicator, not the gate: {ge12}/{n} frames have a person with >= 12 of 17 points "
                 f"above {KPS_CONF_MIN}, {full17}/{n} with all 17; visible-point counts "
                 f"{sorted(ind['nvis'])}. Gate: {gpu['usable_hits']}/{gpu['usable_samples']} "
                 f"full-body reference persons with all 17 BPU points visible")
    if not gpu_ref:
        gates["基本可用"].skip("no GPU reference (scripts/selftest_gpu_ref.py on the PC, then --gpu-ref); "
                            + info_line)
    elif gpu["usable_samples"] < MIN_IMAGES:
        gates["基本可用"].skip(f"only {gpu['usable_samples']} of the {gpu['det_total']} GPU reference persons "
                              f"(score >= {BOX_SCORE_MIN}) are whole-body references (all 17 points c >= "
                              f"{GPU_VIS_CONF}, matched to one of ours), need {MIN_IMAGES}; " + info_line)
    else:
        rate = gpu["usable_hits"] / gpu["usable_samples"]
        gates["基本可用"].set(rate >= USABLE_RATE,
                             f"{gpu['usable_hits']}/{gpu['usable_samples']} full-body reference persons "
                             f"have all 17 BPU points visible (c > {KPS_CONF_MIN}) = {rate * 100:.1f} % "
                             f"(need >= {USABLE_RATE * 100:.0f} % of >= {MIN_IMAGES}); " + info_line)

    if not gpu_ref:
        for g in ("关键点对 GPU", "检出对 GPU", "姿态一致"):
            gates[g].skip("no GPU reference: run scripts/selftest_gpu_ref.py on the PC, then --gpu-ref")
    else:
        names = decoders.COCO17_NAMES
        tot, hit, inv = gpu["k_total"], gpu["k_hit"], gpu["k_invisible"]
        r6 = hit[KPS_6].sum() / max(tot[KPS_6].sum(), 1)
        r17 = hit.sum() / max(tot.sum(), 1)
        per = ", ".join(f"{names[k]} {hit[k]}/{tot[k]}" for k in range(17))
        gates["关键点对 GPU"].set(
            tot.sum() >= MIN_DECODE_POINTS and r6 >= KPS_RATE_6 and r17 >= KPS_RATE_17,
            f"GPU-visible points (c >= {GPU_VIS_CONF}) with the BPU point within {KPS_TOL} x box height, "
            f"BPU points below {KPS_CONF_MIN} counted as misses ({inv.sum()} of {tot.sum()}): "
            f"shoulders/hips/knees {hit[KPS_6].sum()}/{tot[KPS_6].sum()} = {r6 * 100:.1f} % "
            f"(need >= {KPS_RATE_6 * 100:.0f} %), all 17 {hit.sum()}/{tot.sum()} = {r17 * 100:.1f} % "
            f"(need >= {KPS_RATE_17 * 100:.0f} %) over {gpu['images']} images; per point: {per}")
        rd = gpu["det_hit"] / max(gpu["det_total"], 1)
        detail = (f"GPU persons (score >= {BOX_SCORE_MIN}) with a BPU box of IoU >= 0.5: "
                  f"{gpu['det_hit']}/{gpu['det_total']} = {rd * 100:.1f} % (need >= {DET_RATE * 100:.0f} %)")
        if gpu["det_lying_total"] == 0:
            gates["检出对 GPU"].skip(detail + "; no frame is tagged posture 'lying', so the "
                                        f">= {DET_RATE_LYING * 100:.0f} % on lying frames is unverified")
        else:
            rl = gpu["det_lying_hit"] / gpu["det_lying_total"]
            gates["检出对 GPU"].set(rd >= DET_RATE and rl >= DET_RATE_LYING,
                                    detail + f", lying frames {gpu['det_lying_hit']}/"
                                    f"{gpu['det_lying_total']} = {rl * 100:.1f} % "
                                    f"(need >= {DET_RATE_LYING * 100:.0f} %)")
        post = gpu["post"]
        table = ", ".join(f"{k} {v[0]}/{v[1]}" for k, v in post.items())
        tags = ", ".join(f"{k} {v}" for k, v in sorted(gpu["tags"].items())) or "none"
        if isinstance(_POSTURE, Exception) or (_POSTURE is None and gpu["images"] == 0):
            gates["姿态一致"].skip(f"pc/activity/posture.py not importable on this board ({_POSTURE}); "
                                "the deploy script syncs pc/activity")
        elif any(v[1] < MIN_POSTURE_SAMPLES for v in post.values()):
            gates["姿态一致"].skip(f"not enough samples in every class, need {MIN_POSTURE_SAMPLES} of each: "
                                f"{table}; posture tags of the {gpu['images']} compared images: {tags}")
        else:
            rates = {k: v[0] / v[1] for k, v in post.items()}
            gates["姿态一致"].set(all(rates[k] >= POSTURE_RATE[k] for k in rates),
                                 "posture.py on GPU keypoints vs on BPU keypoints, agreement: " +
                                 ", ".join(f"{k} {post[k][0]}/{post[k][1]} = {rates[k] * 100:.1f} % "
                                           f"(need >= {POSTURE_RATE[k] * 100:.0f} %)" for k in rates))


def finish(gates, out_dir: Path, record: str, results_path=None, **what) -> int:
    """Print the gate table, write the record <out_dir>/<record> -- exit code
    first, then `what`, the sha256 of the results it rests on, then the gates --
    and return the exit code."""
    failed = [g.name for g in gates.values() if g.status == "FAIL"]
    not_run = [g.name for g in gates.values() if g.status == "NOT RUN"]
    code = EXIT_FAIL if failed else EXIT_INCOMPLETE if not_run else EXIT_OK
    print("\n== gates (design.md 4.7) ==")
    for g in gates.values():
        print(f"  [{g.status:^7s}] {g.name}: {g.detail}")
    for name, where in ELSEWHERE.items():
        print(f"  [elsewhere] {name}: {where}")
    data = {"exit_code": code, **what}
    if results_path is not None and results_path.is_file():
        data["results_sha256"] = sha256_of(results_path)
    data["gates"] = {g.name: {"status": g.status, "detail": g.detail} for g in gates.values()}
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / record
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=1, ensure_ascii=False)
    print(f"record written: {path}")
    if failed:
        print(f"selftest_bpu: FAIL ({', '.join(failed)})")
    elif not_run:
        print(f"selftest_bpu: INCOMPLETE, not passed: {len(not_run)} gate(s) not evaluated: {', '.join(not_run)}")
    else:
        print("selftest_bpu: PASS (all 7 gates evaluated and passed; 两房间同跑 and the two fallback routes "
              "are evaluated elsewhere)")
    print(f"exit code {code}")
    return code


def recorded_results(path: Path):
    """A recorded <out>/bpu_results.jsonl -> [(record, res)], `res` holding what
    `gpu_add` and the gates read: w, h and the persons with box, score, nvis and
    kps17, rebuilt from the recorded kps19 with KPS_CONF_MIN as the run did.
    The recorded keypoints are rounded to 0.01, so a point within that of the
    confidence limit may differ from the run.  Raises on a file that is not a
    results file."""
    out = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            key = r["key"]
            persons = []
            for p in r["persons"]:
                kps17 = decoders.kps19_to_coco17(np.asarray(p["kps19"], np.float32), KPS_CONF_MIN)
                box = [float(v) for v in p["box"]]
                if len(box) != 4:
                    raise ValueError(f"{key}: a person box needs 4 numbers, got {box!r}")
                persons.append({"box": box, "score": float(p["score"]), "kps19": p["kps19"],
                                "nvis": int((kps17[:, 2] > 0).sum()), "kps17": kps17.tolist()})
            out.append((r, {"w": r["w"], "h": r["h"], "persons": persons}))
    return out


def evaluate_recorded(args) -> int:
    """--results: the gates that need only keypoints, from a recorded
    bpu_results.jsonl.  No BPU, no board; never exit code 0."""
    try:
        records = recorded_results(args.results)
    except (OSError, ValueError, KeyError, TypeError) as e:
        print(f"cannot evaluate {args.results}: {e!r}", file=sys.stderr)
        return EXIT_SETUP
    if not records:
        print(f"cannot evaluate {args.results}: no results in the file", file=sys.stderr)
        return EXIT_SETUP
    data = args.data
    gpu_ref = load_ref(args.gpu_ref if args.gpu_ref is not None else data / "gpu_ref.jsonl")
    vendor_ref = load_ref(args.vendor_ref if args.vendor_ref is not None else data / "vendor_ref.jsonl")
    print(f"selftest_bpu --results: {len(records)} recorded results in {args.results} (offline, no BPU); "
          f"references: GPU {len(gpu_ref)} entries, vendor {len(vendor_ref)} entries")
    gates = new_gates()
    t = totals_new()
    at_limit = 0                # GPU-visible points whose recorded score is exactly the confidence limit
    coco17 = np.asarray(decoders.KPS19_TO_COCO17, np.int64)
    for r, res in records:
        key = r["key"]
        if not key.endswith(FLIP_SUFFIX):
            indicator_add(t["indicator"], res["persons"])
        if key in gpu_ref:
            c = gpu_add(t["gpu"], gpu_ref[key], res, r.get("posture"))
            refp = [q for q in gpu_ref[key]["persons"] if q["score"] >= BOX_SCORE_MIN]
            for i, j in c["pairs"]:
                rk = np.asarray(refp[i]["kps17"], np.float64)
                bk = np.asarray(res["persons"][j]["kps19"], np.float64)[coco17]
                at_limit += int(((rk[:, 2] >= GPU_VIS_CONF) & (bk[:, 2] == KPS_CONF_MIN)).sum())
        if key in vendor_ref:
            vendor_add(t["vendor"], vendor_ref[key], res["persons"])
    set_gates(gates, t, gpu_ref, vendor_ref, None, offline=True)
    out = args.out if args.out is not None else args.results.resolve().parent
    return finish(gates, out, "gates_offline.json", results_path=args.results, kps_conf_min=KPS_CONF_MIN,
                  evaluated=f"offline on this machine from the recorded results {args.results}: no BPU "
                            f"involved, {len(records)} results; the two gates that need the model's "
                            f"output are NOT RUN",
                  recorded_at_conf_limit=(f"{at_limit} GPU-visible points are recorded with a score of exactly "
                                          f"{KPS_CONF_MIN} (scores are rounded to 0.01) and count as "
                                          f"invisible here; the run itself may have seen up to that many "
                                          f"of them" if at_limit else "none"))


def main(argv=None) -> int:
    global KPS_CONF_MIN
    ap = argparse.ArgumentParser(description="BPU self-test (design.md 4.7)")
    ap.add_argument("--data", type=Path, default=HERE / "selftest_data")
    ap.add_argument("--results", type=Path, default=None,
                    help="a recorded <out>/bpu_results.jsonl: evaluate offline, from it, the gates that "
                         "need only keypoints, instead of running the model")
    ap.add_argument("--out", type=Path, default=None,
                    help="output directory (default: b_edge/selftest_out; with --results the directory "
                         "of the results file).  Name it selftest_out* under b_edge/ and "
                         "scripts/deploy_x3.sh copies it back to the PC")
    ap.add_argument("--gpu-ref", type=Path, default=None, help="default: <data>/gpu_ref.jsonl if present")
    ap.add_argument("--vendor-ref", type=Path, default=None, help="default: <data>/vendor_ref.jsonl if present")
    ap.add_argument("--review", type=Path, default=None, help="default: <data>/kps19_review.json if present")
    ap.add_argument("--model", default=None, help="default: config x3_models.body_kps")
    ap.add_argument("--ssd", default=None, help="default: config x3_models.ssd")
    ap.add_argument("--repeats", type=int, default=200, help="inferences per stream in the latency table")
    ap.add_argument("--no-dual", action="store_true", help="skip the core-1 and both-cores rows")
    ap.add_argument("--no-ssd", action="store_true", help="skip the SSD rows")
    ap.add_argument("--kps-conf-min", type=float, default=None, metavar="CONF",
                    help="evaluate with B's kps_conf_min = CONF instead of the default (design.md 3.2, 3.4: "
                         f"{KPS_CONF_MIN_DEFAULT}; --results with 0.25 reproduces a record made before "
                         "2026-12-23).  The gates count a BPU point not above it as invisible; a recorded "
                         "bpu_results.jsonl keeps every score, so the same file can be evaluated at several "
                         "values (design.md 4.7)")
    args = ap.parse_args(argv)
    if args.kps_conf_min is not None and not 0.0 <= args.kps_conf_min <= 1.0:
        ap.error("--kps-conf-min is a confidence between 0 and 1")
    KPS_CONF_MIN = KPS_CONF_MIN_DEFAULT if args.kps_conf_min is None else float(args.kps_conf_min)
    try:
        return run(args)
    finally:
        KPS_CONF_MIN = KPS_CONF_MIN_DEFAULT        # the module is reused (the tests call main again)


def run(args) -> int:
    if args.results is not None:
        return evaluate_recorded(args)
    if args.out is None:
        args.out = HERE / "selftest_out"

    gates = new_gates()
    data = args.data
    gpu_ref = load_ref(args.gpu_ref if args.gpu_ref is not None else data / "gpu_ref.jsonl")
    vendor_ref = load_ref(args.vendor_ref if args.vendor_ref is not None else data / "vendor_ref.jsonl")
    review_path = args.review if args.review is not None else data / "kps19_review.json"

    frames = load_frames(data)
    args.out.mkdir(parents=True, exist_ok=True)
    for old in args.out.glob("*.jpg"):
        old.unlink()
    print(f"selftest_bpu: {len(frames)} frames in {data}, output {args.out}")
    print(f"references: GPU {len(gpu_ref)} entries, vendor {len(vendor_ref)} entries, "
          f"eye-check record {'present' if review_path.is_file() else 'absent'} ({review_path})")

    t_dec, t_conv, t_pipe, t_srv, t_srv_dec, t_post, t_read, t_since = [], [], [], [], [], [], [], []
    precomputed = []            # (nv12 frame, (w, h)) of the original frames, for the latency loops
    tot = totals_new()            # what the loop adds up; set_gates reads it (not `t`: the loop times with t)
    overlays, back_view_overlays = {}, []
    results, ssd_t, ssd_person_hit, ssd_frames = [], {"prep_ms": [], "infer_ms": [], "decode_ms": []}, 0, 0

    srv = bpu.BpuServer(0, model=args.model)
    core1 = None
    ssd = None
    try:
        try:
            bpu.check_no_stray_servers()       # the self-test needs the board to itself
            info = srv.start()
        except bpu.BpuError as e:
            print(f"cannot run: {e}", file=sys.stderr)
            return EXIT_SETUP
        print(f"bpu_server started, model {srv.model} loaded on core 0 in {srv.load_ms:.0f} ms")
        outputs = info["outputs"]
        print("outputs: " + "; ".join(f"[{i}] {o['dtype']} {o['shape']} aligned {o['aligned_shape']}"
                                      for i, o in enumerate(outputs)))
        if len(outputs) != 3 or outputs[srv.kps_output]["shape"][1:] != [16, 16, 57]:
            print("cannot run: not the 3-output body-keypoint model", file=sys.stderr)
            return EXIT_SETUP
        if not args.no_ssd:
            ssd = bpu.SsdModel(model=args.ssd)
            ssd.load()

        for e in frames:
            path = data / e["file"]
            t = time.perf_counter()
            img = cv2.imread(str(path), cv2.IMREAD_COLOR)
            t_dec.append((time.perf_counter() - t) * 1000)
            if img is None:
                print(f"  {e['file']}: cannot decode", file=sys.stderr)
                continue
            stem = e["file"][:-4] if e["file"].lower().endswith(".jpg") else e["file"]
            res = run_model(srv, img)
            precomputed.append((res["frame"], (res["w"], res["h"])))
            for k, lst in (("conv_ms", t_conv), ("pipe_ms", t_pipe), ("post_ms", t_post), ("ms", t_srv),
                           ("decode_ms", t_srv_dec), ("read_ms", t_read), ("since_cmd_ms", t_since)):
                lst.append(res["timing"][k])

            # 解码自洽: the C++ reply of this inference against a Python decode of the raw tensors
            diff, npts = decode_consistency(srv, res["frame"])
            tot["decode"]["diff"] = max(tot["decode"]["diff"], diff)
            tot["decode"]["points"] += npts

            persons = res["persons"]
            indicator_add(tot["indicator"], persons)

            # 镜像配对 and the GPU gates also on the flipped frame
            res_f = run_model(srv, img[:, ::-1])
            fh, ft, cf, ct, matched = flip_pairing(res, res_f)
            tot["flip"]["hits"] += fh
            tot["flip"]["total"] += ft
            tot["flip"]["chits"] += cf
            tot["flip"]["frames"] += matched

            key = e["file"]
            for k_, r_ in ((key, res), (key + FLIP_SUFFIX, res_f)):
                if k_ in gpu_ref:
                    gpu_add(tot["gpu"], gpu_ref[k_], r_, e.get("posture"))
            if key in vendor_ref:
                vendor_add(tot["vendor"], vendor_ref[key], persons)

            ssd_objects = []
            if ssd is not None:
                ssd_objects, st = ssd.detect(img)
                for k in ssd_t:
                    ssd_t[k].append(st[k])
                ssd_frames += 1
                pboxes = [b for c, b, s in ssd_objects if c == "person" and s >= BOX_SCORE_MIN]
                ssd_person_hit += any(any(iou(pb, p["box"]) >= 0.5 for p in persons) for pb in pboxes)

            # renders
            skel = img.copy()
            for p in persons:
                skel = draw_skeleton(skel, p["kps17"], p["box"], p["score"])
            cv2.imwrite(str(args.out / f"{stem}_skel.jpg"), skel, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if persons:
                idx = draw_numbered(img.copy(), persons[0]["kps19"], persons[0]["box"])
                name = f"{stem}_idx.jpg"
                cv2.imwrite(str(args.out / name), idx, [cv2.IMWRITE_JPEG_QUALITY, 85])
                overlays[name] = sha256_of(args.out / name)
                if e.get("view") == "back":
                    back_view_overlays.append(name)
            img_f = img[:, ::-1]
            skel = img_f.copy()
            for p in res_f["persons"]:
                skel = draw_skeleton(skel, p["kps17"], p["box"], p["score"])
            cv2.imwrite(str(args.out / f"{stem}_flip_skel.jpg"), skel, [cv2.IMWRITE_JPEG_QUALITY, 85])
            if res_f["persons"]:
                idx = draw_numbered(np.ascontiguousarray(img_f), res_f["persons"][0]["kps19"], res_f["persons"][0]["box"])
                name = f"{stem}_flip_idx.jpg"
                cv2.imwrite(str(args.out / name), idx, [cv2.IMWRITE_JPEG_QUALITY, 85])
                overlays[name] = sha256_of(args.out / name)
                if e.get("view") == "back":
                    back_view_overlays.append(name)

            for k_, r_ in ((key, res), (key + FLIP_SUFFIX, res_f)):
                # the stage times of the original frame (the latency table below only goes to the
                # terminal): dec = cv2.imread, conv = to_nv12, pipe = the round trip to bpu_server
                # including the inference, server = the inference as bpu_server reports it, post
                timing = None
                if k_ == key:
                    timing = {name + "_ms": round(float(lst[-1]), 2) for name, lst in
                              (("dec", t_dec), ("conv", t_conv), ("pipe", t_pipe), ("server", t_srv), ("post", t_post))}
                results.append({"key": k_, "file": e["file"], "w": r_["w"], "h": r_["h"], "scale": r_["scale"],
                                "pad": r_["pad"], "view": e.get("view"), "posture": e.get("posture"),
                                "timing": timing,
                                "persons": [{"box": [round(v, 2) for v in p["box"]], "score": round(p["score"], 4),
                                             "nvis": p["nvis"],
                                             "kps19": [[round(float(v), 2) for v in q] for q in p["kps19"]]}
                                            for p in r_["persons"]],
                                "ssd": [{"cls": c, "box": [round(v, 1) for v in b], "score": round(s, 3)}
                                        for c, b, s in ssd_objects] if k_ == key else []})
            print(f"  {e['file']:<16s} {res['w']}x{res['h']:<5d} persons {len(persons)} visible "
                  f"{[p['nvis'] for p in persons]}  decode diff {diff:.3f}px  flip pairs {fh}/{ft} "
                  f"(control {cf}/{ct})  dec {t_dec[-1]:5.1f} conv {t_conv[-1]:5.1f} pipe {t_pipe[-1]:5.1f} "
                  f"(server {t_srv[-1]:5.1f}) post {t_post[-1]:4.1f} ms")

        # ---- what the run recorded: results, overlay hashes, then the gates -------
        with open(args.out / "bpu_results.jsonl", "w", encoding="utf-8") as f:
            for r in results:
                f.write(json.dumps(r, separators=(",", ":")) + "\n")
        with open(args.out / "kps19_overlays.json", "w", encoding="utf-8") as f:
            json.dump(overlays, f, indent=1, sort_keys=True)

        set_gates(gates, tot, gpu_ref, vendor_ref, review_path, overlays, back_view_overlays)

        # ---- latency table ------------------------------------------------------
        reps = max(1, args.repeats)
        print(f"\n== latency table: {reps} inferences per stream over the {len(precomputed)} converted frames "
              f"round-robin (ms; server = inside bpu_server, hbDNNInfer..hbDNNReleaseTask; round trip = Python "
              f"write + wait + reply) ==")
        print(f"{'stream':<24s} {'core':>4s}  {'server inference':>30s}  {'python round trip':>30s}  {'fps':>5s}  bpu ratio while running")

        def loop(server, count):
            server_ms, rt = [], []
            k = 0
            t_start = time.perf_counter()
            for _ in range(count):
                frame = precomputed[k % len(precomputed)][0]
                k += 1
                t = time.perf_counter()
                server.infer_body(frame)
                rt.append((time.perf_counter() - t) * 1000)
                server_ms.append(server.last_stats["ms"])
            return server_ms, rt, time.perf_counter() - t_start

        def show(tag, core, server_ms, rt, elapsed, sampler=None):
            print(f"{tag:<24s} {str(core) if core is not None else '-':>4s}  {stats(server_ms):>30s}  "
                  f"{stats(rt):>30s}  {len(server_ms) / elapsed:5.1f}  {sampler.summary() if sampler else ''}")

        with RatioSampler() as s0:
            r0 = loop(srv, reps)
        show("body kps, core 0 only", 0, r0[0], r0[1], r0[2], s0)
        if not args.no_dual:
            core1 = bpu.BpuServer(1, model=args.model)
            core1.start()
            print(f"bpu_server on core 1: model loaded in {core1.load_ms:.0f} ms")
            with RatioSampler() as s1:
                r1 = loop(core1, reps)
            show("body kps, core 1 only", 1, r1[0], r1[1], r1[2], s1)
            dual = {}

            def worker(server, key):
                dual[key] = loop(server, reps)

            with RatioSampler() as sd:
                th = [threading.Thread(target=worker, args=(srv, 0)),
                      threading.Thread(target=worker, args=(core1, 1))]
                t_start = time.perf_counter()
                for t in th:
                    t.start()
                for t in th:
                    t.join()
                elapsed = time.perf_counter() - t_start
            for key in (0, 1):
                show("body kps, both cores", key, dual[key][0], dual[key][1], elapsed, sd)
            core1.close()
            core1 = None
        if ssd is not None:
            ssd_rt = []
            ssd_frames_buf = [ssd.prepare(cv2.imread(str(data / e["file"])))[0] for e in frames[:4]]
            for i in range(reps):
                t = time.perf_counter()
                ssd.forward(ssd_frames_buf[i % len(ssd_frames_buf)])
                ssd_rt.append((time.perf_counter() - t) * 1000)
            show("ssd mobilenetv1 (forward)", None, ssd_rt, ssd_rt, sum(ssd_rt) / 1000.0)

        sizes = [sz for _, sz in precomputed]
        main_frames = [i for i, sz in enumerate(sizes) if sz == (960, 540)]
        other = [i for i, sz in enumerate(sizes) if sz != (960, 540)]
        print("\n== per-frame stages, over the decoded frames (ms) ==")
        print(f"  frames: {len(main_frames)} at 960x540, {len(other)} at other sizes "
              f"({sorted(set(sizes) - {(960, 540)})})")
        print(f"  JPEG decode, cv2.imread, 960x540        {stats(np.asarray(t_dec)[main_frames])}")
        if other:
            print(f"  JPEG decode, cv2.imread, other sizes    {stats(np.asarray(t_dec)[other])}")
        print(f"  letterbox + BGR->NV12, to_nv12, 960x540 {stats(np.asarray(t_conv)[main_frames])}")
        if other:
            print(f"  letterbox + BGR->NV12, to_nv12, other   {stats(np.asarray(t_conv)[other])}")
        print(f"  pipe: Python round trip                 {stats(t_pipe)}")
        print(f"  pipe: server-side inference             {stats(t_srv)}")
        print(f"  pipe: overhead (round trip - inference) {stats(np.asarray(t_pipe) - np.asarray(t_srv))}")
        print(f"  pipe: payload read, inside bpu_server   {stats(t_read)}")
        print(f"  pipe: command line -> reply, in server  {stats(t_since)}")
        print(f"  output decode, inside bpu_server        {stats(t_srv_dec)}")
        print(f"  map to source + 19->17 + clip           {stats(t_post)}")
        if ssd is not None:
            print(f"  SSD: letterbox + NV12 300x300 (stride {nv12.align_stride(300)})   {stats(ssd_t['prep_ms'])}")
            print(f"  SSD: forward                            {stats(ssd_t['infer_ms'])}")
            print(f"  SSD: decode (softmax, priors, NMS)      {stats(ssd_t['decode_ms'])}")
            print(f"  SSD: person box with IoU >= 0.5 to a BPU box in {ssd_person_hit}/{ssd_frames} frames")
    finally:
        if core1 is not None:
            core1.close()
        srv.close()

    return finish(gates, args.out, "gates.json", results_path=args.out / "bpu_results.jsonl", kps_conf_min=KPS_CONF_MIN,
                  evaluated=f"on the board: {len(frames)} frames in {data}, GPU reference {len(gpu_ref)} "
                            f"entries, vendor reference {len(vendor_ref)} entries")


if __name__ == "__main__":
    sys.exit(main())
