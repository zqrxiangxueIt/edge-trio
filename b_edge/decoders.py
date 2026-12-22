"""Output decoding and coordinate mapping for the BPU models (design.md 4.4).

Everything that turns model output into coordinates on the source image lives
here, so that no other module maps coordinates its own way:

- ``to_source`` / ``box_to_source``: model-input pixels -> source pixels
  (undo the letterbox of ``nv12.to_nv12``), clipped to the image.
- ``KPS19_TO_COCO17`` / ``kps19_to_coco17``: the body model's 19 keypoints ->
  the 17 COCO ones in the wire order of design.md 3.2.
- ``decode_body_kps``: the Python twin of the decoder inside bpu_server.cpp
  (the vendor's fasterrcnn parser).  Only the self-test uses it, to check the
  C++ decode against (design.md 4.7 "解码自洽").
- ``decode_ssd``: softmax, prior-box decode and NMS for ssd_mobilenetv1.

Pure numpy (+ cv2.exp for the SSD softmax); runs on the board (Python 3.10)
and on the PC.
"""

from __future__ import annotations

import cv2
import numpy as np

# ---------------------------------------------------------------- keypoints --

COCO17_NAMES = ("nose", "left_eye", "right_eye", "left_ear", "right_ear",
                "left_shoulder", "right_shoulder", "left_elbow", "right_elbow",
                "left_wrist", "right_wrist", "left_hip", "right_hip",
                "left_knee", "right_knee", "left_ankle", "right_ankle")

# The body model gives 19 points.  Upstream does not document which 17 are the
# COCO ones or in what order (board-notes.md 1.2).  What was checked
# (2026-12-22, b_edge/selftest_bpu.py and board-notes.md 1.2):
# - Points 0..16 sit where YOLO11n-pose puts the COCO point of the same index
#   (97 % of the shoulder/hip/knee points within 0.1 x box height on 50 stills
#   and their horizontal flips), and each point's left/right twin (index +-1)
#   lands where the twin should be on the flipped frame (镜像配对, 98 %).  So
#   the pairing structure and the order are right, and 17, 18 are two extra
#   points near the hands.
# - Whether "left" means the person's own left or the image's left is NOT
#   established: every frame available shows the person's left side on the
#   image right (profiles facing either way, or from the front), where both
#   hypotheses predict the same picture, and a horizontal flip does not change
#   that.  It takes back-view frames (manifest ``view: back``); the self-test
#   refuses to pass "19->17 顺序" without them.
# Entry i is the index, in 0..18, of COCO point number i; -1 means the model
# has no such point.
KPS19_TO_COCO17 = (0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16)

KPS19_POINTS = 19


def kps19_to_coco17(kps19, conf_min: float = 0.0) -> np.ndarray:
    """(N, 19, 3) model points -> (N, 17, 3) COCO points in wire order; a
    single (19, 3) skeleton gives a single (17, 3) one.

    Points whose score is not above ``conf_min`` become ``[-1, -1, 0]`` (design.md
    3.2: invisible points are marked that way by whoever produces the record).
    A ``-1`` in the table also gives an invisible point.
    """
    kps19 = np.asarray(kps19, dtype=np.float32)
    single = kps19.ndim == 2
    if single:
        kps19 = kps19[None]
    if kps19.ndim != 3 or kps19.shape[1] != KPS19_POINTS or kps19.shape[2] != 3:
        raise ValueError(f"expected (N, {KPS19_POINTS}, 3), got {kps19.shape}")
    table = np.asarray(KPS19_TO_COCO17, np.int64)
    if table.shape != (17,):
        raise ValueError("KPS19_TO_COCO17 must have 17 entries")
    valid = (table >= 0) & (table < KPS19_POINTS)
    picked = kps19[:, np.where(valid, table, 0), :]                 # (N, 17, 3)
    visible = (picked[:, :, 2] > conf_min) & valid[None, :]
    out = np.full(picked.shape, -1.0, np.float32)
    out[..., 2] = 0.0                                               # invisible: [-1, -1, 0]
    out[visible] = picked[visible]
    return out[0] if single else out


# ------------------------------------------------------------------ mapping --

def to_source(points, scale: float, pad_x: float, pad_y: float, src_size=None) -> np.ndarray:
    """Model-input coordinates -> source-image coordinates.

    ``points``: (N, 2), (N, 3) or (N, K, 3) (a batch of skeletons); the last
    column, when present, is a score and is passed through.
    ``x_src = (x - pad_x) / scale``, ``y_src = (y - pad_y) / scale`` (design.md
    4.4).  With ``src_size = (w, h)`` the result is clipped to the image; x is
    capped at ``w`` and y at ``h`` (a point on the last column stays visible).
    """
    pts = np.asarray(points, dtype=np.float32)
    if pts.ndim < 2 or pts.shape[-1] < 2:
        raise ValueError(f"expected (..., 2) or (..., 3), got {pts.shape}")
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    out = pts.copy()
    out[..., 0] = (pts[..., 0] - pad_x) / scale
    out[..., 1] = (pts[..., 1] - pad_y) / scale
    if src_size is not None:
        out[..., 0] = np.clip(out[..., 0], 0.0, float(src_size[0]))
        out[..., 1] = np.clip(out[..., 1], 0.0, float(src_size[1]))
    return out


def box_to_source(box, scale: float, pad_x: float, pad_y: float, src_size=None) -> np.ndarray:
    """``[l, t, r, b]`` or ``[l, t, r, b, score]`` in model-input pixels -> the
    same in source pixels, clipped to the image.  A box that is empty after
    clipping (``r <= l`` or ``b <= t``) is outside the picture: callers drop it."""
    bx = np.asarray(box, dtype=np.float32).reshape(-1)
    if bx.size < 4:
        raise ValueError("box needs at least [l, t, r, b]")
    if scale <= 0:
        raise ValueError(f"scale must be > 0, got {scale}")
    out = bx.copy()
    out[0] = (bx[0] - pad_x) / scale
    out[1] = (bx[1] - pad_y) / scale
    out[2] = (bx[2] - pad_x) / scale
    out[3] = (bx[3] - pad_y) / scale
    if src_size is not None:
        w, h = float(src_size[0]), float(src_size[1])
        out[0] = min(max(out[0], 0.0), w)
        out[2] = min(max(out[2], 0.0), w)
        out[1] = min(max(out[1], 0.0), h)
        out[3] = min(max(out[3], 0.0), h)
    return out


# ------------------------------------------------------- body keypoints -----

KPS_POINTS = 19
KPS_FEAT = 16
KPS_POS_DISTANCE = 0.1
# The vendor source adds 0.46875 + kps_anchor_param_, and the default anchor
# parameter is -0.46875, so the term is zero.
KPS_ANCHOR_TERM = 0.0


def decode_body_kps(box_tensor, kps_tensor, shifts):
    """Python twin of the decoder in bpu_server.cpp (the vendor's parser).

    ``box_tensor``: float32 ``[1, 1, 31, 6]``: a 24-byte header whose first
    float is the byte size of the records, then ``{l, t, r, b, score, class}``
    per record.  ``kps_tensor``: int32 ``[30, 16, 16, 57]``: per box a 16x16
    heatmap with 19 score channels then 19 (x, y) offset pairs, all fixed-point
    with a per-channel shift.  ``shifts``: the 57 shifts.
    Returns ``(boxes (N, 5), kps (N, 19, 3))`` in model-input pixels, like
    ``INFER`` without ``raw``.
    """
    box_t = np.asarray(box_tensor, np.float64).reshape(-1)
    kps_t = np.asarray(kps_tensor)
    shift = np.asarray(shifts, np.int64)
    if kps_t.ndim != 4 or kps_t.shape[1:] != (KPS_FEAT, KPS_FEAT, 3 * KPS_POINTS):
        raise ValueError(f"unexpected keypoint tensor shape {kps_t.shape}")
    if shift.size != 3 * KPS_POINTS:
        raise ValueError(f"need {3 * KPS_POINTS} shifts, got {shift.size}")
    byte_size = box_t[0]
    n = int(byte_size // 24)
    if n < 0 or (n + 1) * 6 > box_t.size or n > kps_t.shape[0]:
        raise ValueError(f"corrupt box header: byte size {byte_size}, {n} boxes")
    boxes = box_t[6:6 + n * 6].reshape(n, 6)
    if n == 0:
        return np.zeros((0, 5), np.float32), np.zeros((0, KPS_POINTS, 3), np.float32)
    # scores[b, k, h, w]; ties keep the first cell, like the C++ (strict >)
    scores = kps_t[:n, :, :, :KPS_POINTS].transpose(0, 3, 1, 2).reshape(n, KPS_POINTS, -1)
    best = scores.argmax(axis=2)
    max_w = (best % KPS_FEAT).astype(np.float64)
    max_h = (best // KPS_FEAT).astype(np.float64)
    pow2 = np.power(2.0, shift.astype(np.float64))
    max_score = np.take_along_axis(scores, best[:, :, None], axis=2)[:, :, 0] / pow2[:KPS_POINTS]
    bh, bw = max_h.astype(np.int64), max_w.astype(np.int64)
    rows = np.arange(n)[:, None]
    cell = kps_t[rows, bh, bw]                       # (n, 19, 57): the argmax cell of each point
    k = np.arange(KPS_POINTS)
    xidx = (KPS_POINTS + 2 * k)[None, :, None]
    yidx = (KPS_POINTS + 2 * k + 1)[None, :, None]
    dx = np.take_along_axis(cell, xidx, axis=2)[:, :, 0] / pow2[KPS_POINTS + 2 * k]
    dy = np.take_along_axis(cell, yidx, axis=2)[:, :, 0] / pow2[KPS_POINTS + 2 * k + 1]
    fp_delta_x = dx * (KPS_POS_DISTANCE * KPS_FEAT)
    fp_delta_y = dy * (KPS_POS_DISTANCE * KPS_FEAT)
    w = boxes[:, 2] - boxes[:, 0] + 1.0
    h = boxes[:, 3] - boxes[:, 1] + 1.0
    scale_x = KPS_FEAT / w
    scale_y = KPS_FEAT / h
    x = (max_w + fp_delta_x + KPS_ANCHOR_TERM) / scale_x[:, None] + boxes[:, 0:1]
    y = (max_h + fp_delta_y + KPS_ANCHOR_TERM) / scale_y[:, None] + boxes[:, 1:2]
    conf = 1.0 / (1.0 + np.exp(-max_score))
    kps = np.stack([x, y, conf], axis=2).astype(np.float32)
    return boxes[:, :5].astype(np.float32), kps


# ---------------------------------------------------------------------- SSD --

# ssd_mobilenetv1_300x300_nv12.bin: VOC 20 classes plus background (board-notes.md 1.3)
SSD_VOC_CLASSES = ("aeroplane bicycle bird boat bottle bus car cat chair cow diningtable "
                   "dog horse motorbike person pottedplant sheep sofa train tvmonitor").split()
SSD_INPUT_SIZE = 300
SSD_STEPS = (15, 30, 60, 100, 150, 300)
SSD_MIN_SIZES = (60, 105, 150, 195, 240, 285)
SSD_MAX_SIZES = (0, 150, 195, 240, 285, 300)
SSD_ASPECT_RATIOS = ((1.0, 2.0, 0.5),
                     (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0),
                     (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0),
                     (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0),
                     (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0),
                     (1.0, 2.0, 0.5, 3.0, 1.0 / 3.0))
SSD_VARIANCE = (0.1, 0.1, 0.2, 0.2)
SSD_NUM_CLASSES = 21
# Where the sqrt(min*max) anchor sits among a cell's anchors: right after the
# min box (Caffe's PriorBox order) or after the aspect-ratio pairs.
SSD_MAX_FIRST = True


_PRIOR_CACHE = {}


def ssd_priors(fmap_shapes, max_first: bool = SSD_MAX_FIRST) -> np.ndarray:
    """Prior boxes (cx, cy, w, h), normalised to the 300x300 input, in the
    order the model's outputs use.  ``fmap_shapes``: [(H, W, A), ...].
    Cached: the pure-Python loops take 10 ms on the X3, too much per frame."""
    key = (tuple(fmap_shapes), bool(max_first))
    hit = _PRIOR_CACHE.get(key)
    if hit is not None:
        return hit
    priors = []
    size = SSD_INPUT_SIZE
    for k, (fh, fw, n_anchors) in enumerate(fmap_shapes):
        step, min_size, max_size = SSD_STEPS[k], SSD_MIN_SIZES[k], SSD_MAX_SIZES[k]
        ars = SSD_ASPECT_RATIOS[k][1:]
        has_max = max_size > 0
        if len(ars) + (1 if has_max else 0) + 1 != n_anchors:
            raise ValueError(f"map {k}: {n_anchors} anchors, priors describe something else")
        pair_boxes = [(min_size * ar ** 0.5, min_size / ar ** 0.5) for ar in ars]
        mid_box = []
        if has_max:
            side = (min_size * max_size) ** 0.5
            mid_box = [(side, side)]
        cell = [(min_size, min_size)] + (mid_box + pair_boxes if max_first else pair_boxes + mid_box)
        for i in range(fh):
            for j in range(fw):
                cx, cy = (j + 0.5) * step / size, (i + 0.5) * step / size
                for bw, bh in cell:
                    priors.append((cx, cy, bw / size, bh / size))
    out = np.asarray(priors, np.float32).reshape(-1, 4)
    _PRIOR_CACHE[key] = out
    return out


def _softmax(logits: np.ndarray) -> np.ndarray:
    # cv2.exp is NEON-vectorised; numpy's takes 1.8 ms on the 1917x21 SSD
    # scores on the X3 where cv2 takes 0.4 ms (measured; same result to 1e-5).
    z = logits - logits.max(axis=1, keepdims=True)
    cv2.exp(z, z)
    z /= z.sum(axis=1, keepdims=True)
    return z


def _nms(boxes: np.ndarray, iou_thr: float):
    """Greedy NMS on boxes sorted best first.  Returns the kept indices."""
    x1, y1, x2, y2 = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    areas = np.maximum(x2 - x1, 0) * np.maximum(y2 - y1, 0)
    keep = []
    alive = np.ones(len(boxes), bool)
    for i in range(len(boxes)):
        if not alive[i]:
            continue
        keep.append(i)
        ix = np.where(alive)[0]
        ix = ix[ix > i]
        if ix.size == 0:
            continue
        iw = np.minimum(x2[i], x2[ix]) - np.maximum(x1[i], x1[ix])
        ih = np.minimum(y2[i], y2[ix]) - np.maximum(y1[i], y1[ix])
        inter = np.maximum(iw, 0) * np.maximum(ih, 0)
        union = areas[i] + areas[ix] - inter
        alive[ix[inter / np.maximum(union, 1e-9) > iou_thr]] = False
    return keep


def decode_ssd(outputs, score_thr: float = 0.25, nms_thr: float = 0.45, max_det: int = 100,
               max_first: bool = SSD_MAX_FIRST):
    """ssd_mobilenetv1 output -> [(class name, [l, t, r, b], score), ...].

    ``outputs``: the tensor list ``pyeasy_dnn`` returns, pairs of (boxes
    ``(1, H, W, A*4)``, scores ``(1, H, W, A*21)``) for the six feature maps.
    Boxes are pixels on the 300x300 input.  Softmax over the 21 logits (class 0
    is the background), prior-box decode with variances 0.1/0.1/0.2/0.2,
    per-class NMS, ``score >= score_thr``, best first.
    """
    loc_parts, logit_parts, shapes = [], [], []
    for i in range(0, len(outputs), 2):
        bx = np.asarray(outputs[i].buffer)[0].astype(np.float32)
        sc = np.asarray(outputs[i + 1].buffer)[0].astype(np.float32)
        fh, fw = sc.shape[0], sc.shape[1]
        n_anchors = sc.shape[2] // SSD_NUM_CLASSES
        if n_anchors * SSD_NUM_CLASSES != sc.shape[2] or bx.shape[2] != n_anchors * 4:
            raise ValueError(f"output pair {i // 2}: shapes {bx.shape} / {sc.shape}")
        shapes.append((fh, fw, n_anchors))
        loc_parts.append(bx.reshape(-1, 4))
        logit_parts.append(sc.reshape(-1, SSD_NUM_CLASSES))
    loc = np.concatenate(loc_parts)
    logits = np.concatenate(logit_parts)
    priors = ssd_priors(shapes, max_first)
    if priors.shape[0] != loc.shape[0]:
        raise ValueError(f"{priors.shape[0]} priors for {loc.shape[0]} locations")
    prob = _softmax(logits)
    v = SSD_VARIANCE
    cx = priors[:, 0] + v[0] * loc[:, 0] * priors[:, 2]
    cy = priors[:, 1] + v[1] * loc[:, 1] * priors[:, 3]
    w = priors[:, 2] * np.exp(v[2] * loc[:, 2])
    h = priors[:, 3] * np.exp(v[3] * loc[:, 3])
    boxes = np.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], axis=1) * SSD_INPUT_SIZE
    dets = []
    for c in range(1, SSD_NUM_CLASSES):
        idx = np.where(prob[:, c] >= score_thr)[0]
        if idx.size == 0:
            continue
        idx = idx[np.argsort(-prob[idx, c])]
        for j in _nms(boxes[idx], nms_thr):
            dets.append((SSD_VOC_CLASSES[c - 1], boxes[idx[j]].tolist(), float(prob[idx[j], c])))
    dets.sort(key=lambda d: -d[2])
    return dets[:max_det]
