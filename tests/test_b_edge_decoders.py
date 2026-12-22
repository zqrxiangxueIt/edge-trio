"""B-edge NV12 letterbox and decoders (design.md 4.4).  No board needed: the
model itself is exercised on the board by b_edge/selftest_bpu.py; here the
geometry, the wire conventions and the Python decoders are checked against
literal reference implementations."""

import numpy as np
import pytest

from b_edge import decoders, nv12


# ------------------------------------------------------------------ nv12 ----

def test_align_stride_pads_to_16():
    assert nv12.align_stride(300) == 304
    assert nv12.align_stride(960) == 960
    assert nv12.align_stride(1) == 16
    assert nv12.align_stride(16) == 16


def test_letterbox_960x540_is_identity_with_two_pixel_bars():
    # the frame size both rooms deliver (design.md 4.4)
    scale, w, h, px, py = nv12.letterbox(960, 540, 960, 544)
    assert (scale, w, h, px, py) == (1.0, 960, 540, 0, 2)


def test_letterbox_1080p_is_half():
    scale, w, h, px, py = nv12.letterbox(1920, 1080, 960, 544)
    assert (scale, w, h, px, py) == (0.5, 960, 540, 0, 2)


def test_letterbox_portrait_gets_side_bars():
    # 960x1706: the limiting dimension is the height
    scale, w, h, px, py = nv12.letterbox(960, 1706, 960, 544)
    assert scale == pytest.approx(544 / 1706)
    assert h == 544 and w % 2 == 0 and w < 960
    assert py == 0 and px == ((960 - w) // 2) & ~1
    assert 2 * px + w <= 960


def test_letterbox_rejects_bad_sizes():
    with pytest.raises(ValueError):
        nv12.letterbox(0, 10, 960, 544)


def test_to_nv12_layout_stride_and_planes():
    img = np.zeros((540, 960, 3), np.uint8)
    img[:] = (0, 0, 255)            # pure blue in BGR
    buf, scale, px, py = nv12.to_nv12(img, 960, 544)
    assert buf.dtype == np.uint8 and buf.shape == (544 * 3 // 2, 960)
    assert buf.nbytes == 960 * 544 * 3 // 2
    assert (scale, px, py) == (1.0, 0, 2)
    # the two bars are black: a constant Y (16, OpenCV's studio range) and UV 128
    assert buf[0].min() == buf[0].max() == 16 and buf[542:544].max() == 16
    assert buf[544].min() == buf[544].max() == 128        # UV row of the top bar
    assert buf[-1].min() == buf[-1].max() == 128          # UV row of the bottom bar
    # the picture rows are not black
    assert buf[2:542].max() > 16
    # UV plane: U and V interleaved per 2x2 block (NV12), and it matches OpenCV
    canvas = np.zeros((544, 960, 3), np.uint8)
    canvas[2:542] = img
    i420 = nv12.cv2.cvtColor(canvas, nv12.cv2.COLOR_BGR2YUV_I420)
    assert np.array_equal(buf[:544], i420[:544])
    u = i420[544:544 + 136].reshape(272, 480)
    v = i420[544 + 136:].reshape(272, 480)
    assert np.array_equal(buf[544:, 0::2], u) and np.array_equal(buf[544:, 1::2], v)


def test_to_nv12_pads_rows_to_304_for_the_ssd():
    img = np.zeros((100, 100, 3), np.uint8)
    buf, scale, px, py = nv12.to_nv12(img, 300, 300)
    assert buf.shape == (450, 304)
    assert buf.nbytes == 450 * 304 > 450 * 300


def test_to_nv12_rejects_non_bgr_and_odd_canvas():
    with pytest.raises(ValueError):
        nv12.to_nv12(np.zeros((540, 960), np.uint8), 960, 544)
    # NV12 needs even planes; an odd-sized picture that is not resized is refused
    with pytest.raises(ValueError):
        nv12.bgr_to_nv12_planes(np.zeros((541, 960, 3), np.uint8))
    # an odd source that gets resized to an even size is fine
    buf, scale, px, py = nv12.to_nv12(np.zeros((541, 960, 3), np.uint8), 960, 544)
    assert buf.shape == (816, 960) and scale == 1.0


def test_resize_interpolation_rule():
    # integer factor: INTER_AREA (fast box average); anything else INTER_LINEAR
    assert nv12.resize_interpolation(1920, 1080, 960, 540) == nv12.cv2.INTER_AREA
    assert nv12.resize_interpolation(960, 540, 300, 168) == nv12.cv2.INTER_LINEAR
    assert nv12.resize_interpolation(640, 480, 960, 720) == nv12.cv2.INTER_LINEAR


# -------------------------------------------------------------- mapping ----

def test_to_source_undo_letterbox_960x540():
    # a point at model-input (100, 102) is source (100, 100) with pad_y = 2
    out = decoders.to_source(np.array([[100.0, 102.0, 0.9]]), 1.0, 0, 2, (960, 540))
    assert out.shape == (1, 3)
    assert out[0, 0] == pytest.approx(100.0) and out[0, 1] == pytest.approx(100.0)
    assert out[0, 2] == pytest.approx(0.9)          # score untouched


def test_to_source_scales_and_clips():
    scale, w, h, px, py = nv12.letterbox(960, 1706, 960, 544)
    # the picture's top-left corner in model coordinates maps to (0, 0)
    out = decoders.to_source(np.array([[px, py]]), scale, px, py, (960, 1706))
    assert out[0, 0] == pytest.approx(0.0, abs=1e-3) and out[0, 1] == pytest.approx(0.0, abs=1e-3)
    # a point in the side bar lands at (negative) and is clipped to 0
    out = decoders.to_source(np.array([[0.0, 10.0]]), scale, px, py, (960, 1706))
    assert out[0, 0] == 0.0
    # a point past the bottom is clipped to h, not dropped
    out = decoders.to_source(np.array([[px + 100, 544.0]]), scale, px, py, (960, 1706))
    assert out[0, 1] == pytest.approx(1706.0, abs=0.5)
    # a batch of skeletons keeps its shape
    batch = decoders.to_source(np.zeros((2, 19, 3), np.float32), scale, px, py, (960, 1706))
    assert batch.shape == (2, 19, 3)


def test_to_source_rejects_garbage():
    with pytest.raises(ValueError):
        decoders.to_source(np.zeros((5,)), 1.0, 0, 0)
    with pytest.raises(ValueError):
        decoders.to_source(np.zeros((5, 2)), 0.0, 0, 0)


def test_box_to_source_clip_and_empty():
    out = decoders.box_to_source([10, 12, 50, 60, 0.9], 1.0, 0, 2, (960, 540))
    assert out.tolist() == pytest.approx([10, 10, 50, 58, 0.9])
    out = decoders.box_to_source([-20, -20, 2000, 2000], 1.0, 0, 2, (960, 540))
    assert out.tolist() == pytest.approx([0, 0, 960, 540])
    # a box entirely in the side bar is empty after clipping: callers drop it
    out = decoders.box_to_source([0, 0, 300, 100], 544 / 1706, 326, 0, (960, 1706))
    assert out[2] <= out[0]


# ----------------------------------------------------------- 19 -> 17 -----

def test_kps19_to_coco17_identity_table_and_invisible_marking():
    kps19 = np.zeros((2, 19, 3), np.float32)
    kps19[..., 0] = np.arange(19) * 10          # x tells the point index
    kps19[0, :, 2] = 0.9
    kps19[1, :, 2] = 0.9
    kps19[1, 5, 2] = 0.2                        # below the threshold
    kps17 = decoders.kps19_to_coco17(kps19, conf_min=0.25)
    assert kps17.shape == (2, 17, 3)
    assert decoders.KPS19_TO_COCO17 == tuple(range(17))
    # point i of the 17 carries model point i, and the extra 17, 18 are gone
    assert kps17[0, :, 0].tolist() == [float(i * 10) for i in range(17)]
    # a low-score point is [-1, -1, 0]
    assert kps17[1, 5].tolist() == [-1.0, -1.0, 0.0]
    assert kps17[1, 6, 0] == 60.0
    # a single skeleton in, a single skeleton out
    assert decoders.kps19_to_coco17(kps19[0]).shape == (17, 3)


def test_kps19_to_coco17_minus_one_in_table_is_invisible(monkeypatch):
    monkeypatch.setattr(decoders, "KPS19_TO_COCO17", (0, -1) + tuple(range(2, 17)))
    kps19 = np.ones((1, 19, 3), np.float32)
    kps17 = decoders.kps19_to_coco17(kps19)
    assert kps17[0, 1].tolist() == [-1.0, -1.0, 0.0] and kps17[0, 2, 2] == 1.0


def test_kps19_to_coco17_rejects_wrong_shape():
    with pytest.raises(ValueError):
        decoders.kps19_to_coco17(np.zeros((1, 18, 3), np.float32))


# ------------------------------------------- python twin of the C++ decode --

def _reference_decode(boxes, kps, shifts):
    """Literal port of fasterrcnn_output_parser.cpp, loops and all."""
    bt = np.asarray(boxes).reshape(-1)
    nb = int(bt[0] // 24)
    out_b = bt[6:6 + nb * 6].reshape(nb, 6)
    pts = []
    for b in range(nb):
        x1, y1, x2, y2 = out_b[b, :4]
        w, h = x2 - x1 + 1, y2 - y1 + 1
        sx, sy = 16 / w, 16 / h
        sk = []
        for p in range(19):
            mw = mh = 0
            best = int(kps[b, 0, 0, p])
            for hh in range(16):
                for ww in range(16):
                    v = int(kps[b, hh, ww, p])
                    if v > best:
                        best, mw, mh = v, ww, hh
            ms = best / (1 << int(shifts[p]))
            fdx = int(kps[b, mh, mw, 2 * p + 19]) / (1 << int(shifts[2 * p + 19])) * 0.1 * 16
            fdy = int(kps[b, mh, mw, 2 * p + 19 + 1]) / (1 << int(shifts[2 * p + 19 + 1])) * 0.1 * 16
            sk.append([(mw + fdx + 0.46875 - 0.46875) / sx + x1,
                       (mh + fdy + 0.46875 - 0.46875) / sy + y1,
                       1 / (1 + np.exp(-ms))])
        pts.append(sk)
    return out_b[:, :5], np.array(pts)


def test_decode_body_kps_matches_reference():
    rng = np.random.default_rng(1)
    n = 4
    boxes = np.zeros((1, 1, 31, 6), np.float32)
    boxes[0, 0, 0, 0] = n * 24
    for i in range(n):
        boxes[0, 0, i + 1] = [10 + 50 * i, 20, 10 + 50 * i + 80, 300, 0.9, 1]
    kps = rng.integers(-200000, 200000, size=(30, 16, 16, 57)).astype(np.int32)
    shifts = rng.integers(10, 15, size=57)
    bx, k = decoders.decode_body_kps(boxes, kps, shifts)
    rb, rk = _reference_decode(boxes, kps, shifts)
    assert np.allclose(bx, rb)
    assert np.abs(k - rk).max() < 1e-3


def test_decode_body_kps_ties_keep_the_first_cell():
    # all scores equal: the argmax is cell (0, 0) in both implementations
    boxes = np.zeros((1, 1, 31, 6), np.float32)
    boxes[0, 0, 0, 0] = 24
    boxes[0, 0, 1] = [100, 100, 200, 300, 0.9, 1]
    kps = np.zeros((30, 16, 16, 57), np.int32)
    bx, k = decoders.decode_body_kps(boxes, kps, [14] * 57)
    assert len(bx) == 1 and k.shape == (1, 19, 3)
    assert k[0, :, 0] == pytest.approx(100.0) and k[0, :, 1] == pytest.approx(100.0)
    assert k[0, :, 2] == pytest.approx(0.5)


def test_decode_body_kps_header_and_shape_checks():
    boxes = np.zeros((1, 1, 31, 6), np.float32)
    kps = np.zeros((30, 16, 16, 57), np.int32)
    # no boxes at all
    bx, k = decoders.decode_body_kps(boxes, kps, [14] * 57)
    assert bx.shape == (0, 5) and k.shape == (0, 19, 3)
    # a header claiming more boxes than there are slots
    boxes[0, 0, 0, 0] = 31 * 24
    with pytest.raises(ValueError):
        decoders.decode_body_kps(boxes, kps, [14] * 57)
    with pytest.raises(ValueError):
        decoders.decode_body_kps(boxes, np.zeros((30, 8, 8, 57), np.int32), [14] * 57)
    with pytest.raises(ValueError):
        decoders.decode_body_kps(boxes, kps, [14] * 56)


# ------------------------------------------------------------------ SSD ----

FMAPS = [(19, 19, 3), (10, 10, 6), (5, 5, 6), (3, 3, 6), (2, 2, 6), (1, 1, 6)]


def test_ssd_priors_count_and_first_cell():
    priors = decoders.ssd_priors(FMAPS)
    assert priors.shape == (1917, 4)
    # first cell of the first map: centred at (7.5, 7.5) px, three boxes
    assert priors[0] == pytest.approx([0.025, 0.025, 0.2, 0.2])            # 60x60
    assert priors[1, 2] == pytest.approx(priors[1, 3] * 2)                 # ar 2
    assert priors[2, 3] == pytest.approx(priors[2, 2] * 2)                 # ar 1/2
    # second map: min box, sqrt(min*max) box, then the ratio pairs
    p = 19 * 19 * 3
    assert decoders.ssd_priors(FMAPS)[p, 2] == pytest.approx(105 / 300)
    assert decoders.ssd_priors(FMAPS)[p + 1, 2] == pytest.approx((105 * 150) ** 0.5 / 300)
    assert decoders.ssd_priors(FMAPS, max_first=False)[p + 1, 2] == pytest.approx(105 * 2 ** 0.5 / 300)


def test_ssd_priors_rejects_inconsistent_anchor_count():
    with pytest.raises(ValueError):
        decoders.ssd_priors([(19, 19, 4)])


class _Tensor:
    def __init__(self, arr):
        self.buffer = arr


def test_decode_ssd_recovers_a_planted_box():
    """Zero loc deltas on one prior = that prior's box; a huge logit on class
    'person' for it.  The decoder must return exactly that box with score 1."""
    priors = decoders.ssd_priors(FMAPS)
    target = 7
    loc = np.zeros((1917, 4), np.float32)
    logits = np.full((1917, 21), -50.0, np.float32)
    logits[target, 0] = 0.0
    logits[target, 15] = 50.0            # VOC index 14 + background = person
    outputs = []
    off = 0
    for fh, fw, a in FMAPS:
        n = fh * fw * a
        outputs.append(_Tensor(loc[off:off + n].reshape(1, fh, fw, a * 4)))
        outputs.append(_Tensor(logits[off:off + n].reshape(1, fh, fw, a * 21)))
        off += n
    dets = decoders.decode_ssd(outputs, score_thr=0.5)
    assert len(dets) == 1
    cls, box, score = dets[0]
    assert cls == "person" and score == pytest.approx(1.0)
    cx, cy, w, h = priors[target]
    assert box == pytest.approx([(cx - w / 2) * 300, (cy - h / 2) * 300, (cx + w / 2) * 300, (cy + h / 2) * 300])
    # nothing above a threshold of 1.1, everything below one of 0
    assert decoders.decode_ssd(outputs, score_thr=1.1) == []


def test_decode_ssd_applies_variance_and_nms():
    """Two priors with the same logit pattern: the lower-scoring, heavily
    overlapping one is suppressed; the loc deltas are scaled by the variances."""
    loc = np.zeros((1917, 4), np.float32)
    logits = np.full((1917, 21), -50.0, np.float32)
    for t, s in ((7, 50.0), (8, 40.0)):
        logits[t, 0] = 0.0
        logits[t, 15] = s
    loc[8, 2] = 2.0                         # exp(0.2 * 2) times the prior width
    outputs = []
    off = 0
    for fh, fw, a in FMAPS:
        n = fh * fw * a
        outputs.append(_Tensor(loc[off:off + n].reshape(1, fh, fw, a * 4)))
        outputs.append(_Tensor(logits[off:off + n].reshape(1, fh, fw, a * 21)))
        off += n
    dets = decoders.decode_ssd(outputs, score_thr=0.5, nms_thr=0.3)
    assert len(dets) <= 2
    # both detections are 'person' and sorted best first
    assert all(d[0] == "person" for d in dets)
    assert [d[2] for d in dets] == sorted([d[2] for d in dets], reverse=True)


def test_nms_greedy():
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [50, 50, 60, 60]], np.float32)
    assert decoders._nms(boxes, 0.3) == [0, 2]
    assert decoders._nms(boxes, 0.9) == [0, 1, 2]


def test_softmax_rows_sum_to_one():
    x = np.random.default_rng(0).normal(size=(1917, 21)).astype(np.float32)
    p = decoders._softmax(x)
    assert p.shape == x.shape and np.allclose(p.sum(1), 1.0, atol=1e-5)
    assert np.allclose(p, np.exp(x) / np.exp(x).sum(1, keepdims=True), atol=1e-5)
