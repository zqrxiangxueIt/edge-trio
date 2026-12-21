"""Read-only: does the board's SSD see the person once the NV12 rows are padded to an aligned stride?"""
import numpy as np
import cv2
from hobot_dnn import pyeasy_dnn as dnn

VOC = "bg aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
img = cv2.imread("/tmp/_p.jpg")
H0, W0 = img.shape[:2]
m = dnn.load("/opt/hobot/model/x3/basic/ssd_mobilenetv1_300x300_nv12.bin")[0]
h = w = 300


def bgr_to_planes(im, w, h):
    s = min(w / im.shape[1], h / im.shape[0])
    nw, nh = int(round(im.shape[1] * s)) & ~1, int(round(im.shape[0] * s)) & ~1
    x0, y0 = ((w - nw) // 2) & ~1, ((h - nh) // 2) & ~1
    tmp = np.zeros((h, w, 3), np.uint8)
    tmp[y0:y0 + nh, x0:x0 + nw] = cv2.resize(im, (nw, nh), interpolation=cv2.INTER_AREA)
    yuv = cv2.cvtColor(tmp, cv2.COLOR_BGR2YUV_I420)
    Y = yuv[:h]
    U = yuv[h:h + h // 4].reshape(h // 2, w // 2)
    V = yuv[h + h // 4:].reshape(h // 2, w // 2)
    return Y, U, V


def nv12_strided(Y, U, V, ws, hs, pad_val=None):
    """NV12 with row stride ws and height hs (image in the top-left)."""
    h, w = Y.shape
    Yp = np.full((hs, ws), 128 if pad_val is None else pad_val, np.uint8)
    Yp[:h, :w] = Y
    uv = np.empty((h // 2, w), np.uint8)
    uv[:, 0::2] = U
    uv[:, 1::2] = V
    UVp = np.full((hs // 2, ws), 128 if pad_val is None else pad_val, np.uint8)
    UVp[: h // 2, :w] = uv
    return Yp, UVp


def top_dets(out):
    best = []
    for i in range(0, len(out), 2):
        bx = np.asarray(out[i].buffer)[0].astype(np.float64)
        sc = np.asarray(out[i + 1].buffer)[0].astype(np.float64)
        A = sc.shape[2] // 21
        lg = sc.reshape(-1, A, 21)
        pr = np.exp(lg - lg.max(-1, keepdims=True))
        pr /= pr.sum(-1, keepdims=True)
        v = pr[..., 1:].max(-1)
        n, a = np.unravel_index(v.argmax(), v.shape)
        H, W = sc.shape[:2]
        best.append((float(v[n, a]), int(pr[n, a, 1:].argmax()) + 1, (i // 2, n // W, n % W, a)))
    best.sort(reverse=True)
    return best[:3]


Y, U, V = bgr_to_planes(img, w, h)
tests = [
    ("stride 300 (=w), h 300", lambda: np.vstack((Y, np.dstack((U, V)).reshape(h // 2, w)))),
]
for ws in (304, 320):
    Yp, UVp = nv12_strided(Y, U, V, ws, 300)
    tests.append(("stride %d, h 300" % ws, lambda Yp=Yp, UVp=UVp: np.vstack((Yp, UVp))))
for ws in (320,):
    Yp, UVp = nv12_strided(Y, U, V, ws, 320)
    tests.append(("stride %d, h 320" % ws, lambda Yp=Yp, UVp=UVp: np.vstack((Yp, UVp))))

for name, fn in tests:
    n12 = np.ascontiguousarray(fn(), dtype=np.uint8)
    # pad the buffer up to 3*h*w bytes so the binding never over-reads
    buf = np.zeros(h * 3 * w, np.uint8)
    flat = n12.reshape(-1)
    buf[: min(len(flat), len(buf))] = flat[: len(buf)]
    try:
        out = m.forward(buf)
        d = top_dets(out)
        print("%-22s bytes=%6d -> %s" % (name, n12.size, " | ".join("%s %.2f @%s" % (VOC[c], p, loc) for p, c, loc in d)))
    except Exception as e:
        print("%-22s FAILED %s %s" % (name, type(e).__name__, e))
