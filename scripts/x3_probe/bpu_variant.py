"""Read-only: find the input convention of hobot_dnn 2.3.0 Model.forward(). One variant per process.
VARIANT env: 1 (h*3/2, w) | 2 (1, h*3/2, w) | 3 Y plane + U + V planes as (1,3,h,w) | 4 (h*3, w) padded to 3hw."""
import os, time, sys
import numpy as np
import cv2
from hobot_dnn import pyeasy_dnn as dnn

V = int(os.environ.get("VARIANT", "1"))
NAME = os.environ.get("MODEL", "ssd")
P = {
    "ssd": "/opt/hobot/model/x3/basic/ssd_mobilenetv1_300x300_nv12.bin",
    "kps": "/opt/tros/humble/lib/dnn_benchmark_example/config/X3/multitask_body_kps_960x544.hbm",
    "y8": "/opt/hobot/model/x3/basic/yolov8n_640x640_nv12.bin",
}[NAME]
IMG = cv2.imread("/opt/tros/humble/lib/dnn_benchmark_example/config/test0.jpg")


def planes(img, w, h):
    """letterbox -> Y (h,w), U (h/2,w/2), V (h/2,w/2)"""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(round(iw * s)) & ~1, int(round(ih * s)) & ~1
    x0, y0 = ((w - nw) // 2) & ~1, ((h - nh) // 2) & ~1
    tmp = np.zeros((h, w, 3), np.uint8)
    tmp[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    yuv = cv2.cvtColor(tmp, cv2.COLOR_BGR2YUV_I420)
    return yuv[:h], yuv[h:h + h // 4].reshape(h // 2, w // 2), yuv[h + h // 4:].reshape(h // 2, w // 2)


def nv12(Y, U, V):
    h, w = Y.shape
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = U
    uv[:, 1::2] = V
    return np.ascontiguousarray(np.vstack((Y, uv)))


m = dnn.load(P)[0]
_, _, h, w = tuple(m.inputs[0].properties.shape)
Y, U, Vv = planes(IMG, w, h)
n12 = nv12(Y, U, Vv)
if V == 1:
    arr = n12
elif V == 2:
    arr = n12[None]
elif V == 3:
    big = np.zeros((3, h, w), np.uint8)
    big[0] = Y
    big[1, ::2, ::2] = U
    big[2, 1::2, 1::2] = Vv
    arr = big[None]
else:
    arr = np.ascontiguousarray(np.vstack((n12, np.zeros((h * 3 - n12.shape[0], w), np.uint8))))
sys.stdout.write("variant %d arr%s nbytes=%d (3hw=%d, 1.5hw=%d) ... " % (V, arr.shape, arr.nbytes, 3 * h * w, 3 * h * w // 2))
sys.stdout.flush()
try:
    out = m.forward(arr)
except Exception as e:
    print("raised %s: %s" % (type(e).__name__, str(e)[:300]))
    sys.exit(3)
ts = []
for _ in range(30):
    t0 = time.perf_counter()
    out = m.forward(arr)
    ts.append((time.perf_counter() - t0) * 1000)
ts = np.array(ts)
print("OK forward x30: min %.1f p50 %.1f mean %.1f max %.1f ms => %.1f fps" % (
    ts.min(), np.percentile(ts, 50), ts.mean(), ts.max(), 1000 / ts.mean()))

if NAME == "ssd":
    best = []
    for i in range(0, len(out), 2):
        b, s = np.asarray(out[i].buffer, np.float64), np.asarray(out[i + 1].buffer, np.float64)
        H, W = b.shape[1:3]
        A = b.shape[3] // 4
        per = s.shape[3] // A
        for a in range(A):
            sc = s[0, :, :, a * per:(a + 1) * per][..., 1:]
            val = sc.max(-1)
            y, x = np.unravel_index(val.argmax(), val.shape)
            best.append((round(float(val[y, x]), 3), int(sc[y, x].argmax(-1)), [round(float(v), 2) for v in b[0, y, x, a * 4:(a + 1) * 4].ravel()]))
    best.sort(reverse=True)
    VOC = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
    print("  SSD top-6:", [(sc, VOC[c] if 0 <= c < 20 else c, bx) for sc, c, bx in best[:6]])
elif NAME in ("y8",):
    # yolov8 decode-less: out[0] (1,80,80,80) float32 class scores, out[1] (1,80,80,64) int32 xywh (DFL)
    cls = np.asarray(out[0].buffer).reshape(3, -1, 80)  # (levels, anchors, 80)
    for lv in range(3):
        mx = cls[lv].max(-1)
        print("  level %d anchors=%d  max cls score %.3f  mean %.4f  anchors>0.5: %d  argmax=%d" % (
            lv, cls[lv].shape[0], mx.max(), cls[lv].mean(), int((mx > 0.5).sum()), int(cls[lv].argmax(-1)[mx.argmax()])))
else:
    o0, o1 = np.asarray(out[0].buffer, np.float64), np.asarray(out[1].buffer, np.float64)
    print("  out[0] top rows:", np.round(o0[0, 0, :4], 1).tolist())
    print("  out[1] top rows:", np.round(o1[0, 0, :4], 3).tolist())
