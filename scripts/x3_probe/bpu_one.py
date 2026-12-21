"""Read-only: which shipped models survive Model.forward() from Python? One process per model."""
import os, time, sys, faulthandler
import numpy as np
import cv2
faulthandler.enable()
from hobot_dnn import pyeasy_dnn as dnn

path = os.environ["MODEL"]
m = dnn.load(path)[0]
_, _, h, w = tuple(m.inputs[0].properties.shape)
IMG = cv2.imread("/opt/tros/humble/lib/dnn_benchmark_example/config/test0.jpg")
ih, iw = IMG.shape[:2]
s = min(w / iw, h / ih)
nw, nh = int(round(iw * s)) & ~1, int(round(ih * s)) & ~1
x0, y0 = ((w - nw) // 2) & ~1, ((h - nh) // 2) & ~1
tmp = np.zeros((h, w, 3), np.uint8)
tmp[y0:y0 + nh, x0:x0 + nw] = cv2.resize(IMG, (nw, nh), interpolation=cv2.INTER_AREA)
yuv = cv2.cvtColor(tmp, cv2.COLOR_BGR2YUV_I420)
U = yuv[h:h + h // 4].reshape(h // 2, w // 2)
Vv = yuv[h + h // 4:].reshape(h // 2, w // 2)
uv = np.empty((h // 2, w), np.uint8)
uv[:, 0::2] = U
uv[:, 1::2] = Vv
nv12 = np.ascontiguousarray(np.vstack((yuv[:h], uv)))
sys.stdout.write("%s in=%dx%d nv12=%s ... " % (os.path.basename(path), w, h, nv12.shape))
sys.stdout.flush()
ts = []
try:
    for _ in range(10):
        t0 = time.perf_counter()
        out = m.forward(nv12)
        ts.append((time.perf_counter() - t0) * 1000)
except Exception as e:
    print("raised %s: %s" % (type(e).__name__, str(e)[:200]))
    sys.exit(3)
ts = np.array(ts[2:])
print("OK x%d: p50 %.1f mean %.1f min %.1f ms => %.1f fps | outs: %s" % (
    len(ts), np.percentile(ts, 50), ts.mean(), ts.min(), 1000 / ts.mean(),
    ["%s%s" % (o.buffer.dtype, tuple(o.buffer.shape)) for o in out]))
for i, o in enumerate(out[:6]):
    b = np.asarray(o.buffer, np.float64)
    print("   out[%d] min=%.3f max=%.3f mean=%.3f" % (i, b.min(), b.max(), b.mean()))
