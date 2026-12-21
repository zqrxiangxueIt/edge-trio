"""Read-only BPU benchmark (hobot_dnn 2.3.0 object API), NV12 input. Writes nothing to disk."""
import time
import numpy as np
import cv2
from hobot_dnn import pyeasy_dnn as dnn

M = "/opt/tros/humble/lib"
MODELS = [
    ("body_kps_960x544", M + "/dnn_benchmark_example/config/X3/multitask_body_kps_960x544.hbm"),
    ("body_head_face_hand_kps_960x544", M + "/mono2d_body_detection/config/multitask_body_head_face_hand_kps_960x544.hbm"),
    ("handLMKs", M + "/hand_lmk_detection/config/handLMKs.hbm"),
    ("yolov8n_640", "/opt/hobot/model/x3/basic/yolov8n_640x640_nv12.bin"),
    ("yolov10n_640", "/opt/hobot/model/x3/basic/yolov10n_640x640_nv12.bin"),
    ("ssd_mobilenetv1_300", "/opt/hobot/model/x3/basic/ssd_mobilenetv1_300x300_nv12.bin"),
]
IMG = cv2.imread("/opt/tros/humble/lib/dnn_benchmark_example/config/test0.jpg")   # 1600x2400 street scene
print("sample image:", IMG.shape)


def to_nv12(img, w, h):
    """Letterbox (keep aspect, pad) then BGR -> NV12, returned as (h*3/2, w)."""
    ih, iw = img.shape[:2]
    s = min(w / iw, h / ih)
    nw, nh = int(round(iw * s)) & ~1, int(round(ih * s)) & ~1
    canvas = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
    ox, oy = (w - nw) // 2, (h - nh) // 2
    x0, y0 = (ox & ~1), (oy & ~1)
    tmp = np.zeros((h, w, 3), np.uint8)
    tmp[y0:y0 + nh, x0:x0 + nw] = canvas
    yuv = cv2.cvtColor(tmp, cv2.COLOR_BGR2YUV_I420)
    Y = yuv[:h]
    U = yuv[h:h + h // 4].reshape(h // 2, w // 2)
    V = yuv[h + h // 4:].reshape(h // 2, w // 2)
    uv = np.empty((h // 2, w), dtype=np.uint8)
    uv[:, 0::2] = U
    uv[:, 1::2] = V
    return np.ascontiguousarray(np.vstack((Y, uv))), (s, x0, y0)


results = {}
for name, path in MODELS:
    print("\n=== %s ===" % name)
    try:
        t0 = time.perf_counter()
        m = dnn.load(path)[0]
        t_load = (time.perf_counter() - t0) * 1000
        inp = m.inputs[0]
        shp = tuple(inp.properties.shape)
        _, _, h, w = shp
        print("  load %.0f ms | in dtype=%s layout=%s shape=%s | estimate_latency=%s | outs=%d" % (
            t_load, inp.properties.dtype, inp.properties.layout, shp, m.estimate_latency, len(m.outputs)))
        for i, o in enumerate(m.outputs):
            print("    out[%d] %s %s %s scale=%s" % (i, tuple(o.properties.shape), o.properties.dtype,
                                                   o.properties.layout,
                                                   "none" if o.properties.scale_data is None or len(o.properties.scale_data) == 0 else len(o.properties.scale_data)))
        t0 = time.perf_counter()
        nv12, _ = to_nv12(IMG, w, h)
        t_prep = (time.perf_counter() - t0) * 1000
        out = m.forward(nv12)
        call = lambda: m.forward(nv12)
        ts = []
        for _ in range(30):
            t0 = time.perf_counter()
            out = call()
            ts.append((time.perf_counter() - t0) * 1000)
        ts = np.array(ts)
        print("  prep (letterbox+BGR->NV12 %dx%d): %.1f ms" % (w, h, t_prep))
        print("  forward x30: min %.1f  p50 %.1f  mean %.1f  max %.1f ms  => %.1f fps" % (
            ts.min(), np.percentile(ts, 50), ts.mean(), ts.max(), 1000.0 / ts.mean()))
        results[name] = (out, ts)
        for i, o in enumerate(out):
            b = np.asarray(o.buffer, np.float64)
            print("    out[%d] %s min=%.3f max=%.3f mean=%.3f" % (i, o.buffer.shape, b.min(), b.max(), b.mean()))
    except Exception as e:
        import traceback
        traceback.print_exc()

# sanity: does SSD see a person in the sample image?  (class 0 in VOC ordering = aeroplane ...)
try:
    out = results["ssd_mobilenetv1_300"][0]
    best = []
    for i in range(0, len(out), 2):
        b, s = np.asarray(out[i].buffer, np.float64), np.asarray(out[i + 1].buffer, np.float64)
        H, W, A = b.shape[1:4]
        for a in range(A):
            sc = s[0, :, :, a * 63:(a + 1) * 63][..., 1:]
            cls = sc.argmax(-1)
            val = sc.max(-1)
            y, x = np.unravel_index(val.argmax(), val.shape)
            best.append((float(val[y, x]), int(cls[y, x]), b[0, y, x, a * 4:(a + 1) * 4].round(3).tolist()))
    best.sort(reverse=True)
    print("\nSSD top-8 (score, voc_class_id, box):")
    for r in best[:8]:
        print("   ", r)
except Exception as e:
    import traceback
    traceback.print_exc()
print("\nsoc temp: %s" % open("/sys/class/thermal/thermal_zone0/temp").read().strip())
