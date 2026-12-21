"""Read-only: does the X3 hardware JPEG decoder work from Python, and how fast is it vs cv2?"""
import time, inspect
import numpy as np
import cv2
from hobot_vio import libsrcampy as sp

cap = cv2.VideoCapture(8)
cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
cap.set(3, 1280); cap.set(4, 720)
ok, frame = cap.read(); cap.release()
for w in (1280, 960):
    img = cv2.resize(frame, (w, w * 9 // 16), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    open("/tmp/_t.jpg", "wb").write(buf.tobytes())
    h = img.shape[0]
    t0 = time.perf_counter()
    for _ in range(20):
        cv2.imdecode(buf, cv2.IMREAD_COLOR)
    t_cv = (time.perf_counter() - t0) / 20 * 1000
    print("\n%dx%d jpeg %.1f KB | cv2.imdecode %.1f ms" % (w, h, len(buf) / 1024, t_cv))
    try:
        print("  Decoder.decode doc:", (sp.Decoder.decode.__doc__ or "").strip()[:200])
        d = sp.Decoder()
        for vt in (3, 1):
            try:
                ret = d.decode("/tmp/_t.jpg", 0, vt, w, h)
                print("  hw decode(file) type=%d ret=%s" % (vt, ret))
                break
            except Exception as e:
                print("  hw decode type=%d failed: %s %s" % (vt, type(e).__name__, str(e)[:120]))
        out = d.get_img()
        print("  get_img ->", type(out), getattr(out, "shape", None), getattr(out, "dtype", None))
        ts = []
        for _ in range(20):
            t0 = time.perf_counter()
            d.decode("/tmp/_t.jpg", 0, vt, w, h)
            out = d.get_img()
            ts.append((time.perf_counter() - t0) * 1000)
        print("  hw decode+get_img: p50 %.1f ms  min %.1f ms" % (np.median(ts), min(ts)))
        if isinstance(out, (bytes, bytearray)):
            nv12 = np.frombuffer(out, np.uint8)[: w * h * 3 // 2]
        else:
            nv12 = np.asarray(out, np.uint8).reshape(-1)[: w * h * 3 // 2]
        y = nv12[: w * h].reshape(h, w)
        print("  Y plane mean=%.1f (cv2 gray mean=%.1f)" % (y.mean(), cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).mean()))
        d.close()
    except Exception as e:
        import traceback
        traceback.print_exc()
import os
os.remove("/tmp/_t.jpg")
