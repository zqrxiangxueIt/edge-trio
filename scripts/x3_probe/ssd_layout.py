"""Read-only: find the output layout of the board's SSD on an image with a person."""
import itertools
import numpy as np
import cv2
from hobot_dnn import pyeasy_dnn as dnn

VOC = "aeroplane bicycle bird boat bottle bus car cat chair cow diningtable dog horse motorbike person pottedplant sheep sofa train tvmonitor".split()
img = cv2.imread("/tmp/_p.jpg")
H0, W0 = img.shape[:2]
m = dnn.load("/opt/hobot/model/x3/basic/ssd_mobilenetv1_300x300_nv12.bin")[0]
h = w = 300
s = min(w / W0, h / H0)
nw, nh = int(round(W0 * s)) & ~1, int(round(H0 * s)) & ~1
x0, y0 = ((w - nw) // 2) & ~1, ((h - nh) // 2) & ~1
tmp = np.zeros((h, w, 3), np.uint8)
tmp[y0:y0 + nh, x0:x0 + nw] = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA)
yuv = cv2.cvtColor(tmp, cv2.COLOR_BGR2YUV_I420)
uv = np.empty((h // 2, w), np.uint8)
uv[:, 0::2] = yuv[h:h + h // 4].reshape(h // 2, w // 2)
uv[:, 1::2] = yuv[h + h // 4:].reshape(h // 2, w // 2)
nv12 = np.ascontiguousarray(np.vstack((yuv[:h], uv)))
out = m.forward(nv12)
T = [(np.asarray(out[i].buffer)[0].astype(np.float64), np.asarray(out[i + 1].buffer)[0].astype(np.float64)) for i in range(0, len(out), 2)]

# SSD priors (Horizon default): steps, min/max sizes, aspect ratios, variance
steps = [15, 30, 60, 100, 150, 300]
mins, maxs = [60, 105, 150, 195, 240, 285], [-1, 150, 195, 240, 285, 300]
VAR = (0.1, 0.1, 0.2, 0.2)


def priors(fm):
    out = []
    for k, (st, mn, mx) in enumerate(zip(steps, mins, maxs)):
        ar = [1.0, 2.0, 0.5] + ([3.0, 1.0 / 3] if k > 0 else [])
        for i in range(fm[k][0].shape[0]):
            for j in range(fm[k][0].shape[1]):
                cx, cy = (j + 0.5) * st / 300.0, (i + 0.5) * st / 300.0
                for a in ar:
                    sr = np.sqrt(a)
                    out.append((cx, cy, mn * sr / 300.0, mn / sr / 300.0))
        if mx > 0:
            for i in range(fm[k][0].shape[0]):
                for j in range(fm[k][0].shape[1]):
                    out.append(((j + 0.5) * st / 300.0, (i + 0.5) * st / 300.0, np.sqrt(mn * mx) / 300.0, np.sqrt(mn * mx) / 300.0))
    return np.array(out)


P = priors(T)
print("priors:", P.shape[0])


def softmax(x, axis=-1):
    x = x - x.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=axis, keepdims=True)


for layout in ("anchor-major", "class-major"):
    for bg in (0, 20):
        rows = []
        pi = 0
        for k, (bx, sc) in enumerate(T):
            A, C = (3, 21) if sc.shape[2] == 63 else (6, 21)
            sc3 = sc.reshape(-1, sc.shape[2])
            bx3 = bx.reshape(-1, bx.shape[2])
            if layout == "anchor-major":
                lg = sc3.reshape(-1, A, C)
                bb = bx3.reshape(-1, A, 4)
            else:
                lg = np.stack([sc3[:, c::C] for c in range(C)], axis=2)
                bb = np.stack([bx3[:, c * (4 * A // C):][:, :A] if False else bx3[:, c::C] for c in range(4)], axis=2)
            pr = softmax(lg)
            fg = np.delete(pr, bg, axis=2)
            v = fg.max(-1)
            idx = np.argsort(v.ravel())[::-1][:3]
            for t in idx:
                n, a = np.unravel_index(t, v.shape)
                H, W = sc.shape[:2]
                y, x = n // W, n % W
                pidx = pi + y * W * A + a
                rows.append((float(v[n, a]), int(np.delete(np.arange(C), bg)[fg[n, a].argmax()]), (k, int(y), int(x), int(a)), pidx))
            pi += sc.shape[0] * sc.shape[1] * A
        rows.sort(reverse=True)
        print("\nlayout=%s bg=%d  top-4:" % (layout, bg))
        for r in rows[:4]:
            scv, c, loc, pidx = r
            if pidx < len(P):
                cx, cy, pw, ph = P[pidx]
                k, y, x, a = loc
                A = 3 if T[k][1].shape[2] == 63 else 6
                d = T[k][0].reshape(-1, T[k][0].shape[2])[y * T[k][1].shape[1] + x]
                dx, dy, dw, dh = (d[a * 4:(a + 1) * 4] * VAR) if layout == "anchor-major" else (d[0::3] * VAR if A == 3 else d[0::6] * VAR)
                bx_ = VAR[0] * dx * pw + cx
                by_ = VAR[1] * dy * ph + cy
                bw, bh = np.exp(VAR[2] * dw) * pw, np.exp(VAR[3] * dh) * ph
                box = [round(float((v - off) / sc_ * 300), 0) for v, off, sc_ in zip((bx_ - bw / 2, by_ - bh / 2, bx_ + bw / 2, by_ + bh / 2), (0, 0, 0, 0), (1, 1, 1, 1))]
            else:
                box = None
            print("   p=%.3f cls=%2d %-11s at %s  box(300px)=%s" % (scv, c, VOC[c] if 0 <= c < 20 else "?", loc, box))
