"""Synthetic COCO-17 skeletons for the activity tests: no model, no device.

Coordinates are image pixels (x right, y down).  Every builder returns a
(17, 3) float array; invisible points are [-1, -1, 0] as on the wire.
Proportions are an adult's, in torso lengths (shoulder centre to hip centre):
hip to floor ~1.7 standing and ~0.9 sitting on a chair, shoulder width ~0.8.
"""

import math

import numpy as np

NOSE = 0
L_EYE, R_EYE = 1, 2
L_EAR, R_EAR = 3, 4
L_SHOULDER, R_SHOULDER = 5, 6
L_ELBOW, R_ELBOW = 7, 8
L_WRIST, R_WRIST = 9, 10
L_HIP, R_HIP = 11, 12
L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16

LEFT_RIGHT = ((L_EYE, R_EYE), (L_EAR, R_EAR), (L_SHOULDER, R_SHOULDER),
              (L_ELBOW, R_ELBOW), (L_WRIST, R_WRIST), (L_HIP, R_HIP),
              (L_KNEE, R_KNEE), (L_ANKLE, R_ANKLE))
LEFT = (L_EYE, L_EAR, L_SHOULDER, L_ELBOW, L_WRIST, L_HIP, L_KNEE, L_ANKLE)
RIGHT = (R_EYE, R_EAR, R_SHOULDER, R_ELBOW, R_WRIST, R_HIP, R_KNEE, R_ANKLE)
TORSO = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
LOWER = (L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)          # what a desk hides
LEGS = (L_HIP, R_HIP) + LOWER
LIMBS = (L_ELBOW, R_ELBOW, L_WRIST, R_WRIST) + LOWER


def blank() -> np.ndarray:
    """17 invisible points."""
    return np.tile(np.array([-1.0, -1.0, 0.0]), (17, 1))


def put(kps: np.ndarray, i: int, x: float, y: float, c: float = 0.9) -> None:
    kps[i] = (x, y, c)


def hide(kps: np.ndarray, idxs) -> np.ndarray:
    """Make points invisible the way the wire does: [-1, -1, 0]."""
    for i in idxs:
        kps[i] = (-1.0, -1.0, 0.0)
    return kps


def _dir(deg: float) -> tuple[float, float]:
    """Unit vector for an angle from 'down' (0) toward +x (90), in image coords."""
    r = math.radians(deg)
    return math.sin(r), math.cos(r)


def side_view(hip=(300.0, 300.0), torso: float = 60.0, tilt: float = 0.0,
              hip_deg: float = 180.0, knee_deg: float = 180.0, thigh: float = 55.0,
              shin: float = 50.0, side: str = "both", arms: bool = False,
              conf: float = 0.9) -> np.ndarray:
    """Sagittal-plane doll.  `tilt` leans the torso forward (0 upright, 90 flat);
    `hip_deg` / `knee_deg` are the interior joint angles (180 = straight).
    Both sides share one projection; `side` picks which keypoints carry it."""
    kps = blank()
    hx, hy = hip
    up = _dir(180.0 - tilt)
    s = (hx + torso * up[0], hy + torso * up[1])
    nose = (s[0] + 0.35 * torso * up[0], s[1] + 0.35 * torso * up[1])
    # thigh swings forward from the torso direction by the hip angle
    th_ang = (180.0 - tilt) - hip_deg
    k = (hx + thigh * _dir(th_ang)[0], hy + thigh * _dir(th_ang)[1])
    sh_ang = th_ang - (180.0 - knee_deg)
    a = (k[0] + shin * _dir(sh_ang)[0], k[1] + shin * _dir(sh_ang)[1])
    sides = {"left": (L_SHOULDER, L_HIP, L_KNEE, L_ANKLE),
             "right": (R_SHOULDER, R_HIP, R_KNEE, R_ANKLE)}
    chosen = [sides["left"], sides["right"]] if side == "both" else [sides[side]]
    for si, hi, ki, ai in chosen:
        put(kps, si, s[0], s[1], conf)
        put(kps, hi, hx, hy, conf)
        put(kps, ki, k[0], k[1], conf)
        put(kps, ai, a[0], a[1], conf)
    put(kps, NOSE, nose[0], nose[1], conf)
    if arms:
        for si, ei, wi in ((L_SHOULDER, L_ELBOW, L_WRIST), (R_SHOULDER, R_ELBOW, R_WRIST)):
            if kps[si, 2] > 0:
                put(kps, ei, s[0] + 8, s[1] + 28, conf)
                put(kps, wi, s[0] + 10, s[1] + 52, conf)
    return kps


def front_view(hip=(300.0, 300.0), torso: float = 60.0, shoulder_w: float = 48.0,
               hip_w: float = 30.0, knee_dy: float = 55.0, ankle_dy: float = 50.0,
               leg_w: float = 20.0, torso_short: float = 1.0, arms: bool = True,
               conf: float = 0.9) -> np.ndarray:
    """Coronal-plane doll facing the camera.  `torso_short` < 1 shortens the
    torso in the image (bending toward the camera); `knee_dy` / `ankle_dy` are
    the vertical hip-to-knee and knee-to-ankle distances (sitting: small knee_dy)."""
    kps = blank()
    cx, hy = hip
    sy = hy - torso * torso_short
    put(kps, NOSE, cx, sy - 0.35 * torso * torso_short, conf)
    put(kps, L_SHOULDER, cx - shoulder_w / 2, sy, conf)
    put(kps, R_SHOULDER, cx + shoulder_w / 2, sy, conf)
    put(kps, L_HIP, cx - hip_w / 2, hy, conf)
    put(kps, R_HIP, cx + hip_w / 2, hy, conf)
    ky = hy + knee_dy
    ay = ky + ankle_dy
    put(kps, L_KNEE, cx - leg_w / 2, ky, conf)
    put(kps, R_KNEE, cx + leg_w / 2, ky, conf)
    put(kps, L_ANKLE, cx - leg_w / 2, ay, conf)
    put(kps, R_ANKLE, cx + leg_w / 2, ay, conf)
    if arms:
        for sgn in (-1, 1):
            ex = cx + sgn * (shoulder_w / 2 + 6)
            put(kps, L_ELBOW if sgn < 0 else R_ELBOW, ex, sy + 26, conf)
            put(kps, L_WRIST if sgn < 0 else R_WRIST, ex + sgn * 2, sy + 50, conf)
    return kps


def box_of(kps: np.ndarray, pad: float = 8.0, bottom: float | None = None) -> list[float]:
    """Axis-aligned box around the visible points (plus `pad`), `bottom` overrides y2."""
    vis = kps[kps[:, 2] > 0]
    x1, y1 = vis[:, 0].min() - pad, vis[:, 1].min() - pad
    x2 = max(vis[:, 0].max() + pad, x1 + 1.0)
    y2 = vis[:, 1].max() + pad if bottom is None else bottom
    return [float(x1), float(y1), float(x2), float(max(y2, y1 + 1.0))]


def mirror(kps: np.ndarray, axis: float | None = None) -> np.ndarray:
    """Mirror left/right: swap each pair's keypoints and reflect x about `axis`
    (default: the mid x of the visible points)."""
    out = kps.copy()
    if axis is None:
        vis = kps[kps[:, 2] > 0]
        axis = float(vis[:, 0].min() + vis[:, 0].max()) / 2
    for l, r in LEFT_RIGHT:
        out[l], out[r] = kps[r].copy(), kps[l].copy()
    vis = out[:, 2] > 0
    out[vis, 0] = 2 * axis - out[vis, 0]
    return out


def only(kps: np.ndarray, idxs) -> np.ndarray:
    """Keep only `idxs` visible."""
    return hide(kps, [i for i in range(17) if i not in set(idxs)])


def jitter(kps: np.ndarray, rng: np.random.Generator, sigma: float = 0.5) -> np.ndarray:
    """Gaussian pixel jitter on the visible points (independent per frame)."""
    out = kps.copy()
    vis = out[:, 2] > 0
    out[vis, :2] += rng.normal(0.0, sigma, (int(vis.sum()), 2))
    return out


def shifted(kps: np.ndarray, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
    out = kps.copy()
    vis = out[:, 2] > 0
    out[vis, 0] += dx
    out[vis, 1] += dy
    return out


def times(t0: float, seconds: float, fps: float = 15.0) -> list[float]:
    """Record times at `fps` covering `seconds` (inclusive of both ends)."""
    n = int(round(seconds * fps))
    return [t0 + i / fps for i in range(n + 1)]


def person_rec(pid: int, kps: np.ndarray, box=None) -> dict:
    """One `obs` person entry as a dict (what a decoded record looks like)."""
    return {"id": pid, "box": [float(v) for v in (box_of(kps) if box is None else box)], "kps": kps}


# ------------------------------------------------------------- ready poses --

def standing_front(hip=(300.0, 300.0), **kw) -> np.ndarray:
    return front_view(hip, **kw)


def sitting_side(hip=(300.0, 250.0), **kw) -> np.ndarray:
    """On a chair, seen from the side: thighs forward, shins down, torso upright."""
    return side_view(hip, hip_deg=90.0, knee_deg=90.0, **kw)


def sitting_front(hip=(300.0, 250.0), **kw) -> np.ndarray:
    """On a chair, facing the camera: knees just below the hips, shins down."""
    return front_view(hip, knee_dy=12.0, ankle_dy=42.0, **kw)


def lying_side(hip=(300.0, 400.0), **kw) -> np.ndarray:
    """Flat on the back or the floor, seen from the side: torso horizontal, legs straight."""
    return side_view(hip, tilt=90.0, **kw)


def squat_side(hip=(300.0, 380.0), **kw) -> np.ndarray:
    """Deep squat from the side: hips near the heels, knees folded, torso leaning."""
    return side_view(hip, tilt=35.0, hip_deg=40.0, knee_deg=40.0, **kw)


def bend_side(hip=(300.0, 240.0), **kw) -> np.ndarray:
    """Bending over from the side: torso at 60 degrees, legs straight, hips high."""
    return side_view(hip, tilt=60.0, hip_deg=120.0, **kw)


def recline_sofa(hip=(300.0, 250.0), **kw) -> np.ndarray:
    """Sprawled on a sofa from the side: leaning back 40 degrees, legs bent, hips low."""
    return side_view(hip, tilt=-40.0, hip_deg=130.0, knee_deg=100.0, **kw)
