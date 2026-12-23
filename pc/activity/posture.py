"""Posture from COCO-17 keypoints: geometric rules plus second-based hysteresis.

Labels (docs/design.md 5.2): ``standing``, ``sitting``, ``lying``,
``squat_or_bend``, ``unknown``.  A keypoint counts as visible only with
``c > 0`` and finite coordinates; the producer has already blanked
low-confidence points (design 3.2), so there is no second threshold here.

Rules
-----
All lengths are in torso lengths (shoulder centre to hip centre), so nothing
depends on resolution or distance.  ``foot_y`` is the ankle height when the
ankles are visible, else the bottom of the person box.
``hip_frac = (foot_y - hip_y) / torso_len`` is how far the hips are above
that foot point.  With a trustworthy foot point (ankles visible and the box
bottom well inside the frame), first match wins:

1. ``unknown``        fewer than 3 of the 4 shoulder/hip points visible, or a
                      torso shorter than ``min_torso_px``
2. ``lying``          torso tilted >= ``lie_torso_deg`` from the vertical and
                      (hips on the ground: ``hip_frac <= lie_hip_frac``, or box
                      wide); or tilted >= ``lie_torso_deg_box`` and box wide.
                      "Wide" = width >= ``lie_box_ratio`` x height.  NEVER when
                      it is a seated forward lean: legs bent, hips at seat
                      height, shoulders over the knees, tilt < ``lie_seated_deg``
3. ``squat_or_bend``  hips within ``squat_hip_frac`` of the foot point with a
                      bent torso or bent legs; or a bent torso with the hips
                      high (bending over, straight legs); or a foreshortened
                      torso with bent legs (frontal squat); or leaning
                      forward onto bent legs with the hips low.  Never by the
                      knee angle alone: a chair sit in profile has knees as
                      folded as a squat's (measured, see below)
4. ``sitting``        legs in a seated shape: at least one leg whose hip, knee
                      and ankle are visible is "seated" (a bent knee, or a
                      thigh that is horizontal in the image, or a thigh much
                      shorter than the shin -- pointing at the camera), and
                      either every complete leg is seated or the hips are low;
                      or no complete leg visible and the hips low (hidden
                      behind a desk or table)
5. ``standing``       everything else

"Torso bent" = tilt >= ``bend_torso_deg`` from the vertical, either way, or
``torso_len / shoulder_width <= bend_torso_width_ratio`` (frontal view: the
shoulders drop toward the hips).  "Legs bent" = a visible knee angle at or
below ``sit_knee_deg``.

Why the legs and not ``hip_frac`` decide sitting (measured 2026-12-22 on real
GPU keypoints, YOLO11n-pose on 46 COCO stills: 30 standing and 15 sitting
frames with complete legs): the models put the "hips" lower than the joint,
so ``hip_frac`` is 1.15-1.95 standing and 0.29-1.29 sitting on a chair -- the
two overlap, and the old rule ``hips_low or legs_bent`` called a standing
person with straight legs "sitting" whenever the hips came out low (on the
BPU model's keypoints that was 16 of 53 standing persons).  What does
separate them: standing legs have a vertical, full-length thigh (horizontal
share 0.00-0.40, thigh/shin 0.89-1.24, knee 150-180 deg) while a seated leg
has a bent knee (2-150 deg), or a thigh pointing sideways (horizontal share
0.60-0.86 when the knee alone does not catch it), or a thigh foreshortened
toward the camera (thigh/shin 0.30-0.50 from the front).  A straight, vertical leg means "not all legs seated", so a
standing person with one knee bent (walking, a tennis serve) reads as sitting
only when the hips also come out low.

Why the knee angle does not make a squat (measured 2026-12-22 on the desk set
of ``data/room_scale/pi_desk_20261222``, not in the repo: 6 stills 2 s apart,
a person seated at a desk 3 m away, in profile, backlit; the BPU body model
and the GPU model on the same frames): a chair sit seen from the side has
horizontal thighs (horizontal share 0.96-1.00) and knees at 74-86 deg on the
GPU's keypoints and 46-82 deg on the BPU's -- one BPU ankle lands on the chair
base, under the hips, and folds its knee to 46-61 deg -- with the hips
0.76-0.98 torso above the ankles.  The former rule "knees folded (<= 75 deg)
with the hips low (<= ``sit_hip_frac``)" therefore called 4 of the 6 BPU
frames and 2 of the 6 GPU frames ``squat_or_bend``, and with hysteresis the
prolonged-sit reminder would never have fired on someone sitting at a desk:
``sit_hip_frac`` is by definition the range of a chair sit.  A squat is
recognised by its hips (``squat_hip_frac``), its torso, or its frontal
foreshortening.  A squat held with the thighs level and the hips at seat
height (a wall sit) is the shape of sitting on these keypoints and reads
``sitting``; the design accepts the squat/sit confusion (design 5.2).  No
real squat has been measured: the squat poses in the tests are synthetic.

Without a trustworthy foot point
-------------------------------
Feet out of frame (``frame_h`` given, box bottom within ``edge_margin_frac``
of the frame height, no ankle visible) or no leg keypoint at all: ``hip_frac``
says nothing (the box ends at the frame edge, at a desk, or at the hips).
Then lying needs a clearly horizontal body (tilt >= ``lie_torso_deg_box`` and
width >= ``lie_box_ratio`` x height, or ``lie_box_ratio_hidden`` with no leg
point at all); a torso tilted >= ``lie_torso_deg`` that is not that wide is
lying-or-bent-over-a-desk and is reported ``unknown``; a bent torso is
``squat_or_bend``; feet out of frame otherwise ``unknown``; and with the legs
hidden behind something but the box well inside the frame, sitting is judged
from the shoulders and hips alone (design 5.2).

Why so careful about lying: the fall alert fires on lying at a floor or desk
location, and the seated forward lean used to be labelled lying -- it has a
tilted torso and hips as low as any seated person.

Assumptions -- these have NOT been validated; M2 tunes them on the GPU
reference records (design 5.2, 8).  What little has been measured is last.
---------------------------------------------------------------------------
* The camera is roughly level with a standing person's chest, 2-4 m away
  (design 7): an upright torso is vertical in the image and the bottom of the
  box is the feet or the ground.  At that range a torso is 100 px or more.
* Proportions of an adult: torso ~0.3 x body height, hips ~0.85 m above the
  ground standing and ~0.45 m sitting.  On the models' keypoints the "hips"
  sit lower than the joint, so ``hip_frac`` measured 1.15-1.95 standing and
  0.29-1.29 on a chair (see above); it is only used when no leg is complete,
  and for the low hips of a squat (~0.5) or a lie.
* A normal torso is ~1.2-1.5 shoulder widths long in a frontal view; bending
  toward the camera shortens it below 0.9.
* Known confusions, accepted by design 5.2: a frontal squat or bend looks
  like sitting; a standing person hidden behind a waist-high obstacle has the
  hips at the bottom of the visible body and reads as sitting; lying along the
  optical axis (head toward the camera) looks like a short standing person.
* Measured once on real GPU keypoints (PC pose model, 15 fps, the two curl
  clips in ``videos/``; side and three-quarter views, upper body only): an
  upright torso tilts 2-4 degrees; ``torso_len / shoulder_width`` is 2.8-3.0
  in those views, so ``bend_torso_width_ratio`` (0.9) only ever fires in a
  frontal view, where it has NOT been measured.  The detector box stopped
  10-37 px (1.3-3.4 % of 1080 px) short of the frame edge on ``curl_a``.
* Measured 2026-12-22 on the COCO stills of ``b_edge/selftest_data`` (real
  GPU keypoints, full body): the leg figures above, and one chair sit that
  reads standing -- a woman on a low bench, legs hanging straight down
  (``coco_067180``: knee 156-175 deg, thigh vertical, ``hip_frac`` 1.21), which
  no rule on these keypoints can tell from standing.  Lying and squatting
  have been seen on these stills only through the self-test's agreement
  counts (``b_edge/selftest_bpu.py``, gate 姿态一致), not checked pose by pose.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from .config import DEFAULT_MAX_DT_S, from_keys, to_keys
from .filters import LabelHysteresis, clamp_dt
from .geometry import L_HIP, L_SHOULDER, R_HIP, R_SHOULDER, joint_angle

STANDING = "standing"
SITTING = "sitting"
LYING = "lying"
SQUAT_OR_BEND = "squat_or_bend"
UNKNOWN = "unknown"
POSTURE_LABELS = (STANDING, SITTING, LYING, SQUAT_OR_BEND, UNKNOWN)

L_KNEE, R_KNEE = 13, 14
L_ANKLE, R_ANKLE = 15, 16
TORSO_POINTS = (L_SHOULDER, R_SHOULDER, L_HIP, R_HIP)
LEG_POINTS = (L_KNEE, R_KNEE, L_ANKLE, R_ANKLE)
LEGS = ((L_HIP, L_KNEE, L_ANKLE), (R_HIP, R_KNEE, R_ANKLE))
MIN_TORSO_POINTS = 3          # fewer visible shoulders + hips -> unknown (design 5.2)

CONFIG_PREFIX = "posture"     # config keys: posture.<name>


@dataclass(frozen=True)
class PostureConfig:
    """Thresholds, config key ``posture.<name>``.  Lengths in torso lengths,
    angles in degrees, time in s.  Every value is an ASSUMPTION until M2 tunes
    it on the GPU reference records; the basis of each is noted."""

    hold_s: float = 1.0                  # a label needs this long in a 2 s window: rides out
                                         # 20-40 % flips, and the 2 s fall hold follows ~1 s later
    first_s: float = 0.3                 # the FIRST label of a track needs only this long (design 5.2 says
                                         # nothing about it; 0 or less: the full hold).  Measured 2026-12-23
                                         # on the desk_walk replay (scripts/inject_gaps.py): unknown-posture
                                         # time 4.54 -> 1.64 s with this rule alone, on top of the duplicate-
                                         # box rule and the hold give-back (8.64 s before all three), the label
                                         # runs unchanged; the frame-by-frame agreement with the draft
                                         # annotation 0.959 -> 0.975
    min_torso_px: float = 20.0           # below this a 1 px jitter is 5 % of the torso and the
                                         # rules flip (synthetic probe: torso 15 px, sigma 2 px)
    lie_torso_deg: float = 50.0          # a torso within 40 deg of horizontal (reclined sitting
                                         # reaches ~40 deg in the synthetic sofa pose)
    lie_torso_deg_box: float = 30.0      # ... or this tilt together with a wide box
    lie_box_ratio: float = 1.2           # width >= 1.2 x height: an adult lying across the view is
                                         # 3-5 x wider than tall; seated is 0.5-1.1 (synthetic)
    lie_hip_frac: float = 0.6            # hips on the ground: ~0.2 m up = 0.4-0.5 torso; seated ~0.9
    lie_box_ratio_hidden: float = 2.0    # with no leg point: only a clearly horizontal body; a
                                         # torso bent over a desk is ~1.5 (synthetic, 60 deg)
    lie_seated_deg: float = 75.0         # a seated forward lean is flatter than 75 deg only when
                                         # it is lying; a person curled up on the side is ~90
    bend_torso_deg: float = 40.0         # leaning 40 deg or more with the hips high is bending
    bend_torso_width_ratio: float = 0.9  # torso_len / shoulder_width below this: bent toward the
                                         # camera (frontal; unmeasured, see the module docstring)
    squat_hip_frac: float = 0.55         # a deep squat puts the hips ~0.5 torso off the ground (synthetic
                                         # pose: 0.47); a chair sit measures 0.76-0.98.  The hips, not the
                                         # knee angle, are what tells a squat from a chair sit: a profile
                                         # chair sit has knees at 46-86 deg (see the module docstring)
    sit_hip_frac: float = 1.2            # only read when no leg is complete (hidden legs): the hips
                                         # alone cannot separate standing (1.15-1.95 measured) from
                                         # chair sitting (0.29-1.29 measured), see the module docstring
    sit_knee_deg: float = 135.0          # midway in the dead band between a straight leg (170-180)
                                         # and a chair sit (90-120); a seated leg: knee at or below this
    sit_thigh_horiz_frac: float = 0.5    # ... or thigh horizontal: |dx| / thigh length >= this.
                                         # Measured: standing 0.00-0.40 (legs apart, jumping), a
                                         # seated leg the knee alone does not catch 0.60-1.00
    sit_thigh_short_ratio: float = 0.5   # ... or thigh pointing at the camera: thigh / shin length
                                         # <= this.  Measured: standing 0.89-1.24 (GPU), >= 0.63 (BPU);
                                         # seated from the front 0.30-0.50; synthetic frontal sit 0.31
    edge_margin_frac: float = 0.04       # the detector box stops 1.3-3.4 % short of the frame edge
                                         # (measured on curl_a, 1080 p)


@dataclass(frozen=True)
class PostureFeatures:
    """What the rules looked at, for tuning and debugging."""

    tilt_deg: float                      # torso axis vs image vertical: 0 upright, 90 horizontal
    torso_len: float                     # px
    shoulder_width: float | None         # px, None when only one shoulder is visible
    knee_deg: tuple[float, ...]          # interior knee angles of the legs whose 3 points are visible,
                                         # sorted; thigh_horiz / thigh_over_shin follow the same order
    thigh_horiz: tuple[float, ...]       # per leg: |dx| / thigh length (0 vertical, 1 horizontal)
    thigh_over_shin: tuple[float, ...]   # per leg: thigh length / shin length (small: toward the camera)
    hip_frac: float                      # hips above the foot point, in torso lengths
    box_ratio: float                     # box width / height
    onto_knees: bool                     # the shoulders lean the same way the knees point
    foot_at_edge: bool                   # feet out of frame: hip_frac means nothing
    legs_hidden: bool                    # no knee or ankle visible: hip_frac means nothing


@dataclass(frozen=True)
class PostureResult:
    label: str                           # confirmed label (the frame's label for classify_frame)
    confidence: float                    # 0..1; 0 for unknown
    raw: str                             # this frame's geometric label, before hysteresis
    features: PostureFeatures | None


def posture_keys(cfg: PostureConfig | None = None, prefix: str = CONFIG_PREFIX) -> dict:
    """{posture.<name>: value} of `cfg` (default: the defaults)."""
    return {f"{prefix}.{k}": v for k, v in to_keys(cfg or PostureConfig()).items()}


def posture_from_keys(mapping, prefix: str = CONFIG_PREFIX) -> PostureConfig:
    """PostureConfig from a flat {posture.<name>: value} mapping."""
    return from_keys(PostureConfig, {k[len(prefix) + 1:]: v for k, v in mapping.items()
                                     if k.startswith(prefix + ".")})


# ----------------------------------------------------------------- helpers --

def as_keypoints(kps) -> np.ndarray:
    """Validate and convert a (17, 3) keypoint array.  Raises ValueError."""
    arr = np.asarray(kps, dtype=np.float64)
    if arr.shape != (17, 3):
        raise ValueError(f"kps must have shape (17, 3), got {arr.shape}")
    return arr


def as_box(box) -> tuple[float, float, float, float]:
    """Validate an [x1, y1, x2, y2] box.  Raises ValueError."""
    try:
        arr = np.asarray(box, dtype=np.float64).reshape(-1)
    except (TypeError, ValueError) as e:
        raise ValueError(f"box must be 4 numbers [x1, y1, x2, y2], got {box!r}") from e
    if arr.shape != (4,) or not np.all(np.isfinite(arr)):
        raise ValueError(f"box must be 4 finite numbers [x1, y1, x2, y2], got {box!r}")
    x1, y1, x2, y2 = (float(v) for v in arr)
    if not (x2 > x1 and y2 > y1):
        raise ValueError(f"box must satisfy x1 < x2 and y2 > y1, got {box!r}")
    return x1, y1, x2, y2


def visible(kps: np.ndarray, i: int) -> bool:
    """Keypoint i counts only with c > 0 and finite coordinates."""
    return bool(kps[i, 2] > 0.0 and np.isfinite(kps[i, 0]) and np.isfinite(kps[i, 1]))


def torso_axis(kps: np.ndarray, min_len: float = 0.0):
    """(shoulder_centre, hip_centre, torso_len) from the visible shoulder/hip
    points, or None when fewer than MIN_TORSO_POINTS are visible or the torso
    is shorter than `min_len` px."""
    sh = [i for i in (L_SHOULDER, R_SHOULDER) if visible(kps, i)]
    hp = [i for i in (L_HIP, R_HIP) if visible(kps, i)]
    if len(sh) + len(hp) < MIN_TORSO_POINTS:
        return None
    s = kps[sh, :2].mean(axis=0)
    h = kps[hp, :2].mean(axis=0)
    length = float(np.hypot(*(s - h)))
    if length < min_len:
        return None
    return s, h, length


def leg_shapes(arr: np.ndarray):
    """Per complete leg (hip, knee and ankle all visible), sorted by knee angle:
    ``(knee_deg, thigh_horiz, thigh_over_shin)``.

    ``thigh_horiz`` is the horizontal share of the hip->knee segment (0 the
    thigh hangs straight down, 1 it is horizontal); ``thigh_over_shin`` is the
    projected thigh length over the projected shin length (far below 1: the
    thigh points at the camera, as on a frontal view of a chair sit).
    """
    out = []
    for hip, knee, ankle in LEGS:
        if not all(visible(arr, i) for i in (hip, knee, ankle)):
            continue
        thigh = arr[knee, :2] - arr[hip, :2]
        shin = arr[ankle, :2] - arr[knee, :2]
        t_len, s_len = float(np.hypot(*thigh)), float(np.hypot(*shin))
        horiz = abs(float(thigh[0])) / t_len if t_len > 1e-3 else 0.0
        ratio = t_len / s_len if s_len > 1e-3 else float("inf")
        out.append((joint_angle(arr, hip, knee, ankle)[0], horiz, ratio))
    return tuple(sorted(out))


def leg_is_seated(shape, cfg: PostureConfig) -> bool:
    """A leg in a seated shape: knee at or below ``sit_knee_deg``, thigh
    horizontal, or thigh foreshortened toward the camera."""
    knee_deg, horiz, ratio = shape
    return knee_deg <= cfg.sit_knee_deg or horiz >= cfg.sit_thigh_horiz_frac or ratio <= cfg.sit_thigh_short_ratio


# ------------------------------------------------------------------- rules --

def classify_frame(kps, box, cfg: PostureConfig | None = None,
                   frame_h: float | None = None) -> PostureResult:
    """Geometric label of one frame, no memory.  `frame_h` (image height in px)
    turns on the feet-out-of-frame rule; see the module docstring."""
    cfg = cfg or PostureConfig()
    arr = as_keypoints(kps)
    x1, y1, x2, y2 = as_box(box)
    if frame_h is not None:
        frame_h = float(frame_h)
        if not np.isfinite(frame_h) or frame_h <= 0.0:
            raise ValueError(f"frame_h must be a positive number, got {frame_h!r}")
    ax = torso_axis(arr, cfg.min_torso_px)
    if ax is None:
        return PostureResult(UNKNOWN, 0.0, UNKNOWN, None)
    s, h, torso = ax

    tilt = math.degrees(math.atan2(abs(float(h[0] - s[0])), float(h[1] - s[1])))
    shoulder_w = None
    if visible(arr, L_SHOULDER) and visible(arr, R_SHOULDER):
        shoulder_w = float(np.hypot(*(arr[L_SHOULDER, :2] - arr[R_SHOULDER, :2])))
    shapes = leg_shapes(arr)
    knee_deg = tuple(s[0] for s in shapes)
    knees = [i for i in (L_KNEE, R_KNEE) if visible(arr, i)]
    ankles = [i for i in (L_ANKLE, R_ANKLE) if visible(arr, i)]
    # the ankles are the foot reference whenever they are visible: a box that is
    # padded or loose below the feet must not move a seated person's hips
    foot_y = float(arr[ankles, 1].mean()) if ankles else y2
    hip_frac = (foot_y - float(h[1])) / torso
    box_ratio = (x2 - x1) / (y2 - y1)
    # leaning forward onto the knees: the shoulders lean the same way the knees point
    lean_dx = float(s[0] - h[0])
    onto_knees = any(lean_dx * float(arr[k, 0] - h[0]) > 0.0 for k in knees)
    foot_at_edge = (frame_h is not None and not ankles
                    and y2 >= frame_h * (1.0 - cfg.edge_margin_frac))
    legs_hidden = not knees and not ankles
    feats = PostureFeatures(tilt, torso, shoulder_w, knee_deg, tuple(s[1] for s in shapes),
                            tuple(s[2] for s in shapes), hip_frac, box_ratio, onto_knees,
                            foot_at_edge, legs_hidden)

    legs_bent = any(a <= cfg.sit_knee_deg for a in knee_deg)
    # seated legs: "some" = at least one leg in a seated shape, "all" = every
    # complete leg (one straight, vertical leg -- walking, a serve -- means not
    # all seated).  Sitting needs "all", or "some" together with low hips.
    some_seated = any(leg_is_seated(s, cfg) for s in shapes)
    all_seated = some_seated and all(leg_is_seated(s, cfg) for s in shapes)
    tilted = tilt >= cfg.bend_torso_deg
    # side view: the shoulders overlap, the width says nothing about bending
    foreshortened = (shoulder_w is not None and shoulder_w > 1e-3
                     and torso / shoulder_w <= cfg.bend_torso_width_ratio)
    torso_bent = tilted or foreshortened
    hips_low = hip_frac <= cfg.sit_hip_frac
    wide = box_ratio >= cfg.lie_box_ratio
    # a seated person leaning forward: tilted torso, hips as low as any seated
    # person, shoulders over the knees -- a bend, never a lie
    seated_lean = legs_bent and onto_knees and hips_low and tilt < cfg.lie_seated_deg

    if foot_at_edge or legs_hidden:
        # No trustworthy foot point.
        wide_enough = box_ratio >= (cfg.lie_box_ratio_hidden if legs_hidden else cfg.lie_box_ratio)
        if tilt >= cfg.lie_torso_deg_box and wide_enough:
            label = LYING
        elif tilt >= cfg.lie_torso_deg:
            return PostureResult(UNKNOWN, 0.0, UNKNOWN, feats)   # lying or bent over a desk
        elif torso_bent:
            label = SQUAT_OR_BEND
        elif foot_at_edge:
            return PostureResult(UNKNOWN, 0.0, UNKNOWN, feats)   # standing or sitting, no foot point
        else:
            label = SITTING if hips_low else STANDING             # legs hidden behind a desk (5.2)
    elif (not seated_lean) and (
            (tilt >= cfg.lie_torso_deg and (hip_frac <= cfg.lie_hip_frac or wide))
            or (tilt >= cfg.lie_torso_deg_box and wide)):
        label = LYING
    elif hip_frac <= cfg.squat_hip_frac and (torso_bent or legs_bent):
        label = SQUAT_OR_BEND
    elif torso_bent and not hips_low:
        label = SQUAT_OR_BEND
    elif foreshortened and legs_bent:
        label = SQUAT_OR_BEND
    elif tilted and onto_knees and legs_bent and hips_low:
        label = SQUAT_OR_BEND
    elif (all_seated or (some_seated and hips_low)) or (hips_low and not shapes):
        # legs in a seated shape (all of them, or some with the hips low); or no
        # complete leg to look at (knees seen, ankles hidden) and the hips low,
        # as for legs hidden behind a desk
        label = SITTING
    else:
        label = STANDING

    # The label is only as trustworthy as its weakest structural point (same
    # convention as geometry.joint_angle).
    used = [i for i in TORSO_POINTS + LEG_POINTS if visible(arr, i)]
    conf = min(1.0, float(arr[used, 2].min())) if used else 0.0
    return PostureResult(label, conf, label, feats)


class PostureClassifier:
    """Per-person posture with second-based hysteresis (filters.LabelHysteresis).

    Feed one frame at a time: ``update(kps, box, t)`` with t in seconds on any
    consistent clock.  The interval between records is accumulated with
    ``clamp_dt`` (at most ``max_dt_s`` per record), so a dropped-frame gap or a
    1/s keepalive cadence never confirms a label by frame count.  ``dt`` may be
    supplied by the caller (RoomState does) to share one time base, and so may
    ``frame_h`` (the image height, for the feet-out-of-frame rule).
    """

    def __init__(self, cfg: PostureConfig | None = None, max_dt_s: float | None = None) -> None:
        self.cfg = cfg or PostureConfig()
        self.max_dt_s = DEFAULT_MAX_DT_S if max_dt_s is None else float(max_dt_s)
        self._hy = LabelHysteresis(self.cfg.hold_s, UNKNOWN, first_s=self.cfg.first_s)
        self._t_prev: float | None = None
        self.frame_h: float | None = None
        self.label = UNKNOWN
        self.confidence = 0.0
        self.raw = UNKNOWN
        self.features: PostureFeatures | None = None

    def reset(self) -> None:
        """Forget everything: next frame starts from `unknown`."""
        self._hy.reset()
        self._t_prev = None
        self.label, self.confidence, self.raw, self.features = UNKNOWN, 0.0, UNKNOWN, None

    def reconfigure(self, cfg: PostureConfig) -> None:
        """New thresholds for a person already tracked (a config key changed while
        running): the frame rule reads ``cfg`` from now on, and the hysteresis takes
        ``cfg.hold_s`` (and ``first_s``) at once -- the confirmed label stays, the next
        observations are judged with the new hold (review 2026-12-23: the hold used to
        be read only when the person first appeared)."""
        self.cfg = cfg
        self._hy.hold_s = float(cfg.hold_s)
        self._hy.first_s = float(cfg.first_s)

    def update(self, kps, box, t: float, dt: float | None = None, held: bool = False) -> PostureResult:
        """Feed the frame observed at time `t`; returns the confirmed label.
        ``held`` True: this is the first sighting after a missed-detection hold
        (RoomState passes it), so the interval belongs to the confirmed label."""
        t = float(t)
        if not np.isfinite(t):
            raise ValueError(f"t must be finite, got {t!r}")
        if dt is None:
            dt = clamp_dt(t, self._t_prev, self.max_dt_s)
        else:
            dt = max(0.0, float(dt))
        self._t_prev = t

        frame = classify_frame(kps, box, self.cfg, self.frame_h)
        self.raw, self.features = frame.label, frame.features
        self.label = self._hy.update(frame.label, dt, held=held)
        if frame.label == self.label:
            self.confidence = frame.confidence
        return PostureResult(self.label, self.confidence, self.raw, self.features)
