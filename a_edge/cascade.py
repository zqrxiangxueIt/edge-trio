"""On-device person detection for cascade/privacy modes (device A).

Runs the classic SSD-MobileNet-v1 int8 COCO model (300x300) through LiteRT
(`ai_edge_litert`, the official tflite-runtime successor with py3.12
aarch64 wheels).  Class 0 = person.  Typical Pi 5 latency: tens of ms --
measured per frame and shipped in `extra.det_ms`.

Model: Arm-Examples/ML-zoo ssd_mobilenet_v1 tflite_int8 (Apache-2.0); the
original storage.googleapis.com tflite URL is permanently AccessDenied
(verified 2026-11), see scripts notes.

Zones (design.md section 0): the same model misses a person sitting three
metres away when it looks at the whole frame, but finds them when it looks at
the desk area only.  ``detect_zones`` crops each ``[x1, y1, x2, y2]`` region
of the source frame, runs the detector on the crop and maps the boxes back
onto the full frame; ``merge_persons`` joins the duplicates that overlapping
zones produce.  Without zones nothing changes: ``detect`` is what it was.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

try:
    from common.tracker import iou              # one IoU for the whole project
except ImportError:                             # imported with only a_edge/ on sys.path
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from common.tracker import iou

PERSON_CLASS = 0
# Two detections whose IoU reaches this are one person seen by two zones.
# Provisional: half the box in common is "the same person", well above what
# two people side by side overlap.
ZONE_MERGE_IOU = 0.5


def parse_zone(text: str) -> list[int]:
    """``"x1,y1,x2,y2"`` (source pixels) -> ``[x1, y1, x2, y2]``; ValueError
    naming the input when it is not a rectangle."""
    parts = [p.strip() for p in str(text).split(",")]
    try:
        x1, y1, x2, y2 = (int(p) for p in parts)      # a non-integer or the wrong count is a ValueError
    except ValueError:
        raise ValueError(f"zone {text!r} must be four integers x1,y1,x2,y2") from None
    if x1 < 0 or y1 < 0 or x2 <= x1 or y2 <= y1:
        raise ValueError(f"zone {text!r} needs 0 <= x1 < x2 and 0 <= y1 < y2")
    return [x1, y1, x2, y2]


def clip_zone(zone, w: int, h: int):
    """A zone clipped to the ``w x h`` frame: ``(x1, y1, x2, y2)`` ints.  A
    zone that does not intersect the frame comes back empty (x2 <= x1 or
    y2 <= y1) and is skipped by ``detect_zones``."""
    x1, y1, x2, y2 = (int(round(float(v))) for v in zone[:4])
    return max(0, min(x1, w)), max(0, min(y1, h)), max(0, min(x2, w)), max(0, min(y2, h))


def merge_persons(persons, iou_thr: float = ZONE_MERGE_IOU) -> list[list[float]]:
    """``[[x1, y1, x2, y2, score], ...]`` from several zones with the duplicates
    removed: best score first, a box is dropped when its IoU with a box already
    kept is at least ``iou_thr``.  Returns a new list, best first."""
    kept: list[list[float]] = []
    for box in sorted(persons, key=lambda b: -float(b[4])):
        if all(iou(box, k) < iou_thr for k in kept):
            kept.append(box)
    return kept


class PersonDetector:
    def __init__(self, model_path: str = "models/detect.tflite",
                 score_thr: float = 0.45, num_threads: int = 2) -> None:
        # score_thr tuned down from 0.55: this int8 v1 model (mAP 23.4) drops
        # confidence on close-range partial bodies; presence gating tolerates
        # the extra false-positive risk, and hysteresis in the callers
        # absorbs the remaining flicker.
        from ai_edge_litert.interpreter import Interpreter  # lazy: Pi-only dep
        self.it = Interpreter(model_path=model_path, num_threads=num_threads)
        self.it.allocate_tensors()
        self.inp = self.it.get_input_details()[0]
        # Prefer the canonical SSD postprocess names; fall back to positional
        # mapping (boxes, classes, scores, count) so a renamed export fails
        # HERE with a clear message instead of mid-stream with a KeyError.
        details = self.it.get_output_details()
        names = {d["name"] for d in details}
        canonical = ("TFLite_Detection_PostProcess:01",   # boxes [1,N,4]
                     "TFLite_Detection_PostProcess:02",   # classes [1,N]
                     "TFLite_Detection_PostProcess:03",   # scores  [1,N]
                     "TFLite_Detection_PostProcess:04")   # count   [1]
        if all(n in names for n in canonical):
            idx = {d["name"]: d["index"] for d in details}
            self.i_boxes, self.i_classes = idx[canonical[0]], idx[canonical[1]]
            self.i_scores, self.i_count = idx[canonical[2]], idx[canonical[3]]
        elif len(details) == 4:
            print("[cascade] WARNING: unexpected output names, "
                  "using positional mapping", flush=True)
            self.i_boxes = details[0]["index"]
            self.i_classes = details[1]["index"]
            self.i_scores = details[2]["index"]
            self.i_count = details[3]["index"]
        else:
            raise ValueError(
                f"unexpected detector outputs ({len(details)} tensors): "
                "need the standard SSD postprocess head (boxes/classes/scores/count)")
        self.score_thr = score_thr
        self.scale, self.zp = self.inp["quantization"]
        if not self.scale:
            raise ValueError("model input is not quantized; this class expects the int8 export")
        # scale == 1/127.5 -> float input normalized to [-1, 1]
        self._norm = abs(self.scale - 1.0 / 127.5) < 1e-5

    def detect(self, frame_bgr: np.ndarray) -> list[list[float]]:
        """Return person boxes [[x1, y1, x2, y2, score], ...] in source pixels."""
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        rgb = cv2.cvtColor(cv2.resize(frame_bgr, (300, 300),
                                      interpolation=cv2.INTER_LINEAR),
                           cv2.COLOR_BGR2RGB).astype(np.float32)
        if self._norm:
            rgb = rgb / 127.5 - 1.0
        q = np.clip(np.round(rgb / self.scale) + self.zp, -128, 127).astype(np.int8)
        self.it.set_tensor(self.inp["index"], q[None])
        self.it.invoke()

        boxes = self.it.get_tensor(self.i_boxes)[0]
        classes = self.it.get_tensor(self.i_classes)[0]
        scores = self.it.get_tensor(self.i_scores)[0]
        n = int(self.it.get_tensor(self.i_count)[0])

        out = []
        for i in range(n):
            if int(classes[i]) != PERSON_CLASS or scores[i] < self.score_thr:
                continue
            y1, x1, y2, x2 = boxes[i]
            # SSD postprocess does not clip: 34% of raw boxes exceed the frame
            # by a pixel or two -- clamp before handing them to consumers
            out.append([max(0.0, x1 * w), max(0.0, y1 * h),
                        min(float(w), x2 * w), min(float(h), y2 * h),
                        float(scores[i])])
        self.last_ms = (time.perf_counter() - t0) * 1000
        return out

    def detect_zones(self, frame_bgr: np.ndarray, zones) -> list[list[float]]:
        """Person boxes ``[[x1, y1, x2, y2, score], ...]`` in source pixels,
        found by looking at each zone of the frame on its own.

        ``zones``: ``[[x1, y1, x2, y2], ...]`` in source pixels.  Each zone is
        cropped out (clipped to the frame), run through ``detect`` on its own,
        and its boxes are shifted back onto the full frame, so the result is in
        the same coordinates ``detect(frame_bgr)`` uses.  ``last_ms`` is the
        time for all the zones together.  An empty or absent ``zones`` is
        exactly ``detect(frame_bgr)``.

        A person standing in two overlapping zones comes back twice, once per
        zone: ``merge_persons`` (called by ``CascadePreprocessor``) joins them.
        A zone that does not intersect the frame is skipped with a warning.
        """
        if not zones:
            return self.detect(frame_bgr)
        t0 = time.perf_counter()
        h, w = frame_bgr.shape[:2]
        out: list[list[float]] = []
        for zone in zones:
            x1, y1, x2, y2 = clip_zone(zone, w, h)
            if x2 - x1 < 2 or y2 - y1 < 2:
                print(f"[cascade] WARNING: zone {list(zone)} lies outside the {w}x{h} frame, skipped",
                      flush=True)
                continue
            for box in self.detect(frame_bgr[y1:y2, x1:x2]):
                out.append([box[0] + x1, box[1] + y1, box[2] + x1, box[3] + y1, box[4]])
        self.last_ms = (time.perf_counter() - t0) * 1000
        return out
