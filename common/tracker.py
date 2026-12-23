"""Track ids for detected persons by IoU (design.md 3.2, 3.6).

    tracker = Tracker()                     # one per (session, room)
    ids = tracker.update(boxes, t)          # [(id, (x1, y1, x2, y2)), ...]

``boxes`` is a list of ``[x1, y1, x2, y2]`` (a fifth element, a score, is
ignored) in image pixels; ``t`` is the record's time in seconds (B: ``t_cap``
on B's clock; PC: the record's time on the PC's timeline).  The result is in
the order of ``boxes``, so ``zip(boxes, kps, tracker.update(boxes, t))`` keeps
each detection, its keypoints and its id together.

Matching: greedy on IoU, best pair first, a pair counts when its IoU is at
least ``iou_thr``.  A detection that matches no track starts one with the next
id (from 1, never reused inside one Tracker).  A track that was not matched is
kept for ``max_age_s`` after its last sighting, so a person the model misses
for a moment gets the same id back; after that the track is forgotten and the
next sighting is a new id.

``max_age_s`` and the PC's ``person.lost_s`` (pc/activity/room.py,
RoomConfig.person_lost_s) used to be the same number.  Since 2026-12-23 the PC holds
a person longer (5 s) than this tracker keeps a track (``PERSON_LOST_S`` below, 2 s):
after a miss of more than ``max_age_s`` a sighting gets a new id here, and the PC
re-attaches it to the old track by box overlap (design.md 0 and 5.3), so the person
keeps their label and sit time across misses of up to ``person.lost_s``.

Time: ``t`` must not run backwards for the ageing to be right; when it does
(a clock stepped by NTP) ages are clamped at 0, so no track dies of it.  A
forward step ages every track by the step, as it should.

Pure numpy, Python 3.10 compatible (runs on the X3 and on the PC).
"""

from __future__ import annotations

import math
import numbers
from typing import Iterable, List, Optional, Sequence, Tuple

import numpy as np

# The tracker's max_age_s: how long an unmatched track keeps its id.  It stays at the
# old person.lost_s (2 s) now that the PC's person.lost_s is 5 s (pc/activity/room.py,
# 2026-12-23); tests/test_tracker.py pins this value and that age.
PERSON_LOST_S = 2.0
# An overlap of a third is the same person between two records a frame apart
# (SORT's default); less is a new track.  Provisional, not tuned.
IOU_THR = 0.3


def iou(a: Sequence[float], b: Sequence[float]) -> float:
    """Intersection over union of two boxes ``[x1, y1, x2, y2]`` (0 when either
    is empty or they do not overlap)."""
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0.0 or iy <= 0.0:
        return 0.0
    inter = ix * iy
    area_a = max(a[2] - a[0], 0.0) * max(a[3] - a[1], 0.0)
    area_b = max(b[2] - b[0], 0.0) * max(b[3] - b[1], 0.0)
    union = area_a + area_b - inter
    return inter / union if union > 0.0 else 0.0


def iou_matrix(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """(len(a), len(b)) IoUs of two arrays of ``[x1, y1, x2, y2]``."""
    a = np.asarray(a, dtype=np.float64).reshape(-1, 4)
    b = np.asarray(b, dtype=np.float64).reshape(-1, 4)
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ix = np.minimum(a[:, None, 2], b[None, :, 2]) - np.maximum(a[:, None, 0], b[None, :, 0])
    iy = np.minimum(a[:, None, 3], b[None, :, 3]) - np.maximum(a[:, None, 1], b[None, :, 1])
    inter = np.clip(ix, 0.0, None) * np.clip(iy, 0.0, None)
    area_a = np.clip(a[:, 2] - a[:, 0], 0.0, None) * np.clip(a[:, 3] - a[:, 1], 0.0, None)
    area_b = np.clip(b[:, 2] - b[:, 0], 0.0, None) * np.clip(b[:, 3] - b[:, 1], 0.0, None)
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / np.where(union > 0.0, union, 1.0), 0.0)


def _check_box(box, where: str) -> Tuple[float, float, float, float]:
    try:
        vals = [float(v) for v in box[:4]]
    except (TypeError, ValueError) as e:
        raise ValueError(f"{where}: expected [x1, y1, x2, y2], got {box!r}") from e
    if len(box) < 4 or not all(math.isfinite(v) for v in vals):
        raise ValueError(f"{where}: expected four finite numbers [x1, y1, x2, y2], got {box!r}")
    if not (vals[2] > vals[0] and vals[3] > vals[1]):
        raise ValueError(f"{where}: box needs x2 > x1 and y2 > y1, got {vals}")
    return vals[0], vals[1], vals[2], vals[3]


def _check_t(t) -> float:
    """A finite number of seconds (a bool or a numeric string is not a time)."""
    if isinstance(t, bool) or not isinstance(t, numbers.Real):
        raise ValueError(f"t must be a number of seconds, got {type(t).__name__} {t!r}")
    t = float(t)
    if not math.isfinite(t):
        raise ValueError(f"t must be a finite number of seconds, got {t!r}")
    return t


class _Track:
    __slots__ = ("id", "box", "last_t")

    def __init__(self, tid: int, box, t: float):
        self.id = tid
        self.box = box
        self.last_t = t


class Tracker:
    """IoU tracker for one (session, room); see the module docstring."""

    def __init__(self, max_age_s: float = PERSON_LOST_S, iou_thr: float = IOU_THR):
        if not (math.isfinite(max_age_s) and max_age_s > 0.0):
            raise ValueError(f"max_age_s must be > 0, got {max_age_s!r}")
        if not (0.0 < iou_thr <= 1.0):
            raise ValueError(f"iou_thr must be in (0, 1], got {iou_thr!r}")
        self.max_age_s = float(max_age_s)
        self.iou_thr = float(iou_thr)
        self._tracks: List[_Track] = []
        self._next_id = 1

    # --state ----------------------------------------------------------------

    @property
    def next_id(self) -> int:
        """The id the next new track gets."""
        return self._next_id

    def active(self, t: float) -> List[Tuple[int, Tuple[float, float, float, float]]]:
        """``[(id, box)]`` of the tracks alive at ``t`` (seen less than
        ``max_age_s`` ago), oldest sighting first."""
        return [(tr.id, tr.box) for tr in self._alive(t)]

    def reset(self) -> None:
        """Forget every track and start the ids again at 1 (a new session)."""
        self._tracks = []
        self._next_id = 1

    def _alive(self, t: float) -> List[_Track]:
        return [tr for tr in self._tracks if t - tr.last_t < self.max_age_s]

    # --update ---------------------------------------------------------------

    def update(self, boxes: Iterable[Sequence[float]], t: float):
        """Give every box in ``boxes`` an id; returns ``[(id, (x1, y1, x2, y2))]``
        in the order of ``boxes``.  ``t`` in seconds, see the module docstring."""
        t = _check_t(t)
        dets = [_check_box(b, f"boxes[{i}]") for i, b in enumerate(boxes)]
        self._tracks = self._alive(t)
        ids: List[Optional[int]] = [None] * len(dets)
        if dets and self._tracks:
            mat = iou_matrix(np.asarray(dets), np.asarray([tr.box for tr in self._tracks]))
            # greedy: the best pair first, until nothing above the threshold is left
            # (a stable sort gives an exact tie to the earlier detection and track)
            order = np.argsort(-mat, axis=None, kind="stable")
            taken_t, taken_d = set(), set()
            for flat in order:
                d, k = divmod(int(flat), mat.shape[1])
                if mat[d, k] < self.iou_thr:
                    break
                if d in taken_d or k in taken_t:
                    continue
                taken_d.add(d)
                taken_t.add(k)
                track = self._tracks[k]
                track.box, track.last_t = dets[d], t
                ids[d] = track.id
        for d, det in enumerate(dets):
            if ids[d] is None:
                ids[d] = self._next_id
                self._next_id += 1
                self._tracks.append(_Track(ids[d], det, t))
        return [(ids[d], det) for d, det in enumerate(dets)]
