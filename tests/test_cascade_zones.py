"""Zone detection on device A (design.md section 0): PersonDetector.detect_zones,
CascadePreprocessor(zones=...) and the repeatable --zone argument.

ai_edge_litert is a Pi-only dependency, so the interpreter is a stand-in that
"detects" every bright blob of the image it is handed, in the layout of the
SSD post-process head (boxes [ymin, xmin, ymax, xmax], normalised).  The frames
are synthetic: grey with white blocks where a person would be.
"""

import sys
import types

import cv2
import numpy as np
import pytest

from a_edge import cascade, edge_main
from a_edge.cascade import (PersonDetector, ZONE_MERGE_IOU, clip_zone, merge_persons, parse_zone)
from a_edge.preprocess import CascadePreprocessor


class BlobInterpreter:
    """ai_edge_litert.interpreter.Interpreter stand-in: one call per invoke,
    every bright blob of the quantised input comes back as a person (0.9)."""

    def __init__(self, model_path=None, num_threads=2):
        self.calls = 0
        self.last_input = None

    def allocate_tensors(self):
        pass

    def get_input_details(self):
        return [{"index": 0, "quantization": (1.0 / 127.5, 0.0), "shape": [1, 300, 300, 3]}]

    def get_output_details(self):
        names = ["TFLite_Detection_PostProcess"] + [f"TFLite_Detection_PostProcess:0{i}" for i in (1, 2, 3, 4)]
        return [{"name": n, "index": i} for i, n in enumerate(names)]

    def set_tensor(self, index, q):
        self.last_input = q

    def invoke(self):
        self.calls += 1
        q = self.last_input[0]                        # (300, 300, 3) int8: white is about +127
        mask = (q.max(axis=2) > 60).astype(np.uint8)
        n, _, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
        blobs = sorted((tuple(s) for s in stats[1:] if s[4] >= 30), key=lambda s: -s[4])[:10]
        boxes = np.zeros((1, 10, 4), np.float32)
        classes = np.zeros((1, 10), np.int64)
        scores = np.zeros((1, 10), np.float32)
        for i, (x, y, w, h, _) in enumerate(blobs):
            boxes[0, i] = (y / 300.0, x / 300.0, (y + h) / 300.0, (x + w) / 300.0)
            scores[0, i] = 0.9
        self._out = {1: boxes, 2: classes, 3: scores, 4: np.array([len(blobs)], np.int64)}

    def get_tensor(self, index):
        return self._out[index]


@pytest.fixture()
def litert(monkeypatch):
    """Make ``from ai_edge_litert.interpreter import Interpreter`` give BlobInterpreter."""
    made = []
    package = types.ModuleType("ai_edge_litert")
    module = types.ModuleType("ai_edge_litert.interpreter")

    def interpreter(**kw):
        made.append(BlobInterpreter(**kw))
        return made[-1]

    module.Interpreter = interpreter
    package.interpreter = module
    monkeypatch.setitem(sys.modules, "ai_edge_litert", package)
    monkeypatch.setitem(sys.modules, "ai_edge_litert.interpreter", module)
    return made


def frame_with(blocks, w=640, h=480):
    """A grey frame with white blocks: ``blocks`` are (x1, y1, x2, y2)."""
    img = np.full((h, w, 3), 40, np.uint8)
    for x1, y1, x2, y2 in blocks:
        img[y1:y2, x1:x2] = 230
    return img


PERSON = (100, 200, 160, 280)            # 60 x 80, left of centre
OTHER = (420, 120, 500, 400)             # 80 x 280, on the right


def close(box, rect, tol=4.0):
    return all(abs(a - b) <= tol for a, b in zip(box[:4], rect))


# ------------------------------------------------------------ detect_zones --

def test_whole_frame_detect_finds_the_block(litert):
    det = PersonDetector("unused.tflite")
    (interp,) = litert
    boxes = det.detect(frame_with([PERSON]))
    assert len(boxes) == 1 and close(boxes[0], PERSON) and boxes[0][4] == pytest.approx(0.9)
    assert interp.calls == 1 and det.last_ms >= 0.0


def test_no_zones_is_exactly_the_whole_frame_detect(litert):
    det = PersonDetector("unused.tflite")
    img = frame_with([PERSON])
    assert det.detect_zones(img, None) == det.detect(img)
    assert det.detect_zones(img, []) == det.detect(img)
    assert litert[0].calls == 4                # no extra looks behind the caller's back


def test_zone_finds_the_block_and_maps_it_back_onto_the_frame(litert):
    det = PersonDetector("unused.tflite")
    zone = [80, 180, 320, 320]                 # 240 x 140 around PERSON
    boxes = det.detect_zones(frame_with([PERSON]), [zone])
    assert len(boxes) == 1 and close(boxes[0], PERSON)
    assert 80 <= boxes[0][0] < 160 and 180 <= boxes[0][1] < 280      # in frame, not crop, pixels
    assert litert[0].calls == 1


def test_block_outside_every_zone_is_not_reported(litert):
    det = PersonDetector("unused.tflite")
    img = frame_with([PERSON, OTHER])
    assert det.detect_zones(img, [[400, 100, 520, 420]]) == [pytest.approx([*OTHER, 0.9], abs=4.0)]
    assert det.detect_zones(img, [[0, 0, 90, 480]]) == []


def test_full_frame_zone_is_the_whole_frame_detect(litert):
    det = PersonDetector("unused.tflite")
    img = frame_with([PERSON, OTHER])
    assert det.detect_zones(img, [[0, 0, 640, 480]]) == det.detect(img)


def test_two_disjoint_zones_report_their_own_blocks(litert):
    det = PersonDetector("unused.tflite")
    boxes = det.detect_zones(frame_with([PERSON, OTHER]), [[80, 180, 320, 320], [400, 100, 520, 420]])
    assert len(boxes) == 2
    assert sorted(round(b[0]) for b in boxes) == [100, 420]
    assert all(0 <= b[0] < b[2] <= 640 and 0 <= b[1] < b[3] <= 480 for b in boxes)
    assert litert[0].calls == 2


def test_zone_partly_outside_the_frame_is_clipped_and_an_empty_one_skipped(litert, capsys):
    det = PersonDetector("unused.tflite")
    img = frame_with([PERSON])
    boxes = det.detect_zones(img, [[-50, 100, 700, 350], [700, 600, 900, 700]])
    assert len(boxes) == 1 and close(boxes[0], PERSON)
    assert "lies outside the 640x480 frame, skipped" in capsys.readouterr().out
    assert clip_zone([-50, 100, 700, 350], 640, 480) == (0, 100, 640, 350)
    assert clip_zone([700, 600, 900, 700], 640, 480) == (640, 480, 640, 480)


def test_overlapping_zones_report_the_same_block_twice(litert):
    """detect_zones does not merge: a block both zones see comes back twice."""
    det = PersonDetector("unused.tflite")
    boxes = det.detect_zones(frame_with([PERSON]), [[80, 180, 320, 320], [90, 190, 330, 330]])
    assert len(boxes) == 2 and all(close(b, PERSON) for b in boxes)
    assert det.last_ms > 0


# --------------------------------------------------------------- merging --

def test_merge_persons_keeps_the_best_and_drops_what_overlaps_it():
    a = [100, 200, 160, 280, 0.9]
    a_again = [102, 203, 158, 279, 0.6]
    b = [420, 120, 500, 400, 0.8]
    c = [430, 130, 490, 300, 0.95]              # IoU with b = 60*170 / (80*280) = 0.45: below 0.5, kept
    out = merge_persons([a_again, b, a, c])
    assert out == [c, a, b]                     # best first, a_again merged into a
    assert merge_persons([b, c], iou_thr=0.3) == [c]
    assert merge_persons([]) == []


def test_cascade_preprocessor_merges_the_duplicates_of_overlapping_zones(litert):
    det = PersonDetector("unused.tflite")
    pre = CascadePreprocessor(det, zones=[[80, 180, 320, 320], [90, 190, 330, 330]])
    out = pre.process(frame_with([PERSON]))
    assert out is not None and len(out.extra["persons"]) == 1
    (x1, y1, x2, y2, score), = out.extra["persons"]
    assert close((x1, y1, x2, y2), PERSON) and score == pytest.approx(0.9, abs=0.01)
    assert out.extra["det_ms"] == round(det.last_ms, 1) and litert[0].calls == 2   # one look per zone
    assert out.extra["det_ms"] > 0


def test_cascade_preprocessor_keeps_two_people_seen_by_overlapping_zones(litert):
    det = PersonDetector("unused.tflite")
    img = frame_with([PERSON, OTHER])
    pre = CascadePreprocessor(det, zones=[[80, 180, 320, 320], [90, 190, 520, 420]])
    persons = pre.process(img).extra["persons"]
    assert len(persons) == 2
    assert sorted(round(p[0]) for p in persons) == [100, 420]


def test_cascade_preprocessor_without_zones_takes_the_old_path():
    """No zones: detect() on the whole frame, no detect_zones, no merging."""

    class OldStyleDetector:                    # what tests/test_preprocess.py uses
        last_ms = 3.0

        def __init__(self):
            self.seen = []

        def detect(self, frame):
            self.seen.append(frame.shape)
            return [[100, 200, 160, 280, 0.9], [101, 201, 161, 281, 0.5]]   # would merge if merged

    det = OldStyleDetector()
    pre = CascadePreprocessor(det)
    assert pre.zones is None
    out = pre.process(frame_with([PERSON]))
    # the two boxes overlap (IoU 0.9) and would merge: untouched, as before
    assert out.extra["persons"] == [[100, 200, 160, 280, 0.9], [101, 201, 161, 281, 0.5]]
    assert det.seen == [(480, 640, 3)] and out.extra["det_ms"] == 3.0


def test_zones_are_copied_not_aliased(litert):
    zones = [[80, 180, 320, 320]]
    pre = CascadePreprocessor(PersonDetector("unused.tflite"), zones=zones)
    zones[0][0] = 999
    assert pre.zones == [[80, 180, 320, 320]]


# --------------------------------------------------------------------- CLI --

@pytest.mark.parametrize("text, expected", [
    ("480,220,800,640", [480, 220, 800, 640]),
    (" 480 , 220 ,800,640 ", [480, 220, 800, 640]),
    ("0,0,1280,720", [0, 0, 1280, 720]),
])
def test_parse_zone(text, expected):
    assert parse_zone(text) == expected


@pytest.mark.parametrize("text", ["480,220,800", "10,10,10,20", "10,10,5,20", "-1,0,10,10", "a,b,c,d", "1,2,3,4,5", ""])
def test_parse_zone_rejects_what_is_not_a_rectangle(text):
    with pytest.raises(ValueError) as e:
        parse_zone(text)
    assert "zone" in str(e.value)


def test_cli_zone_is_repeatable_and_reaches_the_preprocessor(monkeypatch):
    monkeypatch.setattr(edge_main, "get_detector", lambda path: "fake-detector")
    args = edge_main.parse_args(
        ["--mode", "cascade", "--zone", "480,220,800,640", "--zone", "0,0,320,720"])
    pre = edge_main.build_preprocessor(args)
    assert isinstance(pre, CascadePreprocessor)
    assert pre.zones == [[480, 220, 800, 640], [0, 0, 320, 720]]
    args = edge_main.parse_args(["--mode", "cascade"])
    assert args.zones is None and edge_main.build_preprocessor(args).zones is None


def test_cli_zones_are_ignored_outside_cascade(monkeypatch):
    args = edge_main.parse_args(["--mode", "raw", "--zone", "480,220,800,640"])
    pre = edge_main.build_preprocessor(args)
    assert type(pre).__name__ == "RawPreprocessor" and not hasattr(pre, "zones")


def test_cli_rejects_a_malformed_zone_at_start_up(capsys):
    for bad in ("10,10,5,20", "480,220,800", "a,b,c,d"):
        with pytest.raises(SystemExit) as e:
            edge_main.parse_args(["--zone", bad])
        assert e.value.code == 2
    assert "needs 0 <= x1 < x2" in capsys.readouterr().err


def test_zone_merge_threshold_is_documented_and_above_side_by_side_overlap():
    """Two people standing next to each other overlap far less than the
    threshold; the same person seen by two zones overlaps far more."""
    person = (100, 200, 160, 280)
    neighbour = (150, 200, 210, 280)            # 10 px of overlap on 60 px: IoU = 800 / 5600
    same_person_shifted = (104, 203, 158, 279)
    assert cascade.iou(person, neighbour) < ZONE_MERGE_IOU
    assert cascade.iou(person, same_person_shifted) > ZONE_MERGE_IOU
