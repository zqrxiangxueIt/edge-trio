"""common/tracker.py: IoU matching, ids never reused, the max_age_s hold, and
the agreement with the PC's person.lost_s."""

import math

import numpy as np
import pytest

from common import tracker as T
from common.tracker import Tracker, iou, iou_matrix

A = (10.0, 10.0, 50.0, 90.0)          # a person on the left
B = (200.0, 10.0, 240.0, 90.0)        # a person on the right, no overlap with A


def shift(box, dx=0.0, dy=0.0):
    return (box[0] + dx, box[1] + dy, box[2] + dx, box[3] + dy)


def test_iou_basics():
    assert iou(A, A) == pytest.approx(1.0)
    assert iou(A, B) == 0.0                        # disjoint
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 0, 10), (0, 0, 5, 10)) == 0.0    # empty box: no union business
    inside = (15.0, 15.0, 20.0, 20.0)
    assert iou(A, inside) == pytest.approx(25 / 3200)  # contained box: 25 / area(A), A being 40 x 80


def test_iou_matrix_matches_pairwise_and_handles_empty():
    boxes = [A, B, shift(A, 5, 5), (0, 0, 1, 1)]
    m = iou_matrix(np.array(boxes, np.float32), boxes)
    assert m.shape == (4, 4)
    for i in range(4):
        for j in range(4):
            assert m[i, j] == pytest.approx(iou(boxes[i], boxes[j]))
    assert iou_matrix([], boxes).shape == (0, 4)
    assert iou_matrix(boxes, []).shape == (4, 0)


def test_first_detections_get_ids_in_input_order_and_output_is_aligned():
    tr = Tracker()
    out = tr.update([B, A], 0.0)
    assert out == [(1, B), (2, A)]
    assert tr.next_id == 3


def test_same_box_keeps_its_id_and_a_moved_box_too():
    tr = Tracker()
    first = tr.update([A], 0.0)[0][0]
    assert tr.update([A], 0.066)[0][0] == first
    moved = shift(A, dx=6.0)                      # IoU = 34/46 = 0.74
    assert tr.update([moved], 0.133)[0][0] == first


def test_far_away_box_is_a_new_track():
    tr = Tracker()
    first = tr.update([A], 0.0)[0][0]
    assert tr.update([B], 0.066)[0][0] != first
    assert tr.update([B], 0.066)[0][0] == first + 1


def test_missed_detections_shorter_than_max_age_get_the_same_id():
    tr = Tracker(max_age_s=2.0)
    first = tr.update([A], 10.0)[0][0]
    for t in (10.5, 11.0, 11.5, 11.9):             # not seen for almost 2 s
        assert tr.update([], t) == []
    assert tr.update([A], 11.95)[0][0] == first
    assert tr.active(11.95) == [(first, A)]


def test_track_is_forgotten_at_max_age_and_the_id_is_never_reused():
    tr = Tracker(max_age_s=2.0)
    first = tr.update([A], 0.0)[0][0]
    assert tr.update([A], 1.999)[0][0] == first    # last sighting at 1.999
    assert tr.active(3.998) == [(first, A)]        # 1.999 < 2.0: still held
    assert tr.active(3.999) == []                  # 2.0: gone (PC: lost_s >= person_lost_s)
    second = tr.update([A], 4.0)[0][0]
    assert second != first and second == first + 1
    assert tr.active(4.0) == [(second, A)]         # only the live track is listed


def test_empty_updates_age_the_tracks_without_touching_ids():
    tr = Tracker(max_age_s=1.0)
    first = tr.update([A], 0.0)[0][0]
    assert tr.update([], 0.5) == []
    assert tr.update([A], 0.99)[0][0] == first     # 0.99 since the sighting: same id


def test_two_people_keep_their_ids_when_they_move():
    tr = Tracker()
    (ida, _), (idb, _) = tr.update([A, B], 0.0)
    for k in range(1, 10):
        out = tr.update([shift(A, dx=-3.0 * k), shift(B, dx=2.0 * k, dy=1.0 * k)], 0.066 * k)
        assert out[0][0] == ida and out[1][0] == idb


def test_best_pair_wins_when_two_tracks_overlap_one_detection():
    """Greedy on IoU: of two tracks that overlap one detection, the one with
    the larger IoU keeps it; the other stays unmatched and is held."""
    tr = Tracker(iou_thr=0.1)
    near, far = shift(A, dx=1.0), shift(A, dx=30.0)   # IoU with A: 0.94 and 0.21
    (id_near, _), (id_far, _) = tr.update([near, far], 0.0)
    out = tr.update([A], 0.1)
    assert out == [(id_near, A)]
    assert [tid for tid, _ in tr.active(0.1)] == [id_near, id_far]


def test_equal_overlap_goes_to_the_earlier_track():
    """A detection that overlaps two tracks equally is given to the first of
    them (stable order), never to both."""
    tr = Tracker(iou_thr=0.1)
    left, right = shift(A, dx=-10.0), shift(A, dx=10.0)
    (id_left, _), (id_right, _) = tr.update([left, right], 0.0)
    out = tr.update([A], 0.1)
    assert out[0][0] == id_left
    assert tr.update([A], 0.2)[0][0] == id_left      # and it stays with it


def test_a_detection_never_joins_two_tracks_and_vice_versa():
    """Two near-identical boxes over two near-identical tracks: each track gets
    exactly one detection (which of the two coincident tracks takes which box
    is a coin toss, so only the set of ids is asserted)."""
    tr = Tracker()
    twin = shift(A, dx=0.5)
    (id1, _), (id2, _) = tr.update([A, twin], 0.0)
    out = tr.update([twin, A], 0.1)
    assert id1 != id2
    assert sorted(tid for tid, _ in out) == sorted([id1, id2])
    assert len(tr.active(0.1)) == 2


def test_output_order_follows_the_input_order_not_the_track_order():
    tr = Tracker()
    tr.update([A, B], 0.0)
    out = tr.update([B, A], 0.066)
    assert out[0][1] == B and out[1][1] == A
    assert out[0][0] != out[1][0]


def test_box_with_a_score_is_accepted_and_the_score_dropped():
    tr = Tracker()
    out = tr.update([[10, 10, 50, 90, 0.91]], 0.0)
    assert out == [(1, (10.0, 10.0, 50.0, 90.0))]


def test_numpy_boxes_and_numpy_scalars():
    tr = Tracker()
    boxes = np.array([[10, 10, 50, 90], [200, 10, 240, 90]], np.float32)
    out = tr.update(boxes, np.float64(0.5))
    assert out == [(1, (10.0, 10.0, 50.0, 90.0)), (2, (200.0, 10.0, 240.0, 90.0))]


def test_single_skeleton_shaped_input_is_rejected():
    """A (1, 4) array is one box; a (17, 3) keypoint list is not boxes."""
    tr = Tracker()
    assert tr.update(np.zeros((1, 4)) + [10, 10, 50, 90], 0.0) == [(1, (10.0, 10.0, 50.0, 90.0))]
    with pytest.raises(ValueError):
        tr.update(np.full((17, 3), 5.0), 0.0)


@pytest.mark.parametrize("bad", [[10, 10, 10, 90], [10, 10, 5, 90], [10, 10, 50, 10],
                                 [10, 10, float("nan"), 90], [10, 10], [10, "x", 50, 90], 5, None])
def test_malformed_boxes_raise_value_error(bad):
    tr = Tracker()
    assert tr.update([], 0.0) == []                 # fine
    with pytest.raises(ValueError):
        tr.update([bad], 0.0)
    assert tr.next_id == 1                          # nothing was created


@pytest.mark.parametrize("bad_t", [float("nan"), float("inf"), None, "1.0", True])
def test_bad_time_raises(bad_t):
    with pytest.raises(ValueError):
        Tracker().update([A], bad_t)


def test_time_going_backwards_does_not_kill_tracks():
    tr = Tracker(max_age_s=1.0)
    first = tr.update([A], 100.0)[0][0]
    assert tr.update([A], 99.5)[0][0] == first      # clock stepped back: age clamped
    assert tr.update([A], 100.2)[0][0] == first


def test_forward_time_step_ages_every_track():
    tr = Tracker(max_age_s=2.0)
    first = tr.update([A], 0.0)[0][0]
    second = tr.update([A], 5.0)[0][0]              # a gap of 5 s (B was down): a new id
    assert second != first


def test_reset_starts_the_ids_again():
    tr = Tracker()
    tr.update([A, B], 0.0)
    tr.reset()
    assert tr.update([A], 0.0) == [(1, A)] and tr.active(0.0) == [(1, A)]


def test_constructor_arguments_are_checked():
    with pytest.raises(ValueError):
        Tracker(max_age_s=0.0)
    with pytest.raises(ValueError):
        Tracker(max_age_s=float("nan"))
    with pytest.raises(ValueError):
        Tracker(iou_thr=0.0)
    with pytest.raises(ValueError):
        Tracker(iou_thr=1.5)


def test_iou_threshold_decides_whether_a_moved_box_is_still_the_same_person():
    """The same displacement is 'the same' at a low threshold and 'new' at a high one."""
    moved = shift(A, dx=20.0)                        # overlap 20 x 80, union 2 x 3200 - 1600: IoU = 1/3
    assert iou(A, moved) == pytest.approx(1 / 3)
    low, high = Tracker(iou_thr=0.3), Tracker(iou_thr=0.6)
    assert low.update([moved], 0.066)[0][0] == low.update([A], 0.0)[0][0]
    first = high.update([A], 0.0)[0][0]
    assert high.update([moved], 0.066)[0][0] != first


def test_the_tracker_max_age_is_the_one_definition_and_shorter_than_the_pc_hold():
    """design.md 3.2 said the tracker's max_age_s and the PC's person.lost_s were one number
    (2 s).  Since 2026-12-23 the PC holds a person for person.lost_s = 5 s (a missed
    detection of 2-5 s or an outage must not drop the sit timer) while B's tracker keeps an
    id for max_age_s = 2 s: after 2-5 s the person comes back under a NEW id and the PC
    continues them onto the old track by box (pc/activity/room.py, _continue_ids; the
    continuation is tested in tests/test_room.py).  The tracker's value stays the one
    definition; the PC's hold must be at least it, or there would be nothing to continue."""
    from pc.activity.room import RoomConfig
    assert T.PERSON_LOST_S == Tracker().max_age_s == 2.0
    assert RoomConfig().person_lost_s == 5.0 and RoomConfig().person_lost_s >= T.PERSON_LOST_S
    from pc.activity import DEFAULT_KEYS
    assert DEFAULT_KEYS["person.lost_s"] == RoomConfig().person_lost_s


def test_pure_python_310_syntax():
    """common/ must import on the X3 (Python 3.10): no 3.11+ syntax, no numpy-2-only API."""
    import ast
    import pathlib
    source = pathlib.Path(T.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source, feature_version=(3, 10))
    assert not any(isinstance(n, ast.Match) for n in ast.walk(tree))
