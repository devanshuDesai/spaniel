"""The rules for the objects of a phrase and for their motion."""
import pytest

from vqcore.objects import Tracks, accept, direction, iou, motion


@pytest.mark.parametrize("scores, present, take", [
    ([0.82, 0.35], True, [True, False]),
    ([0.82, 0.60], None, [True, True]),                    # two objects, and no vote on the presence
    ([0.52], False, [False]),                              # the detector is not sure, and the decision model says no
    ([0.40, 0.45], True, [False, True]),                   # the object is there: the best box
    ([0.45], None, [False]),
    ([0.29], True, [False]),
    ([], True, []),
])
def test_accept(scores, present, take):
    assert accept(scores, present) == take


BOX = (900, 400, 1040, 540)


@pytest.mark.parametrize("dx, dy, name", [(60, 10, "to the right"), (-60, 10, "to the left"), (5, -80, "up"), (5, 80, "down"), (20, 20, "it does not move")])
def test_direction(dx, dy, name):
    assert direction(BOX, (BOX[0] + dx, BOX[1] + dy, BOX[2] + dx, BOX[3] + dy)) == name


def test_the_edge_of_a_large_object_is_not_steady():
    big = (100, 100, 1100, 900)
    assert direction(big, (150, 100, 1150, 900)) == "it does not move" and direction(big, (250, 100, 1250, 900)) == "to the right"


def test_motion_of_several_objects():
    right, left = (1000, 400, 1140, 540), (700, 400, 840, 540)
    assert motion({1: BOX}, {1: right}) == "to the right"
    assert motion({1: BOX, 2: BOX}, {1: right, 2: BOX}) == "to the right"      # the second object does not move
    assert motion({1: BOX, 2: BOX}, {1: right, 2: left}) is None
    assert motion({1: BOX}, {2: BOX}) is None and motion({}, {}) is None
    assert motion({1: BOX}, {1: BOX}) == "it does not move"


A, B = (100, 100, 200, 200), (500, 500, 600, 600)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1 and iou((0, 0, 10, 10), (20, 0, 30, 10)) == 0
    assert iou((0, 0, 10, 10), (5, 0, 15, 10)) == pytest.approx(1 / 3)


def test_a_track_starts_at_once_only_if_both_models_are_sure():
    assert Tracks().see([A], [0.6], [True], True, {}) == ([0], [])
    assert Tracks().see([A], [0.6], [True], None, {}) == ([], [])          # the decision model gives no vote
    assert Tracks().see([A], [0.4], [True], True, {}) == ([], [])          # the box is weak
    assert Tracks().see([A], [0.6], [False], False, {}) == ([], [])


def test_an_object_that_is_not_sure_starts_at_the_second_detection_frame():
    t = Tracks()
    assert t.see([A], [0.4], [True], True, {})[0] == [] and t.see([B], [0.4], [True], True, {})[0] == [0]      # it can move far in one second
    t = Tracks()
    assert t.see([A], [0.5], [True], None, {})[0] == [] and t.see([A], [0.5], [False], False, {})[0] == []
    assert t.see([A], [0.5], [True], None, {})[0] == []                    # the frame between them had no accepted box


def test_a_box_on_a_track_starts_nothing_and_the_best_box_starts_first():
    assert Tracks().see([A, B], [0.7, 0.6], [True, True], True, {"1": A}) == ([1], [])
    assert Tracks().see([A, B], [0.6, 0.7], [True, True], True, {}) == ([1, 0], [])


def test_a_track_ends_after_five_detection_frames_with_no_box():
    t = Tracks()
    assert [t.see([B], [0.4], [False], True, {"1": A})[1] for _ in range(5)] == [[], [], [], [], ["1"]]
    t = Tracks()
    ends = [t.see([A], [s], [False], p, {"1": A})[1] for s, p in [(0.4, False)] * 4 + [(0.35, None)] + [(0.4, False)] * 5]
    assert ends == [[]] * 9 + [["1"]]                                     # a weak box keeps the track, if the decision model does not say no
    t = Tracks()
    assert [t.see([A], [0.2], [False], True, {"1": A})[1] for _ in range(5)][-1] == ["1"]
