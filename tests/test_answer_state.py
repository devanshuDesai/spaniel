"""Answer state: votes, medians, the hold time, and missing evidence."""
import random

import pytest

from vqcore.answer_state import AnswerState, Debounce, yes_no_vote


def feed(state, votes):
    """votes: list of (t, vote). Returns all transitions."""
    out = []
    for t, v in votes:
        out += state.update(t, v)
    return out


def test_initial_state_is_unknown_and_three_votes_make_a_change():
    s = AnswerState("yes_no")
    assert s.stable is None
    assert feed(s, [(0, True), (200, True)]) == []
    (tr,) = feed(s, [(400, True)])
    assert (tr.t, tr.old, tr.new, tr.t_onset, tr.cause) == (400, None, True, 0, "votes")
    assert tr.event_type == "answer.on"


def test_abstain_frame_and_missing_frame_give_no_vote():
    s = AnswerState("yes_no")
    trs = feed(s, [(0, True), (200, None), (400, True), (600, None), (800, True)])
    assert [(t.t, t.new) for t in trs] == [(800, True)]


def test_vote_expires_after_the_window():
    s = AnswerState("yes_no")
    assert feed(s, [(0, True), (200, True), (1200, True)]) == []   # the votes at 0 and 200 are gone at 1200


def test_hold_time_delays_a_change_to_its_end():
    s = AnswerState("yes_no")
    feed(s, [(0, True), (200, True), (400, True)])                 # yes at 400, hold to 1400
    assert feed(s, [(600, False), (800, False), (1000, False), (1200, False)]) == []
    (tr,) = feed(s, [(1400, False)])
    assert (tr.t, tr.old, tr.new, tr.t_onset) == (1400, True, False, 600)
    assert tr.event_type == "answer.off"


def test_hold_end_between_two_frames_uses_the_hold_end_time():
    s = AnswerState("yes_no")
    feed(s, [(0, True), (200, True), (400, True)])
    assert feed(s, [(700, False), (900, False), (1100, False), (1300, False)]) == []
    (tr,) = feed(s, [(1500, None)])
    assert tr.t == 1400 and tr.new is False


def test_change_in_hold_time_is_dropped_if_the_votes_no_longer_support_it():
    s = AnswerState("yes_no")
    feed(s, [(0, True), (200, True), (400, True)])
    trs = feed(s, [(600, False), (800, False), (1000, False), (1100, True), (1200, True), (1300, True), (1400, True)])
    assert trs == [] and s.stable is True


def test_time_limit_makes_the_state_unknown_after_2000_ms():
    s = AnswerState("yes_no")
    feed(s, [(0, True), (200, True), (400, True)])
    assert feed(s, [(t, None) for t in range(600, 2400, 200)]) == []
    (tr,) = feed(s, [(2400, None)])
    assert (tr.t, tr.new, tr.cause, tr.event_type) == (2400, None, "ttl", "answer.unknown")


def test_change_to_unknown_has_no_hold_time():
    s = AnswerState("yes_no", Debounce(hold_ms=3000))
    feed(s, [(0, True), (200, True), (400, True)])                 # yes at 400, hold to 3400
    feed(s, [(600, False), (800, False), (1000, False)])
    (tr,) = s.advance(3100)                                        # last vote at 1000, limit at 3000
    assert (tr.t, tr.new, tr.cause) == (3000, None, "ttl")
    assert s.advance(3500) == []                                   # no change to `no` at the old hold end


@pytest.mark.parametrize("qtype,initial,other", [("yes_no", True, False), ("count", 2, 1), ("choice", "A", "B")])
@pytest.mark.parametrize("next_vote", [300, 1000, 1001])
def test_expiry_and_hold_deadlines_crossed_in_one_tick(qtype, initial, other, next_vote):
    # Expiry makes the answer unknown at 200. A subsequent vote waits for
    # the hold to end at 1200. If it has expired by then, it cannot fire.
    s = AnswerState(qtype, Debounce(votes=1, window_ms=5000, hold_ms=1000, ttl_ms=200))
    assert s.update(0, initial)[0].new == initial
    assert s.advance(200)[0].new is None
    assert not s.update(next_vote, other)
    changes = s.advance(1500)
    expected = [] if next_vote <= 1000 else [(1200, other), (next_vote + 200, None)]
    assert [(tr.t, tr.new) for tr in changes] == expected
    assert s.stable is None


def test_gap_clears_the_votes():
    s = AnswerState("yes_no")
    feed(s, [(0, True), (200, True), (400, True)])
    (tr,) = s.gap(500)
    assert (tr.new, tr.cause) == (None, "gap")
    assert feed(s, [(600, True), (800, True)]) == []               # old votes do not count
    assert s.gap(900) == []                                        # unknown already


def test_count_median_is_the_lower_middle_value():
    """An even number of valid counts gives an integer."""
    s = AnswerState("count", Debounce(votes=4))
    (tr,) = feed(s, [(0, 3), (200, 5), (400, 5), (600, 3)])
    assert tr.new == 3 and isinstance(tr.new, int)


def test_count_follows_the_median():
    s = AnswerState("count")
    trs = feed(s, [(0, 2), (200, 2), (400, 9), (600, 2), (800, 2)])
    assert [(t.t, t.new) for t in trs] == [(400, 2)]               # one outlier does not change the count


def test_choice_needs_more_than_half():
    """With no majority, the stable choice does not change."""
    s = AnswerState("choice")
    assert feed(s, [(0, "A"), (200, "B"), (400, "C")]) == []
    assert feed(s, [(600, "A")]) == []                             # 2 of 4 is not more than half
    (tr,) = feed(s, [(800, "A")])
    assert (tr.t, tr.new, tr.event_type) == (800, "A", "answer.changed")
    assert feed(s, [(1000, "B"), (1200, "B")]) == []               # votes in window: A A B B + older, no majority for B
    assert s.stable == "A"


def test_alternating_choice_changes_one_time_each_second_at_most():
    """The hold time limits the rate of changes."""
    s = AnswerState("choice")
    trs = feed(s, [(t, "AB"[(t // 200) % 2]) for t in range(0, 60_000, 200)])
    times = [t.t for t in trs]
    assert len(times) >= 30                                        # the input does make changes
    assert all(b - a >= 1000 for a, b in zip(times, times[1:]))
    assert len(times) <= 60


def test_low_frame_rate_values():
    d = Debounce.for_inference_period(1000)
    assert (d.window_ms, d.ttl_ms, d.votes, d.hold_ms) == (3000, 4000, 3, 1000)
    assert Debounce.for_inference_period(200) == Debounce()
    s = AnswerState("yes_no", d)
    trs = feed(s, [(0, True), (1000, True), (2000, True)])
    assert [(t.t, t.new) for t in trs] == [(2000, True)]


def test_window_question_with_one_vote():
    s = AnswerState("yes_no", Debounce(votes=1))
    assert [t.new for t in feed(s, [(0, True)])] == [True]
    assert [(t.t, t.new) for t in feed(s, [(900, False), (1800, False)])] == [(1000, False)]


def test_yes_no_vote_thresholds():
    assert yes_no_vote(0.7, 0.0) is True
    assert yes_no_vote(0.6, 0.0) is True
    assert yes_no_vote(0.5, 0.0) is None                           # between the two thresholds
    assert yes_no_vote(0.4, 0.0) is False
    assert yes_no_vote(0.3, 0.5, abstain=True) is None             # "cannot tell" is the largest


def test_yes_no_vote_compares_yes_with_no_by_default():
    assert yes_no_vote(0.0001, 0.99) is False                      # an empty scene: "cannot tell" is the best option, and "no" comes next
    assert yes_no_vote(0.3, 0.5) is True and yes_no_vote(0.25, 0.5) is None
    assert yes_no_vote(0.0, 1.0) is None and yes_no_vote(0.0, 1.0000001) is None      # no value for "yes" and "no"


def test_unknown_question_type_is_refused():
    with pytest.raises(ValueError):
        AnswerState("text")


@pytest.mark.parametrize("qtype,values", [("yes_no", [True, False]), ("choice", ["A", "B", "C"]), ("count", [0, 1, 2, 3, 7])])
@pytest.mark.parametrize("seed", range(20))
def test_invariants_on_random_votes(qtype, values, seed):
    rng = random.Random(seed)
    s = AnswerState(qtype)
    t, last_frame, last_change, last_known_change = 0, None, None, None
    for _ in range(600):
        t += rng.choice([200, 200, 200, 400, 1000, 2600])
        vote = rng.choice(values + [None]) if rng.random() < 0.7 else (values[0] if rng.random() < 0.8 else None)
        for tr in s.update(t, vote):
            assert tr.old != tr.new
            assert tr.t <= t
            if last_frame is not None:
                assert tr.t > last_frame          # a change is never dated before the frame that came before it
            if last_change is not None:
                assert tr.t >= last_change
            if tr.new is not None and last_known_change is not None:
                assert tr.t - last_known_change >= 1000   # the hold time
            if qtype == "count" and tr.new is not None:
                assert isinstance(tr.new, int)
            last_change = tr.t
            if tr.new is not None:
                last_known_change = tr.t
        last_frame = t
