"""Backfill: intervals from the answers for stored pictures, their place in the interval store, and the looks in the gaps of the live engine."""
import random

import pytest

from tests.test_late_jobs import PERIOD, World, ask
from vqcore.backfill import confirmed_spans, spans, steady, total
from vqcore.intervals import IntervalRevision, IntervalStore
from vqengine.late_jobs import FILL, LOOK, Filler

Y, N = True, False


def at(*values, step=2000, start=0):
    return [start + step * i for i in range(len(values))], list(values)


def test_an_event_starts_and_ends_between_two_pictures():
    found = spans(*at(N, N, Y, Y, Y, N, N))
    assert [(s.value, s.t_on, s.t_off, s.first, s.last) for s in found] == [(N, 0, 3000, 0, 2000), (Y, 3000, 9000, 4000, 8000), (N, 9000, 12000, 10000, 12000)]
    assert total(found) == {"count": 1, "total_ms": 6000, "error_ms": 2000, "known_ms": 12000}


def test_one_picture_alone_changes_nothing():
    assert total(spans(*at(N, N, Y, N, N, N)))["count"] == 0
    assert total(spans(*at(N, Y, Y, N, Y, Y, N)))["count"] == 1
    assert total(spans(*at(Y, N, N, N)))["count"] == 0 and total(spans(*at(Y, Y, N, N)))["count"] == 1
    assert steady([Y, N]) == [N, N] and steady([2, 5, 2, 3, 3]) == [2, 2, 3, 3, 3]


def test_a_time_with_no_pictures_ends_an_interval():
    a, b = at(Y, Y, Y, Y), at(Y, Y, Y, Y, start=60_000)
    found = spans(a[0] + b[0], a[1] + b[1])
    assert [(s.t_on, s.t_off) for s in found] == [(0, 6000), (60_000, 66_000)] and total(found)["known_ms"] == 12_000
    assert spans([], []) == [] and spans([0, 2000], [None, None]) == []
    lonely = [0, 2000, 4000, 3_600_000, 7_200_000, 7_202_000, 7_204_000]
    assert [(s.t_on, s.t_off) for s in spans(lonely, [Y] * 7)] == [(0, 4000), (7_200_000, 7_204_000)]      # one picture does not connect two long gaps
    few = spans(*at(Y, Y, None, Y, Y))                        # one picture is gone
    assert [(s.t_on, s.t_off) for s in few] == [(0, 8000)]
    many = spans(*at(Y, Y, Y, *[None] * 10, Y, Y, Y))         # no answer for 20 seconds: the value is not known
    assert [(s.t_on, s.t_off) for s in many] == [(0, 4000), (26_000, 30_000)]


def test_the_error_of_the_duration_is_inside_its_limit():
    r = random.Random(1)
    for _ in range(300):
        a = r.choice([r.uniform(5000, 50_000), r.uniform(0, 5000)])
        b = a + r.uniform(4100, 40_000)
        times = list(range(0, 120_000, r.choice([500, 1000, 2000])))
        got = total(spans(times, [a <= t < b for t in times]))
        assert got["count"] == 1 and abs(got["total_ms"] - (b - a)) <= got["error_ms"]
    assert [(s.t_off, s.error_ms) for s in spans(*at(N, Y, Y, Y, Y, Y, N, N, N, N)) if s.value] == [(11_000, 3000)]       # the first "no" has no neighbor that agrees


def test_a_backfill_in_the_interval_store():
    db, q = IntervalStore(), "Is there a dog?"
    found = spans(*at(N, N, Y, Y, Y, N, N))
    assert db.write_backfill("s", q, 0, 14_000, found, 1) == 3
    assert db.count_events("s", q, 0, 14_000).value == 1 and db.total_time("s", q, 0, 14_000).value == 6000
    db.write_backfill("s", q, 0, 14_000, found, 2)            # the same range again: no row is there two times
    assert db.total_time("s", q, 0, 14_000).value == 6000
    db.write_backfill("s", q, 5000, 14_000, [], 3)            # a part of the range: the part before it stays
    assert db.total_time("s", q, 0, 14_000).value == 2000
    assert {x for x, in db.db.execute("SELECT source FROM intervals")} == {"backfill"}
    with pytest.raises(ValueError, match="outside"):
        db.write_backfill("s", q, 0, 5000, found, 4)
    db.write("s", IntervalRevision(f"run:{q}:1", 1, "open", q, True, 20_000, None), 5)
    with pytest.raises(ValueError, match="was live"):
        db.write_backfill("s", q, 0, 30_000, found, 6)
    assert db.write_backfill("s", q, 0, 20_000, found, 7) == 3


def test_an_event_across_two_backfills_is_one_event():
    db, q, day = IntervalStore(), "Is there a dog?", range(0, 100_000, 2000)

    def fill(t0, t1, now):
        times = [t for t in day if t0 <= t < t1]
        return db.write_backfill("s", q, t0, t1, spans(times, [Y] * len(times)), now)
    fill(0, 50_000, 1)
    fill(50_000, 100_000, 2)
    assert (db.count_events("s", q, 0, 100_000).value, db.total_time("s", q, 0, 100_000).value) == (1, 98_000)
    fill(40_000, 60_000, 3)                                   # again, for a part in the middle
    assert (db.count_events("s", q, 0, 100_000).value, db.total_time("s", q, 0, 100_000).value) == (1, 98_000)


def test_a_backfill_does_not_write_a_time_that_the_user_deleted():
    db, q = IntervalStore(), "Is there a dog?"
    db.mark_deleted("s", 4000, 6000, now_ms=50)
    found = spans(*at(N, N, Y, Y, Y, N, N, N))
    assert db.write_backfill("s", q, 0, 16_000, found, 100, started_ms=10) == 2 and db.count_events("s", q, 0, 16_000).value == 0
    with pytest.raises(ValueError, match="the user deleted"):
        db.write_backfill("s", q, 0, 16_000, found, 100, started_ms=60)


def test_the_pictures_around_a_deleted_time_are_no_neighbors():
    """The pictures of the deleted time are gone, and the answers at its two sides must not change each other."""
    db, q = IntervalStore(), "Is there a dog?"

    def fill(times, values):
        db.write_backfill("s", q, 0, 30_000, spans(times, values, deleted=db.deleted("s")), 200, started_ms=60)
        return db.count_events("s", q, 0, 30_000).value, db.ever("s", q, 4000, 6000).value
    db.mark_deleted("s", 4000, 6000, now_ms=50)
    assert fill([0, 2000, 6000, 8000, 10_000], [Y] * 5) == (2, False)
    assert fill([0, 2000, 6000, 8000, 10_000], [N, N, Y, Y, Y]) == (1, False)
    assert fill([2000, 6000, 8000, 10_000], [N, Y, Y, Y]) == (1, False) and db.count_events("s", q, 0, 4000).value == 0


def filled(first, **more):
    w = World(first=first, **more)
    w.work.filler = Filler(w.desk, lambda t0, t1: range(t0, t1, 2000))
    w.work.filler.start()
    return w


def drive(w, fill, frames=400):
    k = int(w.ms // PERIOD) + 1
    for k in range(k, k + frames):
        assert w.ms <= k * PERIOD, "a look made a frame job late"
        w.ms = k * PERIOD + w.frame_ms
        w.work.gap((k + 1) * PERIOD)
        if not w.desk.fills:
            assert fill.done.wait(5)
            return fill
    raise AssertionError("no end")


def test_a_backfill_uses_the_gaps_and_leaves_free_time():
    w = filled(set(range(40_000, 60_000, 2000)))
    fill = drive(w, w.work.filler.ask("Is there a dog?", 0, 400_000))
    assert fill.error is None and len(fill.values) == 200 and total(fill.found)["count"] == 1 and total(fill.found)["total_ms"] == 20_000
    assert w.s.counts[FILL].done == fill.looks == 200 and w.s.counts[FILL].missed == 0
    ends = [(t % PERIOD) + w.look_ms for _, t in w.log]
    assert max(ends) <= PERIOD - 10 - 60                      # the guard time and the free time


def test_a_late_question_goes_before_a_backfill():
    w = filled({40_000, 42_000})
    fill = w.work.filler.ask("Is there a cat?", 0, 400_000)
    t = ask(w)
    assert t.answer.found and t.error is None and t.ended - t.asked < 2000 and not fill.done.is_set()
    assert drive(w, fill).error is None and w.s.counts[LOOK].missed == 0


def test_an_error_of_the_model_stops_one_question_and_not_the_engine():
    w = filled({40_000, 42_000})
    good, count = w.work.models["first"], [0]

    def bad(look):
        count[0] += 1
        if count[0] == 5:
            raise ValueError("the question is too long")
        return good(look)
    w.work.models["first"] = bad
    fill = drive(w, w.work.filler.ask("Is there a dog?", 0, 400_000))
    assert fill.error == "ValueError: the question is too long" and fill.found is None and not w.desk.slow
    assert drive(w, w.work.filler.ask("Is there a dog?", 0, 400_000)).error is None
    count[0] = 4
    assert ask(w).error == "ValueError: the question is too long" and ask(w).answer.found


def test_an_event_that_the_second_model_does_not_confirm_becomes_a_no():
    found = spans(*at(N, N, Y, Y, Y, N, N, Y, Y, N, N))
    says = {4000: 0.1, 8000: 0.7, 14_000: 0.5, 16_000: 0.5}
    kept = confirmed_spans(found, lambda times: [says[t] for t in times])
    assert [(s.value, s.t_on, s.t_off, s.first, s.last) for s in kept] == [(N, 0, 3000, 0, 2000), (Y, 3000, 9000, 4000, 8000), (N, 9000, 20_000, 10_000, 20_000)]
    assert confirmed_spans(found, lambda times: [None, None]) == found        # no answer changes nothing
    assert total(confirmed_spans(found, lambda times: [None, 0.1]))["count"] == 0
    a, b = at(Y, Y, Y), at(N, N, N, start=60_000)             # a time with no pictures stays a time with no value
    assert [(s.t_on, s.t_off) for s in confirmed_spans(spans(a[0] + b[0], a[1] + b[1]), lambda times: [0.1] * len(times))] == [(0, 4000), (60_000, 64_000)]


def test_the_second_model_sees_only_pictures_with_a_yes_of_the_first_model():
    # "yes" at 4 s, "no" at 6 s, "yes" from 8 s: the picture at 6 s takes the value of its neighbors and is the start. The end at 16 s is the same case
    times, values = at(N, N, Y, N, Y, Y, Y, Y, N, Y, N, N)
    event = next(s for s in spans(times, values) if s.value)
    assert (event.first, event.last, event.own) == (6000, 16_000, (8000, 14_000))
    asked = []
    kept = confirmed_spans(spans(times, values), lambda t: asked.extend(t) or [0.99 if x in (8000, 14_000) else 0.4 for x in t])
    assert asked == [8000, 14_000] and total(kept)["count"] == 1
    alone = next(s for s in spans(*at(N, Y, N, Y, N, N)) if s.value)         # the only picture of this event has a "no"
    assert (alone.first, alone.last, alone.own) == (4000, 4000, (4000,))


def test_a_second_model_checks_the_events_of_a_backfill():
    w = filled(set(range(40_000, 60_000, 2000)) | {100_000, 102_000, 104_000}, second={58_000})
    fill = drive(w, w.work.filler.ask("Is there a dog?", 0, 400_000))
    assert fill.error is None and len(fill.values) == 200 and w.asked_second == 4 and fill.second_errors == 0
    assert total(fill.found)["count"] == 1 and total(fill.found)["total_ms"] == 20_000
    assert fill.checked == [(40_000, 0.1), (58_000, 0.9), (100_000, 0.1), (104_000, 0.1)]
    assert w.s.counts[FILL].done == fill.looks == 204 and w.s.counts[FILL].missed == 0
    assert max((t % PERIOD) + (w.look_ms if name == "late/first" else 30) for name, t in w.log) <= PERIOD - 10 - 60


def test_a_backfill_does_not_change_if_the_second_model_gives_no_answer():
    w = filled(set(range(40_000, 60_000, 2000)), second=set(), broken=True)
    fill = drive(w, w.work.filler.ask("Is there a dog?", 0, 400_000))
    assert fill.error is None and total(fill.found)["total_ms"] == 20_000 and fill.second_errors == 2


def test_a_look_of_the_second_model_does_not_start_in_a_gap_that_is_too_short():
    w = filled({40_000, 42_000}, second={40_000, 42_000}, frame_ms=100.0)
    w.work.declared = {"late/first": 22.0, "late/second": 90.0}
    fill = w.work.filler.ask("Is there a dog?", 0, 60_000)
    with pytest.raises(AssertionError, match="no end"):
        drive(w, fill, frames=60)
    assert len(fill.values) == 30 and w.asked_second == 0 and fill.found is None
    w.work.close()
    assert fill.done.wait(5) and fill.error == "the engine stopped"


def test_the_end_of_the_engine_and_a_picture_that_is_gone():
    w = filled({40_000, 42_000, 46_000, 48_000}, gone={44_000})
    fill = drive(w, w.work.filler.ask("Is there a dog?", 30_000, 60_000))
    assert fill.values[7] is None and total(fill.found)["count"] == 1
    fill = w.work.filler.ask("Is there a dog?", 0, 400_000)
    w.work.close()
    assert fill.done.wait(5) and fill.error == "the engine stopped" and fill.found is None and not w.work.filler.is_alive()


def test_two_backfills_do_not_join_across_a_deleted_or_a_live_time():
    def filled_around(between):
        db, q = IntervalStore(), "Is there a dog?"
        db.write_backfill("s", q, 0, 10_001, spans(range(0, 10_001, 2000), [Y] * 6), 1)
        between(db, q)
        db.write_backfill("s", q, 12_000, 22_001, spans(range(12_000, 22_001, 2000), [Y] * 6), 3)
        return db.count_events("s", q, 0, 30_000).value, db.ever("s", q, 10_500, 11_500).value
    assert filled_around(lambda db, q: None) == (1, True)
    assert filled_around(lambda db, q: db.mark_deleted("s", 10_500, 11_500, now_ms=2)) == (2, False)
    live = lambda db, q: [db.write("s", IntervalRevision(f"run:{q}:1", n, state, q, False, 10_500, None, end), 2) for n, state, end in ((1, "open", None), (2, "closed", 11_500))]
    assert filled_around(live) == (2, False)


def test_a_backfill_of_the_engine_around_a_deleted_time_goes_into_the_store():
    db, q = IntervalStore(), "Is there a dog?"
    db.mark_deleted("s", 9000, 11_000, now_ms=0)
    w = filled(first=range(0, 20_000, 2000))
    w.work.filler.times = lambda t0, t1: [t for t in range(t0, t1, 2000) if t != 10_000]
    fill = drive(w, w.work.filler.ask(q, 0, 40_000, db.deleted("s")))
    db.write_backfill("s", q, 0, 40_000, fill.found, 100, started_ms=50)
    assert db.count_events("s", q, 0, 40_000).value == 2 and not db.ever("s", q, 9000, 11_000).value
    w.work.close()
