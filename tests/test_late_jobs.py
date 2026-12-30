"""Late questions in the gaps of the live engine, with a virtual clock and models that only take time."""
import collections
import types

import pytest

from vqcore.scheduler import Job, Overload, Scheduler, Stage
from vqengine.late_jobs import LOOK, Desk, Filler, LateWork
from vqengine.short_text import ShortText

PERIOD = 200.0


class World:
    """A memory with one picture each 2 seconds. `shows`: the pictures that show the event, for the first and for the second model."""

    def __init__(self, first, second=None, look_ms=20.0, frame_ms=30.0, gone=(), broken=False, limit_ms=10_000):
        self.ms, self.log, self.frame_ms, self.look_ms, self.broken, self.asked_second = 0.0, [], frame_ms, look_ms, broken, 0
        times = list(range(0, 400_000, 2000))
        self.s = Scheduler(lambda: self.ms, overload=Overload())
        find = lambda phrase, t0, t1: ([t for t in times if t % 20_000 == 0] + [40_000 + 2000], [t for t in times if t0 <= t < t1])
        self.desk = Desk(find, lambda which, t: None if t in gone else (which, t), lambda: self.ms, second=second is not None, limit_ms=limit_ms)
        models = {"first": lambda look: self.spend(look_ms) or (0.9 if look.data[1] in first else 0.1), "second": lambda look: self.other(look, second)}
        self.work = LateWork(self.desk, self.s, models, self.stage, collections.defaultdict(lambda: look_ms * 1.1), pause_ms=60_000)
        self.desk.start()

    def spend(self, ms):
        self.ms += ms

    def other(self, look, shows):
        self.asked_second += 1
        self.spend(30.0)
        if self.broken:
            raise OSError("no answer")
        return 0.9 if look.data[1] in shows else 0.1

    def stage(self, name, f):
        def run():
            self.log.append((name, self.ms))
            f()
        return Stage(name, 1.1 * self.look_ms if name == "late/first" else 33.0, run)

    def run(self, ticket, frames=400, live=None):
        """The frame job and the gap of each frame, until the question has an answer."""
        k = int(self.ms // PERIOD) + 1
        for k in range(k, k + frames):
            start = k * PERIOD
            assert self.ms <= start, "a look made a frame job late"
            self.ms = start + self.frame_ms
            if live:
                self.s.release(live(start))
            self.work.gap(start + PERIOD)
            if not self.desk.open:
                assert ticket.done.wait(5)
                return ticket
        raise AssertionError("no answer")


def ask(world, **more):
    return world.run(world.desk.ask("Is there a dog?", "a dog"), **more)


def test_a_late_question_finds_the_event_and_no_frame_job_is_late():
    w = World(first=set(range(38_000, 48_000, 2000)))
    t = ask(w)
    assert t.error is None and [(e.first, e.last) for e in t.answer.events] == [(38_000, 46_000)]
    assert t.looks == t.answer.looked > 20 and w.s.counts[LOOK].done == t.looks and w.s.counts[LOOK].missed == 0
    assert t.ended - t.asked < 2000                           # about 30 looks of 20 ms in gaps of 160 ms


class Writer(ShortText):
    """Each token is one letter, and 0 is the end."""

    def __init__(self, limit=8):
        self.tok, self.limit, self.end = types.SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids))), limit, {0}

    def start(self, question):
        return [[1, 2]], [[7]]


def say(text):
    return lambda look: (([*map(ord, text), 0])[len(look.row[0][0]) - 2], 0.9 if len(look.row[0][0]) > 2 else 0.6)


@pytest.mark.parametrize("said, limit, text, whole", [("red", 8, "red", True), ("cannot tell", 20, None, True), ("a long text", 6, "a long", False)])
def test_a_short_text_for_each_event_comes_from_one_look_for_each_token(said, limit, text, whole):
    w = World(first=set(range(38_000, 48_000, 2000)))
    w.desk.writer, w.work.models["text"] = Writer(limit), lambda look: w.spend(20.0) or say(said)(look)
    t = w.run(w.desk.ask("Is there a truck?", "a truck", then="Which color is the truck?"))
    assert t.error is None and t.texts == [{"t": 42_000, "text": text, "p": 0.6, "whole": whole}]
    assert t.looks == t.answer.looked + (len(said) + 1 if whole else limit)


def test_no_event_gives_no_text_and_an_engine_without_texts_refuses_the_question():
    w = World(first=())
    with pytest.raises(ValueError, match="no short texts"):
        w.desk.ask("Is there a truck?", then="Which color is the truck?")
    w.desk.writer = Writer()
    t = w.run(w.desk.ask("Is there a truck?", "a truck", then="Which color is the truck?"))
    assert t.error is None and not t.answer.found and t.texts == []


def test_the_live_jobs_go_first():
    w = World(first={40_000, 42_000})
    order = []

    def live(start):
        return Job("window", [Stage("window", 60.0, lambda: order.append(len(w.log)) or w.spend(55.0))], start + 1000, base=start)
    ask(w, live=live)
    in_gap = [sum(k * PERIOD <= at < (k + 1) * PERIOD for _, at in w.log) for k in range(1, 4)]
    assert w.s.counts["window"].missed == 0 and order[0] == 0 and max(in_gap) <= 5
    assert all((at % PERIOD) >= 85 for _, at in w.log)       # after the frame job (30 ms) and the window (55 ms)


def test_a_second_model_removes_an_event():
    shows = {40_000, 42_000, 100_000, 102_000}
    t = ask(World(first=shows, second={100_000, 102_000}))
    assert [e.first for e in t.answer.events] == [100_000] and [e.first for e in t.answer.removed] == [40_000]


def test_a_second_model_that_does_not_answer_removes_nothing_and_gets_a_pause():
    w = World(first={40_000, 42_000, 100_000, 102_000}, second=set(), broken=True)
    t = ask(w)
    assert t.error is None and len(t.answer.events) == 2 and t.second_errors == 4 and w.asked_second == 1
    w.ms += 60_000
    assert ask(w).second_errors == 4 and w.asked_second == 2  # after the pause, the engine asks the server again


def test_a_question_with_no_time_stops_and_the_live_load_stays():
    w = World(first=set(), look_ms=100.0, limit_ms=1500)
    t = ask(w)
    assert t.answer is None and t.error.startswith("not complete after")
    assert w.s.counts[LOOK].missed > 0 and w.s.overload.steps_taken == 0
    assert ask(World(first={40_000, 42_000})).answer.found


def test_a_picture_that_is_gone_and_a_bad_question():
    w = World(first={40_000, 42_000, 44_000}, gone={40_000})
    assert [e.first for e in ask(w).answer.events] == [42_000]
    w.desk.find = lambda *x: 1 / 0
    t = ask(w)
    assert t.error.startswith("ZeroDivisionError") and w.desk.is_alive()


def test_close_ends_the_open_questions():
    w = World(first=set())
    tickets = [w.desk.ask("Is there a dog?") for _ in range(3)]
    w.work.close()
    assert not w.desk.is_alive() and all(t.error for t in tickets)


@pytest.mark.parametrize("keep, steps", [(True, 0), (False, 1)])
def test_a_job_can_miss_with_no_load_reduction(keep, steps):
    s = Scheduler(lambda: 0.0)
    if keep:
        s.keep_load.add("x")
    s.miss("x")
    assert s.overload.steps_taken == steps and s.counts["x"].missed == 1


def test_no_question_comes_after_the_end_of_the_engine():
    w = World(first=[40_000])
    filler = Filler(w.desk, lambda t0, t1: [])
    w.work.close()
    for late in (lambda: w.desk.ask("Is there a dog?"), lambda: filler.ask("Is there a dog?", 0, 1000)):
        with pytest.raises(RuntimeError, match="stopped"):
            late()
    assert not w.desk.open and not w.desk.fills
