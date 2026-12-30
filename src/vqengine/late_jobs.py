"""Late questions in the live engine: they use the GPU only in the free time between two frames.

Two threads work on a late question:

  - `Desk` is a thread of its own. It finds the candidates in the index, reads the pictures from the disk, and follows the rules of
    `vqcore.search`. It uses the CPU only.
  - The worker of the GPU runs one look at one picture as a gap job (`LateWork`). A look starts only if it ends before the next frame arrives,
    as each other stage. The live jobs and the open phrases go first (`Job.rank`). The deadline of a look is the end of the question.

A second model can confirm each event (`vqcore.search.confirmed`). It runs in a ready-made server (`vqengine.servers`). The request is also a gap job,
so the server does not use the GPU during a frame job.

A question can have a second part with a short text as the answer (`then`): "Is there a truck?", then "Which color is the truck?". The first model makes the text for the
middle picture of each event, one token in each look (`vqengine.short_text`).

A backfill (`Filler`) answers a question on each stored picture of a time range, for counts and durations (`vqcore.backfill`). Its looks come last: one runs only
if no other job fits into the gap, and only if it ends `rest_ms` before the next frame arrives. So the worker keeps free time, and a backfill has no time limit.

Rules:
  - A question that is not complete after `limit_ms` stops, and its result has an error. It does not reduce the live load.
  - The second model also confirms each event of a backfill, on its first and its last picture (`vqcore.backfill.confirmed_spans`).
  - An error of the second model never stops the engine. The event then stays, and the result has the number of these errors. After an error,
    the engine does not ask the server for `pause_ms`, because a server that does not answer blocks the worker until the timeout.
"""
import os
import queue
import threading
from collections import deque
from dataclasses import dataclass, field

from vqcore.backfill import confirmed_spans, spans
from vqcore.scheduler import Job
from vqcore.search import confirmed, late_question

LOOK, FILL = "late_look", "backfill"    # the names of the gap jobs


class TooLate(Exception):
    """The question has no time left."""


@dataclass(eq=False)
class Ticket:
    question: str
    phrase: str
    t0: int
    t1: int
    asked: float                       # ms on the clock of the engine
    deadline: float
    answer: object = None
    candidates: list = field(default_factory=list)
    error: str | None = None
    ended: float | None = None
    ms: dict = field(default_factory=dict)                    # the time until the index has the candidates, and until the first model is complete
    then: str | None = None            # a question with a short text as its answer, for each event
    texts: list = field(default_factory=list)                 # the results: {"t", "text", "p", "whole"}
    looks: int = 0
    second_errors: int = 0
    done: threading.Event = field(default_factory=threading.Event)


@dataclass(eq=False)
class Look:
    ticket: Ticket
    which: str                         # "first", "second", or "text"
    data: object
    p: object = None                   # the probability of "yes" against "no". For "text": (token, probability)
    row: object = None                 # for "text": the row with the tokens before the next one
    lost: bool = False
    error: Exception | None = None
    done: threading.Event = field(default_factory=threading.Event)

    def result(self):
        self.done.wait()
        if self.lost:
            raise TooLate
        if self.error:
            raise self.error
        return self.p


class Desk(threading.Thread):
    """`find(phrase, t0, t1)` gives the candidates, best first, and the times of all pictures. `prepare(which, t)` gives the input of a model
    for the picture of the time t, or None if the picture is gone. `second`: True if a second model must confirm the events."""

    def __init__(self, find, prepare, clock, second=False, limit_ms=10_000, cores=None, writer=None, **rules):
        """`writer`: a `vqengine.short_text.ShortText`, for the questions with `then`."""
        super().__init__(daemon=True)
        self.writer = writer
        self.find, self.prepare, self.clock, self.second, self.limit_ms, self.cores = find, prepare, clock, second, limit_ms, cores
        self.rules = {"batch": 64} | rules                    # all candidates at the same time, so the worker always has the next picture
        self.asked, self.todo, self.change, self.open = queue.SimpleQueue(), deque(), threading.Condition(), 0
        self.slow, self.fills = deque(), 0                    # the looks of the backfills, and the number of open backfills
        self.closed = False

    def ask(self, question, phrase=None, t0=0, t1=10**15, then=None) -> Ticket:
        if then and not self.writer:
            raise ValueError("this engine has no short texts")
        now = self.clock()
        ticket = Ticket(question, phrase or question, t0, t1, now, now + self.limit_ms, then=then)
        with self.change:                                     # with `close` in the same lock, no question comes after the end of the queue
            if self.closed:
                raise RuntimeError("the engine stopped")
            self.open += 1
            self.asked.put(ticket)
        return ticket

    def close(self):
        with self.change:
            self.closed = True
            self.asked.put(None)

    def run(self):
        if self.cores:
            os.sched_setaffinity(0, self.cores)               # 0 is this thread: the frame job keeps its own core
        while (ticket := self.asked.get()) is not None:
            try:
                self._work(ticket)
            except TooLate:
                ticket.error = "the engine stopped" if self.closed else f"not complete after {self.limit_ms / 1000:.0f} seconds"
            except Exception as e:                            # one bad question must not stop the others
                ticket.error = f"{type(e).__name__}: {e}"
            ticket.ended = self.clock()
            with self.change:
                self.open -= 1
                self.change.notify()
            ticket.done.set()

    def _work(self, ticket):
        ticket.candidates, times = self.find(ticket.phrase, ticket.t0, ticket.t1)
        ticket.ms["index"] = self.clock() - ticket.asked
        answer = late_question(times, ticket.candidates, self._check(ticket, "first"), **self.rules)
        ticket.ms["first"] = self.clock() - ticket.asked
        ticket.answer = confirmed(answer, self._check(ticket, "second")) if self.second else answer
        if ticket.then:
            for e in ticket.answer.events:
                t = e.pictures[len(e.pictures) // 2]
                if (data := self.prepare("text", t)) is not None:
                    ticket.texts.append({"t": t} | self.writer.grow(ticket.then, lambda row: self._look(Look(ticket, "text", data, row=row))))
            ticket.ms["text"] = self.clock() - ticket.asked

    def _look(self, look):
        """One look, and the wait for its result."""
        if self.clock() >= look.ticket.deadline:
            raise TooLate
        self._put(look)
        return look.result()

    def _put(self, look):
        with self.change:
            self.todo.append(look)
            self.change.notify()

    def _check(self, ticket, which):
        def check(times):
            looks = []
            for t in times:
                if self.clock() >= ticket.deadline:
                    raise TooLate
                data = self.prepare(which, t)
                looks.append(None if data is None else Look(ticket, which, data))
                if data is not None:
                    self._put(looks[-1])
            return [None if x is None else x.result() for x in looks]
        return check

    def take(self) -> list:
        with self.change:
            out = list(self.todo)
            self.todo.clear()
        return out

    def wait(self, seconds, slow=False) -> bool:
        """Wait for a new look. False if none comes in this time, or if no question is open. `slow`: a look of a backfill also counts."""
        with self.change:
            self.change.wait_for(lambda: self.todo or slow and self.slow or not self.open and not (slow and self.fills), seconds)
            return bool(self.todo or slow and self.slow)


@dataclass(eq=False)
class Fill:
    question: str
    t0: int
    t1: int
    asked: float
    deadline: float = float("inf")
    times: list = field(default_factory=list)                 # all pictures of the range
    values: list = field(default_factory=list)                # the answers up to now: True, False, or None. A backfill that stopped can go on after them
    found: list | None = None                                 # the intervals, at the end
    checked: list = field(default_factory=list)               # the answers of the second model for the ends of the events: (time, probability or None)
    error: str | None = None
    ended: float | None = None
    looks: int = 0
    second_errors: int = 0
    deleted: tuple = ()                # the time ranges that the user deleted
    done: threading.Event = field(default_factory=threading.Event)


class Filler(threading.Thread):
    """`times(t0, t1)` gives the times of the stored pictures. `ahead`: the number of pictures that wait for the worker, so it never waits for the disk."""

    def __init__(self, desk, times, ahead=8, sure=0.5, cores=None):
        super().__init__(daemon=True)
        self.desk, self.times, self.ahead, self.sure, self.cores, self.asked = desk, times, ahead, sure, cores, queue.SimpleQueue()

    def ask(self, question, t0, t1, deleted=()) -> Fill:
        """`deleted`: the result of `IntervalStore.deleted`, which the store needs for the intervals (`write_backfill`)."""
        fill = Fill(question, t0, t1, self.desk.clock(), deleted=tuple(deleted))
        with self.desk.change:
            if self.desk.closed:
                raise RuntimeError("the engine stopped")
            self.desk.fills += 1
            self.asked.put(fill)
        return fill

    def close(self):
        """Call it after the `close` of the desk."""
        self.asked.put(None)

    def run(self):
        if self.cores:
            os.sched_setaffinity(0, self.cores)
        while (fill := self.asked.get()) is not None:
            try:
                self._work(fill)
            except TooLate:
                fill.error = "the engine stopped"
            except Exception as e:
                fill.error = f"{type(e).__name__}: {e}"
            fill.ended = self.desk.clock()
            with self.desk.change:
                self.desk.slow = deque(x for x in self.desk.slow if x.ticket is not fill)     # after an error, its looks do not run
                self.desk.fills -= 1
                self.desk.change.notify()
            fill.done.set()

    def _work(self, fill):
        fill.times, waiting = list(self.times(fill.t0, fill.t1)), deque()

        def put(which, t):
            if self.desk.closed:
                raise TooLate
            if (data := self.desk.prepare(which, t)) is None:
                return None
            look = Look(fill, which, data)
            with self.desk.change:
                self.desk.slow.append(look)
                self.desk.change.notify()
            return look

        def end_one():
            look = waiting.popleft()
            if look is not None:
                look.result()
            fill.values.append(None if look is None or look.p is None else look.p >= self.sure)
        for t in fill.times:
            waiting.append(put("first", t))
            if len(waiting) >= self.ahead:
                end_one()
        while waiting:
            end_one()

        def check(times):
            p = [look and look.result() for look in [put("second", t) for t in times]]
            fill.checked += zip(times, p)
            return p
        found = spans(fill.times, fill.values, deleted=fill.deleted)
        fill.found = confirmed_spans(found, check) if self.desk.second else found


class LateWork:
    """The side of the worker. `models` has one function for each model: it takes a `Look` and returns the probability of "yes".
    `stage(name, f)` makes a stage that measures its time, for example `Engine._stage`."""

    def __init__(self, desk, scheduler, models, stage, declared, pause_ms=60_000, rest_ms=60.0):
        self.rest_ms, self.filler = rest_ms, None
        self.desk, self.s, self.models, self.stage, self.declared, self.pause_ms = desk, scheduler, models, stage, declared, pause_ms
        self.no_second_until = None
        scheduler.keep_load |= {LOOK, FILL}

    def job(self, look) -> Job:
        def run():
            try:
                look.p = self._second(look) if look.which == "second" else self.models[look.which](look)
            except Exception as e:                            # for example a question that is too long: only this question gets the error
                look.error = e
            look.ticket.looks += 1

        def lost(_):
            look.lost = True
            look.done.set()
        return Job(FILL if isinstance(look.ticket, Fill) else LOOK, [self.stage("late/second" if look.which == "second" else "late/first", run)], look.ticket.deadline, rank=2, base=look.ticket.asked, done=lambda _: look.done.set(), missed=lost)

    def _second(self, look):
        now = self.s.clock()
        if self.no_second_until is None or now >= self.no_second_until:
            try:
                return self.models["second"](look)
            except Exception:
                self.no_second_until = self.s.clock() + self.pause_ms
        look.ticket.second_errors += 1
        return None

    def gap(self, until):
        """As `Scheduler.gap`. While a question is open, the worker also takes the looks that come during the gap."""
        while True:
            for look in self.desk.take():
                self.s.release(self.job(look))
            self.s.gap(until)
            left = until - self.s.guard_ms - self.declared["late/first"] - self.s.clock()
            if left <= 0:
                return
            slow = left > self.rest_ms and self.desk.fills > 0           # there is time for a look of a backfill
            if not self.desk.wait((left - self.rest_ms * slow) / 1000, slow):
                if slow and self.desk.open:
                    continue                                  # the rest of the gap is for the late questions only
                return
            if slow and not self.desk.todo:
                with self.desk.change:
                    fits = self.desk.slow and until - self.s.guard_ms - self.declared["late/" + self.desk.slow[0].which] - self.rest_ms > self.s.clock()
                    look = self.desk.slow.popleft() if fits else None
                if look:
                    self.s.release(self.job(look))            # no other job fits now, so this one runs next
                    self.s.gap(until)
                elif self.desk.slow:
                    return                                    # a look of the second model needs more time than this gap has

    def close(self):
        """No look runs any more. Each open question gets an error."""
        self.desk.close()
        if self.filler:
            self.filler.close()
        while self.desk.is_alive() or self.filler and self.filler.is_alive():
            with self.desk.change:
                slow, self.desk.slow = list(self.desk.slow), deque()
            for look in self.desk.take() + slow:
                look.lost = True
                look.done.set()
            for job in [j for j in self.s.waiting if j.name in (LOOK, FILL)]:
                self.s.waiting.remove(job)
                job.missed(job)
            self.desk.join(0.02)
            if self.filler:
                self.filler.join(0.02)
