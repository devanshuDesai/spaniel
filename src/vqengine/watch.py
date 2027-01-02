"""Watch one video or camera: a running answer to each question, the answers on disk, and the pictures for later questions.

The frame job gives a raw answer for each frame. `vqcore.answer_state` makes the stable answer, which needs several frames that agree. Each
change of a stable answer goes to `out`, and its interval goes to `answers.sqlite` in the folder of the memory. The pictures go to the same
folder, so `vqengine.ask` can answer a question that nobody asked at that time.
"""
import time
import uuid
from dataclasses import dataclass, replace

import torch

from vqcore.answer_state import AnswerState, Debounce
from vqcore.intervals import IntervalTracker
from vqcore.settings import VOTES, Settings
from vqcore.temporal import EventOrder, parse_order
from vqengine.engine import Engine, Setup
from vqengine.images import SIZE
from vqengine.memory import STREAM, alone, open_answers
from vqengine.picture_writer import Pictures
from vqengine.questions import label, order_rows, order_votes, readout, tokens
from vqengine.runtime import now_ms
from vqengine.source import Ended, LiveSource, SourceFailed

MAX_ROWS, MAX_TOKENS = 8, 512                                 # the largest compiled shape of the frame pass
CLEANUP_MS, SEEN_MS = 3_600_000, 10_000                      # after a crash, the end of an open answer is at most SEEN_MS early
TICK_S = 1                                                    # without frames, the time limits of the answers still apply


@dataclass(frozen=True)
class Change:
    t: int                                                    # the time of the change, in ms since 1970
    question: str
    answer: str | None                                        # None: not known
    p: float | None                                           # the probability of the raw answer on this frame
    evidence: dict | None = None                              # time bounds for a question about order


@dataclass
class Counts:
    done: int = 0                                             # frames
    dropped: int = 0                                          # frames that the engine did not do in time
    lost: int = 0                                             # pictures that are not in the memory, because the disk or the CPU was late


class Stop:
    """The handler for SIGINT and SIGTERM. While `watch` runs, a stop takes effect between two frames. So each answer has its picture, and each
    interval gets its end. Before that, for example when the models load, it stops the program at once."""

    def __init__(self):
        self.asked = self.running = False

    def __call__(self, *_):
        self.asked = True
        if not self.running:
            raise KeyboardInterrupt


def orders(questions):
    return {q: order for q, row in questions.items() if row["type"] == "yes_no" and (order := parse_order(q))}


class Answers:
    """The stable answers of a stream. It needs no model: `frame` takes the option probabilities of each question.

    `questions` maps the text of a question to its row (`vqengine.questions`). `store`: an `IntervalStore`, or None."""

    def __init__(self, questions, period_ms, store=None, run=None):
        self.questions, self.store, run = questions, store, run or uuid.uuid4().hex
        events = orders(questions)
        self.probes = {q: order_rows(order) for q, order in events.items()}
        self.states = {q: EventOrder(events[q]) if q in events else AnswerState(r["type"], Debounce.for_inference_period(period_ms))
                       for q, r in questions.items()}
        self.trackers = {q: IntervalTracker(run, q) for q in questions}

    def _write(self, revisions, now):
        for r in revisions if self.store else ():             # a choice goes to disk with its words: its number means nothing without the question
            row = self.questions[r.question]
            self.store.write(STREAM, replace(r, value=label(row, r.value)) if row["type"] == "choice" else r, now)

    def frame(self, t, probabilities, empty=False, compare=None, gap=False):
        changes = []
        for (q, row), p in zip(self.questions.items(), probabilities):
            if q in self.probes:
                state, probes = self.states[q], self.probes[q]
                if empty or gap:
                    state.reset()
                if not empty and state.sample(t, lambda: order_votes(compare(VOTES, probes))):
                    if state.stable is not None:
                        self._write(self.trackers[q].open(t, state.stable, t), t)
                    changes.append(Change(t, q, label(row, state.stable), None, state.evidence()))
                continue
            vote, _, best = readout(row, p, empty)
            changes += self._changed(q, self.states[q].update(t, vote), t, best)
        return changes

    def tick(self, t):
        """No frame came up to the time `t`. An answer without votes becomes unknown."""
        return [c for q, state in self.states.items() if q not in self.probes for c in self._changed(q, state.advance(t), t)]

    def _changed(self, q, transitions, t, best=None):
        out = []
        for tr in transitions:
            self._write(self.trackers[q].on_transition(tr), t)
            out.append(Change(tr.t, q, None if tr.new is None else label(self.questions[q], tr.new), None if best is None else round(float(best), 3)))
        return out

    def revise(self, questions, t, period_ms):
        """Keep votes and intervals for unchanged rows. Clear retired signals for downstream readers."""
        fresh = Answers(questions, period_ms, self.store)
        retired = []
        for q, row in self.questions.items():
            if questions.get(q) == row:
                fresh.states[q], fresh.trackers[q] = self.states[q], self.trackers[q]
            else:
                self._write(self.trackers[q].close(t, "config_changed" if q in questions else "retired"), t)
                if self.states[q].stable is not None:
                    retired.append(Change(t, q, None, None))
        return fresh, retired

    def unresolved(self, t):
        return [Change(t, q, None, None, self.states[q].evidence()) for q in self.probes if not self.states[q].done]

    def end(self, t):
        for tracker in self.trackers.values():
            self._write(tracker.close(t, "run_ended"), t)


def event_time(first):
    """The time of day of a frame, in ms since 1970. `first`: its arrival on the clock of `now_ms`, which drifts by seconds in a day."""
    return round(time.time() * 1000 - (now_ms() - first))


def fit(tok, questions):
    """Raise an error if the questions do not fit into the compiled shape."""
    for event in orders(questions).values():
        if max(map(len, tokens(tok, order_rows(event))[0])) > 64:
            raise ValueError("a temporal clause exceeds 64 tokens including the comparison prompt")
    size = [len(x) for x in tokens(tok, list(questions.values()))[0]]
    if len(size) > MAX_ROWS or sum(size) > MAX_TOKENS:
        raise ValueError(f"{len(size)} questions with {sum(size)} tokens. The limits are {MAX_ROWS} questions and {MAX_TOKENS} tokens together")


def watch(video, questions, setup: Setup, settings: Settings = Settings(), memory=None, out=print, frames=None, counts=None, stop=None, edits=None):
    """Run until the video ends, or for `frames` frames. `memory`: the folder for the answers and the pictures, or None.

    `stop`: a `Stop` that is the handler of the signals. Returns `counts`, which also has its values if an error ends the run. A decoder that
    stops with an error gives `SourceFailed`, after the answers up to that time are on disk."""
    counts, stop = counts or Counts(), stop or Stop()
    lock = None if memory is None else alone(memory)
    parts = ("frame", "localization")
    if edits or orders(questions):
        parts += ("order",)
    e = Engine(setup, shapes=(1,), parts=parts, fps=settings.frame_rate)

    def register(rows):
        fit(e.fp.tok, rows)
        e.register(list(rows.values()))

    register(questions)
    warm_order = next(iter(orders(questions).values()), None)
    blank = torch.zeros(*SIZE, 3, dtype=torch.uint8)
    for k in range(8):                                        # compile and record before the source starts
        e.frame(k, blank)
        if warm_order and k >= VOTES:
            e.compare(VOTES, order_rows(warm_order))
    e.reset()
    stop.running, store, pictures = True, None, None
    if lock:
        store = open_answers(memory, settings)
        if settings.picture_memory:
            pictures = Pictures(memory, settings, STREAM, SIZE, 0)
            pictures.start()
    answers, source = Answers(questions, 1000 / settings.frame_rate, store), LiveSource(video, fps=settings.frame_rate, loop=False)
    last = cleaned = seen = 0
    previous = None
    try:
        source.start()
        while not stop.asked and (frames is None or counts.done < frames):
            try:
                got = source.next(TICK_S)
            except Ended:
                if counts.done and not stop.asked:
                    for change in answers.unresolved(last):
                        out(change)
                break
            except SourceFailed:
                if stop.asked:                                # Ctrl-C and systemd stop ffmpeg too
                    break
                raise
            if got is None:
                last = max(last + 1, round(time.time() * 1000))
                for c in answers.tick(last):
                    out(c)
                continue
            seq, first, i, _ = got
            gap = previous is not None and (seq != previous[0] + 1 or first - previous[1] > 2500 / settings.frame_rate)
            previous = seq, first
            last = max(last + 1, event_time(first))           # also after a step back of the clock
            if edits:
                updated = edits.poll(answers.questions, register)
                if updated:
                    answers, retired = answers.revise(updated, last, 1000 / settings.frame_rate)
                    for change in retired:
                        out(change)
            result = e.frame(counts.done, source.memory[i])
            changes = answers.frame(last, result["p"], result["empty"], e.compare if answers.probes else None, gap)
            if pictures:
                pictures.take(last, source.memory[i], event=bool(changes), vector=result["vector"])
            for c in changes:                                 # after the picture, because the reader of the output can be slow
                out(c)
            source.free.put(i)
            counts.done += 1
            if store and last - seen >= SEEN_MS:
                store.mark_seen(STREAM, last)
                seen = last
            if store and last - cleaned >= CLEANUP_MS:
                store.cleanup(STREAM, last, last)
                cleaned = last
    finally:
        source.close()
        answers.end(last)
        error = pictures.close() if pictures else None
        counts.dropped, counts.lost = source.dropped, pictures.lost if pictures else 0
        if lock:
            store.db.close()
            lock.close()
        if error:
            raise RuntimeError(f"the picture writer stopped: {error}")
    return counts
