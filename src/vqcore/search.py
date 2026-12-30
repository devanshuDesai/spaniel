"""Late questions: "did it happen?" and "when?" for a time in the past, also when nobody asked the question at that time.

There are two steps, and the second step has the decision:

  1. The index finds the stored pictures that fit the text best (`Index.best`).
  2. The decision model looks at these pictures and answers the question (`late_question`). It looks at `budget` pictures at most.

Rules for the second step. One late question looks at many pictures, so a small rate of wrong "yes" answers for one picture is a large
rate for the question. For this reason one picture alone is not an event:

  - A picture is a hit if the model says "yes" with a probability of `sure` or more.
  - A hit is an event if the picture before it or after it is also a hit. If the store has no picture near it, `alone` is the limit.
  - The rest of the budget finds the start and the end of the best events: the search goes away from the hit with steps of 1, 2, 4, ...
    pictures until the answer is "no", and then it halves the distance. It does not go across a time with no pictures, or across a picture that
    already has the answer "no". A short break inside an event can stay hidden, because the model does not look at each picture of the event.

The result never says that something did not happen. It says "not found", with the number of pictures that the model looked at and the
largest distance between two pictures. An event that is shorter than this distance can be missing.
"""
from bisect import bisect_left, bisect_right, insort
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .vectors import VectorFiles


def unit(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-9)


class Index:
    """The vectors of one stream. It reads the store and changes nothing, so the engine can write at the same time.

    `fit` multiplies a block of vectors with the vector of the text. A caller with a GPU can give a function that uses it.
    """

    def __init__(self, folder, stream: str, fit=None, keep: int = 4096):
        self.stream, self.files, self.keep = stream, VectorFiles(Path(folder) / "vectors"), keep
        self.fit = fit or (lambda v, text: v.astype(np.float32) @ text)

    def top(self, text, t0: int, t1: int):
        """The times, the scores, and the vectors of the `keep` pictures of [t0, t1) that fit the text best, best first. The fourth result
        has the times of all pictures of the range, sorted."""
        text = unit(np.asarray(text, np.float32).reshape(-1))
        times, scores, vectors, every = np.zeros(0, np.int64), np.zeros(0, np.float32), np.zeros((0, len(text)), np.float16), []
        for x in self.files.read(self.stream, t0, t1):
            every.append(np.array(x["t"]))
            fit = np.asarray(self.fit(x["v"], text))
            if len(x) > self.keep:
                part = np.argpartition(-fit, self.keep)[:self.keep]
                x, fit = x[part], fit[part]
            times, scores, vectors = np.concatenate([times, x["t"]]), np.concatenate([scores, fit]), np.concatenate([vectors, x["v"]])
            order = np.argsort(-scores, kind="stable")[:self.keep]
            times, scores, vectors = times[order], scores[order], vectors[order]
        return times, scores, vectors, np.unique(np.concatenate(every)) if every else np.zeros(0, np.int64)

    def best(self, text, t0: int, t1: int, n: int, **rules):
        """The times of the `n` best pictures that show different moments, best first, and the times of all pictures of the range."""
        times, _, vectors, every = self.top(text, t0, t1)
        return moments(times, vectors, n, **rules), every


def moments(times, vectors, n: int, apart_ms: int = 10_000, same: float = 0.98) -> list[int]:
    """The first `n` times of a sorted list, without those that show the same moment as an earlier one.

    A camera that does not move gives many pictures that are almost equal, and one moment could fill the list. Two pictures show the same
    moment if they have less than `apart_ms` between them and their vectors are almost equal. The time alone is not sufficient: a short
    event has other pictures next to it, and they must not hide it.
    """
    chosen, order = [], []                                    # `chosen`: sorted pairs (time, place in the list)
    vectors = unit(vectors.astype(np.float32))
    for i, t in enumerate(int(t) for t in times):
        a, b = bisect_right(chosen, (t - apart_ms, len(times))), bisect_left(chosen, (t + apart_ms, -1))
        if any(vectors[i] @ vectors[j] > same for _, j in chosen[a:b]):
            continue
        insort(chosen, (t, i))
        order.append(t)
        if len(order) == n:
            break
    return order


def breaks(times, near_ms: int = 5000):
    """For each distance between two pictures: True if it is a time with no pictures. Such a distance is much longer than the middle one of the ten
    distances around it. The distance also grows with the age of the pictures, so a fixed limit is not sufficient."""
    far = np.diff(times)
    out, long = far > near_ms, np.flatnonzero(far > near_ms)
    if len(long) and len(far) > 1:
        around = long[:, None] + np.array([*range(-5, 0), *range(1, 6)])
        beside = np.where((around >= 0) & (around < len(far)), far[np.clip(around, 0, len(far) - 1)], np.nan)
        out[long] = far[long] > 3 * np.nanmedian(beside, axis=1)
    return out


@dataclass
class Event:
    first: int                          # the first picture and the last picture that show it
    last: int
    after: int | None                   # it started after this picture. None: the search did not find a picture without it
    before: int | None                  # it ended before this picture
    p: float                            # the highest probability of "yes"
    pictures: list[int] = field(default_factory=list)


@dataclass
class Answer:
    found: bool
    events: list[Event]                 # in the order of time
    looked: int                         # the number of pictures for which the model gave an answer. A picture that is gone does not count
    pictures: int                       # the number of pictures in the time range
    longest_gap_ms: int                 # the largest distance between two pictures
    single: list[int]                   # pictures with a "yes" that the picture before and the picture after did not confirm
    removed: list[Event] = field(default_factory=list)       # events that a second model did not confirm, see `confirmed`


class _Looks:
    """The answers of the model for the pictures of the range, each at most one time, inside the budget."""

    def __init__(self, times, check, budget, batch):
        self.times, self.check, self.left, self.batch, self.p = times, check, budget, batch, {}

    def look(self, places) -> None:
        todo = [i for i in dict.fromkeys(places) if i not in self.p][:self.left]
        self.left -= len(todo)
        for k in range(0, len(todo), self.batch):
            part = todo[k:k + self.batch]
            for i, p in zip(part, self.check([int(self.times[i]) for i in part]), strict=True):
                self.p[i] = p                                 # None: the picture is not on disk

    def __contains__(self, i):
        return i in self.p


def late_question(times, candidates, check, budget: int = 64, first: int = 40, sure: float = 0.6, alone: float = 0.9,
                  near_ms: int = 5000, events: int = 8, batch: int = 8) -> Answer:
    """`times`: all pictures of the range, sorted. `candidates`: the pictures of the index, best first.
    `check`: takes a list of times and returns the probability of "yes" for each one, or None for a picture that is not there.
    `first`: the part of the budget for the candidates. The rest confirms the hits and finds the start and the end of the events.
    """
    times = np.asarray(times, np.int64)
    looks, end = _Looks(times, check, budget, batch), len(times)
    p, look = looks.p, looks.look
    place = lambda t: int(np.searchsorted(times, t))
    hit = lambda i: (p.get(i) or 0.0) >= sure
    near = lambda i: [j for j in (i - 1, i + 1) if 0 <= j < end and abs(times[j] - times[i]) <= near_ms]
    far, empty = np.diff(times), breaks(times, near_ms)
    starts = [0, *(np.flatnonzero(empty) + 1).tolist(), end]  # the first place of each part with no such distance in it

    look([place(t) for t in candidates[:min(first, budget)]])
    spans, single = [], []                                    # a span is a list [first place, last place]
    inside = lambda i: any(a <= i <= b for a, b in spans)
    for i in sorted((i for i in p if hit(i)), key=lambda i: -p[i]):
        if inside(i):
            continue
        for j in near(i):
            if not any(hit(k) for k in near(i)):
                look([j])
        with_i = [k for k in near(i) if hit(k)]
        if with_i:
            spans.append([min(i, *with_i), max(i, *with_i)])
        elif not near(i) and p[i] >= alone:
            spans.append([i, i])
        else:
            single.append(i)

    def edge(i, step):
        """The place of the last hit in this direction, and the place of the first "no" after it (or None)."""
        good, bad, d = i, None, 1
        part = bisect_right(starts, i)
        limit = starts[part - 1] if step < 0 else starts[part] - 1
        while bad is None and good != limit:
            j = max(limit, good - d) if step < 0 else min(limit, good + d)
            if known := [k for k in p if not hit(k) and 0 < (k - good) * step <= (j - good) * step]:
                bad = min(known, key=lambda k: abs(k - good))
                break
            look([j])
            if j not in looks:
                return good, None                             # no budget left
            if hit(j):
                good, d = j, d * 2
            else:
                bad = j
        while bad is not None and abs(bad - good) > 1:
            j = (good + bad) // 2
            look([j])
            if j not in looks:
                break
            good, bad = (j, bad) if hit(j) else (good, j)
        return good, bad

    out = []
    for a, b in sorted(spans, key=lambda s: -max(p[i] or 0 for i in range(s[0], s[1] + 1) if i in p)):
        if any(e[0] <= a <= e[1] for e in out):
            continue                                          # another event grew over this one
        (a, before), (b, after) = (edge(a, -1), edge(b, 1)) if len(out) < events else ((a, None), (b, None))
        out.append([a, b, before, after])
    at = lambda i: None if i is None else int(times[i])
    result = [Event(at(a), at(b), at(x), at(y), max(p[i] for i in p if a <= i <= b and p[i] is not None),
                    [at(i) for i in sorted(p) if a <= i <= b and hit(i)]) for a, b, x, y in _cut(_joined(out, empty), p, hit)]
    return Answer(bool(result), result, sum(x is not None for x in p.values()), end, int(far.max(initial=0)), [at(i) for i in sorted(single)])


def stays(p, sure: float = 0.6, one: bool = False) -> bool:
    """The rule for an event, from the answers of the second model for its first and its last picture: the mean must be `sure` or more. None: no
    answer, for example because the picture is gone. An event with no answer at all stays. `one`: `sure` on one of the two pictures is enough. The
    backfill uses it, because it gave better counts there. The mean gave fewer wrong "yes" in the search."""
    p = [x for x in p if x is not None]
    return not p or (max(p) if one else sum(p) / len(p)) >= sure


def confirmed(answer: Answer, check, sure: float = 0.6) -> Answer:
    """A second model looks at the first and the last picture of each event, and `stays` has the rule."""
    stay, removed, looked = [], [], 0
    for e in answer.events:
        times = list(dict.fromkeys((e.first, e.last)))
        p = check(times)
        looked += sum(x is not None for x in p)
        (stay if stays(p, sure) else removed).append(e)
    return replace(answer, found=bool(stay), events=stay, removed=removed, looked=answer.looked + looked)


def _joined(spans, empty):
    """Spans that overlap, or that are next to each other with no empty time between them, become one span."""
    out = []
    for a, b, before, after in sorted(spans, key=lambda s: s[:2]):
        if out and (a <= out[-1][1] or a == out[-1][1] + 1 and not empty[a - 1]):
            if b > out[-1][1]:
                out[-1][1], out[-1][3] = b, after
        else:
            out.append([a, b, before, after])
    return out


def _cut(spans, p, hit):
    """An event ends at each picture with no "yes". The search for the end of a later event can find such a picture inside an earlier one. One picture alone
    between two of them is no event."""
    out = []
    for a, b, before, after in spans:
        inside = [k for k in sorted(p) if a < k < b and not hit(k)]
        if not inside:
            out.append([a, b, before, after])
            continue
        ends = [before, *inside, after]
        for x, y in zip(ends, ends[1:]):
            part = [k for k in p if a <= k <= b and hit(k) and (x is None or k > x) and (y is None or k < y)]
            if len(part) > 1:
                out.append([min(part), max(part), x, y])
    return out


__all__ = ["Index", "breaks", "moments", "late_question", "confirmed", "stays", "Answer", "Event", "unit"]
