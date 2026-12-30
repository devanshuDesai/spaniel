"""Backfill: counts and durations for a time in the past, also when nobody asked the question at that time.

The search (`vqcore.search`) looks at 64 pictures and answers "did it happen?". A count or a duration needs the
answer for each stored picture of the time range. This module makes intervals from these answers, and has no model.

Rules:
  - A picture with no answer, or with no file, gives no value.
  - One picture alone changes nothing: the value of a picture is the middle one of three neighbors. So an event needs two pictures, as in the search, and
    one wrong "no" does not divide an event into two.
  - A change is between two pictures. The interval starts and ends in the middle between them, so the error of each end is half of that distance at most,
    if the answers are correct. If the first or the last picture of a range has another answer than its neighbors, the change can be one picture
    later or earlier, and the stated error has this distance too.
  - An interval does not go across a time with no pictures. The value for that time is not known. One picture alone between two such times gives no interval.
"""
from dataclasses import dataclass, field, replace

import numpy as np

from .search import breaks, stays


@dataclass(frozen=True)
class Span:
    value: object
    t_on: int                          # the middle between the last picture before and the first picture of the interval
    t_off: int
    first: int                         # the first and the last picture with the value
    last: int
    error_ms: int                      # the largest error of the duration, if the answers are correct
    own: tuple = field(default=(), compare=False)            # the first and the last picture that have the value as their own answer. If there is none: `first` and `last`


def steady(values) -> list:
    """The middle one of three neighbors for each value. At an end, the three values are the first three or the last three."""
    n = len(values)
    if n < 3:
        return list(values) if n < 2 or values[0] == values[1] else [min(values)] * 2
    out = []
    for i in range(n):
        a = min(max(i - 1, 0), n - 3)
        out.append(sorted(values[a:a + 3])[1])
    return out


def spans(times, values, near_ms: int = 5000, deleted=()) -> list[Span]:
    """`times`: sorted. `values`: True, False, or a number for each picture, and None for no answer. `deleted`: the time ranges [from, to) that the user
    deleted (`IntervalStore.deleted`). The pictures before and after such a range are no neighbors, so no interval goes across it."""
    known = [(int(t), v) for t, v in zip(times, values, strict=True) if v is not None]
    if not known:
        return []
    times = np.array([t for t, _ in known], np.int64)
    apart = breaks(times, near_ms)
    for x, y in deleted:
        apart |= (times[:-1] < y) & (times[1:] >= x)
    cuts, out = [0, *(np.flatnonzero(apart) + 1).tolist(), len(times)], []
    for a, b in zip(cuts, cuts[1:]):
        if b - a < 2:
            continue
        own = [v for _, v in known[a:b]]
        part = steady(own)
        edge = [int(times[a + 1] - times[a]) * (own[0] != part[0]), int(times[b - 1] - times[b - 2]) * (own[-1] != part[-1])]
        starts = [0, *[i for i in range(1, len(part)) if part[i] != part[i - 1]], len(part)]
        for i, j in zip(starts, starts[1:]):
            first, last = int(times[a + i]), int(times[a + j - 1])
            before = first - int(times[a + i - 1]) if i else 0
            after = int(times[a + j]) - last if j < len(part) else 0
            own_i = [k for k in range(i, j) if own[k] == part[i]] or [i, j - 1]
            out.append(Span(part[i], first - before // 2, last + after - after // 2, first, last, (before + 1) // 2 + (after + 1) // 2 + edge[0] * (i == 0) + edge[1] * (j == len(part)),
                            tuple(int(times[a + k]) for k in dict.fromkeys((own_i[0], own_i[-1])))))
    return out


def confirmed_spans(found, check, sure: float = 0.6) -> list[Span]:
    """A second model looks at the first and the last picture of each event, and `sure` on one of them is enough (`vqcore.search.stays`).
    Only pictures with a "yes" of the first model count (`Span.own`). The end of an event can be a picture with a "no" that took the value of its
    neighbors, and such a picture often does not show the event. This removed a true event of 40 seconds in a live run.
    `check(times)`: a probability of "yes" or None for each time. An event that does not stay becomes a "no"."""
    out = []
    for s in found:
        if s.value is True:
            if not stays(check(list(s.own or dict.fromkeys((s.first, s.last)))), sure, one=True):
                s = replace(s, value=False)
        if out and out[-1].value == s.value and out[-1].t_off == s.t_on:
            a = out.pop()
            s = Span(s.value, a.t_on, s.t_off, a.first, s.last, a.error_ms + s.error_ms, tuple(dict.fromkeys((a.own + s.own)[:1] + (a.own + s.own)[-1:])))
        out.append(s)
    return out


def total(found, value=True) -> dict:
    """The number of intervals with the value and their duration. `not_known_ms` is not here: it depends on the range that the user asked for."""
    x = [s for s in found if s.value == value]
    return {"count": len(x), "total_ms": sum(s.t_off - s.t_on for s in x), "error_ms": sum(s.error_ms for s in x), "known_ms": sum(s.t_off - s.t_on for s in found)}


__all__ = ["Span", "confirmed_spans", "spans", "steady", "total"]
