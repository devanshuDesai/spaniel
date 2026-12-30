"""Statistics for minute fragments.

A fragment is the part of one UTC minute in which one run and one configuration
version were active. A run start, a run end, and a configuration change each end
a fragment. A minute with no such change is one fragment of 60,000 ms.
"""
from dataclasses import dataclass, field

MINUTE_MS = 60_000


@dataclass
class Fragment:
    t_start: int
    t_end: int = 0
    known_ms: int = 0
    unknown_ms: int = 0
    positive_ms: int = 0
    value_ms_sum: int = 0
    inference_frames: int = 0
    p_hist: list = field(default_factory=lambda: [0] * 10)

    @property
    def scheduled_ms(self) -> int:
        return self.t_end - self.t_start


class StatsAccumulator:
    """Statistics of one question. The caller gives the stable value at each change."""

    def __init__(self, t_start: int):
        self._frag = Fragment(t_start)
        self._t = t_start
        self._value = None          # the stable value: None is unknown

    def _integrate(self, t: int) -> None:
        dt = t - self._t
        if dt <= 0:
            return
        if self._value is None:
            self._frag.unknown_ms += dt
        else:
            self._frag.known_ms += dt
            if self._value is True:
                self._frag.positive_ms += dt
            elif isinstance(self._value, int) and not isinstance(self._value, bool):
                self._frag.value_ms_sum += self._value * dt
        self._t = t

    def advance(self, t: int) -> list[Fragment]:
        """Move the time forward. Returns the fragments that ended at a minute border."""
        done = []
        while True:
            border = (self._frag.t_start // MINUTE_MS + 1) * MINUTE_MS
            if t < border:
                break
            self._integrate(border)
            self._frag.t_end = border
            done.append(self._frag)
            self._frag = Fragment(border)
        self._integrate(t)
        return done

    def set_value(self, t: int, value) -> list[Fragment]:
        done = self.advance(t)
        self._value = value
        return done

    def frame(self, t: int, raw_p: float | None) -> list[Fragment]:
        """One inference frame, with the probability of its raw answer."""
        done = self.advance(t)
        self._frag.inference_frames += 1
        if raw_p is not None:
            self._frag.p_hist[min(9, int(raw_p * 10))] += 1
        return done

    def cut(self, t: int, resume_at: int | None = None) -> list[Fragment]:
        """End the open fragment at the time t: a run end or a configuration change.

        After a jump of the clock, `resume_at` is the new anchor. The time from t to
        resume_at is not scheduled time, so no fragment covers it.
        """
        done = self.advance(t)
        if t > self._frag.t_start:
            self._frag.t_end = t
            done.append(self._frag)
        start = t if resume_at is None else resume_at
        self._frag = Fragment(start)
        self._t = start
        return done

    @property
    def fragment_start(self) -> int:
        return self._frag.t_start
