"""Compare the first two confirmed visual changes on one continuous stretch of video.

Each vote compares images three samples apart. A persistent change can therefore
appear in three successive comparisons. Keep the entire first positive pair as
the uncertainty interval, even when later comparisons confirm the event.
"""
import re
from collections import deque
from dataclasses import dataclass

from vqcore.settings import VOTES


@dataclass(frozen=True)
class Order:
    left: str
    relation: str
    right: str


def parse_order(question: str) -> Order | None:
    """Split a question about two events. The vision model interprets each clause."""
    text = " ".join(question.split()).rstrip("?").strip()
    # "Before the lights went out, did the car move?" has the same two clauses.
    front = re.fullmatch(r"(before|after) (.+?), (.+)", text, re.I)
    if front:
        relation, right, left = front.groups()
        text = f"{left} {relation} {right}"
    if not re.match(r"^(did|does|do|has|have|had|was|were)\s", text, re.I):
        return None
    parts = re.split(r"\s+(before|after)\s+", text, flags=re.I)
    if len(parts) == 1:
        return None
    if len(parts) != 3:
        raise ValueError("ask about two events with a single before or after")
    left, relation, right = parts
    # Keep ordinary time modifiers such as "Did a truck arrive after noon?"
    # on the existing path. Each event needs a subject and a predicate.
    words = right.split()
    if len(left.split()) < 3 or len(words) < 2 or (len(words) == 2 and words[0].lower() in {"a", "an", "the"}):
        return None
    return Order(left.rstrip(","), relation.lower(), right)


class EventOrder:
    """One verdict per question. Never infer a negative from an absent observation."""

    def __init__(self, order: Order):
        self.order = order
        self.done = False
        self.stable = None
        self.reset()

    def reset(self):
        """Discard partial evidence at a discontinuity. A settled verdict is final."""
        if not self.done:
            self.times = deque(maxlen=VOTES + 1)
            self.armed = False
            self.hits = [None, None]
            self.runs = [deque(maxlen=VOTES), deque(maxlen=VOTES)]

    def sample(self, t, compare):
        """Only use comparisons wholly inside this question's lifetime and after any gap."""
        if self.done:
            return False
        self.times.append(t)
        if len(self.times) <= VOTES:
            return False
        return self.observe(self.times[0], t, *compare())

    def observe(self, start, end, left, right):
        """Votes are True, False or None (unclear). Return True only on a new verdict."""
        if self.done:
            return False
        if not self.armed:
            self.armed = left is False and right is False
            return False
        for i, vote in enumerate((left, right)):
            if self.hits[i] is not None:
                continue
            if vote is not True:
                self.runs[i].clear()
                continue
            self.runs[i].append((start, end))
            if len(self.runs[i]) == VOTES:
                self.hits[i] = self.runs[i][0]
        a, b = self.hits
        if a is None or b is None:
            return False
        self.done = True
        # The change is in (start, end]. Touching intervals have a definite order.
        if a[1] <= b[0] or b[1] <= a[0]:
            self.stable = (a[1] <= b[0]) == (self.order.relation == "before")
        return True

    def evidence(self):
        return {"relation": self.order.relation, "left_ms": self.hits[0], "right_ms": self.hits[1],
                "reason": "ordered" if self.stable is not None else "overlap" if self.done else "insufficient_evidence"}


class Moment:
    """Pulse once per run of positive pair comparisons. Abstention never rearms a detector."""

    stable = None                       # a pulse has no enduring value

    def __init__(self, cooldown_ms):
        self.cooldown_ms = cooldown_ms
        self.fired = None
        self.armed = True
        self.reset()

    def reset(self):
        # A break interrupts a run of negatives. It cannot arm or disarm a moment.
        self.times = deque(maxlen=VOTES + 1)
        self.previous_negative = False

    def sample(self, t, compare):
        """Return (pulse, vote, score, interval). A gap must be reset before adding the next frame."""
        self.times.append(t)
        if len(self.times) <= VOTES:
            return False, None, None, None
        vote, score = compare()
        pulse = False
        if vote is True:
            if self.armed and (self.fired is None or t - self.fired >= self.cooldown_ms):
                self.fired = t
                pulse = True
            self.armed = False
        elif vote is False and self.previous_negative:
            self.armed = True
        self.previous_negative = vote is False
        return pulse, vote, score, (self.times[0], t)
