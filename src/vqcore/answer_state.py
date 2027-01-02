"""Answer state: raw answers of single frames become one stable answer.

Rules:
  - A vote expires window_ms after the capture time of its frame.
  - A frame with an abstain answer gives no vote. A missing frame gives no vote.
  - yes/no: a change needs `votes` votes for the new value in the window.
  - choice: the new value needs more than half of the valid votes, and `votes` votes.
  - count: the stable count is the median of the valid values. With an even number
    of values, it is the lower of the two middle values. It needs `votes` values.
  - Hold time: after a change of the stable answer, the next change to a different
    known value comes hold_ms later at the earliest. A change that the votes support
    inside that time takes effect at its end, if the votes still support it.
  - If no valid vote arrives for ttl_ms, the state becomes unknown. This change has
    no hold time.

For a choice and a count, the minimum of `votes` valid votes also applies.
"""
from collections import Counter, deque
from dataclasses import dataclass

UNKNOWN = None
ARTICLES = ("a", "an", "the")


@dataclass(frozen=True)
class Debounce:
    window_ms: int = 1000
    votes: int = 3
    ttl_ms: int = 2000
    hold_ms: int = 1000

    @staticmethod
    def for_inference_period(period_ms: float, votes: int = 3, hold_ms: int = 1000) -> "Debounce":
        """At 5 inference frames per second, the window of 1,000 ms holds 5 frames.

        Above 5: the window also holds 5 frames, so it is shorter. A window of 1,000 ms holds 10 frames at 10 frames per second. A
        choice and a count would then need a majority of 10 frames, and a higher rate would not find a shorter event. A yes/no answer
        would change after 3 wrong answers anywhere in these 10 frames.
        Below 5: 3 periods for the window, and 4 for the time limit.
        """
        if period_ms < 200:
            return Debounce(window_ms=int(5 * period_ms), votes=votes, hold_ms=hold_ms)
        if period_ms == 200:
            return Debounce(votes=votes, hold_ms=hold_ms)
        return Debounce(window_ms=3 * period_ms, votes=votes, ttl_ms=4 * period_ms, hold_ms=hold_ms)


@dataclass(frozen=True)
class Transition:
    """One change of the stable answer."""

    t: int                  # the time when the change takes effect, in ms
    old: object             # the stable value before, or None for unknown
    new: object             # the stable value after, or None for unknown
    t_onset: int | None     # capture time of the first frame of the votes for the new value
    cause: str              # "votes", "ttl", or "gap"

    @property
    def event_type(self) -> str:
        if self.new is UNKNOWN:
            return "answer.unknown"
        if self.new is True and self.old is not True:
            return "answer.on"
        if self.old is True and self.new is False:
            return "answer.off"
        return "answer.changed"


def yes_no_vote(p_yes: float, p_cannot_tell: float, on: float = 0.6, off: float = 0.4, abstain: bool = False):
    """The vote of one frame for a yes/no question, with the two thresholds of the question. Returns True, False, or None for no vote.

    By default, the vote compares "yes" with "no" only. The decision models select "cannot tell" on many frames on which "no" is right,
    so an empty scene gave no vote. The engine finds a picture with no content itself, and then it gives no vote.

    With `abstain`, a frame on which "cannot tell" is the best option also gives no vote. This is for a question that has no answer on a
    part of the frames.
    """
    p_no = max(0.0, 1.0 - p_yes - p_cannot_tell)
    if abstain:
        if p_cannot_tell >= max(p_yes, p_no):
            return None
    elif p_yes + p_no < 1e-6:
        return None
    else:
        p_yes = p_yes / (p_yes + p_no)
    if p_yes >= on:
        return True
    if p_yes <= off:
        return False
    return None


class AnswerState:
    """The stable answer of one question on one stream."""

    def __init__(self, qtype: str, debounce: Debounce = Debounce()):
        if qtype not in ("yes_no", "choice", "count"):
            raise ValueError(f"unknown question type: {qtype}")
        self.qtype = qtype
        self.d = debounce
        self.stable = UNKNOWN
        self.since: int | None = None       # time of the last change
        self._votes: deque = deque()        # (t_capture, value)
        self._last_vote_t: int | None = None
        self._last_change_t: int | None = None
        self._advanced: int | None = None   # the time up to which `advance` applied the rules

    # ---- candidate from the votes ----

    def _candidate(self, at: int):
        """The value that the votes support at the time `at`, with its onset time, or None."""
        valid = [(t, v) for t, v in self._votes if at - self.d.window_ms < t <= at]
        if len(valid) < self.d.votes:
            return None
        values = [v for _, v in valid]
        if self.qtype == "count":
            value = sorted(values)[(len(values) - 1) // 2]   # the lower middle value
        else:
            value, n = Counter(values).most_common(1)[0]
            if self.qtype == "yes_no":
                if n < self.d.votes:
                    return None
                both = Counter(values)
                if both[True] >= self.d.votes and both[False] >= self.d.votes:
                    value = valid[-1][1]                     # possible with votes = 1: the newest vote
            elif n * 2 <= len(values) or n < self.d.votes:   # a choice needs more than half
                return None
        onset = min(t for t, v in valid if v == value)
        return value, onset

    def _change(self, t: int, new, onset, cause: str) -> Transition:
        tr = Transition(t, self.stable, new, onset, cause)
        self.stable, self.since, self._last_change_t = new, t, t
        return tr

    # ---- time ----

    def advance(self, t: int) -> list[Transition]:
        """Apply the rules that depend on time only: the end of a hold time, and the time limit.

        The end of a hold time is examined one time, at the first call at or after it.
        A later call must not examine it again, because old votes are then gone.
        """
        out = []
        prev = t if self._advanced is None else self._advanced
        ttl_t = None if self._last_vote_t is None else self._last_vote_t + self.d.ttl_ms
        while self._last_change_t is not None:
            hold_end = self._last_change_t + self.d.hold_ms
            if not prev < hold_end <= t:
                break
            # An expired vote cannot confirm a new value at the hold deadline,
            # even when the previous answer has already become unknown.
            if ttl_t is not None and ttl_t <= hold_end:
                break
            prev = hold_end
            cand = self._candidate(hold_end)
            if not cand or cand[0] == self.stable:
                break
            out.append(self._change(hold_end, cand[0], cand[1], "votes"))
        if ttl_t is not None and t >= ttl_t:
            if self.stable is not UNKNOWN:
                out.append(self._change(ttl_t, UNKNOWN, None, "ttl"))
            # A custom window may outlive the TTL. Old votes cannot resurrect the
            # expired value at the next hold deadline or confirm the next sample.
            self._votes.clear()
            self._last_vote_t = None
        self._advanced = t if self._advanced is None else max(self._advanced, t)
        return out

    def update(self, t_capture: int, vote) -> list[Transition]:
        """Process the raw answer of one frame. `vote` is None for an abstain answer."""
        out = self.advance(t_capture)
        while self._votes and self._votes[0][0] <= t_capture - self.d.window_ms:
            self._votes.popleft()
        if vote is None:
            return out
        self._votes.append((t_capture, vote))
        self._last_vote_t = t_capture
        cand = self._candidate(t_capture)
        if cand is None or cand[0] == self.stable:
            return out
        in_hold = self._last_change_t is not None and t_capture < self._last_change_t + self.d.hold_ms
        if in_hold:
            return out   # the change waits for the end of the hold time
        out.append(self._change(t_capture, cand[0], cand[1], "votes"))
        return out

    def gap(self, t: int) -> list[Transition]:
        """A stream gap: the votes are cleared and the state becomes unknown."""
        self._votes.clear()
        self._last_vote_t = None
        if self.stable is UNKNOWN:
            return []
        return [self._change(t, UNKNOWN, None, "gap")]


def same_text(a: str | None, b: str | None) -> bool:
    """True if two short texts are equal in lower case and without articles. No text (None) is equal to no text only."""
    words = lambda text: None if text is None else [w for w in text.lower().split() if w not in ARTICLES]
    return words(a) == words(b)


class StableText:
    """The stable text of an open phrase. It changes only if two consecutive answers agree.

    An answer with no text (the model cannot tell) follows the same rule. A cycle with no answer does not count."""

    def __init__(self):
        self.text: str | None = UNKNOWN
        self._last: str | None = UNKNOWN

    def update(self, text: str | None) -> str | None:
        if same_text(text, self._last) and not same_text(text, self.text):
            self.text = text
        self._last = text
        return self.text
