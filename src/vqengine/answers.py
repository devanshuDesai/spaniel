"""Per-stream state. All interfaces apply the same voting, editing and recording rules."""
import uuid
from dataclasses import dataclass, replace

from vqcore.answer_state import AnswerState, Debounce
from vqcore.api import SPATIAL, Event
from vqcore.intervals import IntervalTracker
from vqcore.settings import VOTES
from vqcore.temporal import EventOrder, Moment
from vqengine.memory import STREAM
from vqengine.questions import label, order_rows, order_votes, readout
from vqengine.registry import moment_rows, orders, prompt


@dataclass(frozen=True)
class Change:
    """Keep scalar CLI strings intact while exposing native types on the SDK and wire."""

    t: int
    question: str
    answer: str | list | None
    p: float | None
    evidence: dict | None = None
    id: str | None = None
    type: str = "yes_no"
    heatmap: dict | None = None
    reason: str | None = None

    def event(self):
        value = self.answer
        if value is not None:
            if self.type in ("yes_no", "moment"):
                value = value == "yes"
            elif self.type == "count":
                value = int(value)
        return Event(self.id or self.question, self.question, self.type, value, self.t, self.p, self.evidence, self.heatmap, self.reason)


def pair_vote(p, threshold):
    yes, no = float(p[0]), float(p[1])
    return (True if yes >= threshold else False if no >= threshold else None), round(max(yes, no), 4)


class Answers:
    """Input keys are explicit signal IDs or, for legacy CLI questions, their text."""

    def __init__(self, questions, period_ms, store=None, run=None):
        self.questions, self.store, self.period_ms = questions, store, period_ms
        self.probes, self.states, self.trackers, self.raw = {}, {}, {}, {}
        run = run or uuid.uuid4().hex
        temporal = orders(questions)
        for k, row in questions.items():
            kind = row["type"]
            if kind in SPATIAL:
                continue
            self.trackers[k] = IntervalTracker(run, k)
            if k in temporal:
                self.states[k] = EventOrder(temporal[k])
                self.probes[k] = order_rows(temporal[k])
            elif kind == "moment":
                self.states[k] = Moment(row["cooldown_ms"])
                self.probes[k] = moment_rows(prompt(k, row))
            else:
                debounce = row["filter"].debounce(period_ms) if row.get("filter") else Debounce.for_inference_period(period_ms)
                self.states[k] = AnswerState(kind, debounce)

    def _write(self, revisions, now):
        if self.store is None:
            return
        for r in revisions:
            row = self.questions[r.question]
            value = label(row, r.value) if row["type"] == "choice" else r.value
            record = replace(r, question=prompt(r.question, row), value=value, question_id=row.get("id"), question_type=row["type"])
            self.store.write(STREAM, record, now)

    def change(self, key, t, value, p=None, evidence=None, heatmap=None, reason=None):
        row = self.questions[key]
        return Change(t, prompt(key, row), value, p, evidence, row.get("id"), row["type"], heatmap, reason)

    def frame(self, t, probabilities, empty=False, compare=None, gap=False, *, raw=False, spatial=None):
        self.raw = {}
        changes, readings = [], iter(probabilities)
        for k, row in self.questions.items():
            if row["type"] in SPATIAL:
                values, heat = (spatial or {}).get(k, (None, None))
                c = self.change(k, t, values, heatmap=heat)
                changes.append(c)
                if raw:
                    self.raw[k] = c.event()
                continue
            p = next(readings)
            if k in self.probes:
                changes.extend(self._temporal(k, t, empty, gap, compare, raw))
                continue
            vote, value, best = readout(row, p, empty)
            if raw:
                self.raw[k] = self.change(k, t, label(row, value), best).event()
            changes.extend(self._changed(k, self.states[k].update(t, vote), t, best))
        return changes

    def _temporal(self, k, t, empty, gap, compare, raw):
        row, state, probes = self.questions[k], self.states[k], self.probes[k]
        if empty or gap:
            state.reset()
        if isinstance(state, Moment):
            def check():
                return pair_vote(compare(VOTES, probes)[0], row.get("threshold", .6))

            pulse, vote, score, span = (False, None, None, None) if empty else state.sample(t, check)
            evidence = {"window_ms": span} if span else None
            if raw:
                self.raw[k] = self.change(k, t, {None: None, True: "yes", False: "no"}[vote], score, evidence).event()
            if pulse:
                tracker = self.trackers[k]
                # Store the instant in one transaction. A crash must not turn it into a lasting state.
                tracker.open(t, True, span[0])
                self._write(tracker.close(t, "moment"), t)
                return [self.change(k, t, "yes", score, evidence)]
            return []

        votes = None

        def check_order():
            nonlocal votes
            votes = order_votes(compare(VOTES, probes))
            return votes

        decided = not empty and state.sample(t, check_order)
        if raw or decided:
            evidence = state.evidence()
            if raw and votes is not None:
                evidence["pair_votes"] = votes
            change = self.change(k, t, label(row, state.stable), evidence=evidence)
            if raw:
                self.raw[k] = change.event()
            if decided:
                if state.stable is not None:
                    self._write(self.trackers[k].open(t, state.stable, t), t)
                return [change]
        return []

    def tick(self, t):
        return [c for k, state in self.states.items() if k not in self.probes for c in self._changed(k, state.advance(t), t)]

    def _changed(self, key, transitions, t, best=None):
        out = []
        for tr in transitions:
            self._write(self.trackers[key].on_transition(tr), t)
            out.append(self.change(key, tr.t, label(self.questions[key], tr.new), None if best is None else round(float(best), 3), reason=tr.cause))
        return out

    def revise(self, questions, t, period_ms, *, disconnect=False):
        """Preserve identical rows, including partial event comparisons. Invalidate retired values before replacement."""
        fresh = Answers(questions, period_ms, self.store)
        retired = []
        for k, row in self.questions.items():
            unchanged = questions.get(k) == row
            if unchanged and not disconnect:
                if k in self.states:
                    fresh.states[k], fresh.trackers[k] = self.states[k], self.trackers[k]
                continue
            if unchanged and isinstance(self.states.get(k), Moment):
                # Keep the moment's cooldown and armed state, never pre-gap samples.
                self.states[k].reset()
                fresh.states[k] = self.states[k]
            reason = "stream_gap" if disconnect else "config_changed" if k in questions else "retired"
            if k in self.trackers:
                self._write(self.trackers[k].close(t, reason), t)
            if k not in self.states or self.states[k].stable is not None:
                retired.append(self.change(k, t, None, reason=reason))
        return fresh, retired

    def unresolved(self, t):
        return [self.change(k, t, None, evidence=state.evidence()) for k, state in self.states.items()
                if isinstance(state, EventOrder) and not state.done]

    def end(self, t):
        for tracker in self.trackers.values():
            self._write(tracker.close(t, "run_ended"), t)
