"""Recorder: turns the frame answers of one stream into records.

This is the part of `engine` that needs no model. It joins the answer state, the
intervals, the sample slots, the minute fragments, the checkpoints, and the journal.

Time order. The recorder processes each time point in sequence: a slot, an hour
border, or a frame. At each point it first applies the changes of the answer state
that depend on time only. An observation therefore reports the answer state at its
slot time.
"""
from dataclasses import dataclass, field

from .answer_state import AnswerState, Debounce
from .intervals import IntervalTracker
from .journal import Journal, checkpoint_records
from .records import config_version, make_record, sha256_hex
from .slots import observe, slot_time_ms, validate_sample_ms
from .stats import Fragment, StatsAccumulator

HOUR_MS = 3_600_000
GAP_SPACING_MS = 2000


@dataclass
class QuestionSpec:
    qid: str
    qtype: str                     # yes_no, choice, or count
    version: int = 1
    sample_ms: int = 1000
    seed: int = 0
    debounce: Debounce = Debounce()
    value_source: str = "readout_frame"
    source_period_ms: int | None = None        # the period of the value source: None is the inference period
    parts: dict = field(default_factory=dict)   # the plan, the thresholds, and the calibration values

    def hash_parts(self) -> dict:
        d = self.debounce
        return {"qid": self.qid, "qtype": self.qtype, "version": self.version, "sample_ms": self.sample_ms,
                "seed": self.seed, "debounce": [d.window_ms, d.votes, d.ttl_ms, d.hold_ms], "parts": self.parts}


class _Q:
    def __init__(self, spec: QuestionSpec):
        self.spec = spec
        self.state = AnswerState(spec.qtype, spec.debounce)
        self.tracker: IntervalTracker | None = None
        self.stats: StatsAccumulator | None = None
        self.next_slot = 0
        self.slot_time = (-1, 0)          # (slot number, slot time) of the next slot
        self.raw = (None, None, None)     # capture time, raw value, raw probability
        self.config_version = ""


class StreamRecorder:
    def __init__(self, stream: str, producer_id: str, journal: Journal, system_parts: dict,
                 questions: list[QuestionSpec], inference_period_ms: int = 200,
                 time_source: str = "ingest", uncertainty_ms: int = 50):
        self.stream, self.producer_id, self.journal = stream, producer_id, journal
        self.system_parts = dict(system_parts)
        self.period = inference_period_ms
        self.time_source, self.uncertainty_ms = time_source, uncertainty_ms
        for q in questions:
            validate_sample_ms(q.sample_ms, inference_period_ms)
            if q.value_source in ("detector", "readout_window") and q.source_period_ms is None:
                raise ValueError(f"question {q.qid}: the value source {q.value_source} needs its period (source_period_ms)")
        self.q = {q.qid: _Q(q) for q in questions}
        self._t: int | None = None          # the time up to which all rules are applied
        self._mono = 0
        self._gap = None                    # a gap that waits for its record: [t_start, t_end, kind, reason]
        self._deferred: list = []           # deletions with an end after the time of the recorder
        self._run_t0 = 0
        self._gap_emit_t: int | None = None
        self.running = False

    # ---- records ----

    def _emit(self, rtype: str, t: int, body: dict, q: _Q | None = None, describes_from: int | None = None) -> None:
        extra = {}
        if q is not None:
            extra = dict(question=q.spec.qid, question_version=q.spec.version, config_version=q.config_version)
        self.journal.append(make_record(
            rtype, producer_id=self.producer_id, stream=self.stream, execution_id=self.journal.execution_id,
            t_event=t, time_source=self.time_source, time_uncertainty_ms=self.uncertainty_ms, body=body,
            describes_from=describes_from, **extra), self._mono)

    def _emit_interval(self, q: _Q, rev) -> None:
        body = {"id": rev.interval_id, "rev": rev.revision, "status": rev.status, "value": rev.value,
                "t_on": rev.t_on, "t_onset": rev.t_onset, "t_off": rev.t_off, "end_cause": rev.end_cause}
        self._emit("interval", rev.t_off if rev.t_off is not None else rev.t_on, body, q, describes_from=rev.t_on)

    def _emit_stats(self, q: _Q, fragments: list[Fragment]) -> None:
        for f in fragments:
            body = {"t_start": f.t_start, "t_end": f.t_end, "scheduled_ms": f.scheduled_ms, "known_ms": f.known_ms,
                    "unknown_ms": f.unknown_ms, "positive_ms": f.positive_ms, "value_ms_sum": f.value_ms_sum,
                    "inference_frames": f.inference_frames, "p_hist": f.p_hist}
            self._emit("stats", f.t_end, body, q, describes_from=f.t_start)

    def _transitions(self, q: _Q, transitions) -> None:
        for tr in transitions:
            self._emit_stats(q, q.stats.set_value(tr.t, tr.new))
            self._emit("event", tr.t, {"event": tr.event_type, "old": tr.old, "new": tr.new,
                                       "t_onset": tr.t_onset, "cause": tr.cause}, q)
            for rev in q.tracker.on_transition(tr):
                self._emit_interval(q, rev)

    def _question_body(self, q: _Q) -> dict:
        d = q.spec.debounce
        return {"qtype": q.spec.qtype, "plan_hash": sha256_hex(q.spec.hash_parts())[:16], "sample_ms": q.spec.sample_ms,
                "seed": q.spec.seed, "debounce": [d.window_ms, d.votes, d.ttl_ms, d.hold_ms]}

    def _config_body(self) -> dict:
        return {"system_hash": sha256_hex(self.system_parts)[:32]}

    def _set_config_versions(self) -> None:
        for q in self.q.values():
            q.config_version = config_version(self.system_parts, q.spec.hash_parts())

    # ---- runs ----

    def _begin(self, t: int) -> None:
        """Write the first records of a run, and open its intervals and fragments."""
        self._set_config_versions()
        self._emit("run", t, {"event": "start", "kind": self.journal.kind, "start_id": self.journal.start_id})
        self._emit("config", t, self._config_body())
        for q in self.q.values():
            self._emit("question", t, self._question_body(q), q)
        for q in self.q.values():
            q.raw = (None, None, None)               # the new run has no inference frame yet
            q.tracker = IntervalTracker(self.journal.execution_id, q.spec.qid)
            q.stats = StatsAccumulator(t)
            q.stats.set_value(t, q.state.stable)
            if q.state.stable is not None:           # the answer state continues across a change of run
                for rev in q.tracker.open(t, q.state.stable, t):
                    self._emit_interval(q, rev)
            k = max(0, t // q.spec.sample_ms - 1)
            while slot_time_ms(self.stream, q.spec.qid, k, q.spec.seed, q.spec.sample_ms) < t:
                k += 1
            q.next_slot = k
        self._t, self._run_t0, self.running = t, t, True
        self._deferred = []      # a deletion covers the runs that started at or before it, and not this run

    def start_run(self, t: int, host_ms: int, mono_ms: int) -> str:
        self._mono = mono_ms
        if self._t is not None:
            if t < self._t:
                raise ValueError("event time of the live runs of a stream never goes backward")
            for q in self.q.values():                # the time rules apply up to the run start; no record describes them
                q.state.advance(t)
            self._gap = None
        execution_id = self.journal.start_run(t, host_ms)
        self._begin(t)
        return execution_id

    def end_run(self, t: int, mono_ms: int) -> None:
        self._advance(t, mono_ms)
        self._flush_gap(t, force=True)
        for q in self.q.values():
            for rev in q.tracker.close(t, "run_ended"):
                self._emit_interval(q, rev)
            self._emit_stats(q, q.stats.cut(t))
        self._emit("run", t, {"event": "end", "kind": self.journal.kind})
        self.running = False

    def service(self, t: int, host_ms: int, mono_ms: int) -> bool:
        """Call this regularly. With a full journal, a live run ends with a loss, and a new run starts.

        Returns True when a new run started. For a file run, the caller pauses while the journal is full.
        """
        if not self.running or not self.journal.is_full(mono_ms) or self.journal.kind == "file":
            return False
        t = max(t, self._t)
        self._advance(t, mono_ms)                    # the new run starts with the answer state of its start time
        self.journal.overflow(t, host_ms, self.low_mark())
        self._gap = None
        self._begin(t)
        return True

    def low_mark(self) -> int | None:
        """The earliest time that a later record of this run can describe, without the records in the journal."""
        if self._t is None:
            return None
        marks = [self._t]
        if self._gap:
            marks.append(self._gap[0])
        for q in self.q.values():
            marks.append(q.stats.fragment_start)
            if q.tracker.open_interval is not None:
                marks.append(q.tracker.open_interval.t_on)
        return min(marks)

    # ---- time ----

    def _slot_time(self, q: _Q) -> int:
        if q.slot_time[0] != q.next_slot:             # the hash of a slot is computed one time
            q.slot_time = (q.next_slot, slot_time_ms(self.stream, q.spec.qid, q.next_slot, q.spec.seed, q.spec.sample_ms))
        return q.slot_time[1]

    def _observation(self, q: _Q, t_slot: int) -> None:
        t_ev, raw, p = q.raw
        # Only a count from the readout can be censored: the value for "10 or more" is the number 10 with the mark.
        readout_count = q.spec.qtype == "count" and q.spec.value_source.startswith("readout")
        o = observe(q.next_slot, t_slot, stable_value=q.state.stable, raw_value=raw, raw_p=p,
                    value_source=q.spec.value_source, t_evidence=t_ev,
                    period_ms=q.spec.source_period_ms or self.period,
                    stable_censored=readout_count and q.state.stable == 10, raw_censored=readout_count and raw == 10)
        body = {"slot": o.slot_number, "stable_state": o.stable_state, "stable": o.stable_value, "raw": o.raw_value,
                "raw_p": o.raw_p, "source": o.value_source, "t_evidence": o.t_evidence, "reason": o.unknown_reason}
        if q.spec.qtype == "count":
            body.update(stable_censored=o.stable_censored, raw_censored=o.raw_censored)
        self._emit("observation", t_slot, body, q)
        q.next_slot += 1

    def _checkpoint(self, t: int) -> None:
        for q in self.q.values():                     # first the statistics for the time before the hour
            self._emit_stats(q, q.stats.advance(t))
        base = dict(producer_id=self.producer_id, stream=self.stream, execution_id=self.journal.execution_id,
                    t_event=t, time_source=self.time_source, time_uncertainty_ms=self.uncertainty_ms, checkpoint=True)
        group = [make_record("run", body={"event": "checkpoint", "kind": self.journal.kind,
                                          "group": 2 + len(self.q) + sum(1 for q in self.q.values() if q.tracker.open_interval)},
                             **base),
                 make_record("config", body=self._config_body(), **base)]
        for q in self.q.values():
            group.append(make_record("question", body=self._question_body(q), question=q.spec.qid,
                                     question_version=q.spec.version, config_version=q.config_version, **base))
        for q in self.q.values():
            o = q.tracker.open_interval
            if o is not None:
                body = {"id": o.interval_id, "rev": o.revision, "status": "open", "value": o.value, "t_on": o.t_on,
                        "t_onset": o.t_onset, "t_off": None, "end_cause": None}
                group.append(make_record("interval", body=body, describes_from=o.t_on, question=q.spec.qid,
                                         question_version=q.spec.version, config_version=q.config_version, **base))
        self.journal.append_group(group, self._mono)

    def _advance(self, t: int, mono_ms: int, inclusive: bool = False) -> None:
        """Apply each rule up to the time t. Slots at t itself are processed only with `inclusive`."""
        self._mono = mono_ms
        if t < self._t:
            raise ValueError("event time of a run never goes backward")
        while True:
            points = [(self._slot_time(q), 1, q.spec.qid) for q in self.q.values()]
            hour = (self._t // HOUR_MS + 1) * HOUR_MS
            points.append((hour, 0, ""))
            b, kind, qid = min(points)
            if b > t or (b == t and kind == 1 and not inclusive):
                break
            for q in self.q.values():
                self._transitions(q, q.state.advance(b))
            if kind == 0:
                self._checkpoint(b)
            else:
                self._observation(self.q[qid], b)
            self._t = max(self._t, b)
        for q in self.q.values():
            self._transitions(q, q.state.advance(t))
            self._emit_stats(q, q.stats.advance(t))
        self._t = t
        self._flush_gap(t)
        for d in [d for d in self._deferred if d[1] <= t]:
            self._deferred.remove(d)
            self.delete_range(d[0], d[1], mono_ms)

    # ---- inputs ----

    def frame(self, t: int, mono_ms: int, answers: dict) -> None:
        """One inference frame. `answers` maps a question to (vote, raw value, raw probability).

        The vote is None for an abstain answer. A question with no entry has no answer for this frame.
        """
        self._advance(t, mono_ms)
        for qid, (vote, raw, p) in answers.items():
            q = self.q[qid]
            q.raw = (t, raw, p)
            self._emit_stats(q, q.stats.frame(t, p))
            self._transitions(q, q.state.update(t, vote))
        self._advance(t, mono_ms, inclusive=True)

    def gap(self, t_start: int, t_end: int, mono_ms: int, reason: str, kind: str = "source", jump: bool = False) -> None:
        """A period with no valid measurement. With `jump`, the clock jumped and the range is not scheduled time.

        The engine learns of a gap after it started. The recorder can be at a later time then, for example
        after a configuration change. The answer state changes at the time of the recorder, and the gap record
        keeps the true start.
        """
        t0 = max(t_start, self._t)
        self._advance(t0, mono_ms)
        for q in self.q.values():
            self._transitions(q, q.state.gap(t0))
        if jump and t_end > t0:
            for q in self.q.values():
                self._emit_stats(q, q.stats.cut(t0, resume_at=t_end))
                while self._slot_time(q) < t_end:      # a slot in the jumped range is not scheduled
                    q.next_slot += 1
            self._t = t_end
        # A record of this run describes no time before the start of the run. The part of a gap before
        # a change of run belongs to the run that ended.
        no_length = t_end == t_start             # a clock step: the event time continues, and the gap is one moment
        t_start = max(t_start, self._run_t0)
        if t_end > t_start or (no_length and t_end == t_start):
            if self._gap is None:
                self._gap = [t_start, t_end, kind, reason]
            else:
                self._gap[1] = max(self._gap[1], t_end)    # a second gap extends the open record
        self._flush_gap(self._t)

    def delete_range(self, t_from: int, t_to: int, mono_ms: int) -> None:
        """A deletion of the time range [t_from, t_to): no later record and no later checkpoint describes that time.

        Each interval that is open and started before the end of the range closes at the end of the range,
        and a new interval starts there. api removes the old interval with the deleted range.
        """
        if self._t is None or not self.running:
            return                                     # no run: no open interval, and a later run is not covered
        if t_to > self._t:
            self._deferred.append((t_from, t_to))      # the recorder handles it when its time reaches the end of the range
            return
        self._mono = mono_ms
        for q in self.q.values():
            o = q.tracker.open_interval
            if o is not None and o.t_on < t_to:
                for rev in q.tracker.close(t_to, "deleted") + q.tracker.open(t_to, o.value, t_to):
                    self._emit_interval(q, rev)
            if q.stats.fragment_start < t_to:
                # The open fragment describes deleted time. It ends now, and api removes it with the range.
                self._emit_stats(q, q.stats.cut(self._t))

    def _flush_gap(self, t: int, force: bool = False) -> None:
        if self._gap is None or (t < self._gap[1] and not force):
            return
        if not force and self._gap_emit_t is not None and t - self._gap_emit_t < GAP_SPACING_MS:
            return                                     # 1 gap record each 2 seconds at most
        t_start, t_end, kind, reason = self._gap
        self._emit("gap", t_end, {"kind": kind, "t_start": t_start, "t_end": t_end, "reason": reason},
                   describes_from=t_start)
        self._gap, self._gap_emit_t = None, t

    def set_system(self, t: int, mono_ms: int, system_parts: dict) -> None:
        """A change of the system configuration: new fragments, one `config` record, no new run."""
        self._advance(t, mono_ms)
        for q in self.q.values():
            self._emit_stats(q, q.stats.cut(t))
        self.system_parts = dict(system_parts)
        self._set_config_versions()
        self._emit("config", t, self._config_body())


__all__ = ["QuestionSpec", "StreamRecorder", "checkpoint_records"]
