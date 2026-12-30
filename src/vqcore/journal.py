"""Engine side of the acknowledged journal with declared loss.

The journal is in memory. It is not durable. The guarantee is narrower and can be
tested: no record is lost silently. A loss always ends its run.
"""
import itertools
from collections import deque

from .records import described_from, make_record


class JournalFull(Exception):
    """The journal is full, and the run cannot drop records: a file run, or the setting `stop`."""


class _Run:
    """The records of one run that api has not confirmed."""

    def __init__(self, start_id, execution_id, t_event, host_ms):
        self.start_id, self.execution_id = start_id, execution_id
        self.run_start_t, self.run_start_host_ms = t_event, host_ms
        self.buf: deque = deque()          # (sequence number, monotonic time, record, last sequence number of its group)
        self.seq = self.confirmed = 0


class Journal:
    """The journal of one stream. It holds the records of the current run and of earlier runs until api confirms them.

    A change of run drops no record: api gets the last records of the run that ended before the first record
    of the next run. Records are dropped only when the journal is full, and that loss is declared.
    """

    def __init__(self, stream: str, new_id, max_age_ms: int = 60_000, max_records: int = 100_000,
                 kind: str = "live", on_persist_failure: str = "loss"):
        if kind not in ("live", "file") or on_persist_failure not in ("loss", "stop"):
            raise ValueError("kind is live or file, and on_persist_failure is loss or stop")
        self.stream = stream
        self.kind, self.on_persist_failure = kind, on_persist_failure
        self._new_id = new_id
        self.max_age_ms, self.max_records = max_age_ms, max_records
        self.pending_loss: dict | None = None   # kept outside the record buffer
        self._runs: deque = deque()             # the last entry is the current run

    # ---- the current run ----

    @property
    def _cur(self):
        return self._runs[-1] if self._runs else None

    @property
    def start_id(self):
        return self._cur.start_id if self._runs else None

    @property
    def execution_id(self):
        return self._cur.execution_id if self._runs else None

    @property
    def run_start_t(self):
        return self._cur.run_start_t if self._runs else None

    @property
    def run_start_host_ms(self):
        return self._cur.run_start_host_ms if self._runs else None

    def start_run(self, t_event: int, host_ms: int) -> str:
        """Start a new run. The records of earlier runs stay until api confirms them. Returns the execution ID."""
        while self._runs and not self._runs[-1].buf:
            self._runs.pop()                    # each record of the run is confirmed, or the run has no record
        self._runs.append(_Run(self._new_id(), self._new_id(), t_event, host_ms))
        return self.execution_id

    # ---- records ----

    def append(self, record: dict, mono_ms: int) -> int:
        run = self._cur
        run.seq += 1
        run.buf.append((run.seq, mono_ms, record, run.seq))
        return run.seq

    def append_group(self, records: list[dict], mono_ms: int) -> int:
        """Append records that api must commit in one transaction, such as a checkpoint."""
        run = self._cur
        last = run.seq + len(records)
        for record in records:
            run.seq += 1
            run.buf.append((run.seq, mono_ms, record, last))
        return run.seq

    def __len__(self) -> int:
        return sum(len(r.buf) for r in self._runs)

    def low_mark(self, external: int | None) -> int | None:
        """The earliest time that a later record of the current run can describe.

        `external` is the minimum of the start of the oldest open interval, the oldest
        slot with no observation, the start of the open fragment, and the start of the
        oldest window with no answer. The journal adds the records that it still holds.
        """
        return self._low_mark(self._cur, external)

    @staticmethod
    def _low_mark(run, external):
        marks = [described_from(e[2]) for e in run.buf]
        if external is not None:
            marks.append(external)
        return min(marks) if marks else None

    def batch(self, external_low_mark: int | None, max_records: int = 1000) -> dict:
        """The next batch for api: records of the oldest run that has records. A batch never ends inside a group."""
        run = next((r for r in self._runs if r.buf), self._cur)
        entries = list(itertools.islice(run.buf, max_records))
        if entries and entries[-1][3] > entries[-1][0]:
            entries = list(itertools.islice(run.buf, max_records + entries[-1][3] - entries[-1][0]))
        # A run that ended can describe only the times of the records that it still holds.
        low = self._low_mark(run, external_low_mark if run is self._cur else None)
        return {
            "stream": self.stream, "kind": self.kind, "start_id": run.start_id, "execution_id": run.execution_id,
            "run_start_t": run.run_start_t, "run_start_host_ms": run.run_start_host_ms,
            "low_mark": low, "pending_loss": self.pending_loss,
            "records": [(e[0], e[2]) for e in entries],
        }

    def confirm(self, start_id: str, through_seq: int) -> None:
        """api confirmed the records of a run up to a sequence number."""
        run = next((r for r in self._runs if r.start_id == start_id), None)
        if run is None:
            return                              # a late confirmation for records that were dropped
        while run.buf and run.buf[0][0] <= through_seq:
            run.buf.popleft()
        run.confirmed = max(run.confirmed, through_seq)
        if run is not self._cur and not run.buf:
            self._runs.remove(run)
        self.pending_loss = None   # api writes the loss record before the records of a run that follows the loss

    # ---- loss ----

    def is_full(self, mono_ms: int) -> bool:
        oldest = min((r.buf[0][1] for r in self._runs if r.buf), default=None)
        if oldest is None:
            return False
        return len(self) > self.max_records or mono_ms - oldest >= self.max_age_ms

    def overflow(self, t_event: int, host_ms: int, external_low_mark: int | None) -> str:
        """The journal of a live run is full: drop its records, end the run, and start a new run.

        The facts of the first loss stay in one pending loss until api commits the loss
        record. A second overflow before that keeps the pending loss as it is.
        The caller must close each open interval and each open fragment, and open new ones.

        A file run drops no record: the caller pauses the run while `is_full` is true.
        With the setting `stop`, a live stream stops with the state `error`.
        """
        if self.kind == "file":
            raise JournalFull("a file run drops no record: pause the run until api confirms")
        if self.on_persist_failure == "stop":
            raise JournalFull("on_persist_failure is stop: the stream stops with the state error")
        if self.pending_loss is None:
            # The first run that loses records: the oldest run that still holds records, or else the current run.
            first = next((r for r in self._runs if r.buf), self._runs[-1])
            marks = [described_from(e[2]) for r in self._runs for e in r.buf]
            if external_low_mark is not None:
                marks.append(external_low_mark)
            self.pending_loss = {
                "start_id": first.start_id, "execution_id": first.execution_id,
                "first_missing_seq": first.confirmed + 1, "low_mark": min(marks) if marks else None,
            }
        self._runs.clear()
        return self.start_run(t_event, host_ms)


def checkpoint_records(*, producer_id: str, stream: str, execution_id: str, t_event: int, run_body: dict,
                       config_body: dict, questions: list[dict], open_intervals: list[dict]) -> list[dict]:
    """The group of records of one checkpoint: the run, the configuration, each question, each open interval."""
    base = dict(producer_id=producer_id, stream=stream, execution_id=execution_id, t_event=t_event, checkpoint=True)
    n = 2 + len(questions) + len(open_intervals)
    out = [make_record("run", body={**run_body, "event": "checkpoint", "group": n}, **base),
           make_record("config", body=config_body, **base)]
    out += [make_record("question", body=q, **base) for q in questions]
    out += [make_record("interval", body=i, describes_from=i.get("t_on"), **base) for i in open_intervals]
    return out
