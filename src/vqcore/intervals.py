"""Intervals of stable answers, the interval store, and the operators.

An operator reads the interval store. Its result is exact for the stored
intervals. No model runs on this path.

The user selects how long the rows stay (`memory_window` in `settings`). With no
limit, the store deletes nothing because of its age.
"""
import ast
import sqlite3
from dataclasses import dataclass, field
from urllib.parse import quote

from .answer_state import Transition
from .settings import HOUR_MS, MIN_WINDOW_MS, keep_window

WRITE_MARGIN_MS = HOUR_MS              # a row stays for the window and one hour more after its write

END_CAUSES = ("value_changed", "became_unknown", "stream_gap", "interrupted", "retired",
              "config_changed", "run_ended", "deleted", "moment")


@dataclass(frozen=True)
class IntervalRevision:
    interval_id: str
    revision: int
    status: str             # "open" or "closed"
    question: str
    value: object
    t_on: int
    t_onset: int | None
    t_off: int | None = None
    end_cause: str | None = None
    question_id: str | None = None
    question_type: str | None = None


class IntervalTracker:
    """Turns the changes of one stable answer into interval revisions with stable IDs."""

    def __init__(self, execution_id: str, question: str):
        self.execution_id, self.question = execution_id, question
        self._n = 0
        self._open: IntervalRevision | None = None

    @property
    def open_interval(self) -> IntervalRevision | None:
        return self._open

    def close(self, t: int, cause: str) -> list[IntervalRevision]:
        if cause not in END_CAUSES:
            raise ValueError(f"unknown end cause: {cause}")
        if self._open is None:
            return []
        o = self._open
        closed = IntervalRevision(o.interval_id, o.revision + 1, "closed", o.question, o.value, o.t_on, o.t_onset, t, cause)
        self._open = None
        return [closed]

    def open(self, t: int, value, t_onset: int | None = None) -> list[IntervalRevision]:
        self._n += 1
        self._open = IntervalRevision(f"{self.execution_id}:{self.question}:{self._n}", 1, "open",
                                      self.question, value, t, t_onset)
        return [self._open]

    def on_transition(self, tr: Transition) -> list[IntervalRevision]:
        cause = {"gap": "stream_gap", "ttl": "became_unknown"}.get(tr.cause, "value_changed")
        out = self.close(tr.t, cause)
        if tr.new is not None:
            out += self.open(tr.t, tr.new, tr.t_onset)
        return out


@dataclass
class OperatorResult:
    value: object
    rows: list = field(default_factory=list)       # the intervals that support the value
    gaps: list = field(default_factory=list)       # the gaps in the time range
    history_complete: bool = True
    oldest_time: int | None = None


class IntervalStore:
    """SQLite store of the intervals of live runs, with the operators."""

    def __init__(self, path: str = ":memory:", window_ms: int | None = None, limit_rows: int | None = None, shorter: bool = False):
        """`window_ms`: the memory window, 24 hours or more. None: no limit. `limit_rows`: a limit for a small disk, off by default.

        `shorter=True` confirms a window that is shorter than the last window of this store."""
        if window_ms is not None and window_ms < MIN_WINDOW_MS:
            raise ValueError(f"the memory window is {window_ms} ms, and the minimum is 24 hours")
        self.db = sqlite3.connect(path)
        self.window_ms, self.limit_rows = window_ms, limit_rows
        keep_window(self.db, window_ms, shorter)
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS intervals(
              id TEXT PRIMARY KEY, stream TEXT, question TEXT, question_version INTEGER, value TEXT,
              t_on INTEGER, t_off INTEGER, t_onset INTEGER, end_cause TEXT, source TEXT DEFAULT 'live',
              written_ms INTEGER);
            CREATE INDEX IF NOT EXISTS i_q ON intervals(stream, question, t_on);
            CREATE INDEX IF NOT EXISTS i_open ON intervals(stream, question) WHERE t_off IS NULL;
            CREATE TABLE IF NOT EXISTS gaps(stream TEXT, t_start INTEGER, t_end INTEGER, reason TEXT, written_ms INTEGER);
            CREATE TABLE IF NOT EXISTS meta(stream TEXT PRIMARY KEY, oldest_kept INTEGER);
            CREATE TABLE IF NOT EXISTS seen(stream TEXT PRIMARY KEY, t INTEGER);
            CREATE TABLE IF NOT EXISTS deleted(id INTEGER PRIMARY KEY, stream TEXT, t_from INTEGER, t_to INTEGER,
              host_ms INTEGER);
            CREATE TABLE IF NOT EXISTS runs(stream TEXT, execution_id TEXT, started_host_ms INTEGER,
              PRIMARY KEY(stream, execution_id));
            CREATE TABLE IF NOT EXISTS removed(
              interval_id TEXT PRIMARY KEY, stream TEXT, question TEXT, question_version INTEGER, value TEXT,
              t_on INTEGER, t_onset INTEGER, t_off INTEGER);
        """)

        # Old memory directories remain readable. New runs can name a signal independently of its prompt.
        columns = {r[1] for r in self.db.execute("PRAGMA table_info(intervals)")}
        for column in ("question_id", "question_type"):
            if column not in columns:
                self.db.execute(f"ALTER TABLE intervals ADD COLUMN {column} TEXT")

    # ---- writes ----

    # A deletion covers the runs that started at or before it. The store knows the start of a run
    # from `run_started`. A run with no known start counts as covered.
    _COVERS = ("host_ms >= coalesce((SELECT started_host_ms FROM runs r"
               " WHERE r.stream = deleted.stream AND r.execution_id = ?), host_ms)")

    def run_started(self, stream: str, execution_id: str, started_host_ms: int) -> None:
        """api learned of a run: its ID and the host time of its start. Call it before the first revision of the run."""
        with self.db:
            self.db.execute("INSERT OR IGNORE INTO runs VALUES(?,?,?)", (stream, execution_id, started_host_ms))

    def _in_deleted_range(self, stream: str, t_on: int, t_off: int | None, execution_id: str) -> bool:
        """True when the extent [t_on, t_off) of an interval overlaps a deleted range that covers its run.

        An open extent has no end. An interval with no length is one moment.
        """
        if t_off == t_on:
            return self.db.execute(
                f"SELECT 1 FROM deleted WHERE stream=? AND t_from <= ? AND ? < t_to AND {self._COVERS}",
                (stream, t_on, t_on, execution_id)).fetchone() is not None
        return self.db.execute(
            f"SELECT 1 FROM deleted WHERE stream=? AND ? < t_to AND (? IS NULL OR ? > t_from) AND {self._COVERS}",
            (stream, t_on, t_off, t_off, execution_id)).fetchone() is not None

    def _insert(self, stream, interval_id, question, question_version, value, t_on, t_off, t_onset, end_cause, now_ms, question_id=None, question_type=None):
        self.db.execute(
            "INSERT INTO intervals(id, stream, question, question_version, value, t_on, t_off, t_onset, end_cause, written_ms, question_id, question_type)"
            " VALUES(?,?,?,?,?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET t_off=excluded.t_off,"
            " end_cause=excluded.end_cause, written_ms=excluded.written_ms",
            (interval_id, stream, question, question_version, value, t_on, t_off, t_onset, end_cause, now_ms, question_id, question_type))

    def write(self, stream: str, rev: IntervalRevision, now_ms: int, question_version: int = 1) -> None:
        """One transaction for each revision. A higher revision replaces the row of its interval.

        An interval is in the scope of a deletion as a whole, when its extent overlaps the deleted range.
        The extent of an open interval is not known. The store holds such an interval apart, and it decides
        when the closing revision arrives or when the run ends. A result for the time of a held or removed
        interval says that its history is not complete.
        """
        with self.db:
            run = rev.interval_id.split(":", 1)[0]            # an interval ID starts with the ID of its run
            held = self.db.execute("SELECT 1 FROM removed WHERE interval_id=?", (rev.interval_id,)).fetchone()
            if held:
                if rev.t_off is None:
                    return                                    # one more revision of an interval with no known end
                if self._in_deleted_range(stream, rev.t_on, rev.t_off, run):
                    self.db.execute("UPDATE removed SET t_off=? WHERE interval_id=?", (rev.t_off, rev.interval_id))
                    return                                    # in the scope: it stays removed
                self.db.execute("DELETE FROM removed WHERE interval_id=?", (rev.interval_id,))   # not in the scope
            elif self._in_deleted_range(stream, rev.t_on, rev.t_off, run):
                self.db.execute("INSERT INTO removed VALUES(?,?,?,?,?,?,?,?)",
                                (rev.interval_id, stream, rev.question, question_version, repr(rev.value), rev.t_on,
                                 rev.t_onset, rev.t_off))
                self.db.execute("DELETE FROM intervals WHERE id=?", (rev.interval_id,))
                return
            self._insert(stream, rev.interval_id, rev.question, question_version, repr(rev.value), rev.t_on, rev.t_off,
                         rev.t_onset, rev.end_cause, now_ms, rev.question_id, rev.question_type)

    def write_backfill(self, stream: str, question: str, t0: int, t1: int, found, now_ms: int, question_version: int = 1,
                       started_ms: int | None = None, near_ms: int = 5000) -> int:
        """The intervals of `vqcore.backfill.spans` for the time range [t0, t1), in one transaction.

        A second backfill of the same question replaces the first one for this range. The intervals of one question must not overlap, so
        a range in which the question was live is not permitted: these answers exist already, from each frame. An interval of an older backfill
        that is `near_ms` or less away from an equal new one is the same event, for example across midnight, so the two become one. They stay apart if the user
        deleted a time between them, or if the question was live there.
        `started_ms`: the host time at the start of the backfill, when it read `deleted` for `spans`. A deletion that came later drops each interval that touches
        its time, because a deleted picture can be the reason of the interval. Returns the number of intervals that it wrote for the range.
        """
        overlap = "stream=? AND question=? AND t_on < ? AND (t_off IS NULL OR t_off > ?)"
        args = (stream, question, t1, t0)
        if any(s.t_on < t0 or s.t_off > t1 for s in found):
            raise ValueError("an interval is outside the time range of the backfill")
        with self.db:
            self.db.execute("BEGIN IMMEDIATE")                # no deletion and no live answer can come between the reads and the writes
            if self.db.execute(f"SELECT 1 FROM intervals WHERE {overlap} AND source='live'", args).fetchone():
                raise ValueError("the question was live in a part of this time range")
            gone = self.db.execute("SELECT t_from, t_to, host_ms >= ? FROM deleted WHERE stream=?", (now_ms if started_ms is None else started_ms, stream)).fetchall()
            found = [s for s in found if not any(late and s.t_on < b and s.t_off > a for a, b, late in gone)]
            near = "stream=? AND question=? AND source='backfill' AND t_on <= ? AND t_off >= ?"
            around = (stream, question, t1 + near_ms, t0 - near_ms)
            old = self.db.execute(f"SELECT question_version, value, t_on, t_off, t_onset FROM intervals WHERE {near}", around).fetchall()
            self.db.execute(f"DELETE FROM intervals WHERE {near}", around)
            if any(s.t_on < b and s.t_off > a for s in found for a, b, _ in gone):
                raise ValueError("an interval goes across a time that the user deleted. Give the result of `deleted` to `spans`")
            parts = [(s.t_on, s.t_off, s.first, question_version, repr(s.value)) for s in found]
            for v, value, a, b, onset in old:                 # the parts of an older backfill that are outside the range stay
                parts += [(a, min(b, t0), onset, v, value)] if a < t0 else []
                parts += [(max(a, t1), b, max(onset, t1), v, value)] if b > t1 else []
            walls = [g[:2] for g in gone] + self.db.execute(
                "SELECT t_on, coalesce(t_off, ?) FROM intervals WHERE stream=? AND question=? AND source='live' AND t_on < ? AND (t_off IS NULL OR t_off > ?)",
                (t1 + near_ms, stream, question, t1 + near_ms, t0 - near_ms)).fetchall()
            rows = []
            for a, b, onset, v, value in sorted(parts):
                if rows and rows[-1][:2] == [v, value] and a - rows[-1][3] <= near_ms and not any(x < a and y > rows[-1][3] for x, y in walls):
                    rows[-1][3] = b
                else:
                    rows.append([v, value, a, b, onset])
            n = self.db.execute("SELECT count(*) FROM intervals").fetchone()[0]
            for i, (v, value, a, b, onset) in enumerate(rows):
                self.db.execute("INSERT INTO intervals(id,stream,question,question_version,value,t_on,t_off,t_onset,end_cause,source,written_ms)"
                                " VALUES(?,?,?,?,?,?,?,?,?,?,?)",
                                (f"backfill-{now_ms}-{n}:{question}:{i}", stream, question, v, value, a, b, onset, "value_changed", "backfill", now_ms))
        return len(found)

    def deleted(self, stream: str) -> list[tuple[int, int]]:
        """The time ranges [from, to) that the user deleted."""
        return self.db.execute("SELECT t_from, t_to FROM deleted WHERE stream=? ORDER BY t_from", (stream,)).fetchall()

    def run_ended(self, stream: str, execution_id: str, t_end: int, now_ms: int) -> None:
        """The run ended, with an end record or with a loss. `t_end` is the time of its last committed record.

        A held interval of the run ended at t_end at the latest: it is in the scope of a deletion if that
        extent overlaps the range. If not, it returns to the store, with the end cause `interrupted`.
        """
        prefix = execution_id + ":"
        with self.db:
            for iid, question, version, value, t_on, t_onset in self.db.execute(
                    "SELECT interval_id, question, question_version, value, t_on, t_onset FROM removed"
                    " WHERE stream=? AND t_off IS NULL AND substr(interval_id, 1, ?) = ?",
                    (stream, len(prefix), prefix)).fetchall():
                t_off = max(t_on, t_end)
                if self._in_deleted_range(stream, t_on, t_off, execution_id):
                    self.db.execute("UPDATE removed SET t_off=? WHERE interval_id=?", (t_off, iid))
                else:
                    self.db.execute("DELETE FROM removed WHERE interval_id=?", (iid,))
                    self._insert(stream, iid, question, version, value, t_on, t_off, t_onset, "interrupted", now_ms)

    def interrupt_open(self, stream: str, t_last_evidence: int, now_ms: int) -> int:
        """After a restart: close each open interval, with the end cause `interrupted`, at its last evidence."""
        with self.db:
            cur = self.db.execute(
                "UPDATE intervals SET t_off=max(t_on, ?), end_cause='interrupted', written_ms=?"
                " WHERE stream=? AND t_off IS NULL", (t_last_evidence, now_ms, stream))
        return cur.rowcount

    def mark_seen(self, stream: str, t: int) -> None:
        """The engine did the frame of the time `t`. An answer can stay the same for hours, and then nothing else in the store says how long it was true."""
        with self.db:
            self.db.execute("INSERT INTO seen VALUES(?,?) ON CONFLICT(stream) DO UPDATE SET t=max(t, excluded.t)", (stream, t))

    def last_time(self, stream: str) -> int | None:
        """The newest time in the store for a stream."""
        return self.db.execute("SELECT max(t) FROM (SELECT max(t_on, coalesce(t_off, t_on)) AS t FROM intervals WHERE stream=:s UNION ALL SELECT t FROM seen WHERE stream=:s)",
                               {"s": stream}).fetchone()[0]

    @staticmethod
    def read(path, stream: str, t0: int = 0) -> list[IntervalRevision]:
        """The intervals that end after `t0`, the oldest one first. It opens the file for reading only, so an engine can write at the same time."""
        db = sqlite3.connect(f"file:{quote(str(path))}?mode=ro", uri=True)
        try:
            columns = {r[1] for r in db.execute("PRAGMA table_info(intervals)")}
            extra = "question_id, question_type" if {"question_id", "question_type"} <= columns else "NULL, NULL"
            rows = db.execute(f"SELECT id, question, value, t_on, t_onset, t_off, end_cause, {extra} FROM intervals"
                              " WHERE stream=? AND (t_off IS NULL OR t_off > ? OR (t_on=t_off AND t_on=? AND end_cause='moment'))"
                              " ORDER BY t_on, id", (stream, t0, t0)).fetchall()
        finally:
            db.close()
        return [IntervalRevision(i, 0, "open" if off is None else "closed", q, ast.literal_eval(v), on, onset, off, cause, qid, kind)
                for i, q, v, on, onset, off, cause, qid, kind in rows]

    def mark_deleted(self, stream: str, t_from: int, t_to: int, now_ms: int) -> int:
        """A deletion of the time range [t_from, t_to).

        Each interval whose extent overlaps the range leaves the store. A closed interval is removed. An open
        interval is held: after a deletion, `engine` closes each open interval at the end of the range and starts
        a new one, and the closing revision decides.
        """
        with self.db:
            self.db.execute("INSERT INTO deleted(stream, t_from, t_to, host_ms) VALUES(?,?,?,?)",
                            (stream, t_from, t_to, now_ms))
            started = dict(self.db.execute("SELECT execution_id, started_host_ms FROM runs WHERE stream=?", (stream,)))
            rows = [r for r in self.db.execute(
                "SELECT id, question, question_version, value, t_on, t_onset, t_off FROM intervals"
                " WHERE stream=? AND t_on < ? AND (t_off IS NULL OR t_off > ? OR (t_off = t_on AND t_on >= ?))",
                (stream, t_to, t_from, t_from)).fetchall()
                if started.get(r[0].split(":", 1)[0], now_ms) <= now_ms]       # only an interval of a covered run
            for iid, question, version, value, t_on, t_onset, t_off in rows:
                self.db.execute("INSERT OR REPLACE INTO removed VALUES(?,?,?,?,?,?,?,?)",
                                (iid, stream, question, version, value, t_on, t_onset, t_off))
                self.db.execute("DELETE FROM intervals WHERE id=?", (iid,))
        return len(rows)

    def write_gap(self, stream: str, t_start: int, t_end: int, reason: str, now_ms: int) -> None:
        with self.db:
            self.db.execute("INSERT INTO gaps VALUES(?,?,?,?,?)", (stream, t_start, t_end, reason, now_ms))

    def cleanup(self, stream: str, event_now_ms: int, host_now_ms: int) -> int:
        """Apply the limits: the memory window in event time, one hour more after the write, and the row limit.

        The store keeps the newest end time of the rows that it removed. Before that time, its history
        is not complete. An open interval is never removed.
        """
        if self.window_ms is None and self.limit_rows is None:
            return 0
        removed, boundary = 0, None
        with self.db:
            old = "stream=? AND t_off IS NOT NULL AND (t_off < ? OR written_ms < ?)"
            args = None
            if self.window_ms is not None:
                args = (stream, event_now_ms - self.window_ms, host_now_ms - self.window_ms - WRITE_MARGIN_MS)
                boundary = self.db.execute(f"SELECT max(t_off) FROM intervals WHERE {old}", args).fetchone()[0]
                removed += self.db.execute(f"DELETE FROM intervals WHERE {old}", args).rowcount
            n = 0 if self.limit_rows is None else self.db.execute("SELECT count(*) FROM intervals WHERE stream=?", (stream,)).fetchone()[0]
            if self.limit_rows is not None and n > self.limit_rows:   # the oldest rows go first
                oldest = ("id IN (SELECT id FROM intervals WHERE stream=? AND t_off IS NOT NULL ORDER BY t_on LIMIT ?)",
                          (stream, n - self.limit_rows))
                b2 = self.db.execute(f"SELECT max(t_off) FROM intervals WHERE {oldest[0]}", oldest[1]).fetchone()[0]
                boundary = b2 if boundary is None else boundary if b2 is None else max(boundary, b2)
                removed += self.db.execute(f"DELETE FROM intervals WHERE {oldest[0]}", oldest[1]).rowcount
            # A gap row that leaves the store also moves the boundary: a result for its time must not say
            # "complete" with no gap.
            if args is not None:
                old_gap = "stream=? AND (t_end < ? OR written_ms < ?)"
                b3 = self.db.execute(f"SELECT max(t_end) FROM gaps WHERE {old_gap}", args).fetchone()[0]
                boundary = b3 if boundary is None else boundary if b3 is None else max(boundary, b3)
                self.db.execute(f"DELETE FROM gaps WHERE {old_gap}", args)
            if boundary is not None:
                self.db.execute("INSERT INTO meta VALUES(?,?) ON CONFLICT(stream) DO UPDATE SET"
                                " oldest_kept=max(oldest_kept, excluded.oldest_kept)", (stream, boundary))
        return removed

    # ---- reads ----

    def _rows(self, stream, question, t0, t1, value=True):
        """The intervals of a question with a given value that overlap [t0, t1).

        The time of this query depends on the time range, and not on the length of the history. The closed intervals of
        one question do not overlap: a run has one open interval for each question, and a new run starts after the last one.
        So of the closed intervals that start before t0, only the newest one can reach into the range. An open interval can
        be older than it, so the query also reads each open one.
        """
        cur = self.db.execute(
            "SELECT id, t_on, t_off, t_onset, end_cause FROM intervals INDEXED BY i_q WHERE stream=:s AND question=:q AND value=:v"
            " AND t_on < :t1 AND t_on >= coalesce((SELECT max(t_on) FROM intervals WHERE stream=:s AND question=:q AND t_on < :t0), :t0)"
            " AND (t_off IS NULL OR t_off > :t0)"
            " UNION SELECT id, t_on, t_off, t_onset, end_cause FROM intervals INDEXED BY i_open"
            " WHERE stream=:s AND question=:q AND value=:v AND t_off IS NULL AND t_on < :t1 ORDER BY t_on",
            {"s": stream, "q": question, "v": repr(value), "t0": t0, "t1": t1})
        return [dict(zip(("id", "t_on", "t_off", "t_onset", "end_cause"), r)) for r in cur.fetchall()]

    def _result(self, stream, value, rows, t0, t1, questions=()) -> OperatorResult:
        gaps = [dict(zip(("t_start", "t_end", "reason"), r)) for r in self.db.execute(
            "SELECT t_start, t_end, reason FROM gaps WHERE stream=? AND t_start < ? AND t_end > ? ORDER BY t_start",
            (stream, t1, t0)).fetchall()]
        row = self.db.execute("SELECT oldest_kept FROM meta WHERE stream=?", (stream,)).fetchone()
        oldest = row[0] if row else None
        complete = oldest is None or t0 >= oldest      # `oldest` is the newest end time of a removed row
        if self.db.execute("SELECT 1 FROM deleted WHERE stream=? AND t_from < ? AND t_to > ?", (stream, t1, t0)).fetchone():
            complete = False   # a deletion removed history in this time range
        for question in questions:
            if self.db.execute("SELECT 1 FROM removed WHERE stream=? AND question=? AND t_on < ? AND (t_off IS NULL OR t_off > ?)",
                               (stream, question, t1, t0)).fetchone():
                complete = False   # an interval of this question for this time is removed, or its end is not known yet
        return OperatorResult(value, rows, gaps, complete, oldest)

    # ---- operators ----

    def ever(self, stream, question, t0, t1, value=True) -> OperatorResult:
        rows = self._rows(stream, question, t0, t1, value)
        return self._result(stream, bool(rows), rows[:1], t0, t1, (question,))

    def since(self, stream, question, t, now, value=True) -> OperatorResult:
        return self.ever(stream, question, t, now, value)

    def count_events(self, stream, question, t0, t1, value=True) -> OperatorResult:
        """The number of intervals that start in the time range."""
        rows = [r for r in self._rows(stream, question, t0, t1, value) if t0 <= r["t_on"] < t1]
        return self._result(stream, len(rows), rows, t0, t1, (question,))

    def total_time(self, stream, question, t0, t1, value=True) -> OperatorResult:
        """The sum of the interval durations inside the time range. An open interval lasts to t1."""
        rows = self._rows(stream, question, t0, t1, value)
        total = sum(min(r["t_off"] if r["t_off"] is not None else t1, t1) - max(r["t_on"], t0) for r in rows)
        return self._result(stream, total, rows, t0, t1, (question,))

    def first(self, stream, question, t0, t1, value=True) -> OperatorResult:
        rows = [r for r in self._rows(stream, question, t0, t1, value) if r["t_on"] >= t0]
        return self._result(stream, rows[0]["t_on"] if rows else None, rows[:1], t0, t1, (question,))

    def last(self, stream, question, t0, t1, value=True) -> OperatorResult:
        rows = [r for r in self._rows(stream, question, t0, t1, value) if r["t_on"] >= t0]
        return self._result(stream, rows[-1]["t_on"] if rows else None, rows[-1:], t0, t1, (question,))

    def before(self, stream, a, b, t0, t1) -> OperatorResult:
        """Yes when the first interval of a starts before the first interval of b."""
        fa, fb = self.first(stream, a, t0, t1), self.first(stream, b, t0, t1)
        value = fa.value is not None and fb.value is not None and fa.value < fb.value
        return self._result(stream, value, fa.rows + fb.rows, t0, t1, (a, b))

    def during(self, stream, a, b, t0, t1) -> OperatorResult:
        """Yes when an interval of a overlaps an interval of b."""
        ra, rb = self._rows(stream, a, t0, t1), self._rows(stream, b, t0, t1)
        end = lambda r: r["t_off"] if r["t_off"] is not None else t1
        for x in ra:
            for y in rb:
                if x["t_on"] < end(y) and y["t_on"] < end(x):
                    return self._result(stream, True, [x, y], t0, t1, (a, b))
        return self._result(stream, False, [], t0, t1, (a, b))

    def for_at_least(self, stream, question, duration_ms, now, value=True) -> OperatorResult:
        """Yes when the current interval is longer than the duration."""
        rows = [r for r in self._rows(stream, question, now - 1, now + 1, value) if r["t_off"] is None]
        ok = bool(rows) and now - rows[-1]["t_on"] > duration_ms
        return self._result(stream, ok, rows[-1:], now - duration_ms, now, (question,))

    def state(self, stream, question, now, value=True) -> bool:
        """The stable answer now: an open interval with the value exists."""
        return any(r["t_off"] is None for r in self._rows(stream, question, now - 1, now + 1, value))

    def and_(self, stream, a, b, now) -> bool:
        return self.state(stream, a, now) and self.state(stream, b, now)

    def or_(self, stream, a, b, now) -> bool:
        return self.state(stream, a, now) or self.state(stream, b, now)

    def not_(self, stream, a, now) -> bool:
        return not self.state(stream, a, now)
