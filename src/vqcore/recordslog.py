"""Records log: the api side of the journal, the retention, and the reads for a client."""
import contextlib
import json
import sqlite3

from .records import described_from, make_record

GUARANTEED_MS = 24 * 3600 * 1000
KEPT_MS = 25 * 3600 * 1000
# The record types that hold measured data. A deletion removes these types only.
# The records of the structure (run, config, question, gap, loss, deletion) stay,
# so that a reader can still follow the log.
DATA_TYPES = ("observation", "event", "interval", "stats", "audit_sample")


class ProtocolError(Exception):
    """The engine sent records that do not follow the journal protocol."""


class OperationConflict(Exception):
    """An operation ID was used before, for a different stream or a different time range."""


class Expired(Exception):
    """Status 410: the position is older than the log."""

    def __init__(self, oldest_pos, lost_from, lost_to, checkpoint_pos, stream_state):
        super().__init__("the position is older than the log")
        self.oldest_pos = oldest_pos
        self.lost_from, self.lost_to = lost_from, lost_to
        self.checkpoint_pos = checkpoint_pos     # read after this position to get the first checkpoint
        self.stream_state = stream_state         # given when the log has no checkpoint


class RecordsLog:
    def __init__(self, path: str = ":memory:", producer_id: str = "producer"):
        self.db = sqlite3.connect(path)
        self.producer_id = producer_id
        self.fail_commits = False   # test hook: a full disk
        self._env_cache: dict = {}
        self.db.executescript("""
            CREATE TABLE IF NOT EXISTS envelopes(
              id INTEGER PRIMARY KEY, producer_id TEXT, stream TEXT, execution_id TEXT, time_source TEXT,
              question TEXT, question_version INTEGER, config_version TEXT, v TEXT,
              UNIQUE(producer_id, stream, execution_id, time_source, question, question_version, config_version, v));
            CREATE TABLE IF NOT EXISTS records(
              log_pos INTEGER PRIMARY KEY AUTOINCREMENT, stream_id INTEGER, env INTEGER, type TEXT, t_event INTEGER,
              uncertainty_ms INTEGER, describes_from INTEGER, commit_ms INTEGER, checkpoint INTEGER, body TEXT,
              item TEXT);
            CREATE INDEX IF NOT EXISTS r_item ON records(stream_id, item, log_pos) WHERE item IS NOT NULL;
            CREATE TABLE IF NOT EXISTS deleted_items(stream TEXT, item TEXT, PRIMARY KEY(stream, item));
            CREATE INDEX IF NOT EXISTS r_stream ON records(stream_id, log_pos);
            CREATE INDEX IF NOT EXISTS r_commit ON records(stream_id, commit_ms, log_pos);
            CREATE INDEX IF NOT EXISTS r_env ON records(env);
            CREATE TABLE IF NOT EXISTS streams(id INTEGER PRIMARY KEY, name TEXT UNIQUE);
            CREATE TABLE IF NOT EXISTS stream_state(
              stream TEXT PRIMARY KEY, start_id TEXT, execution_id TEXT, last_seq INTEGER, low_mark INTEGER,
              high_event INTEGER, run_ended INTEGER, last_run_end_t INTEGER,
              removed_through INTEGER, removed_from_t INTEGER, removed_to_t INTEGER);
            CREATE TABLE IF NOT EXISTS runs(
              execution_id TEXT PRIMARY KEY, stream TEXT, start_id TEXT, started_host_ms INTEGER, ended_t INTEGER);
            CREATE TABLE IF NOT EXISTS pending_items(stream TEXT, item TEXT, execution_id TEXT, t_from INTEGER, t_to INTEGER);
            CREATE TABLE IF NOT EXISTS losses(start_id TEXT PRIMARY KEY);
            CREATE TABLE IF NOT EXISTS deletions(
              operation_id TEXT PRIMARY KEY, stream TEXT, t_from INTEGER, t_to INTEGER, host_ms INTEGER, result TEXT);
        """)

    # ---- helpers ----

    @contextlib.contextmanager
    def _tx(self):
        """One transaction. If it fails, the cache of envelope IDs can hold IDs that the rollback removed."""
        try:
            with self.db:
                yield
        except BaseException:
            self._env_cache.clear()
            raise

    def _ensure_state(self, stream: str) -> dict:
        """The state row of a stream. A stream can have a deletion record before its first commit."""
        self.db.execute("INSERT OR IGNORE INTO stream_state(stream, last_seq, run_ended) VALUES(?, 0, 1)", (stream,))
        return self._state(stream)

    @staticmethod
    def _in_scope(dfrom: int, t_event: int, t_from: int, t_to: int) -> bool:
        """True when a record describes a time in the half-open range [t_from, t_to).

        A record with a span describes [dfrom, t_event). A record of one moment describes t_event.
        """
        if dfrom == t_event:
            return t_from <= t_event < t_to
        return dfrom < t_to and t_event > t_from

    _SCOPE_SQL = ("coalesce(describes_from, t_event) < :t_to AND (t_event > :t_from OR"
                  " (coalesce(describes_from, t_event) = t_event AND t_event >= :t_from))")

    def _state(self, stream):
        row = self.db.execute("SELECT * FROM stream_state WHERE stream=?", (stream,)).fetchone()
        if row is None:
            return None
        return dict(zip([c[1] for c in self.db.execute("PRAGMA table_info(stream_state)")], row))

    def _stream_id(self, stream: str, create: bool = False):
        row = self.db.execute("SELECT id FROM streams WHERE name=?", (stream,)).fetchone()
        if row is None and create:
            return self.db.execute("INSERT INTO streams(name) VALUES(?)", (stream,)).lastrowid
        return row[0] if row else None

    def _insert(self, rec: dict, now_ms: int) -> None:
        """Store one record. The envelope fields that repeat are stored one time for each combination."""
        key = (rec["producer_id"], rec["stream"], rec["execution_id"], rec["time_source"], rec.get("question"),
               rec.get("question_version"), rec.get("config_version"), rec["v"])
        env = self._env_cache.get(key)
        if env is None:
            row = self.db.execute(
                "SELECT id FROM envelopes WHERE producer_id=? AND stream=? AND execution_id=? AND time_source=?"
                " AND question IS ? AND question_version IS ? AND config_version IS ? AND v=?", key).fetchone()
            env = row[0] if row else self.db.execute(
                "INSERT INTO envelopes(producer_id, stream, execution_id, time_source, question, question_version,"
                " config_version, v) VALUES(?,?,?,?,?,?,?,?)", key).lastrowid
            self._env_cache[key] = env
        # The body is stored as `make_record` measured it: UTF-8, with no ASCII escapes.
        item = rec["body"].get("id") if rec["type"] == "interval" else None
        self.db.execute(
            "INSERT INTO records(stream_id, env, type, t_event, uncertainty_ms, describes_from, commit_ms, checkpoint, body, item)"
            " VALUES(?,?,?,?,?,?,?,?,?,?)",
            (self._stream_id(rec["stream"], create=True), env, rec["type"], rec["t_event"], rec["time_uncertainty_ms"],
             rec.get("describes_from"), now_ms, 1 if rec.get("checkpoint") else 0,
             json.dumps(rec["body"], separators=(",", ":"), ensure_ascii=False), item))

    _SELECT = ("SELECT r.log_pos, r.type, r.t_event, r.uncertainty_ms, r.describes_from, r.checkpoint, r.body,"
               " e.producer_id, e.stream, e.execution_id, e.time_source, e.question, e.question_version, e.config_version, e.v"
               " FROM records r JOIN envelopes e ON e.id = r.env ")

    @staticmethod
    def _record(row) -> dict:
        """Build the JSON form of a record again, with the same field sequence as `make_record`."""
        (log_pos, rtype, t_event, unc, dfrom, checkpoint, body, producer, stream, execution, source, question, qv, cv, v) = row
        rec = {"log_pos": log_pos, "v": v, "type": rtype, "producer_id": producer, "stream": stream,
               "execution_id": execution, "t_event": t_event, "time_source": source, "time_uncertainty_ms": unc}
        if question is not None:
            rec.update(question=question, question_version=qv, config_version=cv)
        if dfrom is not None:
            rec["describes_from"] = dfrom
        if checkpoint:
            rec["checkpoint"] = True
        rec["body"] = json.loads(body)
        return rec

    def _remove_item(self, stream: str, item: str) -> int:
        """Remove an interval as a whole: each revision in the log, and each revision that arrives later."""
        self.db.execute("INSERT OR IGNORE INTO deleted_items VALUES(?,?)", (stream, item))
        self.db.execute("DELETE FROM pending_items WHERE stream=? AND item=?", (stream, item))
        return self.db.execute("DELETE FROM records WHERE stream_id=? AND item=?", (self._stream_id(stream), item)).rowcount

    def _run_ended(self, stream: str, execution_id: str, t_end: int) -> None:
        """A run ended, with an end record or with a loss. An interval that was still open ended at t_end at the latest.

        Such an interval waits for a decision when a deletion found it open. It is in the scope of that
        deletion if the run ended after the start of the range.
        """
        self.db.execute("UPDATE runs SET ended_t=? WHERE execution_id=? AND ended_t IS NULL", (t_end, execution_id))
        for item, t_from in self.db.execute(
                "SELECT item, t_from FROM pending_items WHERE stream=? AND execution_id=?", (stream, execution_id)).fetchall():
            if t_end > t_from:
                self._remove_item(stream, item)
        self.db.execute("DELETE FROM pending_items WHERE stream=? AND execution_id=?", (stream, execution_id))

    def _deleted(self, stream, execution_id, rec) -> bool:
        """True when a stored deletion covers the run and the time of this record.

        An interval is in the scope as a whole: when one revision is in the scope, each revision is.
        """
        if rec["type"] not in DATA_TYPES:
            return False
        item = rec["body"].get("id") if rec["type"] == "interval" else None
        if item is not None:
            if self.db.execute("SELECT 1 FROM deleted_items WHERE stream=? AND item=?", (stream, item)).fetchone():
                return True
            waiting = self.db.execute("SELECT t_from FROM pending_items WHERE stream=? AND item=?", (stream, item)).fetchall()
            if waiting and rec["body"].get("status") == "closed":
                # A deletion found this interval open. Its closing revision says where it ended.
                self.db.execute("DELETE FROM pending_items WHERE stream=? AND item=?", (stream, item))
                if any(rec["body"]["t_off"] > t_from for t_from, in waiting):
                    self._remove_item(stream, item)
                    return True
        run = self.db.execute("SELECT started_host_ms FROM runs WHERE execution_id=?", (execution_id,)).fetchone()
        late_open = []
        for t_from, t_to, host_ms in self.db.execute(
                "SELECT t_from, t_to, host_ms FROM deletions WHERE stream=?", (stream,)).fetchall():
            if not run or run[0] > host_ms:
                continue                       # the run started after the deletion: it is not covered
            if self._in_scope(described_from(rec), rec["t_event"], t_from, t_to):
                if item is not None:           # remove the revisions of this interval that are in the log already
                    self._remove_item(stream, item)
                return True
            if item is not None and rec["body"].get("status") == "open" and rec["t_event"] <= t_from:
                late_open.append((t_from, t_to))
        for t_from, t_to in late_open:         # an interval that started before a deleted range: its end decides
            self.db.execute("INSERT INTO pending_items VALUES(?,?,?,?,?)", (stream, item, execution_id, t_from, t_to))
        return False

    def high_event_time(self, stream: str) -> int | None:
        st = self._state(stream)
        return st["high_event"] if st else None

    # ---- commit ----

    def commit(self, batch: dict, now_ms: int) -> int:
        """Commit one batch in one transaction. Returns the last committed sequence number of the run."""
        if self.fail_commits:
            raise OSError("no space left on device")
        stream = batch["stream"]
        with self._tx():
            st = self._state(stream)
            if st is None or st["start_id"] != batch["start_id"]:
                # A run with no committed record leaves no trace, so it gets no loss record.
                if st is not None and not st["run_ended"] and st["last_seq"] > 0:
                    already = self.db.execute("SELECT 1 FROM losses WHERE start_id=?", (st["start_id"],)).fetchone()
                    if not already:
                        pending = batch.get("pending_loss")
                        marks = [m for m in (st["low_mark"], pending["low_mark"] if pending and
                                             pending["start_id"] == st["start_id"] else None) if m is not None]
                        low = min(marks) if marks else (st["high_event"] or batch["run_start_t"])
                        loss = make_record(
                            "loss", producer_id=self.producer_id, stream=stream, execution_id=st["execution_id"],
                            t_event=batch["run_start_t"], describes_from=low,
                            body={"start_id": st["start_id"], "first_missing_seq": st["last_seq"] + 1,
                                  "last_missing_seq": None, "low_mark": low, "new_run_start": batch["run_start_t"]})
                        self._insert(loss, now_ms)   # before each record of the new run
                        self.db.execute("INSERT INTO losses VALUES(?)", (st["start_id"],))
                        # The run ended at its last committed record, as far as the log can tell.
                        self._run_ended(stream, st["execution_id"],
                                        st["high_event"] if st["high_event"] is not None else batch["run_start_t"])
                self.db.execute("INSERT OR IGNORE INTO runs(execution_id, stream, start_id, started_host_ms) VALUES(?,?,?,?)",
                                (batch["execution_id"], stream, batch["start_id"], batch["run_start_host_ms"]))
                keep = st or {}
                self.db.execute(
                    "INSERT INTO stream_state(stream, start_id, execution_id, last_seq, low_mark, high_event, run_ended,"
                    " last_run_end_t, removed_through, removed_from_t, removed_to_t) VALUES(?,?,?,?,?,?,?,?,?,?,?)"
                    " ON CONFLICT(stream) DO UPDATE SET start_id=excluded.start_id, execution_id=excluded.execution_id,"
                    " last_seq=0, low_mark=excluded.low_mark, run_ended=0",
                    (stream, batch["start_id"], batch["execution_id"], 0, batch["low_mark"], keep.get("high_event"),
                     0, keep.get("last_run_end_t"), keep.get("removed_through"), keep.get("removed_from_t"),
                     keep.get("removed_to_t")))
                st = self._state(stream)
            last, high, ended, end_t = st["last_seq"], st["high_event"], st["run_ended"], st["last_run_end_t"]
            for seq, rec in batch["records"]:
                if seq <= last:
                    continue                      # a repeat after a lost confirmation: write nothing
                if seq != last + 1:
                    raise ProtocolError(f"sequence gap inside a run: {last} then {seq}")
                last = seq
                # The high mark is the time of the last record that api accepted. A record that a deletion
                # drops also shows that the run reached its time.
                high = rec["t_event"] if high is None else max(high, rec["t_event"])
                if self._deleted(stream, batch["execution_id"], rec):
                    continue                      # a covered run cannot write into a deleted range
                self._insert(rec, now_ms)
                if rec["type"] == "run" and rec["body"].get("event") == "end":
                    ended, end_t = 1, rec["t_event"]
                    self._run_ended(stream, batch["execution_id"], rec["t_event"])
            self.db.execute("UPDATE stream_state SET last_seq=?, low_mark=?, high_event=?, run_ended=?, last_run_end_t=?"
                            " WHERE stream=?", (last, batch["low_mark"], high, ended, end_t, stream))
        return last

    def fail_file_run(self, stream: str, t_processed_end: int, now_ms: int) -> None:
        """`engine` stopped during a file run: the loss covers the low mark to the end of the processed range."""
        with self._tx():
            st = self._state(stream)
            if st is None or st["run_ended"]:
                return
            if self.db.execute("SELECT 1 FROM losses WHERE start_id=?", (st["start_id"],)).fetchone():
                return
            low = st["low_mark"] if st["low_mark"] is not None else t_processed_end
            self._insert(make_record(
                "loss", producer_id=self.producer_id, stream=stream, execution_id=st["execution_id"],
                t_event=t_processed_end, describes_from=low,
                body={"start_id": st["start_id"], "first_missing_seq": st["last_seq"] + 1, "last_missing_seq": None,
                      "low_mark": low, "new_run_start": None, "job_state": "failed"}), now_ms)
            self.db.execute("INSERT INTO losses VALUES(?)", (st["start_id"],))
            self._run_ended(stream, st["execution_id"], t_processed_end)
            self.db.execute("UPDATE stream_state SET run_ended=1, last_run_end_t=? WHERE stream=?",
                            (t_processed_end, stream))

    # ---- read ----

    def read(self, stream: str, after: int, now_ms: int, limit: int = 1000) -> dict:
        st, sid = self._state(stream), self._stream_id(stream)
        # Two queries: SQLite answers one min() or one max() from the index, and it scans the index for both in one query.
        bounds = (self.db.execute("SELECT min(log_pos) FROM records WHERE stream_id=?", (sid,)).fetchone()[0],
                  self.db.execute("SELECT max(log_pos) FROM records WHERE stream_id=?", (sid,)).fetchone()[0])
        if st and st["removed_through"] is not None and after < st["removed_through"]:
            oldest = bounds[0]
            cp = None
            if oldest is not None:
                row = self.db.execute(
                    "SELECT min(log_pos) FROM records WHERE stream_id=? AND checkpoint=1 AND type='run' AND log_pos>=?",
                    (sid, oldest)).fetchone()
                cp = row[0] - 1 if row and row[0] is not None else None
            state = None
            if cp is None:
                # With no end record, the end time of the last run is the time of its last committed record.
                end_t = st["last_run_end_t"] if st["run_ended"] else st["high_event"]
                state = {"run_ended": bool(st["run_ended"]), "last_run_end_t": end_t, "newest_pos": bounds[1]}
            raise Expired(oldest, st["removed_from_t"], st["removed_to_t"], cp, state)
        rows = self.db.execute(self._SELECT + "WHERE r.stream_id=? AND r.log_pos>? ORDER BY r.log_pos LIMIT ?",
                               (sid, after, limit)).fetchall()
        # The commit time never decreases with the position, so the first row by commit time has the lowest position.
        row = self.db.execute("SELECT log_pos FROM records WHERE stream_id=? AND commit_ms>=? ORDER BY commit_ms, log_pos LIMIT 1",
                              (sid, now_ms - GUARANTEED_MS)).fetchone()
        guaranteed = row[0] if row else None
        return {"records": [self._record(r) for r in rows], "oldest_guaranteed": guaranteed, "newest": bounds[1]}

    # ---- retention ----

    def cleanup(self, now_ms: int) -> int:
        """Remove the records that were committed more than 25 hours ago. Runs for each stream, also a stopped one."""
        removed = 0
        with self._tx():
            for sid, stream in self.db.execute("SELECT id, name FROM streams").fetchall():
                row = self.db.execute(
                    "SELECT max(log_pos), min(coalesce(describes_from, t_event)), max(t_event), count(*) FROM records"
                    " WHERE stream_id=? AND commit_ms<?", (sid, now_ms - KEPT_MS)).fetchone()
                if not row[3]:
                    continue
                st = self._ensure_state(stream)
                lo = row[1] if st["removed_from_t"] is None else min(st["removed_from_t"], row[1])
                self.db.execute("DELETE FROM records WHERE stream_id=? AND commit_ms<?", (sid, now_ms - KEPT_MS))
                hi = row[2] if st["removed_to_t"] is None else max(st["removed_to_t"], row[2])
                self.db.execute("UPDATE stream_state SET removed_through=?, removed_from_t=?, removed_to_t=? WHERE stream=?",
                                (row[0], lo, hi, stream))
                removed += row[3]
            if removed:
                self.db.execute("DELETE FROM envelopes WHERE NOT EXISTS (SELECT 1 FROM records WHERE records.env = envelopes.id)")
                self._env_cache.clear()
        return removed

    # ---- deletion ----

    def delete_range(self, stream: str, t_from: int, t_to: int, operation_id: str, now_ms: int) -> dict:
        """Delete the records of the covered runs that describe a time in [t_from, t_to).

        A run is covered when its start time is at or before the time of the deletion.
        A second call with the same operation ID changes nothing and returns the same answer.
        """
        done = self.db.execute("SELECT stream, t_from, t_to, result FROM deletions WHERE operation_id=?",
                               (operation_id,)).fetchone()
        if done:
            if done[:3] != (stream, t_from, t_to):
                # The stored answer belongs to a different deletion. To return it would report a deletion
                # that did not occur.
                raise OperationConflict(f"operation ID {operation_id!r} was used for {done[0]!r}, {done[1]} to {done[2]}")
            return json.loads(done[3])
        with self._tx():
            sid = self._stream_id(stream, create=True)
            st = self._ensure_state(stream)
            covered = ("env IN (SELECT e.id FROM envelopes e JOIN runs ON runs.execution_id = e.execution_id"
                       " WHERE runs.stream=:stream AND runs.started_host_ms<=:now)")
            args = {"sid": sid, "t_from": t_from, "t_to": t_to, "stream": stream, "now": now_ms}
            # An interval is in the scope as a whole. First: each interval with a revision in the scope.
            items = {r[0] for r in self.db.execute(
                f"SELECT DISTINCT item FROM records WHERE stream_id=:sid AND item IS NOT NULL AND {self._SCOPE_SQL} AND {covered}",
                args)}
            # Second: each interval that started before the range and whose last revision in the log is `open`.
            # If its run ended, the interval ended with the run. If its run is the current run, the log cannot
            # tell: the closing revision can be on its way. The interval then waits for that revision.
            n = 0
            for item, execution_id in self.db.execute(
                    "SELECT r.item, e.execution_id FROM records r JOIN envelopes e ON e.id = r.env"
                    " WHERE r.stream_id=:sid AND r.item IS NOT NULL AND r.t_event <= :t_from"
                    " AND r.log_pos = (SELECT max(x.log_pos) FROM records x WHERE x.stream_id = r.stream_id AND x.item = r.item)"
                    f" AND json_extract(r.body, '$.status') = 'open' AND r.{covered}", args).fetchall():
                ended_t = self.db.execute("SELECT ended_t FROM runs WHERE execution_id=?", (execution_id,)).fetchone()[0]
                if ended_t is None:
                    self.db.execute("INSERT INTO pending_items VALUES(?,?,?,?,?)", (stream, item, execution_id, t_from, t_to))
                elif ended_t > t_from:
                    items.add(item)
            for item in items:
                n += self._remove_item(stream, item)
            types = ",".join(f"'{t}'" for t in DATA_TYPES)
            n += self.db.execute(
                f"DELETE FROM records WHERE stream_id=:sid AND type IN ({types}) AND {self._SCOPE_SQL} AND {covered}",
                args).rowcount
            self._insert(make_record(
                "deletion", producer_id=self.producer_id, stream=stream,
                execution_id=st["execution_id"] or "none", t_event=t_to, describes_from=t_from,
                body={"operation_id": operation_id, "t_from": t_from, "t_to": t_to, "host_ms": now_ms}), now_ms)
            result = {"operation_id": operation_id, "records_removed": n, "host_ms": now_ms}
            self.db.execute("INSERT INTO deletions VALUES(?,?,?,?,?,?)",
                            (operation_id, stream, t_from, t_to, now_ms, json.dumps(result)))
        return result
