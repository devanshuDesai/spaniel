"""Fault cases of the records: a full disk, a full journal, a change of run, clock steps, and deletions. Each test had a defect as its cause."""
import itertools
import sqlite3

import pytest

from vqcore.answer_state import Debounce
from vqcore.intervals import IntervalStore, IntervalTracker
from vqcore.journal import Journal
from vqcore.recorder import QuestionSpec, StreamRecorder
from vqcore.records import make_record
from vqcore.recordslog import RecordsLog
from vqcore.timemodel import LiveTimeModel

H = 3_600_000
T0 = 1_700_000_000_000 - 1_700_000_000_000 % H + 60_000      # one minute after a full UTC hour
SYSTEM = {"model": "m@1", "fps": 5}


def ids(prefix="id"):
    c = itertools.count(1)
    return lambda: f"{prefix}{next(c)}"


def rec_of(journal, t, rtype="observation", describes_from=None, body=None, **kw):
    return make_record(rtype, producer_id="p", stream="cam", execution_id=journal.execution_id, t_event=t,
                       describes_from=describes_from, body=body or {}, **kw)


def pump(journal, log, now_ms, low=None):
    """One exchange between engine and api: a batch, its commit, and its confirmation."""
    b = journal.batch(low)
    last = log.commit(b, now_ms)
    journal.confirm(b["start_id"], last)
    return last


def rows(log, stream="cam"):
    return log.read(stream, 0, now_ms=0, limit=1_000_000)["records"]


def drain(journal):
    b = journal.batch(None, max_records=10**9)
    if b["records"]:
        journal.confirm(b["start_id"], b["records"][-1][0])
    return [r for _, r in b["records"]]


def recorder(questions=None, **kw):
    j = Journal("cam", ids())
    return StreamRecorder("cam", "prod", j, SYSTEM, questions or [QuestionSpec("person", "yes_no")], **kw), j


def yes(t):
    return {"person": (True, True, 0.9)}


# ---------------------------------------------------------------------------------------------
# 1. recordslog.py: a commit that fails in the middle leaves envelope IDs in the cache
# ---------------------------------------------------------------------------------------------

def test_commit_after_a_full_disk_keeps_each_record_readable():
    """The disk is full during a commit, and engine sends the batch again.

    Each record that api confirms must be readable. The limit of the page count makes SQLite
    answer "database or disk is full" in the middle of the transaction, as a full disk does.
    """
    log = RecordsLog()
    j = Journal("cam", ids())
    j.start_run(0, 0)
    for t in range(0, 1000, 200):
        j.append(rec_of(j, t, question="q1", question_version=1, config_version="c1"), 0)
    assert pump(j, log, 1000, low=0) == 5
    pages = log.db.execute("PRAGMA page_count").fetchone()[0]
    log.db.execute(f"PRAGMA max_page_count={pages}")           # the disk is full
    for t in range(1000, 61_000, 200):                         # the configuration changed: a new envelope
        j.append(rec_of(j, t, question="q1", question_version=1, config_version="c2", body={"pad": "x" * 300}), 0)
    with pytest.raises(sqlite3.Error):
        pump(j, log, 2000, low=0)
    assert len(j) == 300                                       # engine keeps the records
    log.db.execute("PRAGMA max_page_count=1073741823")         # the disk has space again
    assert pump(j, log, 3000, low=0) == 305 and len(j) == 0    # api confirms each record
    got = rows(log)
    assert len(got) == 305
    assert {r["config_version"] for r in got[5:]} == {"c2"}


def test_commit_after_a_refused_batch_keeps_the_envelope_of_each_record():
    """The same defect with a second trigger: api refuses a batch (sequence gap), and engine sends a correct batch.

    The current code returns the record of question `qa` with the envelope of question `qb`.
    """
    from vqcore.recordslog import ProtocolError
    log = RecordsLog()
    j = Journal("cam", ids())
    j.start_run(0, 0)
    j.append(rec_of(j, 1000, question="qa", question_version=1, config_version="c"), 0)
    j.append(rec_of(j, 1200, question="qb", question_version=1, config_version="c"), 0)
    bad = j.batch(0)
    bad["records"] = [bad["records"][0], (3, bad["records"][1][1])]
    with pytest.raises(ProtocolError):
        log.commit(bad, 2000)                                  # the transaction is rolled back
    assert pump(j, log, 3000, low=0) == 2
    assert [(r["t_event"], r["question"]) for r in rows(log)] == [(1000, "qa"), (1200, "qb")]


# ---------------------------------------------------------------------------------------------
# 2. recorder.py: a new run starts with an answer state that no rule moved to the run start
# ---------------------------------------------------------------------------------------------

def _check_run_is_complete_from_its_start(recs, run_start):
    for r in recs:
        assert r["t_event"] >= run_start, (r["type"], r["t_event"] - run_start)
        assert r.get("describes_from", r["t_event"]) >= run_start, r["type"]
        if r["type"] == "interval" and r["body"]["t_off"] is not None:
            assert r["body"]["t_off"] >= r["body"]["t_on"], r["body"]


def test_full_journal_while_a_change_waits_for_the_hold_end():
    """A new run is complete from its start.

    The answer changes to no at 64.010 s (one frame is 10 ms late) and the votes say yes again.
    That change waits for the end of the hold time at 65.010 s. The last frame is at 65.000 s.
    The journal is full, and `service` starts a new run at 65.100 s. The new run must start
    with the answer of 65.100 s. No record of it describes a time before its start.
    """
    rec, j = recorder()
    rec.start_run(T0, T0, 0)

    def frame(ms, value):
        rec.frame(T0 + ms, ms, {"person": (value, value, 0.9)})

    for ms in range(0, 63_600, 200):
        frame(ms, True)
    for ms in (63_600, 63_800, 64_010):
        frame(ms, False)
    for ms in (64_200, 64_400, 64_600, 64_800, 65_000):
        frame(ms, True)
    assert rec.service(T0 + 65_100, T0 + 65_100, mono_ms=65_100) is True     # api did not answer for 65 seconds
    run2 = j.execution_id
    for ms in (65_200, 65_400, 65_600):
        frame(ms, True)
    new = [r for _, r in j.batch(None, max_records=10**9)["records"]]
    assert all(r["execution_id"] == run2 for r in new)
    _check_run_is_complete_from_its_start(new, T0 + 65_100)


def test_run_start_after_a_pause_does_not_use_the_old_answer_state():
    """The same defect with `end_run` and `start_run`: two run starts, 10 seconds apart."""
    rec, j = recorder()
    rec.start_run(T0, T0, 0)
    for t in range(T0, T0 + 5000, 200):
        rec.frame(t, t - T0, yes(t))
    rec.end_run(T0 + 5000, 5000)
    drain(j)
    rec.start_run(T0 + 15_000, T0 + 15_000, 15_000)
    for t in range(T0 + 15_000, T0 + 17_000, 200):
        rec.frame(t, t - T0, yes(t))
    _check_run_is_complete_from_its_start(drain(j), T0 + 15_000)


def test_gap_that_started_before_a_configuration_change_gets_its_record():
    """A gap and a configuration change occur together.

    The frames stop at 4.8 s, the system configuration changes at 6 s, and the frames return at 9 s.
    The recorder learns of a gap when it ends, so `gap` must accept a start before the change.
    """
    rec, j = recorder()
    rec.start_run(T0, T0, 0)
    for t in range(T0, T0 + 5000, 200):
        rec.frame(t, t - T0, yes(t))
    rec.set_system(T0 + 6000, 6000, {**SYSTEM, "overload_level": 1})
    rec.gap(T0 + 4800, T0 + 9000, mono_ms=9000, reason="no_frames")
    rec.frame(T0 + 9000, 9000, yes(0))
    rec.end_run(T0 + 12_000, 12_000)
    gaps = [r["body"] for r in drain(j) if r["type"] == "gap"]
    assert [(g["t_start"] - T0, g["t_end"] - T0) for g in gaps] == [(4800, 9000)]


# ---------------------------------------------------------------------------------------------
# 3. journal.py: a run start drops the records of the run that ended
# ---------------------------------------------------------------------------------------------

def test_change_of_run_keeps_the_last_records_of_the_run_that_ended():
    """Engine drops records only when the journal is full. A change of run.

    The run ends and the next run starts at once. api is healthy, and it gets the next batch
    1 second later. The log must hold the end record of the first run, and no loss record.
    """
    log = RecordsLog()
    rec, j = recorder()
    run1 = rec.start_run(T0, T0, 0)
    for t in range(T0, T0 + 5000, 200):
        rec.frame(t, t - T0, yes(t))
    b = j.batch(rec.low_mark())
    j.confirm(b["start_id"], log.commit(b, T0 + 5000))
    for t in range(T0 + 5000, T0 + 8000, 200):
        rec.frame(t, t - T0, yes(t))
    rec.end_run(T0 + 8000, 8000)
    rec.start_run(T0 + 8000, T0 + 8000, 8000)                  # the change of run
    for t in range(T0 + 8000, T0 + 9000, 200):
        rec.frame(t, t - T0, yes(t))
    for _ in range(4):                                         # api takes each batch that engine has
        b = j.batch(rec.low_mark())
        j.confirm(b["start_id"], log.commit(b, T0 + 9000))
    got = rows(log)
    assert [r["type"] for r in got if r["type"] == "loss"] == []
    ends = [r for r in got if r["type"] == "run" and r["body"]["event"] == "end"]
    assert [r["execution_id"] for r in ends] == [run1]
    closes = [r for r in got if r["type"] == "interval" and r["execution_id"] == run1 and r["body"]["status"] == "closed"]
    assert [r["body"]["end_cause"] for r in closes] == ["run_ended"]


# ---------------------------------------------------------------------------------------------
# 4. intervals.py: the store says that its history is complete after it removed rows
# ---------------------------------------------------------------------------------------------

def _play(store, question, spans, execution="run1"):
    tr = IntervalTracker(execution, question)
    for t_on, t_off in spans:
        for rev in tr.open(t_on, True, t_on):
            store.write("cam", rev, now_ms=t_on)
        if t_off is not None:
            for rev in tr.close(t_off, "value_changed"):
                store.write("cam", rev, now_ms=t_off)
    return tr


def test_retention_with_a_long_interval_still_says_that_history_is_not_complete():
    """Section "L4: interval store": after a limit removed rows, each operator result says so.

    Question `light` is yes from 0 and stays yes. Question `door` was yes from 3 s to 4 s.
    After 24 hours, the cleanup removes the row of `door`. A query for `door` over that time
    must not say that its history is complete.
    """
    s = IntervalStore(window_ms=24 * H)
    _play(s, "light", [(0, None)])
    _play(s, "door", [(3000, 4000)])
    assert s.cleanup("cam", event_now_ms=24 * H + 4001, host_now_ms=24 * H) == 1
    r = s.ever("cam", "door", 2000, 20_000)
    assert r.value is False
    assert r.history_complete is False


def test_deletion_of_a_range_inside_an_open_interval_keeps_the_time_outside_the_range():
    """Only the result for the deleted time is not complete.

    The interval is open from 1 s. A deletion covers 2 s to 3 s. The answer is still yes at 9 s.
    The store must still know the time after the range, or it must say that the history is not complete.
    """
    s = IntervalStore()
    _play(s, "q", [(1000, None)])
    s.mark_deleted("cam", 2000, 3000, now_ms=50_000)
    r = s.total_time("cam", "q", 5000, 9000)
    assert r.value == 4000 or r.history_complete is False


def test_closing_revision_after_a_deletion_does_not_bring_the_deleted_time_back():
    """A covered run cannot write into a deleted range, in each store."""
    s = IntervalStore()
    tr = _play(s, "q", [(1000, None)])
    s.mark_deleted("cam", 2000, 3000, now_ms=50_000)
    for rev in tr.close(8000, "value_changed"):                # the interval of the covered run closes later
        s.write("cam", rev, now_ms=60_000)
    assert s.total_time("cam", "q", 2000, 3000).value == 0


# ---------------------------------------------------------------------------------------------
# 5. recordslog.py: deletion
# ---------------------------------------------------------------------------------------------

def _interval(j, t, iid, rev, t_on, t_off=None):
    return rec_of(j, t, "interval", describes_from=t_on, question="q", question_version=1, config_version="c",
                  body={"id": iid, "rev": rev, "status": "open" if t_off is None else "closed", "t_on": t_on, "t_off": t_off})


def test_deletion_leaves_one_open_interval_at_most_for_a_question():
    """A reader of the log must not find two open intervals for one question.

    Interval 1 is from 5 s to 15 s, interval 2 from 15 s to 25 s, and interval 3 is open from 25 s.
    The deletion covers 10 s to 20 s. The current code removes the close of interval 1 and keeps its start.
    """
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(0, host_ms=1000)
    j.append(rec_of(j, 0, "run", body={"event": "start"}), 0)
    for r in (_interval(j, 5000, "i1", 1, 5000), _interval(j, 15_000, "i1", 2, 5000, 15_000),
              _interval(j, 15_000, "i2", 1, 15_000), _interval(j, 25_000, "i2", 2, 15_000, 25_000),
              _interval(j, 25_000, "i3", 1, 25_000)):
        j.append(r, 0)
    pump(j, log, 40_000, low=0)
    log.delete_range("cam", 10_000, 20_000, "op1", now_ms=50_000)
    status = {}
    for r in rows(log):
        if r["type"] == "interval":
            status[r["body"]["id"]] = r["body"]["status"]
    assert [i for i, s in status.items() if s == "open"] in ([], ["i3"])


def test_deletion_keeps_a_fragment_that_ends_at_the_start_of_the_range():
    """The time range is half-open. A fragment from 4 s to 10 s describes no time of [10 s, 20 s)."""
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(0, host_ms=1000)
    j.append(rec_of(j, 10_000, "stats", describes_from=4000, body={"t_start": 4000, "t_end": 10_000}), 0)
    j.append(rec_of(j, 20_000, "stats", describes_from=10_000, body={"t_start": 10_000, "t_end": 20_000}), 0)
    j.append(rec_of(j, 30_000, "stats", describes_from=20_000, body={"t_start": 20_000, "t_end": 30_000}), 0)
    pump(j, log, 40_000, low=0)
    assert log.delete_range("cam", 10_000, 20_000, "op1", now_ms=50_000)["records_removed"] == 1
    assert [r["body"]["t_start"] for r in rows(log) if r["type"] == "stats"] == [4000, 20_000]


def test_cleanup_after_a_deletion_for_a_stream_with_no_committed_record():
    """The cleanup task removes old records of each stream. It must not stop with an error."""
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(0, 0)
    j.append(rec_of(j, 0), 0)
    pump(j, log, 1000, low=0)
    log.delete_range("cam2", 0, 60_000, "op1", now_ms=2000)    # this stream has committed no record yet
    assert log.cleanup(now_ms=25 * H + 5000) == 2


# ---------------------------------------------------------------------------------------------
# 6. recorder.py: the limit for old evidence uses the inference period for each value source
# ---------------------------------------------------------------------------------------------

def test_detector_value_is_valid_for_three_detection_periods():
    """A detector result is valid for 3 detection periods.

    The stream has 5 inference frames each second. The detector gives a result each second.
    """
    d = Debounce(window_ms=3000, votes=1, ttl_ms=4000)
    with pytest.raises(ValueError):                            # the recorder needs the period of the detector
        recorder([QuestionSpec("cars", "count", debounce=d, value_source="detector")], inference_period_ms=200)
    rec, j = recorder([QuestionSpec("cars", "count", debounce=d, value_source="detector", source_period_ms=1000)],
                      inference_period_ms=200)
    rec.start_run(T0, T0, 0)
    for t in range(T0, T0 + 20_000, 200):
        rec.frame(t, t - T0, {"cars": (2, 2, None)} if (t - T0) % 1000 == 0 else {})
    obs = [r["body"] for r in drain(j) if r["type"] == "observation"]
    assert len(obs) == 20
    assert [o["reason"] for o in obs if o["reason"] == "stale_evidence"] == []


# ---------------------------------------------------------------------------------------------
# 7. timemodel.py: a backward step below the jump limit
# ---------------------------------------------------------------------------------------------

def test_small_backward_step_of_the_camera_clock_raises_the_uncertainty():
    """After a backward step, the uncertainty is the size of the step at least."""
    m = LiveTimeModel("camera", base_uncertainty_ms=50)
    m.anchor(1_000_000, 0)
    assert m.stamp(200, camera_utc_ms=1_000_200).t_event == 1_000_200
    s = m.stamp(400, camera_utc_ms=998_900)                    # the camera clock steps back 1.5 seconds
    assert s.t_event == 1_000_201                              # event time does not go backward
    assert s.uncertainty_ms >= 1500


# ---------------------------------------------------------------------------------------------
# 8. records.py and recordslog.py: the size check does not measure the stored form
# ---------------------------------------------------------------------------------------------

def test_stored_body_of_an_accepted_record_is_inside_the_limit():
    """The stored row is 512 bytes or less. Names have 32 characters at most.

    `make_record` measures the body in UTF-8. The log stores it with ASCII escapes.
    """
    from vqcore.records import MAX_STORED_ROW_BYTES
    j, log = Journal("cam", ids()), RecordsLog()
    run = j.start_run(0, 0)
    question = "\u5165\u53e3\u5927\u5385\u7684\u95e8\u662f\u5426" * 4       # 32 characters
    value = "\u95e8\u73b0\u5728\u5904\u4e8e\u6253\u5f00\u72b6" * 4          # 32 characters
    assert len(question) == 32 and len(value) == 32
    t = 1_700_000_000_000
    body = {"id": f"{'f' * 32}:{question}:1000", "rev": 2, "status": "closed", "value": value, "t_on": t, "t_onset": t,
            "t_off": t, "end_cause": "became_unknown"}
    try:
        record = make_record("interval", producer_id="p", stream="cam", execution_id=run, t_event=t, question=question,
                             question_version=1, config_version="c" * 32, describes_from=t, body=body)
    except ValueError:
        return                                                 # to refuse the record is also correct
    j.append(record, 0)
    pump(j, log, t, low=0)
    stored = log.db.execute("SELECT length(CAST(body AS BLOB)) FROM records").fetchone()[0]
    assert stored <= MAX_STORED_ROW_BYTES


# ---------------------------------------------------------------------------------------------
# 10. recorder.py: the marks for a censored count
# ---------------------------------------------------------------------------------------------

def test_readout_count_of_10_carries_the_censored_marks():
    """The value for 10 or more is the number 10 with the mark.

    Votes 7, 7, and "10 or more": the stable count is 7 with no mark, and the raw count is 10 with the mark.
    Then each vote is "10 or more": the stable count is 10 with the mark.
    """
    rec, j = recorder([QuestionSpec("cars", "count")])
    rec.start_run(T0, T0, 0)
    for i, t in enumerate(range(T0, T0 + 6000, 200)):
        n = 10 if i % 3 == 2 else 7
        rec.frame(t, t - T0, {"cars": (n, n, 0.8)})
    for t in range(T0 + 6000, T0 + 12_000, 200):
        rec.frame(t, t - T0, {"cars": (10, 10, 0.8)})
    obs = [r["body"] for r in drain(j) if r["type"] == "observation" and r["body"]["stable_state"] == "known"]
    mixed = [o for o in obs if o["stable"] == 7 and o["raw"] == 10]
    full = [o for o in obs if o["stable"] == 10]
    assert mixed and full
    assert all(not o.get("stable_censored") and o.get("raw_censored") is True for o in mixed)
    assert all(o.get("stable_censored") is True and o.get("raw_censored") is True for o in full)
