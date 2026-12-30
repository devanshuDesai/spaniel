"""Journal and records log: stops, losses, retention, and deletions.

The tests use one process. A stop of `engine` is a new Journal object. A stop of
`api` is a commit with no confirmation.
"""
import itertools
import time

import pytest

from vqcore.journal import Journal, JournalFull, checkpoint_records
from vqcore.records import make_record
from vqcore.recordslog import Expired, ProtocolError, RecordsLog

H = 3_600_000


def ids(prefix="id"):
    c = itertools.count(1)
    return lambda: f"{prefix}{next(c)}"


def rec(journal, t, rtype="observation", describes_from=None, body=None):
    return make_record(rtype, producer_id="p", stream="cam", execution_id=journal.execution_id, t_event=t,
                       describes_from=describes_from, body=body or {})


def pump(journal, log, now_ms, low=None, confirm=True):
    b = journal.batch(low)
    last = log.commit(b, now_ms)
    if confirm:
        journal.confirm(b["start_id"], last)
    return last


def rows(log):
    return [r for r in log.read("cam", 0, now_ms=0, limit=100_000)["records"]]


def test_record_gets_a_position_at_the_commit():
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(1000, host_ms=1000)
    j.append(rec(j, 1000), 0)
    j.append(rec(j, 1200), 0)
    assert rows(log) == []                                     # a reader sees a record only after its commit
    assert pump(j, log, now_ms=5000) == 2
    got = rows(log)
    assert [r["log_pos"] for r in got] == [1, 2] and [r["t_event"] for r in got] == [1000, 1200]
    assert len(j) == 0


def test_lost_confirmation_writes_nothing_twice():
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(1000, 1000)
    for t in (1000, 1200, 1400):
        j.append(rec(j, t), 0)
    assert pump(j, log, 5000, confirm=False) == 3              # api stops before it confirms
    j.append(rec(j, 1600), 0)
    assert pump(j, log, 6000) == 4                             # engine sends the 3 records again, with 1 new record
    assert [r["t_event"] for r in rows(log)] == [1000, 1200, 1400, 1600]


def test_sequence_gap_inside_a_run_is_refused():
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(1000, 1000)
    j.append(rec(j, 1000), 0)
    b = j.batch(None)
    b["records"] = [(2, b["records"][0][1])]
    with pytest.raises(ProtocolError):
        log.commit(b, 5000)
    assert rows(log) == []                                     # the transaction wrote nothing


def test_full_journal_ends_the_run_with_one_loss_record():
    j, log = Journal("cam", ids()), RecordsLog()
    run1 = j.start_run(1000, 1000)
    j.append(rec(j, 1000), mono_ms=0)
    pump(j, log, 2000, low=1000)
    j.append(rec(j, 3000, "interval", describes_from=1500), mono_ms=2000)
    assert not j.is_full(mono_ms=61_999)
    assert j.is_full(mono_ms=62_000)                           # the oldest record is 60 seconds old
    run2 = j.overflow(t_event=63_000, host_ms=63_000, external_low_mark=2500)
    assert run2 != run1 and len(j) == 0
    j.append(rec(j, 63_000, "run", body={"event": "start"}), mono_ms=62_000)
    j.append(rec(j, 63_200), mono_ms=62_200)
    pump(j, log, 70_000, low=63_000)
    got = rows(log)
    assert [(r["type"], r["execution_id"]) for r in got] == [
        ("observation", run1), ("loss", run1), ("run", run2), ("observation", run2)]
    loss = got[1]
    assert loss["body"]["first_missing_seq"] == 2              # sequence number 1 is committed
    assert loss["body"]["new_run_start"] == 63_000
    assert loss["body"]["low_mark"] == 1000                    # the stored low mark of the old run
    assert loss["describes_from"] == 1000 and loss["t_event"] == 63_000
    assert j.pending_loss is None


def test_two_overflows_give_one_loss_record_and_no_trace_of_the_middle_run():
    j, log = Journal("cam", ids()), RecordsLog()
    run1 = j.start_run(1000, 1000)
    j.append(rec(j, 1000), 0)
    pump(j, log, 2000, low=1000)
    j.append(rec(j, 5000), 3000)
    run2 = j.overflow(64_000, 64_000, external_low_mark=4000)
    first = dict(j.pending_loss)
    j.append(rec(j, 64_000), 64_000)
    run3 = j.overflow(125_000, 125_000, external_low_mark=64_000)
    assert j.pending_loss == first                             # the facts of the first loss stay
    assert first["start_id"] != j.start_id and first["first_missing_seq"] == 2 and first["low_mark"] == 4000
    j.append(rec(j, 125_000), 125_000)
    pump(j, log, 130_000, low=125_000)
    got = rows(log)
    assert [(r["type"], r["execution_id"]) for r in got] == [("observation", run1), ("loss", run1), ("observation", run3)]
    assert run2 not in {r["execution_id"] for r in got}
    assert log.db.execute("SELECT count(*) FROM runs WHERE execution_id=?", (run2,)).fetchone()[0] == 0


def test_engine_stop_with_a_pending_loss_and_an_open_interval():
    """Api writes the loss record from its stored values."""
    log = RecordsLog()
    j = Journal("cam", ids("a"))
    run1 = j.start_run(1000, 1000)
    j.append(rec(j, 9000), 0)
    pump(j, log, 9500, low=5000)                               # an interval is open since 5000
    j.append(rec(j, 9500), 0)                                  # not confirmed
    del j                                                      # engine stops
    j2 = Journal("cam", ids("b"))
    run2 = j2.start_run(20_000, 20_000)
    j2.append(rec(j2, 20_000, "run", body={"event": "start"}), 0)
    pump(j2, log, 21_000, low=20_000)
    got = rows(log)
    assert [(r["type"], r["execution_id"]) for r in got] == [("observation", run1), ("loss", run1), ("run", run2)]
    assert got[1]["body"]["low_mark"] == 5000 and got[1]["describes_from"] == 5000
    assert got[1]["body"]["first_missing_seq"] == 2


def test_full_disk():
    """The first commit after it is the loss record."""
    j, log = Journal("cam", ids()), RecordsLog()
    run1 = j.start_run(1000, 1000)
    j.append(rec(j, 1000), 0)
    pump(j, log, 2000, low=1000)
    log.fail_commits = True
    j.append(rec(j, 3000), 3000)
    with pytest.raises(OSError):
        pump(j, log, 4000, low=1000)
    assert len(j) == 1                                         # engine keeps the record
    assert j.is_full(63_000)
    run2 = j.overflow(64_000, 64_000, external_low_mark=1000)
    j.append(rec(j, 64_000), 64_000)
    log.fail_commits = False
    pump(j, log, 65_000, low=64_000)
    got = rows(log)
    assert [(r["type"], r["execution_id"]) for r in got] == [("observation", run1), ("loss", run1), ("observation", run2)]
    assert got[1]["log_pos"] < got[2]["log_pos"]


def test_normal_end_of_a_run_gives_no_loss_record():
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(1000, 1000)
    j.append(rec(j, 1000), 0)
    j.append(rec(j, 2000, "run", body={"event": "end"}), 0)
    pump(j, log, 3000, low=2000)
    j.start_run(10_000, 10_000)
    j.append(rec(j, 10_000, "run", body={"event": "start"}), 0)
    pump(j, log, 11_000, low=10_000)
    assert [r["type"] for r in rows(log)] == ["observation", "run", "run"]


def test_file_run_drops_no_record():
    """A full journal pauses a file run, and a stop of engine fails the job."""
    j, log = Journal("clip", ids(), kind="file"), RecordsLog()
    run1 = j.start_run(0, host_ms=1000)
    j.append(make_record("observation", producer_id="p", stream="clip", execution_id=run1, t_event=500), 0)
    log.commit(j.batch(0), 2000)
    j.append(make_record("observation", producer_id="p", stream="clip", execution_id=run1, t_event=900), 0)
    assert j.is_full(60_000)                                   # the caller pauses the run
    with pytest.raises(JournalFull):
        j.overflow(900, 61_000, 0)
    assert len(j) == 2                                         # nothing is dropped
    log.fail_file_run("clip", t_processed_end=30_000, now_ms=70_000)
    log.fail_file_run("clip", t_processed_end=30_000, now_ms=70_001)       # a second call changes nothing
    got = log.read("clip", 0, now_ms=70_000)["records"]
    assert [r["type"] for r in got] == ["observation", "loss"]
    assert got[1]["describes_from"] == 0 and got[1]["t_event"] == 30_000 and got[1]["body"]["job_state"] == "failed"


def test_stop_in_place_of_loss():
    j = Journal("cam", ids(), on_persist_failure="stop")
    j.start_run(0, 0)
    j.append(rec(j, 0), 0)
    with pytest.raises(JournalFull):
        j.overflow(61_000, 61_000, 0)


def test_low_mark_includes_the_records_in_the_journal():
    j = Journal("cam", ids())
    j.start_run(0, 0)
    assert j.low_mark(None) is None
    j.append(rec(j, 9000, "interval", describes_from=4000), 0)
    assert j.low_mark(8000) == 4000 and j.low_mark(3000) == 3000


def test_checkpoint_group_stays_in_one_batch():
    j, log = Journal("cam", ids()), RecordsLog()
    run = j.start_run(0, 0)
    j.append(rec(j, 100), 0)
    group = checkpoint_records(producer_id="p", stream="cam", execution_id=run, t_event=H, run_body={"kind": "live"},
                               config_body={}, questions=[{"q": i} for i in range(3)],
                               open_intervals=[{"id": "i1", "t_on": 500}])
    assert len(group) == 6 and group[0]["body"]["group"] == 6
    j.append_group(group, 0)
    j.append(rec(j, H + 100), 0)
    b = j.batch(None, max_records=3)
    assert [s for s, _ in b["records"]] == [1, 2, 3, 4, 5, 6, 7]           # the batch grows to the end of the group
    assert b["low_mark"] == 100
    log.commit(b, 1000)
    assert sum(1 for r in rows(log) if r.get("checkpoint")) == 6


# ---- retention and the read endpoint ----

def filled_log(with_checkpoint=True, end_run=False):
    j, log = Journal("cam", ids()), RecordsLog()
    run = j.start_run(0, 0)
    for t in range(0, 1000, 200):
        j.append(rec(j, t), 0)
    pump(j, log, now_ms=1000, low=0)                           # positions 1 to 5, committed at 1000
    if with_checkpoint:
        j.append(rec(j, 20 * H - 10, "stats", describes_from=20 * H - 60_000), 0)
        j.append_group(checkpoint_records(producer_id="p", stream="cam", execution_id=run, t_event=20 * H,
                                          run_body={"kind": "live"}, config_body={}, questions=[{"q": 1}],
                                          open_intervals=[]), 0)
    j.append(rec(j, 20 * H + 200), 0)
    if end_run:
        j.append(rec(j, 20 * H + 400, "run", body={"event": "end"}), 0)
    pump(j, log, now_ms=20 * H + 1000, low=20 * H)
    return j, log


def test_read_gives_the_oldest_guaranteed_and_the_newest_position():
    _, log = filled_log()
    r = log.read("cam", 0, now_ms=20 * H + 2000, limit=3)
    assert [x["log_pos"] for x in r["records"]] == [1, 2, 3]
    assert (r["oldest_guaranteed"], r["newest"]) == (1, 10)
    r = log.read("cam", 0, now_ms=24 * H + 1001)
    assert r["oldest_guaranteed"] == 6 and len(r["records"]) == 10         # still served, no longer guaranteed


def test_cleanup_by_the_host_clock_also_for_a_stopped_stream():
    _, log = filled_log()
    assert log.cleanup(now_ms=25 * H + 1000) == 0              # exactly 25 hours: still there
    assert log.cleanup(now_ms=25 * H + 1001) == 5
    assert log.cleanup(now_ms=25 * H + 1002) == 0


def test_expired_position_continues_at_the_first_checkpoint():
    """Status 410 with the oldest position, the lost time range, and the first checkpoint."""
    _, log = filled_log()
    log.cleanup(now_ms=25 * H + 1001)
    with pytest.raises(Expired) as e:
        log.read("cam", after=2, now_ms=25 * H + 2000)
    x = e.value
    assert (x.oldest_pos, x.lost_from, x.lost_to) == (6, 0, 800)
    assert x.checkpoint_pos == 6 and x.stream_state is None
    got = log.read("cam", after=x.checkpoint_pos, now_ms=25 * H + 2000)["records"]
    assert got[0]["checkpoint"] is True and got[0]["type"] == "run" and got[0]["body"]["event"] == "checkpoint"
    assert [r["type"] for r in got] == ["run", "config", "question", "observation"]
    assert len(log.read("cam", after=5, now_ms=25 * H + 2000)["records"]) == 5   # a reader that had all of them


def test_expired_position_with_no_checkpoint():
    """The answer says that no checkpoint exists, and it gives the end time of the last run."""
    _, log = filled_log(with_checkpoint=False, end_run=True)
    log.cleanup(now_ms=25 * H + 1001)
    with pytest.raises(Expired) as e:
        log.read("cam", after=0, now_ms=25 * H + 2000)
    x = e.value
    assert x.checkpoint_pos is None
    assert x.stream_state == {"run_ended": True, "last_run_end_t": 20 * H + 400, "newest_pos": 7}


def test_reader_at_the_oldest_guaranteed_position_gets_each_record():
    """The endpoint serves 2,000 records each second or more."""
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(0, 0)
    n = 20_000
    for i in range(n):
        j.append(rec(j, i * 20, body={"slot": i, "stable": True, "raw_p": 0.93}), 0)
        if len(j) == 1000:
            pump(j, log, now_ms=i * 20, low=i * 20)
    start = log.read("cam", 0, now_ms=n * 20)["oldest_guaranteed"]
    pos, got, t0 = start - 1, 0, time.perf_counter()
    while True:
        page = log.read("cam", pos, now_ms=n * 20, limit=1000)["records"]
        if not page:
            break
        assert page[0]["log_pos"] == pos + 1                   # no position is missing
        pos, got = page[-1]["log_pos"], got + len(page)
    rate = got / (time.perf_counter() - t0)
    assert got == n and rate > 2000


# ---- deletion ----

def test_deletion_removes_the_data_of_covered_runs_and_writes_its_record():
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(0, host_ms=1000)
    j.append(rec(j, 0, "run", body={"event": "start"}), 0)
    for t in (5000, 15_000, 25_000):
        j.append(rec(j, t), 0)
    j.append(rec(j, 30_000, "interval", describes_from=12_000), 0)         # an interval across the range
    pump(j, log, 40_000, low=0)
    r1 = log.delete_range("cam", 10_000, 20_000, "op1", now_ms=50_000)
    assert r1 == {"operation_id": "op1", "records_removed": 2, "host_ms": 50_000}
    got = rows(log)
    assert [(r["log_pos"], r["type"], r["t_event"]) for r in got] == [
        (1, "run", 0), (2, "observation", 5000), (4, "observation", 25_000), (6, "deletion", 20_000)]
    assert got[-1]["body"] == {"operation_id": "op1", "t_from": 10_000, "t_to": 20_000, "host_ms": 50_000}


def test_reader_behind_a_deletion_finds_the_reason():
    """Positions with no record, and the deletion record gives the reason."""
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(0, 1000)
    for t in (5000, 15_000, 16_000, 25_000):
        j.append(rec(j, t), 0)
    pump(j, log, 40_000, low=0)
    cursor = 1                                                 # the reader has position 1
    log.delete_range("cam", 10_000, 20_000, "op1", now_ms=50_000)
    got = log.read("cam", cursor, now_ms=50_000)["records"]
    assert [r["log_pos"] for r in got] == [4, 5]               # positions 2 and 3 have no record
    assert got[-1]["type"] == "deletion" and got[-1]["describes_from"] == 10_000


def test_run_that_started_before_the_deletion_and_commits_after_it():
    """The run is covered by its start time."""
    log = RecordsLog()
    j = Journal("cam", ids())
    j.start_run(0, host_ms=1000)                               # started before the deletion, nothing committed
    j.append(rec(j, 0, "run", body={"event": "start"}), 0)
    j.append(rec(j, 15_000), 0)
    j.append(rec(j, 25_000), 0)
    log.delete_range("cam", 10_000, 20_000, "op1", now_ms=50_000)
    assert pump(j, log, 60_000, low=0) == 3                    # the sequence numbers still advance
    assert [(r["type"], r["t_event"]) for r in rows(log)] == [("deletion", 20_000), ("run", 0), ("observation", 25_000)]


def test_second_call_with_the_same_operation_id_changes_nothing():
    """The evidence of a newer run stays."""
    log = RecordsLog()
    j = Journal("cam", ids("a"))
    j.start_run(0, host_ms=1000)
    j.append(rec(j, 15_000), 0)
    j.append(rec(j, 30_000, "run", body={"event": "end"}), 0)
    pump(j, log, 40_000, low=0)
    r1 = log.delete_range("cam", 10_000, 20_000, "op1", now_ms=50_000)
    j2 = Journal("cam", ids("b"))
    j2.start_run(60_000, host_ms=60_000)                       # a newer run measures the same time again
    j2.append(rec(j2, 15_500), 0)
    pump(j2, log, 61_000, low=15_500)
    before = rows(log)
    assert log.delete_range("cam", 10_000, 20_000, "op1", now_ms=70_000) == r1
    assert rows(log) == before
    assert [(r["type"], r["t_event"]) for r in before] == [("run", 30_000), ("deletion", 20_000), ("observation", 15_500)]


# ---- stored form ----

def test_read_returns_the_record_that_was_committed():
    j, log = Journal("cam", ids()), RecordsLog()
    run = j.start_run(0, 0)
    sent = [
        make_record("observation", producer_id="p", stream="cam", execution_id=run, t_event=1000, question="q1",
                    question_version=2, config_version="c" * 32, body={"slot": 1, "stable": True, "raw_p": 0.93}),
        make_record("interval", producer_id="p", stream="cam", execution_id=run, t_event=2000, question="q1",
                    question_version=2, config_version="c" * 32, describes_from=500, time_source="camera",
                    time_uncertainty_ms=1000, body={"n": 1, "rev": 2}),
        make_record("run", producer_id="p", stream="cam", execution_id=run, t_event=3000, checkpoint=True,
                    body={"event": "checkpoint"}),
    ]
    for r in sent:
        j.append(r, 0)
    pump(j, log, 5000)
    got = rows(log)
    assert [{k: v for k, v in r.items() if k != "log_pos"} for r in got] == sent
    assert [list(r)[1:] for r in got] == [list(r) for r in sent]              # the same field sequence
    assert log.db.execute("SELECT count(*) FROM envelopes").fetchone()[0] == 3


def test_largest_record_of_each_type_fits_the_limits():
    """With names of 32 characters and IDs of 32 characters, each record fits the body limit and the JSON limit."""
    import json

    from vqcore.records import MAX_BODY_BYTES, MAX_RECORD_BYTES
    T, ID, name = 1_700_000_000_000, "f" * 32, "x" * 32
    bodies = {
        "observation": {"slot": 1_700_000_000, "stable_state": "unknown", "stable": name, "raw": name, "raw_p": 0.123456,
                        "source": "readout_window", "t_evidence": T, "reason": "no_stable_answer", "stable_censored": False,
                        "raw_censored": False, "count_detector": 10, "count_tracker": 10, "count_conflict": False},
        "event": {"event": "answer.changed", "old": name, "new": name, "t_onset": T, "cause": "votes"},
        "interval": {"id": f"{ID}:{name}:1000000", "rev": 3, "status": "closed", "value": name, "t_on": T, "t_onset": T,
                     "t_off": T, "end_cause": "became_unknown"},
        "stats": {"t_start": T, "t_end": T, "scheduled_ms": 60000, "known_ms": 60000, "unknown_ms": 60000,
                  "positive_ms": 60000, "value_ms_sum": 600000, "inference_frames": 300, "p_hist": [300] * 10,
                  "brightness_mean": 0.123, "blur_mean": 0.123, "scene_distance": 0.123},
        "gap": {"kind": "measurement", "t_start": T, "t_end": T, "reason": "clock_step_back"},
        "loss": {"start_id": ID, "first_missing_seq": 10**9, "last_missing_seq": None, "low_mark": T, "new_run_start": T},
        "deletion": {"operation_id": ID, "t_from": T, "t_to": T, "host_ms": T},
    }
    for rtype, body in bodies.items():
        r = make_record(rtype, producer_id=ID, stream=name, execution_id=ID, t_event=T, time_source="ingest",
                        time_uncertainty_ms=10_000, question=name, question_version=99, config_version=ID,
                        describes_from=T, body=body)
        assert len(json.dumps(body, separators=(",", ":"))) <= MAX_BODY_BYTES, rtype
        assert len(json.dumps(r, separators=(",", ":"))) <= MAX_RECORD_BYTES, rtype
