"""The journal with several runs, the way of a deletion from the recorder to the log, and random tests of the journal protocol."""
import itertools
import random

import pytest

from vqcore.intervals import IntervalStore, IntervalTracker
from vqcore.journal import Journal
from vqcore.recorder import QuestionSpec, StreamRecorder
from vqcore.records import make_record
from vqcore.recordslog import Expired, RecordsLog
from vqcore.timemodel import LiveTimeModel

H = 3_600_000
T0 = 1_700_000_000_000 - 1_700_000_000_000 % H + 60_000
SEEN = {"sequences": 0, "with_loss_record": 0, "overflows": 0, "runs_with_missing_records": 0}


def ids(prefix="id"):
    c = itertools.count(1)
    return lambda: f"{prefix}{next(c)}"


def rec(journal, t, rtype="observation", body=None, describes_from=None):
    return make_record(rtype, producer_id="p", stream="cam", execution_id=journal.execution_id, t_event=t,
                       describes_from=describes_from, body=body or {})


def rows(log):
    return log.read("cam", 0, now_ms=0, limit=10**6)["records"]


# ---- journal with several runs ----

def test_two_changes_of_run_before_api_returns_lose_nothing():
    """The journal keeps the records of each run that ended, and api gets the runs in sequence."""
    j, log = Journal("cam", ids()), RecordsLog()
    runs = []
    for k in range(3):
        runs.append(j.start_run(k * 10_000, k * 10_000))
        j.append(rec(j, k * 10_000, "run", {"event": "start"}), 0)
        j.append(rec(j, k * 10_000 + 500), 0)
        if k < 2:
            j.append(rec(j, k * 10_000 + 900, "run", {"event": "end"}), 0)
    assert len(j) == 8
    seen = []
    while len(j):
        b = j.batch(20_000)
        seen.append(b["execution_id"])
        j.confirm(b["start_id"], log.commit(b, 30_000))
    assert seen == runs                                       # one batch for each run, the oldest run first
    got = rows(log)
    assert [r["type"] for r in got] == ["run", "observation", "run"] * 2 + ["run", "observation"]
    assert [r["execution_id"] for r in got] == [runs[0]] * 3 + [runs[1]] * 3 + [runs[2]] * 2
    assert j.execution_id == runs[2]


def test_run_with_no_record_leaves_no_trace():
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(0, 0)
    empty = j.execution_id
    run = j.start_run(1000, 1000)
    j.append(rec(j, 1000), 0)
    b = j.batch(1000)
    j.confirm(b["start_id"], log.commit(b, 2000))
    assert {r["execution_id"] for r in rows(log)} == {run} and empty != run


def test_low_mark_of_a_run_that_ended_comes_from_its_records():
    j = Journal("cam", ids())
    j.start_run(0, 0)
    j.append(rec(j, 9000, "interval", describes_from=4000), 0)
    j.start_run(10_000, 10_000)
    j.append(rec(j, 10_500), 0)
    assert j.batch(external_low_mark=10_000)["low_mark"] == 4000      # the batch of the first run
    assert j.low_mark(10_000) == 10_000                                # the current run


@pytest.mark.parametrize("seed", range(150))
def test_random_protocol_sequences_lose_no_record_silently(seed):
    """Each record is in the log one time, or a loss record names its run."""
    rng = random.Random(seed)
    log = RecordsLog()
    j = Journal("cam", ids("a"))
    appended, order, ended = {}, [], set()       # run -> the numbers of its records, the runs in sequence
    mono, t, engine = 0, 0, 0

    def start():
        nonlocal t
        t += 1
        run = j.start_run(t, t)
        appended[run] = []
        order.append(run)

    def add(rtype="observation", body=None):
        nonlocal t
        t += 1
        n = len(appended[j.execution_id]) + 1
        j.append(rec(j, t, rtype, {**(body or {}), "n": n}), mono)
        appended[j.execution_id].append(n)

    def pump(confirm=True):
        b = j.batch(t)
        last = log.commit(b, mono)
        if confirm:
            j.confirm(b["start_id"], last)

    start()
    for _ in range(80):
        op = rng.random()
        mono += rng.choice([100, 1000, 5000, 20_000])
        if op < 0.45:
            add()
        elif op < 0.65:
            pump()
        elif op < 0.72:
            pump(confirm=False)                              # api stops after the commit and before its confirmation
        elif op < 0.80:
            add("run", {"event": "end"})                     # a change of run
            ended.add(j.execution_id)
            start()
        elif op < 0.88:
            if j.is_full(mono):                              # api did not answer: the journal is full
                SEEN["overflows"] += 1
                j.overflow(t + 1, t + 1, t)
                t += 1
                appended[j.execution_id] = []
                order.append(j.execution_id)
        elif op < 0.93:
            engine += 1                                      # engine stops: its journal is gone
            j = Journal("cam", ids(f"e{engine}-"))
            start()
        else:
            log.fail_commits = True                          # the disk is full for one exchange
            with pytest.raises(OSError):
                pump()
            log.fail_commits = False
    for _ in range(len(order) + 300):
        if not len(j):
            break
        pump()
    pump()                                                   # the current run is known to api
    got = rows(log)
    position = {r: i for i, r in enumerate(order)}
    last_run, losses = -1, {}
    in_log = {}
    for r in got:
        run = r["execution_id"]
        if r["type"] == "loss":
            assert run not in losses, "two loss records for one run"
            losses[run] = r
            continue
        assert position[run] >= last_run, "the records of a run follow the records of a later run"
        if position[run] > last_run:
            assert all(position[x] <= last_run or x == run or x not in in_log or position[x] < position[run] for x in losses)
        last_run = position[run]
        in_log.setdefault(run, []).append(r["body"]["n"])
    for run, numbers in in_log.items():
        assert numbers == appended[run][:len(numbers)], "the records of a run are a prefix of its records, one time each"
        complete = len(numbers) == len(appended[run])
        if not complete:
            assert run in losses, "records are missing and no loss record names the run"
            assert losses[run]["body"]["first_missing_seq"] == len(numbers) + 1
        if run in losses:
            assert not (complete and run in ended), "a loss record for a run that ended with all its records"
    for run in losses:
        assert run in in_log, "a loss record for a run with no committed record"
    SEEN["sequences"] += 1
    SEEN["with_loss_record"] += bool(losses)
    SEEN["runs_with_missing_records"] += sum(len(n) < len(appended[r]) for r, n in in_log.items())
    for run in ended:                                        # a run that ended in the same process as the next run
        if run in in_log and len(in_log[run]) == len(appended[run]):
            assert run not in losses


def test_random_sequences_reach_the_loss_cases():
    """The random test is useful only if its sequences contain overflows, lost records, and loss records."""
    assert SEEN["sequences"] == 150
    assert SEEN["with_loss_record"] >= 50 and SEEN["overflows"] >= 20 and SEEN["runs_with_missing_records"] >= 50, SEEN


# ---- deletion: from the recorder to the log ----

def test_deletion_closes_an_open_interval_at_the_end_of_the_range():
    """An interval that overlaps the range is in the scope as a whole.

    The recorder closes it at the end of the range and starts a new interval there. After the deletion,
    no record and no checkpoint of the log describes the deleted time.
    """
    log = RecordsLog()
    j = Journal("cam", ids())
    recorder = StreamRecorder("cam", "prod", j, {"m": 1}, [QuestionSpec("person", "yes_no")])
    recorder.start_run(T0, T0, 0)
    for t in range(T0, T0 + 30_000, 200):
        recorder.frame(t, t - T0, {"person": (True, True, 0.9)})
    b = j.batch(recorder.low_mark(), max_records=10**6)
    j.confirm(b["start_id"], log.commit(b, T0 + 30_000))
    old_id = recorder.q["person"].tracker.open_interval.interval_id
    t_from, t_to = T0 + 10_000, T0 + 20_000

    result = log.delete_range("cam", t_from, t_to, "op1", now_ms=T0 + 31_000)       # api deletes
    recorder.delete_range(t_from, t_to, mono_ms=31_000)                             # engine closes and opens
    new_id = recorder.q["person"].tracker.open_interval.interval_id
    assert new_id != old_id and recorder.q["person"].tracker.open_interval.t_on == t_to
    assert recorder.low_mark() >= t_to
    for t in range(T0 + 30_000, T0 + 40_000, 200):
        recorder.frame(t, t - T0, {"person": (True, True, 0.9)})
    recorder.end_run(T0 + 40_000, 40_000)
    while len(j):
        b = j.batch(recorder.low_mark(), max_records=10**6)
        j.confirm(b["start_id"], log.commit(b, T0 + 41_000))

    got = rows(log)
    assert result["records_removed"] > 0
    for r in got:
        if r["type"] in ("observation", "event", "interval", "stats"):
            lo, hi = r.get("describes_from", r["t_event"]), r["t_event"]
            described = (t_from <= hi < t_to) if lo == hi else (lo < t_to and hi > t_from)
            assert not described, (r["type"], lo - T0, hi - T0)
    intervals = {}
    for r in got:
        if r["type"] == "interval":
            intervals[r["body"]["id"]] = r["body"]
    assert old_id not in intervals                                # the old interval is gone as a whole
    assert intervals[new_id]["t_on"] == t_to and intervals[new_id]["end_cause"] == "run_ended"
    assert [r["type"] for r in got].count("deletion") == 1
    assert log.delete_range("cam", t_from, t_to, "op1", now_ms=T0 + 50_000) == result


def test_interval_store_after_a_deletion_and_the_engine_revisions():
    """The interval store gets the same revisions as the log: the old interval stays removed, and the new one counts."""
    s = IntervalStore()
    tr = IntervalTracker("run1", "q")
    for rev in tr.open(1000, True, 600):
        s.write("cam", rev, now_ms=1000)
    s.mark_deleted("cam", 2000, 3000, now_ms=50_000)
    for rev in tr.close(3000, "deleted") + tr.open(3000, True, 3000):          # the revisions of the recorder
        s.write("cam", rev, now_ms=50_100)
    for rev in tr.close(8000, "value_changed"):
        s.write("cam", rev, now_ms=60_000)
    assert s.total_time("cam", "q", 3000, 10_000).value == 5000                # counted one time
    assert s.total_time("cam", "q", 2000, 3000).value == 0
    assert s.total_time("cam", "q", 1000, 3000).history_complete is False      # the removed time before the range
    assert s.total_time("cam", "q", 3000, 10_000).history_complete is True
    assert s.count_events("cam", "q", 3000, 10_000).value == 1


def test_row_limit_never_removes_an_open_interval():
    s = IntervalStore(limit_rows=2)
    for rev in IntervalTracker("run1", "light").open(0, True):
        s.write("cam", rev, now_ms=0)
    tr = IntervalTracker("run1", "q")
    for i in range(1, 5):
        for rev in tr.open(i * 1000, True) + tr.close(i * 1000 + 500, "value_changed"):
            s.write("cam", rev, now_ms=i * 1000)
    assert s.cleanup("cam", event_now_ms=9000, host_now_ms=9000) == 3
    assert s.state("cam", "light", 9000) is True
    assert s.ever("cam", "q", 0, 9000).history_complete is False


# ---- other corrections ----

def test_small_backward_step_does_not_slow_the_event_time():
    """After a backward step of 1.5 seconds, the event time runs at the normal rate again."""
    m = LiveTimeModel("camera", base_uncertainty_ms=50)
    m.anchor(1_000_000, 0)
    m.stamp(200, camera_utc_ms=1_000_200)
    assert m.stamp(400, camera_utc_ms=998_900).t_event == 1_000_201
    s = m.stamp(600, camera_utc_ms=999_100)
    assert s.t_event == 1_000_401 and s.gap is None and s.uncertainty_ms >= 1500


def test_expired_position_with_no_end_record_gives_the_last_committed_time():
    """Engine stopped, so the last run has no end record. The end time is its last committed record."""
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(0, 0)
    j.append(rec(j, 100), 0)
    b = j.batch(0)
    j.confirm(b["start_id"], log.commit(b, 1000))
    j.append(rec(j, 20 * H + 700), 0)
    b = j.batch(0)
    j.confirm(b["start_id"], log.commit(b, 20 * H + 1000))
    log.cleanup(now_ms=25 * H + 1001)
    with pytest.raises(Expired) as e:
        log.read("cam", after=0, now_ms=25 * H + 2000)
    assert e.value.stream_state == {"run_ended": False, "last_run_end_t": 20 * H + 700, "newest_pos": 2}


def test_a_run_start_resets_the_evidence():
    """A slot of a run with no inference frame yet has the reason `no_frame`."""
    j = Journal("cam", ids())
    recorder = StreamRecorder("cam", "prod", j, {"m": 1}, [QuestionSpec("person", "yes_no")])
    recorder.start_run(T0, T0, 0)
    for t in range(T0, T0 + 3000, 200):
        recorder.frame(t, t - T0, {"person": (True, True, 0.9)})
    recorder.end_run(T0 + 3000, 3000)
    run2 = recorder.start_run(T0 + 3200, T0 + 3200, 3200)
    recorder.end_run(T0 + 6000, 6000)
    b = j.batch(None, max_records=10**6)
    while b["execution_id"] != run2:
        j.confirm(b["start_id"], b["records"][-1][0])
        b = j.batch(None, max_records=10**6)
    obs = [r["body"] for _, r in b["records"] if r["type"] == "observation"]
    assert obs and all(o["reason"] == "no_frame" for o in obs)


def test_random_deletions_from_the_journal_to_the_log_find_nothing():
    """Two random generators: recorder, journal, and log with deletions,
    and recorder and interval store with deletions. Each sequence checks its invariants."""
    from tests.fuzz import fuzz_log_deletion, fuzz_store_deletion
    found = []
    for seed in range(60):
        found += [(seed, x) for x in fuzz_log_deletion.Sim(seed).run(600)]
    for seed in range(120):
        found += [(seed, x) for x in fuzz_store_deletion.Sim2(seed, run_changes=seed % 2 == 0).run(400)]
    assert found == []


def test_store_decides_a_held_interval_at_the_end_of_its_run():
    """An interval was open when a deletion removed it from the store, and its closing revision was lost.

    The run ends. If the run ended before the deleted range, the interval returns with the end cause
    `interrupted`. If the run ended inside the range or after it, the interval stays removed.
    """
    for t_end, back in ((8000, True), (15_000, False)):
        s = IntervalStore()
        for rev in IntervalTracker("run1", "q").open(1000, True, 1000):
            s.write("cam", rev, now_ms=1000)
        s.mark_deleted("cam", 10_000, 20_000, now_ms=30_000)
        assert s.total_time("cam", "q", 0, 9000).history_complete is False       # the end is not known yet
        s.run_ended("cam", "run1", t_end, now_ms=31_000)
        r = s.total_time("cam", "q", 0, 9000)
        if back:
            assert (r.value, r.history_complete) == (7000, True)
            assert s.db.execute("SELECT end_cause FROM intervals").fetchone() == ("interrupted",)
        else:
            assert (r.value, r.history_complete) == (0, False)
        assert s.total_time("cam", "q", 25_000, 30_000).history_complete is True


def test_interval_with_no_length_is_one_moment_for_a_deletion():
    s = IntervalStore()
    tr = IntervalTracker("run1", "q")
    for t in (10_000, 20_000):
        for rev in tr.open(t, True, t) + tr.close(t, "run_ended"):
            s.write("cam", rev, now_ms=t)
    s.mark_deleted("cam", 10_000, 20_000, now_ms=30_000)                         # the range includes 10 s and excludes 20 s
    assert [r[0] for r in s.db.execute("SELECT t_on FROM intervals")] == [20_000]


def test_log_decides_an_interval_whose_first_revision_arrives_after_the_deletion():
    """The opening revision is in the journal when api handles the deletion. The interval started before the
    range. Its closing revision decides: inside the range it is removed as a whole, before the range it stays."""
    for t_off, kept in ((8000, True), (15_000, False)):
        j, log = Journal("cam", ids()), RecordsLog()
        j.start_run(0, host_ms=0)
        iv = lambda t, status, off: make_record(
            "interval", producer_id="p", stream="cam", execution_id=j.execution_id, t_event=t, describes_from=5000,
            body={"id": "i1", "rev": 1 if off is None else 2, "status": status, "t_on": 5000, "t_off": off})
        j.append(rec(j, 0, "run", {"event": "start"}), 0)
        b = j.batch(0)
        j.confirm(b["start_id"], log.commit(b, 1000))
        j.append(iv(5000, "open", None), 0)                                      # still in the journal
        log.delete_range("cam", 10_000, 20_000, "op1", now_ms=30_000)
        j.append(iv(t_off, "closed", t_off), 0)
        b = j.batch(0)
        j.confirm(b["start_id"], log.commit(b, 31_000))
        got = [r["body"]["status"] for r in rows(log) if r["type"] == "interval"]
        assert got == (["open", "closed"] if kept else [])


def test_recorder_handles_a_deletion_when_its_time_reaches_the_end_of_the_range():
    j = Journal("cam", ids())
    recorder = StreamRecorder("cam", "prod", j, {"m": 1}, [QuestionSpec("person", "yes_no")])
    recorder.start_run(T0, T0, 0)
    for t in range(T0, T0 + 5000, 200):
        recorder.frame(t, t - T0, {"person": (True, True, 0.9)})
    first = recorder.q["person"].tracker.open_interval.interval_id
    recorder.delete_range(T0 + 2000, T0 + 8000, mono_ms=5000)                    # the range ends in the future
    assert recorder.q["person"].tracker.open_interval.interval_id == first       # nothing yet
    for t in range(T0 + 5000, T0 + 9000, 200):
        recorder.frame(t, t - T0, {"person": (True, True, 0.9)})
    o = recorder.q["person"].tracker.open_interval
    assert o.interval_id != first and o.t_on == T0 + 8000


def test_camera_clock_jump_across_a_reconnect_gives_a_gap():
    m = LiveTimeModel("camera", base_uncertainty_ms=50)
    m.anchor(1_000_000, 0)
    m.stamp(200, camera_utc_ms=1_000_200)
    m.anchor(1_000_700, 700)                                                     # the reconnect
    s = m.stamp(900, camera_utc_ms=1_010_900)                                    # the camera clock moved 10 seconds ahead
    assert s.gap == (1_000_200, 1_010_900, "clock_jump")


def test_random_deletions_and_changes_of_run_find_nothing():
    """Two more generators: ranges that end in the future, bursts of deletions that overlap,
    engine restarts, changes of run, a restart of api, and two questions."""
    from tests.fuzz import fuzz_log_runs, fuzz_store_runs
    assert not fuzz_log_runs.main(["0", "24", "300"])
    assert not fuzz_store_runs.main(["0", "60"])
    assert not fuzz_store_runs.main(["0", "60", "future"])


def test_store_covers_a_run_with_no_known_start():
    """Without `run_started`, the store cannot know when a run started. It then takes the safe result: the
    deletion applies, and the interval is removed."""
    for told, kept in ((False, False), (True, True)):
        s = IntervalStore()
        s.mark_deleted("cam", 10_000, 60_000, now_ms=12_000)
        if told:
            s.run_started("cam", "run2", 25_000)                 # the run started after the deletion
        tr = IntervalTracker("run2", "q")
        for rev in tr.open(30_000, True, 30_000) + tr.close(40_000, "value_changed"):
            s.write("cam", rev, now_ms=41_000)
        assert (s.db.execute("SELECT count(*) FROM intervals").fetchone()[0] == 1) is kept


def test_operation_id_of_a_different_deletion_is_refused():
    from vqcore.recordslog import OperationConflict
    log = RecordsLog()
    first = log.delete_range("cam", 1000, 2000, "op1", now_ms=5000)
    assert log.delete_range("cam", 1000, 2000, "op1", now_ms=6000) == first      # the same deletion again: the same answer
    for stream, t_from, t_to in (("cam2", 1000, 2000), ("cam", 1000, 3000)):
        try:
            log.delete_range(stream, t_from, t_to, "op1", now_ms=7000)
        except OperationConflict:
            continue
        raise AssertionError("a different deletion with a used operation ID must be refused")


def test_clock_step_before_the_start_of_the_run_gives_no_gap_record():
    j = Journal("cam", ids())
    recorder = StreamRecorder("cam", "prod", j, {"m": 1}, [QuestionSpec("person", "yes_no")])
    recorder.start_run(T0, T0, 0)
    recorder.frame(T0 + 200, 200, {"person": (True, True, 0.9)})
    recorder.gap(T0 - 500, T0 - 500, 300, "clock_step_back", kind="measurement")     # one moment, before this run
    recorder.gap(T0 + 300, T0 + 300, 400, "clock_step_back", kind="measurement")     # one moment, in this run
    recorder.end_run(T0 + 3000, 3000)
    gaps = [r for _, r in j.batch(None, max_records=10**6)["records"] if r["type"] == "gap"]
    assert [(r["body"]["t_start"] - T0, r["body"]["t_end"] - T0) for r in gaps] == [(300, 300)]
