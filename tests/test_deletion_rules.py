"""The rules of a deletion. Each test had a defect as its cause.

  - The time range of a deletion is half-open. An interval is in the scope as a whole when its time overlaps
    the range. Only a run that started at or before the deletion is covered.
  - A store decides an interval that it found open when its end is known: the closing revision, or else the
    end of the run. For a run that ended with a loss, that is the time of its last committed record. An
    interval with no length is one moment.
"""
import itertools
import sys

import pytest

from vqcore.intervals import IntervalRevision, IntervalStore, IntervalTracker
from vqcore.journal import Journal
from vqcore.recorder import QuestionSpec, StreamRecorder
from vqcore.recordslog import DATA_TYPES, RecordsLog
from vqcore.timemodel import LiveTimeModel

H = 3_600_000
HOUR = 1_700_000_000_000 - 1_700_000_000_000 % H          # a full UTC hour
T0 = HOUR + 60_000                                         # one minute after it
YES = {"person": (True, True, 0.9)}


def ids(prefix="id"):
    c = itertools.count(1)
    return lambda: f"{prefix}{next(c)}"


def new_engine(prefix="id", stream="cam"):
    j = Journal(stream, ids(prefix))
    return j, StreamRecorder(stream, "prod", j, {"m": 1}, [QuestionSpec("person", "yes_no")])


def play(rec, t_from, t_to, base=T0, service=False):
    """Frames with the answer yes, each 200 ms, for the event times [t_from, t_to)."""
    for t in range(t_from, t_to, 200):
        rec.frame(t, t - base, YES)
        if service:
            rec.service(t, t, t - base)


def pump(j, log, rec, now_ms, store=None, stream="cam"):
    """api takes each batch that engine has. With `store`, it gives each interval revision to the interval store."""
    for _ in range(100):
        b = j.batch(rec.low_mark(), max_records=10**6)
        last = log.commit(b, now_ms)
        if store is not None:
            for _seq, r in b["records"]:
                if r["type"] == "interval" and not r.get("checkpoint"):
                    x = r["body"]
                    store.write(stream, IntervalRevision(x["id"], x["rev"], x["status"], r["question"], x["value"], x["t_on"],
                                                         x["t_onset"], x["t_off"], x["end_cause"]), now_ms=now_ms)
        j.confirm(b["start_id"], last)
        if not len(j):
            return
    raise AssertionError("the journal does not become empty")


def rows(log, stream="cam"):
    return log.read(stream, 0, now_ms=0, limit=10**6)["records"]


def intervals_in(log, stream="cam"):
    """Interval ID -> the bodies of its revisions in the log."""
    out = {}
    for r in rows(log, stream):
        if r["type"] == "interval":
            out.setdefault(r["body"]["id"], []).append(r["body"])
    return out


def ended_t(log, execution_id):
    return log.db.execute("SELECT ended_t FROM runs WHERE execution_id=?", (execution_id,)).fetchone()[0]


# ---------------------------------------------------------------------------------------------
# 1. intervals.py, IntervalStore.write / mark_deleted: the store does not know which runs a deletion covers
# ---------------------------------------------------------------------------------------------

def test_store_shows_the_interval_of_a_run_that_started_after_the_deletion():
    """"A run is covered when it started at or before the time of the record. For the
    covered runs, the system removes each stored item of the scope". Newer evidence stays.

    At 10 s a client deletes [5 s, 60 s): the last 5 seconds and the next 50 seconds. engine stops at 20 s and
    starts again at 25 s (a new process: it does not know the deletion). The new run started after the deletion,
    so it is not covered, and the records log keeps its interval, which is open from 25.4 s.

    The interval store holds that interval apart, because it starts before the end of the range, and it waits
    for a closing revision. The new engine never splits the interval at 60 s. The store therefore shows no
    answer for as long as the interval is open (hours, for a scene that does not change), and it removes the
    interval as a whole when it closes. At 120 s, one minute after the end of the range:
      - `state` says "no person", with no mark;
      - the total time for [70 s, 110 s) is 0 with "history not complete". Nothing of that time was deleted.
    """
    log, store = RecordsLog(), IntervalStore()
    j, rec = new_engine()
    run1 = rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 10_000)
    pump(j, log, rec, T0 + 10_000, store)

    t_from, t_to = T0 + 5000, T0 + 60_000
    log.delete_range("cam", t_from, t_to, "op1", now_ms=T0 + 10_000)        # api: the log,
    store.mark_deleted("cam", t_from, t_to, now_ms=T0 + 10_000)              # the interval store,
    rec.delete_range(t_from, t_to, mono_ms=10_000)                           # and engine (it waits for 60 s)
    play(rec, T0 + 10_000, T0 + 20_000)
    pump(j, log, rec, T0 + 20_000, store)

    j2, rec2 = new_engine("e2-")                                             # engine stopped and starts again
    run2 = rec2.start_run(T0 + 25_000, T0 + 25_000, 25_000)
    # The first batch of run 2: api writes the loss record of run 1. Before it gives the revisions of run 2 to
    # the store, it closes the open rows of the stream and tells the store the end of run 1.
    b = j2.batch(rec2.low_mark(), max_records=10**6)
    j2.confirm(b["start_id"], log.commit(b, T0 + 25_000))
    # Added with the correction: api also tells the store the start of run 2, with the host time from the batch.
    # The store then uses the rule of the records log: a deletion covers a run that started at or before it.
    store.run_started("cam", run2, b["run_start_host_ms"])
    assert [r["execution_id"] for r in rows(log) if r["type"] == "loss"] == [run1]
    store.interrupt_open("cam", ended_t(log, run1), now_ms=T0 + 25_000)
    store.run_ended("cam", run1, ended_t(log, run1), now_ms=T0 + 25_000)
    play(rec2, T0 + 25_000, T0 + 120_000)
    pump(j2, log, rec2, T0 + 120_000, store)

    new_id = rec2.q["person"].tracker.open_interval.interval_id
    assert rec2.q["person"].tracker.open_interval.t_on == T0 + 25_400
    assert [x["status"] for x in intervals_in(log)[new_id]] == ["open"]      # the log keeps it: run 2 is not covered
    assert run2 != run1

    r = store.total_time("cam", "person", T0 + 70_000, T0 + 110_000)
    got = {"state at 120 s": store.state("cam", "person", T0 + 120_000), "total 70 s to 110 s": r.value,
           "history complete": r.history_complete}
    assert got == {"state at 120 s": True, "total 70 s to 110 s": 40_000, "history complete": True}, got


def test_log_holds_no_interval_that_engine_closed_for_a_deletion():
    """"the closing revision has the end cause for a deletion. The old interval is in the scope as a
    whole, with each of its revisions."

    The same deletion of [5 s, 60 s) at 10 s. The run changes at 20 s with no fault, in the same engine process
    (the same happens after a full journal). The recorder keeps the deletion that waits for 60 s, and at 60 s
    it closes the interval of the new run with the end cause `deleted`. The records log does not cover the new
    run, so it keeps that interval, [20 s, 60 s), and 40 seconds of observations and statistics inside the
    range that the client deleted. engine and api use two different rules for the same deletion: either the
    deletion applies to the new run (then the log must remove the interval), or it does not (then engine must
    not close the interval for it).
    """
    log = RecordsLog()
    j, rec = new_engine()
    rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 10_000)
    pump(j, log, rec, T0 + 10_000)
    log.delete_range("cam", T0 + 5000, T0 + 60_000, "op1", now_ms=T0 + 10_000)
    rec.delete_range(T0 + 5000, T0 + 60_000, mono_ms=10_000)
    play(rec, T0 + 10_000, T0 + 20_000)
    rec.end_run(T0 + 20_000, 20_000)
    rec.start_run(T0 + 20_000, T0 + 20_000, 20_000)
    play(rec, T0 + 20_000, T0 + 90_000)
    pump(j, log, rec, T0 + 90_000)
    closed_for_deletion = [(x["t_on"] - T0, x["t_off"] - T0) for revs in intervals_in(log).values() for x in revs
                           if x["end_cause"] == "deleted"]
    assert closed_for_deletion == [], f"the log holds an interval with the end cause `deleted`: {closed_for_deletion} (ms)"


# ---------------------------------------------------------------------------------------------
# 2. intervals.py, IntervalStore.cleanup: gap rows leave the store, and the boundary does not move
# ---------------------------------------------------------------------------------------------

def test_cleanup_that_removes_a_gap_row_does_not_leave_a_complete_history_without_the_gap():
    """Section "L4: interval store": when a limit removes rows, "each operator result for an earlier time then
    states that its history is not complete". Section "Clock, gaps, restart, and edits": "an operator result
    names the gaps in its time range".

    The answer is yes from 00:00 to 01:00. The camera is off from 01:00 to 04:00 (one gap row). From 04:00 the
    answer is yes again, and that interval stays open. At 29:00 the cleanup removes the interval that ended at
    01:00 and the gap row. The boundary "history complete from" is 01:00. A question about 02:00 to 03:00 then
    gets "no", a complete history, and no gap: the result says that the camera saw nothing, and in fact it
    was off.
    """
    s = IntervalStore(window_ms=24 * H)
    tr = IntervalTracker("run1", "q")
    for rev in tr.open(0, True, 0) + tr.close(1 * H, "stream_gap"):
        s.write("cam", rev, now_ms=1 * H)
    s.write_gap("cam", 1 * H, 4 * H, "no_frames", now_ms=4 * H)
    for rev in tr.open(4 * H, True, 4 * H):
        s.write("cam", rev, now_ms=4 * H)
    before = s.ever("cam", "q", 2 * H, 3 * H)
    assert before.gaps == [{"t_start": 1 * H, "t_end": 4 * H, "reason": "no_frames"}] and before.history_complete

    s.cleanup("cam", event_now_ms=29 * H, host_now_ms=29 * H)
    after = s.ever("cam", "q", 2 * H, 3 * H)
    assert after.gaps or not after.history_complete, \
        "the gap row from 01:00 to 04:00 is gone, and the result for 02:00 to 03:00 says: no, history complete, no gap"


def test_cleanup_of_a_store_that_holds_only_a_gap_row():
    """The same rule with no interval at all: the stream had no frames for its first hours."""
    s = IntervalStore(window_ms=24 * H)
    s.write_gap("cam", 1 * H, 4 * H, "no_frames", now_ms=4 * H)
    s.cleanup("cam", event_now_ms=29 * H, host_now_ms=29 * H)
    r = s.total_time("cam", "q", 2 * H, 3 * H)
    assert r.gaps or not r.history_complete


# ---------------------------------------------------------------------------------------------
# 3. recordslog.py, delete_range: an operation ID that was used before makes a different deletion a silent no-op
# ---------------------------------------------------------------------------------------------

def _two_streams():
    log = RecordsLog()
    for name in ("cam1", "cam2"):
        j, rec = new_engine(name + "-", stream=name)
        rec.start_run(T0, T0, 0)
        play(rec, T0, T0 + 30_000)
        pump(j, log, rec, T0 + 30_000)
    return log


def _data_in(log, stream, t_from, t_to):
    return [r["type"] for r in rows(log, stream) if r["type"] in DATA_TYPES and t_from <= r["t_event"] < t_to]


def test_same_operation_id_for_a_second_stream_does_not_report_a_deletion_that_did_not_happen():
    """"One endpoint takes a stream, a UTC time range, and an operation ID from the client.
    The system commits a deletion record in the records log of the stream."
    A second call of the same deletion gives the stored answer. A different request with the same ID is refused.

    A client deletes 10 s to 20 s on two cameras for one request, with one operation ID. The second call is a
    different deletion. The log answers it with the stored answer of the first call ("records_removed": 10),
    removes nothing, and writes no deletion record for the second stream. The client has no sign that the
    records of the second camera are still there.
    """
    log = _two_streams()
    t_from, t_to = T0 + 10_000, T0 + 20_000
    assert _data_in(log, "cam1", t_from, t_to) and _data_in(log, "cam2", t_from, t_to)
    first = log.delete_range("cam1", t_from, t_to, "request-17", now_ms=T0 + 31_000)
    assert _data_in(log, "cam1", t_from, t_to) == [] and first["records_removed"] > 0
    try:
        second = log.delete_range("cam2", t_from, t_to, "request-17", now_ms=T0 + 31_100)
    except Exception:
        return                                        # a refusal is a correct answer: the client knows
    left = _data_in(log, "cam2", t_from, t_to)
    assert left == [] or second != first, \
        f"the call for cam2 returned the answer of the call for cam1 ({second}), and {len(left)} records of cam2 are still in the log"


def test_same_operation_id_with_a_different_time_range_does_not_report_a_deletion_that_did_not_happen():
    """The same on one stream: a second range with an operation ID that was used before."""
    log = _two_streams()
    first = log.delete_range("cam1", T0 + 10_000, T0 + 15_000, "request-18", now_ms=T0 + 31_000)
    try:
        second = log.delete_range("cam1", T0 + 20_000, T0 + 25_000, "request-18", now_ms=T0 + 31_100)
    except Exception:
        return
    left = _data_in(log, "cam1", T0 + 20_000, T0 + 25_000)
    assert left == [] or second != first, \
        f"the second range got the answer of the first range ({second}), and {len(left)} of its records are still in the log"


# ---------------------------------------------------------------------------------------------
# 4. recordslog.py, delete_range: an interval whose last revision is the checkpoint copy at the start of the range
# ---------------------------------------------------------------------------------------------

def test_range_that_starts_at_a_full_hour_removes_the_interval_that_was_open_across_that_hour():
    """Deletion rule: an interval that a store finds open, with a start before the range, is in the scope if it
    ended after the start of the range. For a run that ended with a loss, the end is the time of its last
    committed record.

    The run starts 30 seconds before a full hour, and its interval is open from then. The checkpoint of the
    hour is committed, and records up to 3 seconds after the hour. Then api does not answer, the journal is
    full, and the run ends with a loss. A client deletes [hour, hour + 3 s). The interval was open at the
    hour + 3 s, so it is in the scope as a whole.

    `delete_range` finds "the last revision in the log is open" with `t_event < t_from`. The last revision is
    the checkpoint copy, and its event time is the hour, which is equal to the start of the range. The
    interval stays in the log. With a range that starts 1 ms earlier, it is removed.
    """
    hour = HOUR + H
    start = hour - 30_000
    results = {}
    for name, t_from in (("at the hour", hour), ("1 ms before the hour", hour - 1)):
        log = RecordsLog()
        j, rec = new_engine()
        run1 = rec.start_run(start, start, 0)
        play(rec, start, hour + 5000, base=start)
        pump(j, log, rec, hour + 5000)
        iid = rec.q["person"].tracker.open_interval.interval_id
        play(rec, hour + 5000, hour + 80_000, base=start, service=True)       # api does not answer: the journal is full
        assert j.execution_id != run1
        pump(j, log, rec, hour + 80_000)
        assert [r["execution_id"] for r in rows(log) if r["type"] == "loss"] == [run1]
        assert hour < ended_t(log, run1) < hour + 5000                        # the last committed record of run 1
        assert [b["status"] for b in intervals_in(log)[iid]] == ["open", "open"]   # the first revision and the checkpoint copy
        log.delete_range("cam", t_from, hour + 3000, "op1", now_ms=hour + 81_000)
        results[name] = iid in intervals_in(log)
    assert results == {"at the hour": False, "1 ms before the hour": False}, \
        f"interval still in the log: {results}. In both cases it was open until 3.3 s after the hour"


# ---------------------------------------------------------------------------------------------
# 5. recordslog.py, commit: a record that a deletion drops does not move "the last committed record" of its run
# ---------------------------------------------------------------------------------------------

def test_end_of_a_lost_run_is_the_last_record_that_api_accepted_also_inside_a_deleted_range():
    """Deletion rule: "for a run that ended with a loss, [the end] is the time of its last committed record".

    The interval is open from 0.4 s. At 5 s a client deletes [5 s, 605 s): from now, for 10 minutes. api then
    accepts the records of the run up to 35 s (it stores their sequence numbers) and writes none of them,
    because they are in the range. engine stops at 35 s, and the run ends with a loss. The run, and its open
    interval, reached 30 seconds into the deleted range: the interval is in the scope.

    `commit` moves `high_event` only for a record that it writes. The log takes 4.2 s as the end of the run,
    which is before the range, and it keeps the interval.
    """
    log = RecordsLog()
    j, rec = new_engine()
    run1 = rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 5000)
    pump(j, log, rec, T0 + 5000)
    iid = rec.q["person"].tracker.open_interval.interval_id
    seq_before = log._state("cam")["last_seq"]
    log.delete_range("cam", T0 + 5000, T0 + 605_000, "op1", now_ms=T0 + 5000)
    rec.delete_range(T0 + 5000, T0 + 605_000, mono_ms=5000)
    play(rec, T0 + 5000, T0 + 35_000)
    pump(j, log, rec, T0 + 35_000)                                           # api accepts the records up to 34.8 s
    assert log._state("cam")["last_seq"] >= seq_before + 30                  # 1 observation each second, at least

    j2, rec2 = new_engine("e2-")                                             # engine stopped and starts again
    rec2.start_run(T0 + 40_000, T0 + 40_000, 40_000)
    play(rec2, T0 + 40_000, T0 + 45_000)
    pump(j2, log, rec2, T0 + 45_000)
    assert [r["execution_id"] for r in rows(log) if r["type"] == "loss"] == [run1]
    assert ended_t(log, run1) >= T0 + 34_000, f"the log takes {ended_t(log, run1) - T0} ms as the end of run 1"
    assert iid not in intervals_in(log), "the interval was open at 35 s, inside the deleted range, and it is still in the log"


# ---------------------------------------------------------------------------------------------
# 6. recorder.py, gap: a gap with no length gives no gap record
# ---------------------------------------------------------------------------------------------

def test_backward_step_of_the_camera_clock_above_two_seconds_gives_a_gap_record():
    """"If the media time or the camera time jumps by more than 2 seconds, the system writes a gap
    record, sets a new anchor, and continues", and only "a backward step of 2 seconds or less gives no gap record".

    The camera clock steps back 5 seconds. The time model gives the gap (t, t, "clock_step_back"): the event time
    continues 1 ms above the highest time, so this gap has no length. `StreamRecorder.gap` clears the votes,
    closes the interval with the end cause `stream_gap`, and writes no gap record, because `t_end > t_start` is
    false. The log then has an interval that ended at a gap, and no gap. (The same holds for a jump of the
    media time, which gives (t, t, "media_jump").)
    """
    m = LiveTimeModel("camera", base_uncertainty_ms=50)
    m.anchor(T0, 0)
    j, rec = new_engine()
    rec.start_run(T0, T0, 0)
    cam, mono, stamp, steps = T0, 0, None, 0
    for i in range(1, 40):
        mono += 200
        cam += 200 - (5000 if i == 20 else 0)
        stamp = m.stamp(mono, camera_utc_ms=cam)
        if stamp.gap is not None:
            steps += 1
            assert stamp.gap[2] == "clock_step_back" and stamp.gap[0] == stamp.gap[1]
            rec.gap(stamp.gap[0], stamp.gap[1], mono, stamp.gap[2], kind="measurement")
        rec.frame(stamp.t_event, mono, YES)
    rec.end_run(stamp.t_event + 200, mono + 200)
    recs = [r for _, r in j.batch(None, max_records=10**6)["records"]]
    assert steps == 1
    assert [r["body"]["end_cause"] for r in recs if r["type"] == "interval" and r["body"]["status"] == "closed"] == \
        ["stream_gap", "run_ended"]                                          # the recorder did handle the gap
    assert [r["body"]["reason"] for r in recs if r["type"] == "gap"] == ["clock_step_back"]


# ---------------------------------------------------------------------------------------------
# 7. intervals.py, run_ended: a held interval with no length stays removed, also outside each range
# ---------------------------------------------------------------------------------------------

def test_held_interval_with_no_length_returns_when_its_moment_is_not_in_the_range():
    """Deletion rule: "an interval with no length is one moment", and one moment is in the scope when it is in
    the range.

    The interval starts at 1 s, and its first revision is the last record that api commits for the run. A
    deletion of [10 s, 20 s) finds the interval open and holds it. The run ended with a loss, and its last
    committed record has the time 1 s: the interval is [1 s, 1 s), which is not in the range. The records log
    keeps it (`_run_ended`: 1 s is not after 10 s). The interval store keeps it removed, because `run_ended`
    has the condition `or t_off == t_on`, and each result around 1 s says "not complete" for ever.
    """
    s = IntervalStore()
    for rev in IntervalTracker("run1", "q").open(1000, True, 1000):
        s.write("cam", rev, now_ms=1000)
    s.mark_deleted("cam", 10_000, 20_000, now_ms=30_000)
    s.run_ended("cam", "run1", 1000, now_ms=31_000)
    assert s.db.execute("SELECT t_on, t_off, end_cause FROM intervals").fetchall() == [(1000, 1000, "interrupted")]
    r = s.count_events("cam", "q", 0, 5000)
    assert (r.value, r.history_complete) == (1, True), (r.value, r.history_complete)


# ---------------------------------------------------------------------------------------------
# 8. recorder.py, delete_range: a deletion before the first run of the recorder
# ---------------------------------------------------------------------------------------------

def test_recorder_accepts_a_deletion_before_its_first_run():
    """engine started, and the camera is not connected yet: the recorder of the stream has no run. A client
    deletes a range of the day before (the log holds records of earlier runs). api passes the deletion to
    engine, as for each deletion. `delete_range` compares the end of the range with the time of the recorder,
    which is None: TypeError.
    """
    j, rec = new_engine()
    rec.delete_range(T0 - 24 * H, T0 - 23 * H, mono_ms=0)       # nothing to do, and no error
    rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 2000)
    assert rec.q["person"].tracker.open_interval is not None


# ---------------------------------------------------------------------------------------------
# 9. timemodel.py, stamp: a jump of the media time sets the uncertainty back to the base value
# ---------------------------------------------------------------------------------------------

def test_media_time_jump_keeps_the_uncertainty_of_an_earlier_backward_step_of_the_host_clock():
    """After a backward step of the clock source, "the uncertainty is the size of the
    step at least".

    Time source `ingest`. The host clock steps back 10 seconds, and the stream reconnects: the new anchor is
    clamped 9.7 seconds above the host clock, and the uncertainty is 9.7 seconds. Then the media time jumps
    (the camera starts its timestamps again). `stamp` calls `anchor` with the event time, not with the time of
    the host, so the clamp is 0 and the uncertainty returns to 50 ms. The event time is still 9.7 seconds above
    the host clock.
    """
    m = LiveTimeModel("ingest", base_uncertainty_ms=50)
    m.anchor(1_000_000, 0)
    m.stamp(200, media_ms=200)
    host0, mono0 = 990_500, 500                                  # the reconnect: the host clock is 10 s behind
    clamp = m.anchor(host0, mono0)
    assert clamp == 9701 and m.stamp(700, media_ms=0).uncertainty_ms == 9701
    m.stamp(900, media_ms=200)
    s = m.stamp(1100, media_ms=50_000)                           # the media time jumps
    assert s.gap is not None and s.gap[2] == "media_jump"
    host_now = host0 + (1100 - mono0)
    assert s.t_event - host_now == 9701
    assert s.uncertainty_ms >= s.t_event - host_now, f"uncertainty {s.uncertainty_ms} ms, distance to the clock source {s.t_event - host_now} ms"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
