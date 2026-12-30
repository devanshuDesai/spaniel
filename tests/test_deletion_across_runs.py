"""Deletions that meet a change of run, a loss, or a second deletion. Each test had a defect as its cause."""

import itertools
import random
from collections import deque

from vqcore.intervals import IntervalRevision, IntervalStore, IntervalTracker
from vqcore.journal import Journal
from vqcore.recorder import QuestionSpec, StreamRecorder
from vqcore.records import described_from, make_record
from vqcore.recordslog import RecordsLog
from vqcore.timemodel import LiveTimeModel

H = 3_600_000
T0 = 1_700_000_000_000 - 1_700_000_000_000 % H + 60_000      # one minute after a full UTC hour
YES = {"person": (True, True, 0.9)}


def ids(prefix="id"):
    c = itertools.count(1)
    return lambda: f"{prefix}{next(c)}"


def new_system():
    log, j = RecordsLog(), Journal("cam", ids())
    return log, j, StreamRecorder("cam", "prod", j, {"m": 1}, [QuestionSpec("person", "yes_no")])


def pump(j, log, rec, now_ms):
    """api takes each batch that engine has."""
    for _ in range(100):
        b = j.batch(rec.low_mark(), max_records=10**6)
        j.confirm(b["start_id"], log.commit(b, now_ms))
        if not len(j):
            return
    raise AssertionError("the journal does not become empty")


def rows(log):
    return log.read("cam", 0, now_ms=0, limit=10**6)["records"]


def intervals_in(log):
    """Interval ID -> the bodies of its revisions in the log."""
    out = {}
    for r in rows(log):
        if r["type"] == "interval":
            out.setdefault(r["body"]["id"], []).append(r["body"])
    return out


# ---------------------------------------------------------------------------------------------
# 1. recordslog.py, delete_range: "still open" is read from the last committed revision
# ---------------------------------------------------------------------------------------------

def test_deletion_keeps_the_interval_of_a_run_that_ended_with_a_loss_before_the_range():
    """The time range is half-open, and an interval is in the scope as a whole.

    Run 1 has an interval that is open from 0.4 s. api does not answer for 65 seconds: the journal is full,
    run 1 ends with a loss at 65 s, and run 2 starts. The log never gets a closing revision for the interval of
    run 1. At 120 s a client deletes [100 s, 110 s). Run 1 ended at 65 s, so its interval describes no time of
    the range, and its record must stay. The current code removes it, because its last revision says `open`.
    """
    log, j, rec = new_system()
    run1 = rec.start_run(T0, T0, 0)
    for t in range(T0, T0 + 5000, 200):
        rec.frame(t, t - T0, YES)
    pump(j, log, rec, T0 + 5000)
    old_id = rec.q["person"].tracker.open_interval.interval_id
    for t in range(T0 + 5000, T0 + 70_000, 200):               # api does not answer
        rec.frame(t, t - T0, YES)
        rec.service(t, t, t - T0)
    assert j.execution_id != run1                               # the journal was full: a new run
    for t in range(T0 + 70_000, T0 + 120_000, 200):             # api answers again
        rec.frame(t, t - T0, YES)
        if (t - T0) % 5000 == 0:
            pump(j, log, rec, t)
    loss = [r for r in rows(log) if r["type"] == "loss"]
    assert [r["execution_id"] for r in loss] == [run1] and loss[0]["body"]["new_run_start"] < T0 + 100_000
    assert old_id in intervals_in(log)

    log.delete_range("cam", T0 + 100_000, T0 + 110_000, "op1", now_ms=T0 + 120_000)
    rec.delete_range(T0 + 100_000, T0 + 110_000, mono_ms=120_000)
    pump(j, log, rec, T0 + 120_500)
    assert old_id in intervals_in(log), "the deletion of [100 s, 110 s) removed an interval of a run that ended at 65 s"


def test_deletion_keeps_an_interval_that_closed_before_the_range_when_its_close_is_committed_later():
    """The time range is half-open, and a record with a span is in the scope when it overlaps.

    Run 1 ends with no fault at 8 s: its interval is [0.4 s, 8 s). Run 2 starts at 8 s. api is busy from 5 s
    to 35 s (less than 60 seconds, so no loss). The first call that api handles at 35 s is a deletion of
    [20 s, 30 s); then it takes the batches. The interval of run 1 does not overlap the range: both revisions
    must be in the log. The current code removes the opening revision and drops the closing revision.
    """
    log, j, rec = new_system()
    rec.start_run(T0, T0, 0)
    for t in range(T0, T0 + 5000, 200):
        rec.frame(t, t - T0, YES)
    pump(j, log, rec, T0 + 5000)
    id1 = rec.q["person"].tracker.open_interval.interval_id
    for t in range(T0 + 5000, T0 + 8000, 200):
        rec.frame(t, t - T0, YES)
    rec.end_run(T0 + 8000, 8000)
    rec.start_run(T0 + 8000, T0 + 8000, 8000)
    for t in range(T0 + 8000, T0 + 35_000, 200):
        rec.frame(t, t - T0, YES)
        assert rec.service(t, t, t - T0) is False               # the journal is not full
    id2 = rec.q["person"].tracker.open_interval.interval_id

    log.delete_range("cam", T0 + 20_000, T0 + 30_000, "op1", now_ms=T0 + 35_000)
    rec.delete_range(T0 + 20_000, T0 + 30_000, mono_ms=35_000)
    pump(j, log, rec, T0 + 35_500)
    got = intervals_in(log)
    assert id2 not in got                                       # [8 s, 30 s) overlaps the range: gone as a whole
    assert [(b["status"], b["t_on"] - T0, b["t_off"] and b["t_off"] - T0) for b in got.get(id1, [])] == \
        [("open", 400, None), ("closed", 400, 8000)], "an interval that ended 12 seconds before the range is gone"


# ---------------------------------------------------------------------------------------------
# 2. intervals.py: the mark for a removed open interval is cleared only by an interval that starts at t_to
# ---------------------------------------------------------------------------------------------

def test_history_is_complete_again_after_the_removed_interval_closed():
    """An operator result for the removed time says that its
    history is not complete. The result for a later time must not say so for ever.

    The interval is open from 1 s. The answer changes at 50 s, and engine closes the interval. Before api
    writes that revision, a deletion of [10 s, 20 s) removes the open row. engine has no open interval that
    started before 20 s, so it starts no interval at 20 s. The store then says "not complete" for each later
    time range of the question, with no end.
    """
    s = IntervalStore()
    tr = IntervalTracker("run1", "q")
    for rev in tr.open(1000, True, 1000):
        s.write("cam", rev, now_ms=1000)
    closing = tr.close(50_000, "value_changed")                 # in the journal
    s.mark_deleted("cam", 10_000, 20_000, now_ms=50_100)        # api deletes first
    for rev in closing:
        s.write("cam", rev, now_ms=50_200)
    for rev in tr.open(60_000, True, 60_000) + tr.close(70_000, "value_changed"):
        s.write("cam", rev, now_ms=70_000)
    assert s.total_time("cam", "q", 30_000, 40_000).history_complete is False      # the removed interval was here
    r = s.total_time("cam", "q", 60_000, 80_000)
    assert r.value == 10_000
    assert r.history_complete is True, "nothing was removed after 50 s"
    assert s.ever("cam", "q", 100_000, 200_000).history_complete is True


def test_two_deletions_that_overlap_do_not_leave_the_history_incomplete_for_ever():
    """After engine started the new interval, the history of the question is complete again.

    The interval is open from 5 s. A client deletes [10 s, 20 s) and then [15 s, 25 s) (a burst of operations
    is permitted). engine handles both: it closes at 20 s, opens at 20 s, closes at 25 s, and opens at 25 s.
    The store skips the interval that starts at 20 s, because the second range covers it, so the mark of the
    first deletion stays for ever.
    """
    s = IntervalStore()
    tr = IntervalTracker("run1", "q")
    for rev in tr.open(5000, True, 5000):
        s.write("cam", rev, now_ms=5000)
    s.mark_deleted("cam", 10_000, 20_000, now_ms=30_000)
    s.mark_deleted("cam", 15_000, 25_000, now_ms=30_050)
    revs = tr.close(20_000, "deleted") + tr.open(20_000, True, 20_000)       # the revisions of the recorder
    revs += tr.close(25_000, "deleted") + tr.open(25_000, True, 25_000)
    revs += tr.close(40_000, "value_changed")
    for rev in revs:
        s.write("cam", rev, now_ms=40_000)
    assert s.total_time("cam", "q", 12_000, 18_000).history_complete is False
    r = s.total_time("cam", "q", 25_000, 40_000)
    assert r.value == 15_000
    assert r.history_complete is True, "the interval from 25 s is in the store, and no row after 25 s was removed"
    assert s.ever("cam", "q", 50_000, 60_000).history_complete is True


def test_removed_interval_is_reported_when_its_first_revision_arrives_after_the_deletion():
    """An operator result for the removed time says that its history is not complete.

    The interval starts at 5 s. api is busy, and its first revision is still in the journal when api handles
    the deletion of [10 s, 20 s). The store skips each revision of the interval (it is in the scope as a whole),
    but it does not keep the time from 5 s to 10 s. The result for that time is "no", with a complete history.
    """
    s = IntervalStore()
    tr = IntervalTracker("run1", "q")
    opening = tr.open(5000, True, 5000)                          # in the journal
    s.mark_deleted("cam", 10_000, 20_000, now_ms=25_000)
    for rev in opening + tr.close(20_000, "deleted") + tr.open(20_000, True, 20_000):
        s.write("cam", rev, now_ms=25_100)
    r = s.ever("cam", "q", 5000, 10_000)
    assert r.value is True or r.history_complete is False


def test_random_deletions_leave_the_newest_history_complete():
    """A randomized check of the same rule, with the recorder as the source of the revisions (30 sequences).

    Each sequence has frames with an answer that changes, and deletions of ranges in the past. api marks
    the store at once. engine handles a deletion 0 to 10 frames later, and its revisions reach the store with
    a delay, in sequence. At the end, engine has handled each deletion, 20 more seconds have passed, and each
    revision is in the store. No removed interval reaches the last 2 seconds, so the result for them is exact
    and its history is complete.
    """
    failed = []
    for seed in range(30):
        rng = random.Random(seed)
        j = Journal("cam", ids())
        rec = StreamRecorder("cam", "prod", j, {"m": 1}, [QuestionSpec("person", "yes_no")])
        store, queue, extent, waiting = IntervalStore(), deque(), {}, []
        rec.start_run(T0, T0, 0)
        t, value = T0, True

        def collect():
            b = j.batch(None, max_records=10**9)
            if b["records"]:
                j.confirm(b["start_id"], b["records"][-1][0])
            for _, r in b["records"]:
                if r["type"] == "interval":
                    x = r["body"]
                    queue.append(IntervalRevision(x["id"], x["rev"], x["status"], r["question"], x["value"], x["t_on"],
                                                  x["t_onset"], x["t_off"], x["end_cause"]))
                    extent[x["id"]] = (x["value"], x["t_on"], x["t_off"])

        def frame():
            nonlocal t, value
            t += 200
            if rng.random() < 0.04:
                value = not value
            rec.frame(t, t - T0, {"person": (value, value, 0.9)})
            for d in list(waiting):
                d[0] -= 1
                if d[0] <= 0:
                    waiting.remove(d)
                    rec.delete_range(d[1], d[2], t - T0)           # engine handles the deletion
            collect()

        for _ in range(300):
            op = rng.random()
            if op < 0.8:
                frame()
            elif op < 0.9:
                for _ in range(min(len(queue), rng.choice([1, 2, 5, 100]))):
                    store.write("cam", queue.popleft(), now_ms=t)
            else:
                t_to = rec._t - rng.choice([0, 1000, 4000, 10_000])
                t_from = t_to - rng.choice([2000, 5000])
                store.mark_deleted("cam", t_from, t_to, now_ms=t)   # api deletes at once
                waiting.append([rng.choice([0, 1, 3, 10]), t_from, t_to])
        for _ in range(100):
            frame()
        while queue:
            store.write("cam", queue.popleft(), now_ms=t)
        r = store.total_time("cam", "person", t - 2000, t)
        want = sum(min(off if off is not None else t, t) - max(on, t - 2000) for v, on, off in extent.values()
                   if v is True and on < t and (off is None or off > t - 2000))
        if r.value != want or not r.history_complete:
            failed.append((seed, r.value, want, r.history_complete))
    assert failed == [], f"{len(failed)} of 30 sequences: (seed, value, expected value, history_complete)"


# ---------------------------------------------------------------------------------------------
# 3. recorder.py, gap: a start in the past can be before the start of the run and before its low mark
# ---------------------------------------------------------------------------------------------

def test_gap_that_is_reported_after_a_change_of_run_respects_the_low_mark_of_the_new_run():
    """The low mark is the earliest time that a later record of this run can describe.

    The frames stop at 4.8 s. The run changes at 6 s. api commits the first batch of the new run with its low
    mark (6 s). The frames return at 9 s, and engine reports the gap from 4.8 s. No later record of the new
    run can describe a time before the low mark that api stored for it.
    """
    log, j, rec = new_system()
    rec.start_run(T0, T0, 0)
    for t in range(T0, T0 + 5000, 200):
        rec.frame(t, t - T0, YES)
    rec.end_run(T0 + 6000, 6000)
    run2 = rec.start_run(T0 + 6000, T0 + 6000, 6000)
    low = None
    while len(j):
        b = j.batch(rec.low_mark(), max_records=10**6)
        j.confirm(b["start_id"], log.commit(b, T0 + 6500))
        if b["execution_id"] == run2:
            low = b["low_mark"]                                 # api stores it with the first records of the new run
    assert low is not None
    rec.gap(T0 + 4800, T0 + 9000, mono_ms=9000, reason="no_frames")
    rec.frame(T0 + 9000, 9000, YES)
    later = [r for _, r in j.batch(rec.low_mark(), max_records=10**6)["records"]]
    assert later and all(r["execution_id"] == run2 for r in later)
    early = [(r["type"], described_from(r) - T0) for r in later if described_from(r) < low]
    assert early == [], "a record of the new run describes a time before its start and before its low mark"


# ---------------------------------------------------------------------------------------------
# 4. timemodel.py: the offset after a backward step
# ---------------------------------------------------------------------------------------------

def test_two_small_backward_steps_keep_the_event_time_inside_its_uncertainty():
    """After a backward step, the uncertainty is the size of the step at least.

    The camera clock steps back 1.5 seconds two times, 2 seconds apart. Each step moves the offset by 1.3
    seconds. The event time is then 2.6 seconds above the camera time, and the record says 1.5 seconds.
    `anchor` (the path for a step above 2 seconds) uses the full distance to the clock source.
    """
    m = LiveTimeModel("camera", base_uncertainty_ms=50)
    m.anchor(1_000_000, 0)
    cam, s = 1_000_000, None
    for i in range(1, 21):
        cam += 200 - (1500 if i in (5, 15) else 0)
        s = m.stamp(i * 200, camera_utc_ms=cam)
        assert s.gap is None
    assert s.t_event - cam <= s.uncertainty_ms, (s.t_event - cam, s.uncertainty_ms)


def test_reconnect_does_not_move_the_event_time_away_from_a_camera_clock_that_did_not_step():
    """"After a backward step of the clock source, the new anchor is above the highest event time".

    The camera clock is 3 seconds ahead of the host clock, and it never steps. The stream reconnects after
    0.5 seconds, and the system stores an anchor with the UTC time of the host. `anchor` clamps that time
    and keeps the clamp as an offset for the camera time: the event time jumps 2.5 seconds ahead of the
    camera time, with no gap record, and each further reconnect adds to it.
    """
    m = LiveTimeModel("camera", base_uncertainty_ms=50)
    m.anchor(1_000_000, 0)
    for i in range(1, 6):
        assert m.stamp(i * 200, camera_utc_ms=1_003_000 + i * 200).t_event == 1_003_000 + i * 200
    m.anchor(1_001_500, 1500)                                   # the reconnect
    s = m.stamp(1700, camera_utc_ms=1_004_700)
    assert s.t_event == 1_004_700, s


# ---------------------------------------------------------------------------------------------
# 6. journal.py: a run that is complete before the next run starts is never removed
# ---------------------------------------------------------------------------------------------

def test_pending_loss_names_the_run_that_lost_records():
    """The pending loss holds the start ID and the first missing sequence number of the first run
    that lost records.

    Run 1 ends, and api confirms each record. Run 2 starts later (two run starts, 10 seconds apart). api
    stops, and the journal is full. Only run 2 lost records. The journal still holds run 1, with no record,
    and the pending loss names run 1 with a sequence number that no record ever had.
    """
    log, j = RecordsLog(), Journal("cam", ids())

    def rec(t, rtype="observation", body=None):
        return make_record(rtype, producer_id="p", stream="cam", execution_id=j.execution_id, t_event=t, body=body or {})

    j.start_run(0, 0)
    j.append(rec(0, "run", {"event": "start"}), 0)
    j.append(rec(500), 500)
    j.append(rec(900, "run", {"event": "end"}), 900)
    b = j.batch(0)
    j.confirm(b["start_id"], log.commit(b, 1000))               # run 1 is complete in the log
    j.start_run(10_000, 10_000)
    start2 = j.start_id
    j.append(rec(10_000, "run", {"event": "start"}), 10_000)
    j.append(rec(10_500), 10_500)
    assert j.is_full(70_500)                                    # api did not answer for 60 seconds
    j.overflow(70_500, 70_500, 10_000)
    assert (j.pending_loss["start_id"], j.pending_loss["first_missing_seq"]) == (start2, 1)


# ---------------------------------------------------------------------------------------------
# 7. recordslog.py, cleanup: the end of the removed time range can go backward
# ---------------------------------------------------------------------------------------------

def test_expired_answer_keeps_the_end_of_the_removed_time_range():
    """The answer with status 410 gives "the time range that is gone".

    The stream stops after 2 hours. Five minutes later a client deletes an old range, [0 s, 0.5 s): the
    deletion record has the event time 0.5 s. After 25 hours, one cleanup removes the records of the stream,
    and the next cleanup removes the deletion record. `cleanup` keeps the minimum for the start of the removed
    range, but it replaces the end: the answer then says that only the time up to 0.5 s is gone.
    """
    from vqcore.recordslog import Expired
    j, log = Journal("cam", ids()), RecordsLog()
    j.start_run(0, 0)
    for t in (1000, 2 * H, 2 * H + 1000):
        j.append(make_record("observation", producer_id="p", stream="cam", execution_id=j.execution_id, t_event=t), 0)
    b = j.batch(0)
    j.confirm(b["start_id"], log.commit(b, 2 * H + 2000))
    log.delete_range("cam", 0, 500, "op1", now_ms=2 * H + 300_000)
    assert log.cleanup(now_ms=27 * H + 3000) == 3               # the records of the stream
    assert log.cleanup(now_ms=27 * H + 400_000) == 1            # 10 minutes later: the deletion record
    try:
        log.read("cam", after=0, now_ms=27 * H + 400_000)
        raise AssertionError("the position is older than the log")
    except Expired as e:
        assert e.lost_from <= 1000 and e.lost_to >= 2 * H + 1000, (e.lost_from, e.lost_to)
