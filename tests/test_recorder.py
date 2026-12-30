"""Recorder: traces of frame answers become records.

Also: equal records for equal input, and the operators on a recorded trace.
"""
import itertools
from collections import Counter

import pytest

from vqcore.intervals import IntervalRevision, IntervalStore
from vqcore.journal import Journal
from vqcore.recorder import QuestionSpec, StreamRecorder
from vqcore.recordslog import RecordsLog

T0 = 1_700_000_000_000 - 1_700_000_000_000 % 3_600_000 + 60_000      # one minute after a full UTC hour
H = 3_600_000
SYSTEM = {"model": "m@1", "fps": 5, "tokens": 144}


def ids(prefix="id"):
    c = itertools.count(1)
    return lambda: f"{prefix}{next(c)}"


def make(questions=None, prefix="id", **kw):
    questions = questions or [QuestionSpec("person", "yes_no"), QuestionSpec("cars", "count", seed=3)]
    j = Journal("cam", ids(prefix))
    return StreamRecorder("cam", "prod", j, SYSTEM, questions, **kw), j


def drain(journal):
    """All records in the journal, in sequence, and confirm them."""
    b = journal.batch(None, max_records=10**9)
    if b["records"]:
        journal.confirm(b["start_id"], b["records"][-1][0])
    return [r for _, r in b["records"]]


def play(rec, t_from, t_to, answer, mono0=0, step=200):
    for t in range(t_from, t_to, step):
        rec.frame(t, mono0 + t - t_from, answer(t))


def person(t_yes_from, t_yes_to):
    def f(t):
        yes = t_yes_from <= t < t_yes_to
        return {"person": (yes, yes, 0.95 if yes else 0.9), "cars": (2 if yes else 0, 2 if yes else 0, 0.8)}
    return f


def test_basic_trace():
    rec, j = make()
    run = rec.start_run(T0, host_ms=T0, mono_ms=0)
    play(rec, T0, T0 + 10_000, person(T0 + 2000, T0 + 6000))
    rec.end_run(T0 + 10_000, mono_ms=10_000)
    recs = drain(j)
    assert all(r["execution_id"] == run for r in recs)
    assert [r["type"] for r in recs[:4]] == ["run", "config", "question", "question"]
    assert recs[-1]["type"] == "run" and recs[-1]["body"]["event"] == "end"

    ev = [(r["t_event"] - T0, r["body"]["event"], r["body"]["new"]) for r in recs if r["type"] == "event" and r["question"] == "person"]
    assert ev == [(400, "answer.changed", False), (2400, "answer.on", True), (6400, "answer.off", False)]
    iv = [(r["body"]["id"], r["body"]["rev"], r["body"]["status"], r["body"]["value"], r["body"]["end_cause"])
          for r in recs if r["type"] == "interval" and r["question"] == "person"]
    assert iv == [
        (f"{run}:person:1", 1, "open", False, None), (f"{run}:person:1", 2, "closed", False, "value_changed"),
        (f"{run}:person:2", 1, "open", True, None), (f"{run}:person:2", 2, "closed", True, "value_changed"),
        (f"{run}:person:3", 1, "open", False, None), (f"{run}:person:3", 2, "closed", False, "run_ended")]
    on = next(r for r in recs if r["type"] == "event" and r["body"]["event"] == "answer.on")
    assert on["body"]["t_onset"] == T0 + 2000                  # the first frame that voted yes

    obs = [r for r in recs if r["type"] == "observation" and r["question"] == "person"]
    assert len(obs) == 10 and [r["body"]["slot"] for r in obs] == list(range(obs[0]["body"]["slot"], obs[0]["body"]["slot"] + 10))
    for r in recs:
        assert r["producer_id"] == "prod" and r["stream"] == "cam"


def test_observation_reports_the_answer_state_at_its_slot_time():
    rec, j = make()
    rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 30_000, person(T0 + 7000, T0 + 19_000))
    recs = drain(j)
    for q in ("person", "cars"):
        events = [(r["t_event"], r["body"]["new"]) for r in recs if r["type"] == "event" and r["question"] == q]
        for o in (r for r in recs if r["type"] == "observation" and r["question"] == q):
            want = None
            for t, new in events:
                if t <= o["t_event"]:
                    want = new
            assert o["body"]["stable"] == want
            assert o["body"]["stable_state"] == ("unknown" if want is None else "known")
            assert o["body"]["t_evidence"] is None or 0 <= o["t_event"] - o["body"]["t_evidence"] <= 200


def test_equal_input_gives_equal_records():
    """Equal input gives equal records: only the IDs of the run differ."""
    def run(prefix):
        rec, j = make(prefix=prefix)
        e = rec.start_run(T0, T0, 0)
        play(rec, T0, T0 + 60_000, person(T0 + 5000, T0 + 31_000))
        rec.end_run(T0 + 60_000, 60_000)
        text = repr(drain(j))
        assert e.startswith(prefix) and j.start_id.startswith(prefix)
        return text.replace(e, "RUN").replace(j.start_id, "START")
    assert run("first-run-") == run("second-run-")


def test_statistics_cover_the_run_exactly():
    """Fragments, and the sums of their times."""
    rec, j = make()
    start = T0 + 25_000                                        # the run starts inside a minute
    rec.start_run(start, start, 0)
    play(rec, start, start + 100_000, person(start + 10_000, start + 50_000))
    rec.set_system(start + 100_000, 100_000, {**SYSTEM, "overload_level": 1})    # inside a minute
    v1 = rec.q["person"].config_version
    play(rec, start + 100_000, start + 180_000, person(0, 0), mono0=100_000)
    rec.end_run(start + 180_000, 180_000)
    recs = drain(j)
    st = [r for r in recs if r["type"] == "stats" and r["question"] == "person"]
    spans = [(r["body"]["t_start"] - T0, r["body"]["t_end"] - T0) for r in st]
    assert spans == [(25_000, 60_000), (60_000, 120_000), (120_000, 125_000), (125_000, 180_000), (180_000, 205_000)]
    assert st[0]["body"]["scheduled_ms"] == 35_000
    assert len({r["config_version"] for r in st[:3]}) == 1 and len({r["config_version"] for r in st[3:]}) == 1
    assert st[2]["config_version"] != st[3]["config_version"]             # two fragments in one minute
    assert st[3]["config_version"] == v1
    assert sum(r["body"]["scheduled_ms"] for r in st) == 180_000
    assert all(r["body"]["known_ms"] + r["body"]["unknown_ms"] == r["body"]["scheduled_ms"] for r in st)
    assert sum(r["body"]["positive_ms"] for r in st) == 40_000  # yes from 10.4 s to 50.4 s
    assert sum(r["body"]["inference_frames"] for r in st) == 900
    assert len({r["execution_id"] for r in recs}) == 1          # no new run
    at_change = [r["type"] for r in recs if r["t_event"] == start + 100_000 and r["type"] in ("config", "stats")]
    assert Counter(at_change) == {"stats": 2, "config": 1}      # 1 config record and 1 statistics record for each question


def test_full_journal_starts_a_new_run():
    log = RecordsLog()
    rec, j = make()
    run1 = rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 5000, person(T0, T0 + 10**9))
    log.commit(b := j.batch(rec.low_mark()), now_ms=T0 + 5000)
    j.confirm(b["start_id"], b["records"][-1][0])
    committed = len(b["records"])
    open_since = rec.q["person"].tracker.open_interval.t_on
    # api does not answer for 61 seconds
    play(rec, T0 + 5000, T0 + 66_000, person(T0, T0 + 10**9), mono0=5000)
    assert rec.service(T0 + 66_000, T0 + 66_000, mono_ms=66_000) is True
    run2 = j.execution_id
    assert run2 != run1
    play(rec, T0 + 66_000, T0 + 130_000, person(T0, T0 + 10**9), mono0=66_000)
    log.commit(b := j.batch(rec.low_mark()), now_ms=T0 + 130_000)
    got = log.read("cam", 0, now_ms=T0 + 130_000, limit=10**6)["records"]
    assert [r["execution_id"] for r in got[:committed]] == [run1] * committed
    loss = got[committed]
    assert loss["type"] == "loss" and loss["execution_id"] == run1
    assert open_since == T0 + 400
    assert loss["body"]["low_mark"] == T0                       # the open minute fragment started before the interval
    assert loss["body"]["new_run_start"] == T0 + 66_000
    new = got[committed + 1:]
    assert all(r["execution_id"] == run2 for r in new)
    assert [r["type"] for r in new[:4]] == ["run", "config", "question", "question"]
    # the answer state continues: the new run opens its intervals at its start, with new IDs
    opens = [r for r in new if r["type"] == "interval" and r["t_event"] == T0 + 66_000]
    assert {r["body"]["id"] for r in opens} == {f"{run2}:person:1", f"{run2}:cars:1"}
    assert all(r["body"]["t_on"] == T0 + 66_000 for r in opens)
    # no fragment and no described time of the new run is before its start
    assert all(r.get("describes_from", r["t_event"]) >= T0 + 66_000 for r in new)
    stats = [r for r in new if r["type"] == "stats" and r["question"] == "person"]
    assert stats[0]["body"]["t_start"] == T0 + 66_000 and stats[0]["body"]["positive_ms"] == stats[0]["body"]["scheduled_ms"]
    assert not any(r["type"] == "event" for r in new)           # the stable answers did not change


def test_file_run_is_not_restarted():
    j = Journal("cam", ids(), kind="file")
    rec = StreamRecorder("cam", "prod", j, SYSTEM, [QuestionSpec("person", "yes_no")])
    run = rec.start_run(0, 0, 0)
    play(rec, 0, 70_000, lambda t: {"person": (True, True, 0.9)})
    assert j.is_full(70_000) and rec.service(70_000, 70_000, 70_000) is False
    assert j.execution_id == run


def test_forward_jump_of_the_clock():
    """One gap record, no statistics for the jumped range, and a new fragment at the new anchor."""
    rec, j = make()
    rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 10_000, person(T0, T0 + 10**9))
    rec.gap(T0 + 9800, T0 + 309_800, mono_ms=10_000, reason="clock_jump", jump=True)   # a jump of 5 minutes
    play(rec, T0 + 309_800, T0 + 320_000, person(T0, T0 + 10**9), mono0=10_000)
    rec.end_run(T0 + 320_000, 20_200)
    recs = drain(j)
    gaps = [r for r in recs if r["type"] == "gap"]
    assert len(gaps) == 1
    assert gaps[0]["body"] == {"kind": "source", "t_start": T0 + 9800, "t_end": T0 + 309_800, "reason": "clock_jump"}
    lo, hi = T0 + 9800, T0 + 309_800
    for r in recs:
        if r["type"] == "stats":
            assert r["body"]["t_end"] <= lo or r["body"]["t_start"] >= hi
        if r["type"] == "observation":
            assert not lo < r["t_event"] < hi
    st = [r["body"] for r in recs if r["type"] == "stats" and r["question"] == "person"]
    assert sum(b["scheduled_ms"] for b in st) == 9800 + 10_200
    assert any(b["t_start"] == hi for b in st)
    closes = [r["body"]["end_cause"] for r in recs if r["type"] == "interval" and r["t_event"] == lo]
    assert closes == ["stream_gap", "stream_gap"]


def test_gap_with_no_frames_is_scheduled_and_unknown():
    rec, j = make([QuestionSpec("person", "yes_no")])
    rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 10_000, lambda t: {"person": (True, True, 0.9)})
    rec.gap(T0 + 9800, T0 + 15_000, mono_ms=15_000, reason="no_frames")
    play(rec, T0 + 15_000, T0 + 20_000, lambda t: {"person": (True, True, 0.9)}, mono0=15_000)
    rec.end_run(T0 + 20_000, 20_000)
    recs = drain(j)
    obs = {r["t_event"] - T0: r["body"] for r in recs if r["type"] == "observation"}
    inside = [b for t, b in obs.items() if 10_100 < t < 15_000]
    assert inside and all(b["stable_state"] == "unknown" and b["reason"] == "stale_evidence" for b in inside)
    st = [r["body"] for r in recs if r["type"] == "stats"]
    assert sum(b["scheduled_ms"] for b in st) == 20_000         # the time of the gap is scheduled time
    assert sum(b["unknown_ms"] for b in st) == 400 + (15_400 - 9800)
    assert [r["body"]["reason"] for r in recs if r["type"] == "gap"] == ["no_frames"]


def test_gap_records_are_two_seconds_apart():
    """A second gap extends the open record."""
    rec, j = make([QuestionSpec("person", "yes_no")])
    rec.start_run(T0, T0, 0)
    t = T0
    for i in range(10):                                         # a short gap each 600 ms
        rec.frame(t, t - T0, {"person": (True, True, 0.9)})
        rec.gap(t + 200, t + 400, mono_ms=t + 400 - T0, reason="no_frames")
        t += 600
    rec.frame(t, t - T0, {"person": (True, True, 0.9)})
    rec.end_run(t + 5000, t + 5000 - T0)
    gaps = [r for r in drain(j) if r["type"] == "gap"]
    assert 1 < len(gaps) <= 4
    assert gaps[0]["body"]["t_start"] == T0 + 200 and gaps[-1]["body"]["t_end"] == T0 + 9 * 600 + 400
    spans = [(g["body"]["t_start"], g["body"]["t_end"]) for g in gaps]
    assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:]))  # the records do not overlap


def test_largest_rates():
    """8 questions that change at each frame stay inside the admission rate."""
    qs = [QuestionSpec(f"q{i}", "choice", seed=i) for i in range(8)]
    rec, j = make(qs)
    rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 120_000, lambda t: {q.qid: ("AB"[(t // 200) % 2], "AB"[(t // 200) % 2], 0.6) for q in qs})
    recs = drain(j)
    per_second = Counter((r["t_event"] - T0) // 1000 for r in recs if r["type"] in ("observation", "event", "interval"))
    assert max(per_second.values()) <= 8 * 5                    # a limit of 5 for each question
    assert max(per_second.values()) >= 8 * 3                    # the input does reach a high rate
    changes = Counter((r["question"], (r["t_event"] - T0) // 1000) for r in recs if r["type"] == "event")
    assert max(changes.values()) <= 2                           # two changes in one clock second are 1 second apart
    for q in qs:
        times = [r["t_event"] for r in recs if r["type"] == "event" and r["question"] == q.qid]
        assert all(b - a >= 1000 for a, b in zip(times, times[1:]))
    total = Counter((r["t_event"] - T0) // 1000 for r in recs)
    assert max(v for s, v in total.items() if s > 0) <= 54      # the admission rate for 8 questions


def test_hour_checkpoint():
    """The checkpoint follows each statistics record for the time before its hour."""
    rec, j = make()
    start = T0 + H - 60_000 - 30_000                            # 30 seconds before the next full hour
    hour = T0 - 60_000 + H
    rec.start_run(start, start, 0)
    play(rec, start, start + 60_000, person(start + 2000, start + 10**9))
    b = j.batch(None, max_records=10**9)
    recs = [r for _, r in b["records"]]
    cp = [i for i, r in enumerate(recs) if r.get("checkpoint")]
    assert len(cp) == 2 + 2 + 2 and cp == list(range(cp[0], cp[0] + 6))    # run, config, 2 questions, 2 open intervals
    group = recs[cp[0]:cp[-1] + 1]
    assert [r["type"] for r in group] == ["run", "config", "question", "question", "interval", "interval"]
    assert all(r["t_event"] == hour for r in group) and group[0]["body"]["group"] == 6
    assert {r["body"]["id"] for r in group[4:]} == {rec.q[q].tracker.open_interval.interval_id for q in ("person", "cars")}
    before = [i for i, r in enumerate(recs) if r["type"] == "stats" and r["body"]["t_end"] <= hour]
    assert len(before) == 2 and max(before) < cp[0]
    small = j.batch(None, max_records=cp[0] + 1)                # a batch that would end inside the group
    assert len(small["records"]) == cp[-1] + 1
    closes_after = [r for r in recs[cp[-1] + 1:] if r["type"] == "interval"]
    assert closes_after == []                                   # the intervals stay open across the hour


def test_low_mark_follows_the_oldest_open_thing():
    rec, j = make([QuestionSpec("person", "yes_no")])
    rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 200_000, lambda t: {"person": (True, True, 0.9)})
    assert rec.low_mark() == T0 + 400                           # the interval is open since the third vote
    assert j.low_mark(rec.low_mark()) <= T0 + 400
    drain(j)
    rec.gap(T0 + 199_800, T0 + 205_000, 205_000, "no_frames")   # the interval closes
    assert rec.low_mark() == T0 + 180_000                       # the start of the open minute fragment


def test_operators_on_a_recorded_trace():
    """The interval records of the log fill the interval store, and the operators give exact values."""
    log, store = RecordsLog(), IntervalStore()
    rec, j = make([QuestionSpec("person", "yes_no"), QuestionSpec("door_open", "yes_no", seed=5)])
    rec.start_run(T0, T0, 0)
    def answers(t):
        s = (t - T0) // 1000
        person = 10 <= s < 40 or 70 <= s < 75
        door = 20 <= s < 30
        return {"person": (person, person, 0.9), "door_open": (door, door, 0.9)}
    play(rec, T0, T0 + 100_000, answers)
    rec.gap(T0 + 99_800, T0 + 103_000, 103_000, "no_frames")
    play(rec, T0 + 103_000, T0 + 110_000, answers, mono0=103_000)
    log.commit(j.batch(rec.low_mark(), max_records=10**9), now_ms=T0 + 110_000)
    for r in log.read("cam", 0, now_ms=T0 + 110_000, limit=10**6)["records"]:
        if r["type"] == "interval":
            b = r["body"]
            store.write("cam", IntervalRevision(b["id"], b["rev"], b["status"], r["question"], b["value"], b["t_on"],
                                                b["t_onset"], b["t_off"], b["end_cause"]), now_ms=T0 + 110_000)
        elif r["type"] == "gap":
            store.write_gap("cam", r["body"]["t_start"], r["body"]["t_end"], r["body"]["reason"], now_ms=T0 + 110_000)
    t0, t1 = T0, T0 + 110_000
    assert store.count_events("cam", "person", t0, t1).value == 2
    assert store.total_time("cam", "person", t0, t1).value == 30_000 + 5000
    assert store.first("cam", "person", t0, t1).value == T0 + 10_400
    assert store.before("cam", "person", "door_open", t0, t1).value is True
    assert store.during("cam", "door_open", "person", t0, t1).value is True
    assert store.ever("cam", "door_open", T0 + 50_000, t1).value is False
    assert store.total_time("cam", "door_open", t0, t1).value == 10_000
    assert store.state("cam", "person", T0 + 109_000) is False
    r = store.ever("cam", "person", t0, t1)
    assert [(g["t_start"] - T0, g["t_end"] - T0) for g in r.gaps] == [(99_800, 103_000)]
    no_person = store.total_time("cam", "person", t0, t1, value=False)
    assert no_person.value == 100_000 - 400 - 35_000 - 200 + (110_000 - 103_400)


def test_sample_time_below_the_inference_period_is_refused():
    with pytest.raises(ValueError):
        make([QuestionSpec("person", "yes_no", sample_ms=1000)], inference_period_ms=2000)


def test_low_frame_rate_stream_uses_the_newest_frame():
    """At 1 inference frame each second, no slot starts an inference."""
    from vqcore.answer_state import Debounce
    d = Debounce.for_inference_period(1000)
    qs = [QuestionSpec(f"q{i}", "yes_no", seed=i, debounce=d) for i in range(3)]
    rec, j = make(qs, inference_period_ms=1000)
    rec.start_run(T0, T0, 0)
    play(rec, T0, T0 + 30_000, lambda t: {q.qid: (True, True, 0.9) for q in qs}, step=1000)
    obs = [r for r in drain(j) if r["type"] == "observation"]
    assert len({r["t_event"] % 1000 for r in obs}) > 3          # the questions have different slot offsets
    for r in obs:
        assert r["body"]["t_evidence"] == r["t_event"] - r["t_event"] % 1000   # the newest frame at or before the slot
    late = [r for r in obs if r["t_event"] >= T0 + 3000]
    assert all(r["body"]["stable_state"] == "known" for r in late)
