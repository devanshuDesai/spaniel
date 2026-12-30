"""Minute fragments, interval revisions, the interval store, and the operators."""
import pytest

from vqcore.answer_state import Transition
from vqcore.intervals import IntervalStore, IntervalTracker
from vqcore.stats import StatsAccumulator

H = 3_600_000


# ---- fragments ----

def test_minute_with_no_change_is_one_fragment():
    a = StatsAccumulator(0)
    assert a.advance(59_999) == []
    (f,) = a.advance(60_000)
    assert (f.t_start, f.t_end, f.scheduled_ms, f.unknown_ms, f.known_ms) == (0, 60_000, 60_000, 60_000, 0)


def test_start_inside_a_minute():
    """The first fragment is shorter than a minute."""
    a = StatsAccumulator(25_000)
    (f,) = a.advance(60_000)
    assert (f.t_start, f.t_end, f.scheduled_ms) == (25_000, 60_000, 35_000)


def test_configuration_change_inside_a_minute():
    """Two fragments in one minute."""
    a = StatsAccumulator(0)
    (f1,) = a.cut(30_000)
    (f2,) = a.advance(60_000)
    assert (f1.t_start, f1.t_end) == (0, 30_000) and (f2.t_start, f2.t_end) == (30_000, 60_000)
    assert a.cut(60_000) == []                                   # a cut at a border makes no empty fragment


def test_known_unknown_and_positive_time():
    a = StatsAccumulator(0)
    a.set_value(10_000, True)
    a.set_value(40_000, False)
    (f,) = a.advance(60_000)
    assert (f.unknown_ms, f.known_ms, f.positive_ms, f.value_ms_sum) == (10_000, 50_000, 30_000, 0)


def test_count_sum_and_value_across_a_minute_border():
    a = StatsAccumulator(0)
    a.set_value(0, 2)
    a.set_value(30_000, 4)
    f1, f2 = a.advance(120_000)
    assert f1.value_ms_sum == 2 * 30_000 + 4 * 30_000 and f1.positive_ms == 0
    assert f2.value_ms_sum == 4 * 60_000 and f2.known_ms == 60_000


def test_frames_and_histogram():
    a = StatsAccumulator(0)
    for p in (0.05, 0.95, 1.0, None):
        a.frame(1000, p)
    (f,) = a.advance(60_000)
    assert f.inference_frames == 4 and f.p_hist[0] == 1 and f.p_hist[9] == 2 and sum(f.p_hist) == 3


def test_jumped_range_is_not_scheduled_time():
    """No fragment covers the jumped range."""
    a = StatsAccumulator(60_000)
    a.set_value(60_000, True)
    (f1,) = a.cut(100_000, resume_at=105_000)
    (f2,) = a.advance(120_000)
    assert (f1.t_start, f1.t_end) == (60_000, 100_000)
    assert (f2.t_start, f2.t_end, f2.scheduled_ms, f2.positive_ms) == (105_000, 120_000, 15_000, 15_000)


# ---- interval revisions ----

def test_tracker_makes_revisions_with_stable_ids():
    tr = IntervalTracker("run1", "q")
    (o,) = tr.on_transition(Transition(1000, None, True, 600, "votes"))
    assert (o.interval_id, o.revision, o.status, o.t_on, o.t_onset) == ("run1:q:1", 1, "open", 1000, 600)
    c, o2 = tr.on_transition(Transition(5000, True, False, 4600, "votes"))
    assert (c.interval_id, c.revision, c.status, c.t_off, c.end_cause) == ("run1:q:1", 2, "closed", 5000, "value_changed")
    assert (o2.interval_id, o2.value) == ("run1:q:2", False)
    (c2,) = tr.on_transition(Transition(9000, False, None, None, "ttl"))
    assert c2.end_cause == "became_unknown" and tr.open_interval is None
    tr.on_transition(Transition(9500, None, True, 9100, "votes"))
    (c3,) = tr.on_transition(Transition(9900, True, None, None, "gap"))
    assert c3.end_cause == "stream_gap"
    with pytest.raises(ValueError):
        tr.close(1, "no such cause")


# ---- store and operators ----

@pytest.fixture
def store():
    """q: yes in [1000, 5000), [8000, 9000), and from 12000. b: yes in [3000, 4000). c: yes in [6000, 7000)."""
    s = IntervalStore(window_ms=24 * H)
    def play(question, spans):
        tr = IntervalTracker("run1", question)
        for t_on, t_off in spans:
            for rev in tr.open(t_on, True, t_on - 400):
                s.write("cam", rev, now_ms=t_on)
            if t_off is not None:
                for rev in tr.close(t_off, "value_changed"):
                    s.write("cam", rev, now_ms=t_off)
    play("q", [(1000, 5000), (8000, 9000), (12000, None)])
    play("b", [(3000, 4000)])
    play("c", [(6000, 7000)])
    s.write_gap("cam", 6000, 7000, "no_frames", now_ms=7000)
    return s


def test_ever_and_since(store):
    assert store.ever("cam", "q", 0, 20_000).value is True
    assert store.ever("cam", "q", 5000, 8000).value is False      # intervals are half-open
    assert store.ever("cam", "q", 4999, 5000).value is True
    assert store.since("cam", "q", 9000, 11_000).value is False
    assert store.ever("cam", "none", 0, 20_000).value is False


def test_count_and_total_time(store):
    assert store.count_events("cam", "q", 0, 20_000).value == 3
    assert store.count_events("cam", "q", 2000, 20_000).value == 2  # the first interval started before the range
    assert store.total_time("cam", "q", 0, 10_000).value == 5000
    assert store.total_time("cam", "q", 0, 15_000).value == 8000    # the open interval lasts to the end of the range
    assert store.total_time("cam", "q", 3000, 8500).value == 2500
    r = store.total_time("cam", "q", 0, 10_000)
    assert [x["id"] for x in r.rows] == ["run1:q:1", "run1:q:2"]    # the rows that support the value


def test_first_last_before_during(store):
    assert store.first("cam", "q", 0, 20_000).value == 1000
    assert store.last("cam", "q", 0, 20_000).value == 12_000
    assert store.first("cam", "q", 2000, 20_000).value == 8000
    assert store.before("cam", "q", "b", 0, 20_000).value is True
    assert store.before("cam", "b", "q", 0, 20_000).value is False
    assert store.during("cam", "b", "q", 0, 20_000).value is True
    assert store.during("cam", "c", "q", 0, 20_000).value is False


def test_state_operators(store):
    assert store.for_at_least("cam", "q", 2000, now=15_000).value is True
    assert store.for_at_least("cam", "q", 3000, now=15_000).value is False   # longer than, not equal to
    assert store.for_at_least("cam", "b", 100, now=15_000).value is False
    assert store.state("cam", "q", 15_000) is True and store.state("cam", "b", 15_000) is False
    assert store.and_("cam", "q", "b", 15_000) is False
    assert store.or_("cam", "q", "b", 15_000) is True
    assert store.not_("cam", "b", 15_000) is True


def test_result_names_the_gaps_in_its_range(store):
    r = store.ever("cam", "q", 0, 20_000)
    assert r.gaps == [{"t_start": 6000, "t_end": 7000, "reason": "no_frames"}] and r.history_complete
    assert store.ever("cam", "q", 7000, 20_000).gaps == []


def test_higher_revision_replaces_the_row(store):
    n = store.db.execute("SELECT count(*) FROM intervals WHERE question='q'").fetchone()[0]
    assert n == 3


def test_retention_by_event_time_and_by_write_time(store):
    assert store.cleanup("cam", event_now_ms=24 * H + 4001, host_now_ms=24 * H) == 1     # b ended at 4000
    r = store.ever("cam", "q", 0, 20_000)
    assert r.history_complete is False and r.oldest_time == 4000     # the end time of the removed row
    assert store.ever("cam", "q", 4000, 20_000).history_complete is True
    assert store.cleanup("cam", event_now_ms=20_000, host_now_ms=25 * H + 8000) == 2     # written at 5000 and 7000
    assert store.count_events("cam", "q", 0, 20_000).value == 2
    assert store.state("cam", "q", 15_000) is True               # an open interval is never removed by age


def test_row_limit_removes_the_oldest_rows():
    """At the row limit, the oldest rows go first, and the result says so."""
    s = IntervalStore(limit_rows=5)
    tr = IntervalTracker("run1", "q")
    for i in range(8):
        for rev in tr.open(i * 1000, True) + tr.close(i * 1000 + 500, "value_changed"):
            s.write("cam", rev, now_ms=i * 1000)
    assert s.cleanup("cam", event_now_ms=8000, host_now_ms=8000) == 3
    r = s.count_events("cam", "q", 0, 8000)
    assert (r.value, r.history_complete, r.oldest_time) == (5, False, 2500)
    assert s.count_events("cam", "q", 2500, 8000).history_complete is True


def test_restart_closes_open_intervals(store):
    assert store.interrupt_open("cam", t_last_evidence=14_800, now_ms=99_000) == 1
    row = store.db.execute("SELECT t_off, end_cause FROM intervals WHERE id='run1:q:3'").fetchone()
    assert row == (14_800, "interrupted")
    assert store.state("cam", "q", 15_000) is False


def test_deletion_makes_the_history_not_complete(store):
    """An operator result for a deleted time says that its history is not complete."""
    assert store.mark_deleted("cam", 2000, 3500, now_ms=50_000) == 2          # q:1 and b:1 overlap the range
    assert store.ever("cam", "q", 0, 20_000).history_complete is False
    assert store.ever("cam", "q", 8000, 20_000).history_complete is True
