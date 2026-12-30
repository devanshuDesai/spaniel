"""The settings of the user: memory window, frame rate, and picture rate."""
import random

import pytest

from vqcore.answer_state import AnswerState, Debounce
from vqcore.intervals import IntervalRevision, IntervalStore
from vqcore.settings import DAY_MS, Settings, highest_rate, window_ms

H = 3_600_000


def test_window_from_text():
    assert window_ms("unlimited") is None
    assert (window_ms("24h"), window_ms("1d"), window_ms("2w"), window_ms("1 y")) == (DAY_MS, DAY_MS, 14 * DAY_MS, 365 * DAY_MS)
    for bad in ("23h", "0d", "24", "-2d", "1.5d", "", "a week", 24):
        with pytest.raises(ValueError):
            window_ms(bad)


def test_limits_of_the_settings():
    s = Settings()
    assert s.window_ms is None and s.frame_rate == 5 and s.shortest_event_ms == 600 and s.shortest_past_event_ms == 2000
    assert Settings(frame_rate=10).shortest_event_ms == 300 and Settings(frame_rate=15, picture_rate=5).shortest_past_event_ms == 200
    for bad in ({"memory_window": "12h"}, {"frame_rate": 4}, {"frame_rate": 31}, {"frame_rate": 7.5}, {"picture_rate": 6}, {"picture_rate": 0},
                {"picture_disk_limit_gb": 0}, {"picture_memory": "no"}, {"frame_rate": True}):
        with pytest.raises(ValueError):
            Settings(**bad)


def test_settings_file(tmp_path):
    f = tmp_path / "settings.toml"
    f.write_text('memory_window = "30d"\nframe_rate = 10\npicture_rate = 2\n')
    assert Settings.load(f) == Settings(memory_window="30d", frame_rate=10, picture_rate=2)
    f.write_text('memory_windw = "30d"\n')
    with pytest.raises(ValueError, match="memory_windw"):
        Settings.load(f)


def test_disk_space_of_the_pictures():
    """The sizes that the documents give: 1.8 GB each day, 250 GB for one year, and 430 GB for ten years."""
    s = Settings()
    assert s.disk_gb(1) == pytest.approx(1.81, abs=0.01) and s.disk_gb(365) == pytest.approx(250, abs=8) and s.disk_gb(3650) == pytest.approx(430, abs=8)
    assert Settings(memory_window="24h").disk_gb(3650) == pytest.approx(1.81, abs=0.01)
    assert Settings(frame_rate=10, picture_rate=5).disk_gb(1) == pytest.approx(18.1, abs=0.1)


def test_highest_rate_of_a_gpu():
    """With the times of the RTX 5090 and the 4B model, and with these times multiplied by 4.4 for the reference GPU."""
    assert highest_rate(36.9, 40, 14.3) == 16
    assert highest_rate(4.4 * 36.9, 4.4 * 40, 4.4 * 14.3) == 0
    assert highest_rate(5, 40, 3) == 30


# ---- the window in the interval store ----

def put(s, n, t_on, t_off, value=True, question="q"):
    s.write("cam", IntervalRevision(f"run1:{question}:{n}", 1, "closed" if t_off else "open", question, value, t_on, t_on, t_off, "value_changed" if t_off else None), now_ms=t_off or t_on)


def test_no_limit_keeps_each_row():
    s = IntervalStore()
    put(s, 1, 0, 1000)
    assert s.cleanup("cam", event_now_ms=10 * 365 * DAY_MS, host_now_ms=10 * 365 * DAY_MS) == 0
    r = s.ever("cam", "q", 0, 2000)
    assert r.value and r.history_complete


def test_window_of_seven_days():
    s = IntervalStore(window_ms=window_ms("7d"))
    for day in range(10):
        put(s, day, day * DAY_MS, day * DAY_MS + H)
    now = 9 * DAY_MS + 2 * H
    assert s.cleanup("cam", now, now) == 3                     # the rows of day 0, 1 and 2 ended more than 7 days before now
    assert s.count_events("cam", "q", 0, now).value == 7
    assert not s.ever("cam", "q", 0, now).history_complete and s.ever("cam", "q", 3 * DAY_MS, now).history_complete
    with pytest.raises(ValueError, match="24 hours"):
        IntervalStore(window_ms=DAY_MS - 1)


def test_a_shorter_window_needs_a_confirmation(tmp_path):
    path = str(tmp_path / "i.db")
    IntervalStore(path, window_ms=window_ms("30d")).db.close()
    IntervalStore(path, window_ms=window_ms("1y")).db.close()          # longer: no question
    with pytest.raises(ValueError, match="memory window of 1y. A window of 1d deletes"):
        IntervalStore(path, window_ms=DAY_MS)
    IntervalStore(path).db.close()                                     # no limit
    with pytest.raises(ValueError, match="unlimited"):
        IntervalStore(path, window_ms=window_ms("1y"))
    IntervalStore(path, window_ms=DAY_MS, shorter=True).db.close()
    IntervalStore(path, window_ms=DAY_MS).db.close()                   # the confirmed window stays


def test_the_bounded_query_gives_the_rows_of_a_full_scan():
    """Random histories with intervals of no length, equal start times, gaps, and an open interval that a lost run left behind."""
    full = "SELECT id FROM intervals WHERE stream='cam' AND question=? AND value=? AND t_on < ? AND (t_off IS NULL OR t_off > ?) ORDER BY t_on, id"
    rnd = random.Random(3)
    for _ in range(60):
        s, t = IntervalStore(), 0
        for n in range(40):
            t += rnd.choice((0, 0, 5, 20))
            end = t + rnd.choice((0, 0, 3, 10, 50))
            put(s, n, t, None if rnd.random() < 0.05 else max(1, end), rnd.random() < 0.5, rnd.choice("qr"))
            t = max(1, end)
        for _ in range(60):
            t0 = rnd.randrange(-5, t + 5)
            t1, q, v = t0 + rnd.randrange(1, 60), rnd.choice("qr"), rnd.random() < 0.5
            assert sorted(r["id"] for r in s._rows("cam", q, t0, t1, v)) == sorted(r[0] for r in s.db.execute(full, (q, repr(v), t1, t0)))


def test_the_query_does_not_read_the_older_rows():
    s = IntervalStore()
    with s.db:
        s.db.executemany("INSERT INTO intervals(id, stream, question, value, t_on, t_off) VALUES(?, 'cam', 'q', 'True', ?, ?)",
                         ((f"r:q:{n}", n * 10, n * 10 + 5) for n in range(50_000)))
    steps = [0]
    s.db.set_progress_handler(lambda: steps.__setitem__(0, steps[0] + 1), 100)       # called each 100 steps of the SQLite program
    assert s.count_events("cam", "q", 499_900, 500_000).value == 10
    assert steps[0] < 10


# ---- the vote rule at a higher rate ----

def seen(rate, event_ms, offset_ms):
    """Does the stable answer become yes for an event of this length, with a model that is right on each frame?"""
    period = 1000 / rate
    s = AnswerState("yes_no", Debounce.for_inference_period(period))
    out = []
    for k in range(6 * rate):
        t = round(k * period)
        out += s.update(t, 3000 + offset_ms <= t < 3000 + offset_ms + event_ms)
    return any(tr.new is True for tr in out)


@pytest.mark.parametrize("rate", [5, 6, 10, 12, 15, 20, 25, 30])
def test_a_higher_rate_finds_a_shorter_event(rate):
    shortest = Settings(frame_rate=rate).shortest_event_ms
    assert all(seen(rate, shortest + 1, o) for o in range(0, 200, 7))            # each position between two frames
    assert not any(seen(rate, 1.9 * 1000 / rate, o) for o in range(0, 200, 7))   # two frames at most: never enough


def test_why_the_vote_window_holds_5_frames_at_each_rate():
    """With the window of 1,000 ms at 10 frames per second, a choice misses the event of 3 frames, and 3 scattered errors change a yes/no answer."""
    def new_values(qtype, debounce, votes):
        s = AnswerState(qtype, debounce)
        return {tr.new for i, v in enumerate(votes) for tr in s.update(i * 100, v)}
    old, new = Debounce(), Debounce.for_inference_period(100)
    event = ["A"] * 30 + ["B"] * 3 + ["A"] * 30
    assert new_values("choice", old, event) == {"A"} and new_values("choice", new, event) == {"A", "B"}
    errors = [i in (30, 33, 36) for i in range(60)]
    assert new_values("yes_no", old, errors) == {False, True} and new_values("yes_no", new, errors) == {False}
