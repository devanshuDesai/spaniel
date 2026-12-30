"""The picture memory: the rate, the memory window, the thinning, the disk limit, and deletes."""
import pytest

from vqcore.pictures import PictureStore
from vqcore.settings import DAY_MS, Settings

H = 3_600_000


def files(s):
    return sorted(int(p.stem) for p in s.folder.rglob("*.webp"))


def fill(s, days, each=2 * H, size=10, stream="cam"):
    """One picture each 2 hours, so a test with years of history is fast."""
    for t in range(0, days * DAY_MS, each):
        s.add(stream, t, b"x" * size)


def agree(s, stream="cam"):
    """The index, the files, and the byte count agree."""
    times = s.times(stream, 0, 10**15)
    assert files(s) == times and s.bytes == sum(p.stat().st_size for p in s.folder.rglob("*.webp"))
    return times


@pytest.mark.parametrize("rate, each", [(0.5, 2000), (1, 1000), (5, 200), (10, 100)])
def test_the_rate_selects_the_frames(tmp_path, rate, each):
    s = PictureStore(tmp_path, Settings(frame_rate=10, picture_rate=rate))
    for k in range(100):                                       # 10 seconds at 10 frames per second
        if s.due("cam", k * 100):
            s.add("cam", k * 100, b"x")
    assert agree(s) == list(range(0, 10_000, each))


def test_a_new_start_continues_the_schedule(tmp_path):
    s = PictureStore(tmp_path, Settings())
    s.add("cam", 4100, b"one")
    s.db.close()
    s = PictureStore(tmp_path, Settings())
    assert not s.due("cam", 5900) and s.due("cam", 6000) and s.bytes == 3
    s.add("cam", 6000, b"two")
    assert s.db.execute("SELECT n FROM pictures ORDER BY t").fetchall() == [(0,), (1,)]
    assert s.read("cam", 4100) == b"one" and s.read("cam", 4101) is None


def test_the_window_removes_the_files_too(tmp_path):
    s = PictureStore(tmp_path, Settings(memory_window="24h"))
    fill(s, 3)
    out = s.cleanup({"cam": 3 * DAY_MS})
    assert out == {"window": 24, "thinned": 0, "over_limit": 0, "full_days": 60}
    assert agree(s) == list(range(2 * DAY_MS, 3 * DAY_MS, 2 * H))
    assert not (tmp_path / "cam" / "0").exists()               # no empty folder stays
    s.db.close()
    PictureStore(tmp_path, Settings()).db.close()
    with pytest.raises(ValueError, match="deletes older history"):
        PictureStore(tmp_path, Settings(memory_window="24h"))


def test_the_window_is_for_each_stream(tmp_path):
    s = PictureStore(tmp_path, Settings(memory_window="24h"))
    fill(s, 1, stream="a"), fill(s, 1, stream="b")
    s.cleanup({"a": 5 * DAY_MS})
    assert not s.times("a", 0, 10**15) and len(s.times("b", 0, 10**15)) == 12


def test_thinning_with_age(tmp_path):
    """All pictures stay for 60 days. From 60 to 120 days one of 2 stays, from 120 to 240 days one of 4, and so on."""
    s = PictureStore(tmp_path, Settings())
    fill(s, 300)
    now = 300 * DAY_MS
    s.cleanup({"cam": now})
    t = agree(s)
    count = lambda young, old: sum(young * DAY_MS < now - x <= old * DAY_MS for x in t)
    assert (count(0, 59), count(60, 120), count(120, 240), count(240, 300)) == (59 * 12, 60 * 6, 120 * 3, 90)
    before = len(t)
    assert s.cleanup({"cam": now})["thinned"] == 0 and len(s.times("cam", 0, now)) == before        # a second cleanup removes nothing


def test_thinning_in_steps_gives_the_same_pictures_as_one_step(tmp_path):
    a, b = PictureStore(tmp_path / "a", Settings()), PictureStore(tmp_path / "b", Settings())
    for day in range(0, 260, 13):
        for t in range(day * DAY_MS, (day + 13) * DAY_MS, 6 * H):
            a.add("cam", t, b"x"), b.add("cam", t, b"x")
        a.cleanup({"cam": (day + 13) * DAY_MS})
    b.cleanup({"cam": 260 * DAY_MS})
    assert agree(a) == agree(b)


def test_an_event_picture_stays_one_step_longer(tmp_path):
    s = PictureStore(tmp_path, Settings())
    for n in range(40):
        s.add("cam", n * 1000, b"x"), s.add("cam", n * 1000 + 500, b"x", event=True)
    left = lambda days: (s.cleanup({"cam": days * DAY_MS}), [sum(t % 1000 == r for t in agree(s)) for r in (0, 500)])[1]
    assert left(59) == [40, 40] and left(61) == [20, 40] and left(121) == [10, 20] and left(241) == [5, 10]


def test_a_schedule_picture_and_an_event_at_the_same_time(tmp_path):
    s = PictureStore(tmp_path, Settings())
    s.add("cam", 2000, b"abc")
    s.add("cam", 2000, b"abcde", event=True)
    assert agree(s) == [2000] and s.bytes == 5
    assert s.db.execute("SELECT event FROM pictures").fetchall() == [(1,)]


def test_the_disk_limit_thins_earlier_and_keeps_the_oldest_time(tmp_path):
    s = PictureStore(tmp_path, Settings())
    fill(s, 60, size=1000)                                     # 720 pictures
    s.limit = 400_000
    out = s.cleanup({"cam": 60 * DAY_MS})
    assert s.bytes <= s.limit and out["over_limit"] == 0 and out["full_days"] == 15
    t = agree(s)
    assert t[0] == 0 and sum(x >= 46 * DAY_MS for x in t) == 14 * 12           # the past has fewer pictures, and the last days have all


def test_a_very_small_limit_removes_the_oldest_pictures(tmp_path):
    s = PictureStore(tmp_path, Settings())
    fill(s, 3, size=1000)
    s.limit = 8000
    out = s.cleanup({"cam": 3 * DAY_MS})
    assert out["over_limit"] > 0 and s.bytes <= 8000 and agree(s)[-1] == 3 * DAY_MS - 2 * H
    with pytest.raises(ValueError, match="one day of pictures"):
        PictureStore(tmp_path / "x", Settings(frame_rate=10, picture_rate=10, picture_disk_limit_gb=20))


def test_delete_call_and_a_row_with_no_file(tmp_path):
    s = PictureStore(tmp_path, Settings())
    fill(s, 1)
    s.path("cam", 2 * H).unlink()                              # a crash between the row and the file
    assert s.read("cam", 2 * H) is None
    assert s.delete("cam", 0, 6 * H) == 3                      # 0, 2 and 4 hours
    assert agree(s)[0] == 6 * H
    for bad in ("../x", "a/b", "", "x" * 65):
        with pytest.raises(ValueError):
            s.add(bad, 0, b"x")


def test_the_writer_process(tmp_path):
    """The pictures of 2 seconds at 10 frames per second, with an event between two pictures of the schedule."""
    torch = pytest.importorskip("torch")
    from vqengine.picture_writer import Pictures
    w = Pictures(tmp_path, Settings(frame_rate=10, picture_rate=2), "cam", (108, 192), start_ms=1_000_000, buffers=30)
    w.start()
    for k in range(20):
        w.take(k * 100, torch.full((108, 192, 3), k, dtype=torch.uint8), event=k == 7)
    assert w.close() is None and w.lost == 0 and len(w.ms) == 5
    s = PictureStore(tmp_path, Settings(frame_rate=10, picture_rate=2))
    assert agree(s) == [1_000_000, 1_000_500, 1_000_700, 1_001_000, 1_001_500]
    assert s.read("cam", 1_000_700)[8:12] == b"WEBP"


def test_the_writer_loses_a_picture_and_never_waits(tmp_path):
    torch = pytest.importorskip("torch")
    from vqengine.picture_writer import Pictures
    w = Pictures(tmp_path, Settings(), "cam", (8, 8), start_ms=0, buffers=2)       # the process does not run
    with pytest.warns(UserWarning, match="not in the memory") as told:
        for k in range(5):
            w.take(k * 2000, torch.zeros(8, 8, 3, dtype=torch.uint8))
    assert w.lost == 3 and len(told) == 1


def test_the_writer_reports_its_errors(tmp_path):
    torch = pytest.importorskip("torch")
    from vqengine.picture_writer import Pictures
    PictureStore(tmp_path, Settings(memory_window="30d")).db.close()
    w = Pictures(tmp_path, Settings(memory_window="24h"), "cam", (8, 8), start_ms=0)
    with pytest.raises(RuntimeError, match="Confirm the shorter window"):
        w.start()
    assert "Confirm the shorter window" in w.close()
    w = Pictures(tmp_path, Settings(memory_window="30d"), "cam", (8, 8), start_ms=0)
    w.start()
    w.process.kill()                                          # as the system does when the memory is full
    w.process.join(10)
    with pytest.raises(RuntimeError, match="the process stopped"):       # at the first picture, and not after all buffers are full
        w.take(0, torch.zeros(8, 8, 3, dtype=torch.uint8))
    assert w.close() == "the process stopped"
