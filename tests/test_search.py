"""Late questions: the index of the picture vectors, and the rules for the check with the decision model."""
import numpy as np
import pytest

from vqcore.pictures import PictureStore
from vqcore.search import Index, late_question, moments
from vqcore.settings import DAY_MS, Settings
from vqcore.vectors import RECORD, WIDTH, VectorFiles

EACH = 2000


def vector(kind, seed=0):
    """A vector that points along the axis `kind`, with a little noise."""
    v = np.random.default_rng(seed).normal(0, 0.002, WIDTH)
    v[kind] += 1
    return v.astype(np.float16).tobytes()


def text(kind):
    return np.eye(WIDTH)[kind]


def stored(folder, stream="cam"):
    return [t for x in VectorFiles(folder / "vectors").read(stream, 0, 10**15) for t in x["t"].tolist()]


def store(tmp_path, n=100, special=(40, 41, 42), **settings):
    s = PictureStore(tmp_path, Settings(**settings))
    for k in range(n):
        s.add("cam", k * EACH, b"x", vector=vector(3 if k in special else 0, k))
    return s


def model(true, odd=()):
    """A decision model that knows the answer, with some wrong "yes" answers. It counts how often it looks at each picture."""
    seen = []

    def check(times):
        seen.extend(times)
        return [0.99 if t // EACH in true or t // EACH in odd else 0.01 for t in times]
    return check, seen


def ask(true, n=1000, candidates=None, odd=(), times=None, **more):
    times = [k * EACH for k in range(n)] if times is None else times
    check, seen = model(set(true), set(odd))
    out = late_question(times, [k * EACH for k in (candidates if candidates is not None else [*true][:1])], check, **more)
    assert len(seen) == len(set(seen)) == out.looked <= more.get("budget", 64)
    return out


# ---- the index ----

def test_the_index_finds_the_picture_that_fits(tmp_path):
    s = store(tmp_path)
    x = Index(tmp_path, "cam")
    times, scores, vectors, every = x.top(text(3), 0, 10**9)
    assert sorted(times) == list(every) == s.times("cam", 0, 10**9) and set(times[:3] // EACH) == {40, 41, 42} and list(scores) == sorted(scores, reverse=True)
    assert x.best(text(3), 0, 10**9, 5)[0][0] // EACH in (40, 41, 42)
    assert x.best(text(3), 0, 40 * EACH, 1)[0][0] // EACH < 40    # the end of the range is not in it
    assert x.best(text(3), 10**9, 10**10, 5)[0] == []
    assert Index(tmp_path, "other").best(text(3), 0, 10**9, 5)[0] == []


def test_the_best_pictures_of_many_days(tmp_path):
    s = PictureStore(tmp_path, Settings())
    for k in range(400):                                       # 20 days with 20 pictures each
        s.add("cam", k * DAY_MS // 20, b"x", vector=vector(3 if k in (7, 150, 399) else 0, k))
    assert len(list(s.vectors.read("cam", 0, 10**15))) == 20
    times, scores, _, every = Index(tmp_path, "cam", keep=5).top(text(3), 0, 10**15)
    assert len(every) == 400 and len(times) == 5 and set(times[:3] * 20 // DAY_MS) == {7, 150, 399}
    assert list(times) == list(Index(tmp_path, "cam", keep=1000).top(text(3), 0, 10**15)[0][:5])


def test_the_index_reads_what_the_engine_writes_later(tmp_path):
    s = store(tmp_path, special=())
    x = Index(tmp_path, "cam")
    s.add("cam", 100 * EACH, b"x", vector=vector(3))
    assert x.best(text(3), 0, 10**9, 1)[0] == [100 * EACH]


def test_a_delete_removes_the_vectors_too(tmp_path):
    s = store(tmp_path)
    secret = vector(3, 41)
    s.vectors.add("cam", 41 * EACH + 1, secret)                # a stop of the computer can leave a vector with no row
    s.delete("cam", 40 * EACH, 43 * EACH)
    assert stored(tmp_path) == s.times("cam", 0, 10**9) and 41 * EACH not in stored(tmp_path)
    assert not any(secret in p.read_bytes() for p in tmp_path.rglob("*") if p.is_file())
    s.delete("cam", 0, 10**9)
    assert stored(tmp_path) == [] and s.bytes == 0 and not list(tmp_path.rglob("*.vec"))


def test_the_thinning_and_the_window_remove_the_vectors_too(tmp_path):
    for name, settings, now in (("thin", {}, 130), ("window", {"memory_window": "24h"}, 3)):
        s = PictureStore(tmp_path / name, Settings(**settings))
        for t in range(0, now * DAY_MS, 6 * 3_600_000):
            s.add("cam", t, b"x", vector=vector(0))
        out = s.cleanup({"cam": now * DAY_MS})
        assert out["thinned"] + out["window"] > 0
        assert stored(tmp_path / name) == s.times("cam", 0, 10**15)
        assert sum(p.stat().st_size for p in (tmp_path / name).rglob("*.vec")) < 2 * RECORD.itemsize * len(stored(tmp_path / name)) + 1
        assert s.bytes == len(stored(tmp_path / name)) * (1 + RECORD.itemsize)


def test_a_file_with_a_part_of_a_record(tmp_path):
    s = store(tmp_path, n=3, special=())
    path = s.vectors.path("cam", 0)
    path.write_bytes(path.read_bytes() + b"part")
    assert stored(tmp_path) == [0, EACH, 2 * EACH]
    s.add("cam", 3 * EACH, b"x", vector=vector(3))
    assert stored(tmp_path) == [0, EACH, 2 * EACH, 3 * EACH] and Index(tmp_path, "cam").best(text(3), 0, 10**9, 1)[0] == [3 * EACH]


def test_the_second_vector_of_one_time_replaces_the_first(tmp_path):
    s = store(tmp_path, n=3, special=())
    s.add("cam", EACH, b"xy", event=True, vector=vector(3))
    assert sorted(stored(tmp_path)) == [0, EACH, 2 * EACH] and s.bytes == 4 + 3 * RECORD.itemsize
    with pytest.raises(ValueError, match="1536 bytes"):
        s.add("cam", 5 * EACH, b"x", vector=b"short")


def test_a_picture_without_a_vector_stays_a_picture(tmp_path):
    s = PictureStore(tmp_path, Settings())
    s.add("cam", 0, b"x")
    s.add("cam", EACH, b"x", vector=vector(0))
    assert s.times("cam", 0, 10**9) == [0, EACH] and stored(tmp_path) == [EACH]
    with pytest.raises(ValueError, match="stream name"):
        s.add("vectors", 0, b"x")


def test_the_places_of_the_list_show_different_moments():
    times = np.arange(30, 0, -1) * EACH                        # the best picture is the newest one
    v = np.stack([np.frombuffer(vector(0, k), np.float16) for k in range(30)])
    got = moments(times, v, 30)
    assert got == [60_000, 50_000, 40_000, 30_000, 20_000, 10_000]
    assert moments(times, v, 2) == [60_000, 50_000] and moments(times[:0], v[:0], 5) == []
    v[1] = np.frombuffer(vector(3), np.float16)                # another picture 2 seconds from the best one stays in the list
    assert moments(times, v, 3) == [60_000, 58_000, 50_000]


# ---- the check with the decision model ----

def test_an_event_has_its_start_and_its_end():
    out = ask(range(300, 340), candidates=[310])
    e, = out.events
    assert out.found and (e.after, e.first, e.last, e.before) == tuple(k * EACH for k in (299, 300, 339, 340))
    assert out.pictures == 1000 and out.longest_gap_ms == EACH and out.looked < 25 and e.p == 0.99


def test_one_yes_alone_is_not_an_event():
    out = ask([], candidates=[10, 50, 90], odd=[50])
    assert not out.found and out.single == [50 * EACH] and out.looked == 5


def test_two_pictures_are_sufficient():
    e, = ask([50, 51], candidates=[51]).events
    assert (e.first, e.last) == (50 * EACH, 51 * EACH)


def test_an_event_at_the_ends_of_the_range():
    out = ask([*range(0, 5), *range(995, 1000)], candidates=[2, 998])
    assert [(e.after, e.first // EACH, e.last // EACH, e.before) for e in out.events] == [(None, 0, 4, 5 * EACH), (994 * EACH, 995, 999, None)]


def test_two_candidates_of_one_event_give_one_event():
    e, = ask(range(300, 340), candidates=[305, 320, 335]).events
    assert (e.first, e.last) == (300 * EACH, 339 * EACH)


def test_an_event_does_not_go_across_a_time_without_pictures():
    times = [k * EACH for k in range(100)] + [60_000 + k * EACH for k in range(100, 200)]
    check = lambda ts: [0.99] * len(ts)                       # "yes" for each picture on the two sides
    e, = late_question(times, [98 * EACH], check).events
    assert (e.first, e.last, e.after, e.before) == (0, 99 * EACH, None, None)
    a, b = late_question(times, [98 * EACH, times[101]], check, budget=128).events
    assert (a.first, a.last, b.first, b.last) == (0, 99 * EACH, times[100], times[199])
    # More distance with more age, and an extra picture at an event, are not such a time.
    times = [k * 4 * EACH for k in range(50)] + [200 * EACH + k * EACH for k in range(50)] + [220 * EACH + 300]
    e, = late_question(sorted(times), [205 * EACH], check).events
    assert (e.first, e.last) == (0, 249 * EACH)


def test_the_budget_is_a_limit():
    out = ask(range(0, 1000), candidates=range(0, 1000, 5), budget=64)
    assert out.found and out.looked == 64
    out = ask(range(300, 340), candidates=[310], budget=1)
    assert out.looked == 1 and not out.found and out.single == [310 * EACH]


def test_old_pictures_have_a_large_distance():
    """After the thinning, no picture is near a hit. A high probability is then sufficient."""
    times = [k * EACH for k in range(0, 1000, 16)]
    check = lambda p: lambda ts: [p if t == times[10] else 0.0 for t in ts]
    sure = late_question(times, [times[10]], check(0.95))
    assert sure.found and sure.longest_gap_ms == 16 * EACH and sure.events[0].first == sure.events[0].last == times[10]
    assert not late_question(times, [times[10]], check(0.7)).found


def test_a_picture_that_is_gone_is_not_an_answer():
    out = late_question([0, EACH], [0, EACH], lambda ts: [None] * len(ts))
    assert not out.found and out.looked == 0 and out.pictures == 2


@pytest.mark.parametrize("times", [[], [0]])
def test_a_range_with_no_picture_or_one(times):
    out = late_question(times, times, lambda ts: [0.2] * len(ts))
    assert not out.found and out.pictures == len(times) and out.longest_gap_ms == 0


def test_a_second_model_removes_an_event_only_with_a_clear_no():
    from vqcore.search import Answer, Event, confirmed
    events = [Event(t, t + 2000, None, None, 0.9) for t in (0, 10_000, 20_000)] + [Event(30_000, 30_000, None, None, 0.9)]
    p = {0: 0.55, 2000: 0.7, 10_000: 0.2, 12_000: 0.9, 20_000: None, 22_000: None, 30_000: 0.0}
    seen = []
    a = confirmed(Answer(True, events, 40, 100, 2000, []), lambda times: seen.append(times) or [p[t] for t in times])
    assert [e.first for e in a.events] == [0, 20_000] and [e.first for e in a.removed] == [10_000, 30_000]
    assert a.found and a.looked == 45 and seen[-1] == [30_000]
    assert not confirmed(Answer(True, events[1:2], 40, 100, 2000, []), lambda times: [0.0] * len(times)).found


def test_a_vector_comes_only_after_its_picture_is_on_disk(tmp_path, monkeypatch):
    import os
    s = store(tmp_path, 2, ())
    monkeypatch.setattr(os, "replace", lambda *_: (_ for _ in ()).throw(OSError("the disk is full")))
    with pytest.raises(OSError):
        s.add("cam", 2 * EACH, b"x", vector=vector(0))
    assert stored(tmp_path) == [0, EACH]


def test_an_event_does_not_go_across_a_picture_with_the_answer_no():
    """The model saw picture 13 before the search for the end of the event. The steps of 1, 2, 4 pictures must not jump over it."""
    out = ask({10, 11, 12, 14, 15, 16}, n=30, candidates=[11, 13, 15])
    assert [(e.first // EACH, e.last // EACH) for e in out.events] == [(10, 12), (14, 16)]
    assert out.events[0].before == 13 * EACH == out.events[1].after


@pytest.mark.parametrize("seed", range(200))
def test_no_event_has_a_picture_inside_that_the_model_saw_without_a_yes(seed):
    """Random answers, and some pictures that are gone."""
    r = np.random.default_rng(seed)
    n = int(r.integers(8, 60))
    truth = r.choice([0.99, 0.01, None], n, p=[0.8, 0.12, 0.08]).tolist()
    seen = {}

    def check(times):
        seen.update({t: truth[t // EACH] for t in times})
        return [seen[t] for t in times]
    out = late_question([k * EACH for k in range(n)], (r.permutation(n)[:4] * EACH).tolist(), check, budget=24)
    for e in out.events:
        assert not [t for t, p in seen.items() if e.first < t < e.last and p != 0.99] and seen[e.first] == seen[e.last] == 0.99
        assert all(x is None or seen[x] != 0.99 for x in (e.after, e.before))
    assert out.looked == sum(p is not None for p in seen.values())
