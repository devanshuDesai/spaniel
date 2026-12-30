"""The live benchmark with a virtual clock and with programs that only take time. No model and no GPU."""
import argparse
import collections
import math
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from benchmarks import live_load as run_live
from vqengine import engine as engine_module
from vqengine.questions import L4_ROWS

CELLS = 18 * 32
FIRST = 25                                                    # frames before the measurement at 5 frames per second


class Clock:
    def __init__(self):
        self.ms = 1000.0

    def perf(self):
        return self.ms / 1000

    def now(self):
        return self.ms


class FakeTracks:
    """The bookkeeping of `LiveTracks`, with a record of the frames that each new object saw."""

    def __init__(self, places, spend):
        self.places, self.spend, self.ids, self.seen, self.log, self.newest = places, spend, [], [], [], lambda: None

    free = property(lambda self: self.places - len(self.ids))

    def frame(self, image):
        return (None, torch.zeros(max(1, len(self.ids)), 6 + CELLS)) if self.ids else None

    def start(self, k, box):
        self.spend("start")
        self.seen = [k]

    def follow(self, k):
        self.spend("follow")
        self.seen.append(k)

    def join(self, name):
        assert self.free > 0
        self.ids.append(name)
        self.log.append((name, self.seen, self.newest()))

    def remove(self, name):
        self.ids.remove(name)


@pytest.fixture
def build(monkeypatch):
    """Returns a function that makes a run with stage times `factor` times as long as the times on the RTX 5090."""
    def make(factor, load="L4", objects=None, reduce=False, lose=(), find="check", fps=5, open_phrase=(), say=None):
        clock, windows, patches, looks = Clock(), [], torch.zeros(1), []
        monkeypatch.setattr(run_live, "now_ms", clock.now)
        monkeypatch.setattr(run_live.time, "perf_counter", clock.perf)
        cost = {"frame": 21.3, "start": 5.0, "follow": 4.0, "backbone": 1.8, "encoder": 0.8, "decoder": 1.6, "vision_1": 6.8, "text_1": 5.4, "text_2": 5.8,
                "phrase_1": 4.6, "phrase_2": 5.0, "phrase_3": 4.0, "look": 12.0}

        def spend(name):
            clock.ms += cost[name] * factor
        e = engine_module.Engine.__new__(engine_module.Engine)
        a = argparse.Namespace(load=load, window="recent", objects=objects, reduce=reduce, new_questions=100, find=find, open_phrase=open_phrase)
        e.setup, e.device, e.slow, e.newest, e.programs, e.parts = engine_module.Setup(".", torch.device("cpu"), mode="none"), torch.device("cpu"), 1.0, -1, 0, ("frame", "window", "phrase", "localization")
        e.declared, e.ms = collections.defaultdict(lambda: 40.0), collections.defaultdict(list)
        e.fp = types.SimpleNamespace(tok=None)
        monkeypatch.setattr(engine_module, "tokens", lambda tok, rows: ([[0] * 20] * len(rows), [[0, 1, 2]] * len(rows)))
        e.fps, e.ring = fps, math.ceil(engine_module.RING_S * fps)
        e.full, e.held = [None] * e.ring, [-1] * e.ring
        e.small = lambda frame: windows.append(frame) or torch.zeros(1)
        pass_ = types.SimpleNamespace(load_rows=lambda *x: None, n_options=[3] * 8, loaded=None)
        e.windows = {("recent", 128): types.SimpleNamespace(images=[torch.zeros(1)] * 4, fixed=pass_, result=lambda: [(torch.ones(3), 1.0)] * 4)}
        e.window_run = {("recent", 128): {k: (lambda k=k: spend(k)) for k in ("vision_1", "text_1", "text_2")}}
        e.phrase = types.SimpleNamespace(fixed=pass_, at=torch.zeros(1), result=lambda: [(torch.tensor([0.1, 0.8, 0.1]), 1.0)] * 8)
        e.phrase_run = {f"text_{i}": (lambda i=i: spend(f"phrase_{i}")) for i in (1, 2, 3)}
        e.detector = types.SimpleNamespace(load=lambda classes: None, select=lambda size: {"boxes": torch.tensor([[10.0, 20.0, 200.0, 300.0]])})
        e.detector_image = lambda frame: None
        e.detector_run = {k: (lambda k=k: spend(k)) for k in ("backbone", "encoder", "decoder")}
        e.tracker_image = lambda frame: frame
        e.images = lambda frame: (patches.fill_(frame),)       # each call overwrites the last output, as a recorded graph does

        def late_word(picture, row):
            question, *said = row[0][0]
            spend("look")
            looks.append((int(picture), question, clock.ms))
            return say(question, int(picture))[len(said)], 0.9
        e.late_word = late_word
        e.tracks = FakeTracks(8 if load == "L8" else 4, spend)
        e.tracks.newest = lambda: e.newest
        e.register = lambda rows: None

        def frame(k, held):
            spend("frame")
            e.full[k % e.ring] = e.held[k % e.ring] = k
            e.newest = k
            return {"p": [torch.tensor([0.7, 0.2, 0.1])] * 8, "tracks": [], "track_ids": list(e.tracks.ids)}
        e.frame = frame
        live = run_live.Live(a, e, [None])
        calibration = live.calibrate(5)

        class Source:
            memory, free, n = [None], types.SimpleNamespace(put=lambda i: None), 0

            def next(self):
                while self.n in lose:
                    self.n += 1
                first = 100_000 + self.n * 1000 / fps
                assert clock.ms <= first + 1000 / fps, "the worker lost a frame"
                clock.ms = max(clock.ms, first + 4)            # the frame is complete 4 ms after its first byte
                self.n += 1
                return self.n - 1, first, 0, first + 4
        windows.clear()
        looks.clear()
        e.read, e.looks, e.clock = windows, looks, clock
        return live, e, Source(), calibration
    return make


@pytest.mark.parametrize("fps", [10, 15])
def test_a_higher_rate_keeps_each_period_and_each_window_in_seconds(build, fps):
    live, e, source, _ = build(1.3, fps=fps, find="detector")
    out = live.run(source, None, 60 * fps)                     # 1 minute
    jobs = out["jobs"]
    assert jobs["window_1"]["cycles"] == 60 and jobs["detector"]["cycles"] == 60 and jobs["detector_triggered"]["cycles"] == 6
    assert all(j["missed"] == 0 for j in jobs.values()) and all(out["thresholds"]["T0"].values())
    assert f"frame_jobs_in_{750 / fps:.0f}_ms_99" in out["thresholds"]["T0"]
    assert e.window_frames(100, "recent") == [100 - round(0.6 * fps) * i for i in (3, 2, 1, 0)]
    assert len(e.held) == math.ceil(3.2 * fps)
    first = 5 * fps                                            # each window ends on a frame of its second, and it covers 1.8 seconds
    assert e.read[:4] == [first - round(0.6 * fps) * i for i in (3, 2, 1, 0)]
    q = live.rec.q["q0"].spec
    assert q.debounce.window_ms == 5000 // fps and live.rec.period == 1000 / fps


def test_the_highest_rate_of_the_measured_times(build):
    live, e, _, calibration = build(1.0, find="detector")
    assert e.highest_rate(calibration["frame_job"]["p99"]) == 25          # 21.3 ms, and the longest stage has 7.5 ms: 38.8 ms with the guard
    live, e, _, calibration = build(4.4, find="detector")
    assert e.highest_rate(calibration["frame_job"]["p99"]) == 6
    live, e, _, calibration = build(8.0, find="detector")
    assert e.highest_rate(calibration["frame_job"]["p99"]) == 0


def test_one_slow_run_in_the_calibration_does_not_stop_a_stage(build):
    live, e, source, _ = build(1.3, fps=15, find="detector")
    decoder, runs = e.detector_run["decoder"], []

    def slow_one_time():
        runs.append(1)
        decoder()
        if len(runs) == 7:
            e.clock.ms += 40.0
    e.detector_run["decoder"] = slow_one_time
    calibration = live.calibrate(40)
    assert calibration["stages"]["detector/decoder"]["max"] > 40 and e.declared["detector/decoder"] == pytest.approx(1.6 * 1.3 * 1.1, abs=0.01)
    assert e.highest_rate(calibration["frame_job"]["p99"]) >= 15
    out = live.run(source, None, 60 * 15)
    assert out["jobs"]["detector"]["cycles"] == 60 and all(j["missed"] == 0 for j in out["jobs"].values())


def test_the_load_of_the_spec_on_a_fast_gpu(build):
    live, e, source, calibration = build(1.0)
    out = live.run(source, None, 1500)                         # 5 minutes
    jobs = out["jobs"]
    assert jobs["window_1"]["cycles"] == 300 and jobs["detector"]["cycles"] == 300
    assert jobs["detector_triggered"]["cycles"] == 30 and jobs["phrase_check"]["cycles"] == 330
    assert jobs["tracker_catch_up"]["cycles"] == 30
    assert all(j["missed"] == 0 for j in jobs.values())
    assert all(out["thresholds"]["T0"].values())
    assert out["live_objects"] == 4 and out["missing_frames"] == 0
    assert all(j["due"] == j["cycles"] + j["open_at_the_end"] for j in jobs.values())
    assert calibration["stages"]["detector/encoder"]["declared"] == pytest.approx(0.88, abs=0.01)
    assert out["thresholds"]["T3"].startswith("not applicable")            # the eager mode proves nothing about compiled code
    assert out["found"]["detector_runs"] == 330 and out["jobs"]["registration"]["due"] == 15 and out["jobs"]["registration"]["cycles"] == 14


def test_the_default_load_has_no_phrase_check(build):
    """The detector finds the phrase, and one more row on each frame says if the object is there."""
    live, e, source, _ = build(1.0, find="detector", lose={106, 206})          # two detector runs are lost
    assert len(live.rows) == 5 and "a person that carries a bag" in live.rows[-1]["suffix"]
    out = live.run(source, None, 1500)
    assert "phrase_check" not in out["jobs"] and out["jobs"]["detector"]["missed"] == 2 and out["jobs"]["tracker_catch_up"]["cycles"] > 25
    assert out["thresholds"]["T0"]["each_cycle_is_counted"] and not any(n.startswith("phrase_check") for n in e.ms)
    assert len(build(1.0, load="L8", find="detector")[0].rows) == 8


def test_an_empty_picture():
    flat = torch.full((1080, 1920, 3), 17, dtype=torch.uint8)
    assert engine_module.empty_picture(flat)
    flat[300:700, 400:900] = 60                                # one dark object in a dark room
    assert not engine_module.empty_picture(flat)


def caught_up(e, lose=()):
    """Each new object starts on a frame of the detector and sees each frame after it that the source gave, up to its place in the batch."""
    joins = [(seen, newest) for _, seen, newest in e.tracks.log if newest >= FIRST]
    for seen, newest in joins:
        assert seen[0] % 5 == 1 or seen[0] % 50 == 3           # the periods of the two detector jobs
        assert seen == [k for k in range(seen[0], newest + 1) if k not in lose]
        assert len(seen) <= 16
    return len(joins)


@pytest.mark.parametrize("factor, longest", [(1.0, 1), (4.4, 2), (5.4, 3)])
def test_a_new_object_sees_each_frame_from_the_detection_on(build, factor, longest):
    """Two stages of a catch-up can have a frame between them. The object must see that frame also, before it joins the batch."""
    live, e, source, _ = build(factor)
    e.tracks.log.clear()
    out = live.run(source, None, 600)
    c = out["jobs"]["tracker_catch_up"]
    assert caught_up(e) == c["cycles"] - c["missed"] and c["due"] == 12
    assert max(len(seen) for _, seen, _ in e.tracks.log) >= longest
    assert len(set(e.tracks.ids)) == 4


def test_a_slow_gpu_misses_and_gives_messages(build):
    live, e, source, _ = build(6.8)
    out = live.run(source, None, 600)
    assert not all(out["thresholds"]["T0"].values())
    assert any(m["type"] == "system.degraded" for m in live.messages)
    assert out["overload_step_at_end"] == 0                    # with a fixed load, no step comes


def test_the_overload_rule_reduces_the_load(build):
    live, e, source, _ = build(6.8, reduce=True)
    out = live.run(source, None, 600)
    assert out["overload_step_at_end"] > 0
    assert out["thresholds"]["T0"].startswith("no result")


def test_nothing_of_the_calibration_stays_in_the_stream(build):
    live, e, source, _ = build(1.0)
    old = set(e.tracks.ids)
    assert old and e.newest > 50 and any(q.state.stable is not None for q in live.rec.q.values())
    seen, frame = [], live.frame

    def watch(k, first, held):
        ms = frame(k, first, held)
        seen.append((k, live.t, set(e.tracks.ids), [q.state.stable for q in live.rec.q.values()]))
        return ms
    live.frame = watch
    live.run(source, None, 100)
    assert seen[0] == (0, 0, set(), [None] * 4) and seen[1][1] == 200                  # frame 0 at time 0, with no object and no vote
    assert not any(old & ids for _, _, ids, _ in seen) and len(seen[FIRST][2]) == 4
    assert e.read[:4] == [16, 19, 22, 25]                      # the first window of the measurement has 4 frames of the stream


@pytest.mark.parametrize("factor", [1.0, 4.4])
def test_a_job_that_needs_a_lost_frame_is_a_miss(build, factor):
    lose = set(range(107, 1490, 29))
    live, e, source, _ = build(factor, lose=lose)
    e.tracks.log.clear()
    out = live.run(source, None, 1500 - FIRST - len(lose))
    assert out["missing_frames"] == len(lose) == 48
    first, last = FIRST, 1499
    windows = [k for k in range(first, last + 1) if k % 5 == 0]
    bad = [k for k in windows if lose & {k, k - 3, k - 6, k - 9}]
    jobs = out["jobs"]
    assert jobs["window_1"]["due"] == len(windows) and jobs["window_1"]["missed"] == len(bad) > 30
    read = [e.read[i:i + 4] for i in range(0, len(e.read), 4)]
    assert len(read) == len(windows) - len(bad) - jobs["window_1"]["open_at_the_end"]
    assert all([x - r[0] for x in r] == [0, 3, 6, 9] for r in read)        # the exact frames of the prompt, and no other frame in their place
    lost_runs = sum(k in lose for k in range(first, last + 1) if k % 5 == 1) + sum(k in lose for k in range(first, last + 1) if k % 50 == 3)
    assert jobs["detector"]["missed"] + jobs["detector_triggered"]["missed"] == jobs["phrase_check"]["missed"] == lost_runs > 5
    assert out["thresholds"]["T0"]["each_cycle_is_counted"] and not out["thresholds"]["T0"]["frame_jobs_in_150_ms_99"]
    assert caught_up(e, lose) > 20


def test_frames_that_are_lost_at_the_start_are_in_the_result(build):
    live, e, source, _ = build(1.0, lose={0, 1, 2, 3, 30})
    out = live.run(source, None, 100)
    assert out["before_the_measurement"] == {"frames": 25, "missing_frames": 4} and out["missing_frames"] == 1


def test_lost_frames_give_a_message(build):
    live, e, source, _ = build(1.0, lose={38, 68, 98, 128})       # no job starts on these frames
    out = live.run(source, None, 200)
    assert out["missing_frames"] == 4 and sum(missed for _, missed in live.s.overload.recent["frame_job"]) == 4
    assert any(m["type"] == "system.degraded" and m["job"] == "frame_job" for m in live.messages)


def test_the_clients_count_only_the_frames_of_the_measurement():
    clients = [[(k, 30.0) for k in range(125)], [(k, 30.0) for k in range(25)], []]    # the second client stopped before the measurement
    assert [len(c) for c in run_live.received(clients, 25, 124)] == [100, 0, 0]


def test_a_catch_up_that_ends_late_changes_nothing(build):
    """The scheduler accepts or refuses the job. Only then does the new object take the place of an old one."""
    for late in (False, True):
        live, e, source, _ = build(1.0)
        live.run(source, None, 100)
        live.s.waiting.clear()
        before, joined = list(e.tracks.ids), []
        base = e.clock.ms - 3200 + (2 if late else 50)         # the job has 2 ms or 50 ms left, and its only stage takes 5 ms
        live.s.counts.clear()
        live.s.release(e.catch_up_job(e.newest, base, (0, 0, 10, 10), "new", place=live.make_place, done=joined.append))
        live.s.gap(e.clock.ms + 150)
        c = live.s.counts["tracker_catch_up"]
        assert (c.done, c.missed, len(joined)) == ((0, 1, 0) if late else (1, 0, 1))
        assert (list(e.tracks.ids) == before) is late and ("new" in e.tracks.ids) is not late and len(e.tracks.ids) == 4


def test_a_window_answers_its_own_questions(build, monkeypatch):
    """Two jobs with different questions share one program."""
    live, e, _, _ = build(1.0)
    monkeypatch.setattr(engine_module, "tokens", lambda tok, rows: ([[r["suffix"]] for r in rows], [[0, 1, 2]] * len(rows)))
    fixed = types.SimpleNamespace(loaded=None, loads=0)

    def load_rows(ids, options):
        fixed.loaded, fixed.loads = (ids, options), fixed.loads + 1
    fixed.load_rows = load_rows
    w = e.windows["recent", 128]
    w.fixed, w.result = fixed, lambda: [i[0] for i in fixed.loaded[0]]
    ask = lambda rows=None: e._finish(e.window_job(e.newest, 0, rows=rows)).data
    default, custom = [r["suffix"] for r in L4_ROWS], [run_live.yes_no("Is the door open?")]
    assert ask() == default and ask(custom) == [custom[0]["suffix"]] and ask() == default and ask() == default
    assert fixed.loads == 3                                    # the same questions again need no new load


def answers_at(live, times, p):
    live.e.reset()
    live.t0, live.t = None, 0
    live.set_rows([run_live.yes_no("Is a person there?")])
    live.e.frame = lambda k, held: {"p": [torch.tensor(p)]}
    out = []
    for k, t in enumerate(times):
        live.frame(k, 50_000.0 + t, None)
        out.append(live.rec.q["q0"].state.stable)
    return out


def test_the_answer_state_uses_the_capture_time_and_the_thresholds(build):
    live, *_ = build(1.0)
    yes, weak = [0.7, 0.2, 0.1], [0.51, 0.48, 0.01]
    assert answers_at(live, [0, 200, 400], yes) == [None, None, True]
    assert answers_at(live, [0, 200, 1200], yes) == [None, None, None]                 # the first two votes are too old
    assert answers_at(live, [0, 200, 1200, 1400, 1600], yes)[-1] is True
    assert answers_at(live, [i * 200 for i in range(10)], weak) == [None] * 10         # between 0.4 and 0.6: no vote
    assert answers_at(live, [0, 200, 400, 2500], yes) == [None, None, True, None]      # a gap of more than 2 seconds
    assert run_live.readout(run_live.yes_no("x", abstain=True), torch.tensor([0.1, 0.2, 0.7])) == (None, None, 0.7)
    assert run_live.readout(run_live.yes_no("x"), torch.tensor([0.1, 0.2, 0.7])) == (False, False, 0.6667)      # "yes" against "no"
    assert run_live.readout(run_live.yes_no("x"), torch.tensor([0.0, 1.0, 0.0]), empty=True) == (None, None, None)
    assert run_live.readout(run_live.yes_no("x"), torch.tensor([0.0, 0.0, 1.0])) == (None, None, 1.0)
    assert run_live.readout(run_live.yes_no("x"), torch.tensor(weak)) == (None, True, 0.5152)
    assert run_live.readout(run_live.count_digits("x"), torch.tensor([0.1, 0.9])) == (1, 1, 0.9)


def test_cannot_tell_gives_no_vote_for_a_choice(build):
    row, last = L4_ROWS[3], torch.eye(8)[7]
    assert run_live.readout(row, last) == (None, "o7", 1.0) and run_live.readout(row, torch.eye(8)[6])[0] == "o6"
    other = run_live.LONG_ROWS[1]                              # a choice with no such option: the last option is an answer
    assert run_live.readout(other, torch.eye(4)[3]) == ("o3", "o3", 1.0)
    live, *_ = build(1.0)
    live.e.reset()
    live.t0, live.t = None, 0
    live.set_rows([row])
    live.e.frame = lambda k, held: {"p": [last]}
    for k in range(10):
        live.frame(k, 200.0 * k, None)
    assert live.rec.q["q0"].state.stable is None


def test_a_missed_detector_run_is_a_missed_phrase_check(build):
    live, e, source, _ = build(8.0)
    out = live.run(source, None, 600)
    jobs = out["jobs"]
    runs = jobs["detector"]["due"] + jobs["detector_triggered"]["due"]
    assert jobs["detector"]["missed"] > 0 and out["thresholds"]["T0"]["each_cycle_is_counted"]
    assert jobs["phrase_check"]["due"] == runs and jobs["phrase_check"]["missed"] >= jobs["detector"]["missed"]


def test_variation_looks_at_the_frames_during_uploads_only():
    starts, ms = [i * 200.0 for i in range(3000)], [20.0] * 3000
    uploads = [{"start": k * 2000.0, "end": k * 2000.0 + 700} for k in range(300)]
    assert run_live.variation(starts, ms, uploads, 3)["at_most_30"]
    for i in range(0, 3000, 100):                              # 1% of all frames are late, and each of them is during an upload
        ms[i] = 90.0
    got = run_live.variation(starts, ms, uploads, 3)
    assert got["frames_during_uploads"] == 1200 and got["p99_minus_median"] == 70.0 and not got["at_most_30"]
    ms = [m if i % 10 < 4 else 60.0 for i, m in enumerate(ms)]                         # slow frames outside the uploads change nothing
    assert run_live.variation(starts, ms, uploads, 3)["p99_minus_median"] == 70.0
    assert "no result" in run_live.variation(starts, ms, uploads[:12], 3)["result"]
    assert "no result" in run_live.variation(starts, ms, uploads, 2)["result"]


def test_t3_needs_proof_that_the_programs_were_compiled():
    c = lambda graphs, recordings, programs=10: {"frames": 9, "graphs": graphs, "graph_breaks": 0, "graph_recordings": recordings, "calls_without_a_graph": 0,
                                                 "programs_recorded": min(programs, recordings)}
    result = lambda before, after, mode="reduce-overhead", cuda=True: run_live.compile_result(mode, cuda, 10, before, after)
    assert result(c(10, 30), c(10, 30)) == {"no_new_compile": True}
    assert result(c(10, 30), c(10, 31)) == {"no_new_compile": False}
    assert result(c(10, 0), c(10, 0)).startswith("no result") and result(c(3, 30), c(3, 30)).startswith("no result")
    assert result(c(10, 30, 9), c(10, 30, 9)).startswith("no result")                  # many recordings, and one program has none
    assert result({"error": "x"}, {"error": "x"}).startswith("no result")
    assert result(c(10, 0), c(10, 0), cuda=False) == {"no_new_compile": True}          # the CPU has no CUDA graphs
    assert result(c(0, 0), c(0, 0), mode="none").startswith("not applicable")


def test_a_source_that_fails_stops_the_run():
    for cores, video in (([100_000], "no_file.mp4"), (None, "no_file.mp4")):           # a core that does not exist, and a file that does not exist
        source = run_live.LiveSource(video, cores=cores, wait_s=20)
        source.start()
        with pytest.raises((OSError, ValueError, RuntimeError)):
            source.next()
        source.close()
        assert not source.is_alive() and source.proc.returncode is not None


def test_a_sender_that_fails_stops_the_run_and_a_slow_one_loses_messages():
    class Broken:
        def send(self, data):
            raise ConnectionError("no client")
    sender = run_live.Sender(Broken())
    sender.start()
    sender.put({"type": "x"})
    assert isinstance(sender.close(), ConnectionError)         # also when nothing comes after the lost result
    with pytest.raises(RuntimeError):
        sender.put({"type": "x"})
    slow = run_live.Sender(None, size=3)                       # this thread never starts, so nothing leaves the queue
    for _ in range(5):
        slow.put({"type": "x"})
    assert slow.dropped == 2 and slow.queue.qsize() == 3
