"""The commands `spaniel watch`, `spaniel history`, and `spaniel models` without a model, and the direction of the imports."""
import ast
import json
import sqlite3
from pathlib import Path

import pytest

from vqcore.intervals import IntervalRevision, IntervalStore
from vqcore.settings import Settings

ROOT = Path(__file__).parents[1]


@pytest.mark.parametrize("package, foreign", [("vqcore", {"vqengine", "benchmarks", "evals", "torch", "transformers"}), ("vqengine", {"benchmarks", "evals"})])
def test_no_package_imports_from_the_code_above_it(package, foreign):
    found = set()
    for path in (ROOT / "src" / package).glob("*.py"):
        for n in ast.walk(ast.parse(path.read_text())):
            names = [x.name for x in n.names] if isinstance(n, ast.Import) else [n.module] if isinstance(n, ast.ImportFrom) and not n.level else []
            found |= {(path.name, x) for x in names if x.split(".")[0] in foreign}
    assert not found


def test_no_two_modules_import_each_other():
    """With a circle, a module works or fails by the order in which a program loads the modules."""
    needs = {}
    for path in (ROOT / "src" / "vqengine").glob("*.py"):
        body = ast.parse(path.read_text()).body                # an import inside a function runs later, so it makes no circle
        froms = [n for n in body if isinstance(n, ast.ImportFrom) and (n.module or "").startswith("vqengine")]
        needs[path.stem] = {n.module.split(".")[1] for n in froms if "." in n.module} | {x.name for n in froms if n.module == "vqengine" for x in n.names}
    while free := [m for m, need in needs.items() if not need & needs.keys()]:
        for m in free:
            del needs[m]
    assert not needs


def test_the_stored_events_can_be_read_while_the_engine_writes(tmp_path):
    store = IntervalStore(str(tmp_path / "answers.sqlite"))
    store.write("camera", IntervalRevision("r:q:1", 1, "open", "Is there a dog?", True, 1000, 800), 1000)
    store.write("camera", IntervalRevision("r:q:1", 2, "closed", "Is there a dog?", True, 1000, 800, 5000, "value_changed"), 5000)
    store.write("camera", IntervalRevision("r:q:2", 1, "open", "What color is the car?", 2, 6000, 6000), 6000)
    got = IntervalStore.read(tmp_path / "answers.sqlite", "camera")
    assert [(r.question, r.value, r.t_on, r.t_off) for r in got] == [("Is there a dog?", True, 1000, 5000), ("What color is the car?", 2, 6000, None)]
    assert [r.value for r in IntervalStore.read(tmp_path / "answers.sqlite", "camera", 5500)] == [2] and store.last_time("camera") == 6000 and store.last_time("other") is None
    with pytest.raises(sqlite3.OperationalError):
        IntervalStore.read(tmp_path / "nothing.sqlite", "camera")


def test_the_command_line_reads_choices_and_times():
    from vqengine.cli import parse_choice, parser
    assert parse_choice("What color is the car? red, blue, no car") == ("What color is the car?", ["red", "blue", "no car"])
    a = parser().parse_args(["ask", "memory", "Is there a dog?", "--last", "90m"])
    assert a.last == 5_400_000 and parser().parse_args(["history", "memory", "--last", "2d"]).last == 2 * 86_400_000
    for wrong in (["ask", "memory", "x", "--last", "2 hours"], ["watch", "x.mp4", "--choice", "What color? red"], []):
        with pytest.raises(SystemExit):
            parser().parse_args(wrong)


def test_the_lock_file_names_a_wrong_file_and_an_unknown_model(tmp_path):
    from vqengine.lock import LOCK, get, sha256, wrong_files
    (tmp_path / "a").write_text("one")
    files = {"a": {"bytes": 3, "sha256": sha256(tmp_path / "a")}, "b": {"bytes": 1, "sha256": ""}}
    assert wrong_files(tmp_path, files) == ["missing file b"]
    (tmp_path / "a").write_text("two")
    assert wrong_files(tmp_path, files)[0] == "file a differs from the lock file"
    pytest.importorskip("huggingface_hub")
    with pytest.raises(ValueError, match="no model has the name"):
        get(tmp_path, ["other"])
    assert all(m["revision"] and m["files"] for m in json.loads(LOCK.read_text())["models"].values())


def test_each_number_format_has_the_ranges_of_the_default_model():
    pytest.importorskip("transformers")
    from vqengine.low_bit import read_ranges
    from vqengine.models import DECISION
    assert min(read_ranges(DECISION).values()) > 0


def answers(store=None):
    pytest.importorskip("transformers")
    from vqengine.questions import choice, count_digits, yes_no
    from vqengine.watch import Answers
    return Answers({"Is there a dog?": yes_no("Is there a dog?"), "How many cars?": count_digits("How many cars?"), "What color?": choice("What color?", ["red", "blue"])}, 200, store, "run")


def test_an_answer_changes_only_when_the_frames_agree(tmp_path):
    torch = pytest.importorskip("torch")
    store = IntervalStore(str(tmp_path / "answers.sqlite"))
    a, two = answers(store), [0.0, 0.0, 1.0] + [0.0] * 7
    dog, none = [0.9, 0.05, 0.05], [0.05, 0.9, 0.05]
    changes = []
    for k in range(40):
        yes = 10 <= k < 25 or k == 32                         # one wrong frame at 32 changes nothing
        changes += a.frame(k * 200, [torch.tensor(x) for x in (dog if yes else none, two, [0.2, 0.8])])
    a.end(8000)
    assert [(c.question, c.answer) for c in changes if c.question != "Is there a dog?"] == [("How many cars?", "2"), ("What color?", "blue")]
    assert [c.answer for c in changes if c.question == "Is there a dog?"] == ["no", "yes", "no"]
    stored = IntervalStore.read(tmp_path / "answers.sqlite", "camera")
    assert [r.value for r in stored if r.question == "Is there a dog?"] == [False, True, False] and all(r.t_off is not None for r in stored)
    assert [r.value for r in stored if r.question != "Is there a dog?"] == [2, "blue"]


def test_an_interval_that_a_stopped_process_left_open_gets_an_end(tmp_path):
    from vqengine.memory import open_answers
    store = open_answers(tmp_path, Settings())
    store.write("camera", IntervalRevision("r:q:1", 1, "open", "q", True, 1000, 800), 1000)
    open_answers(tmp_path, Settings())
    assert [(r.t_off, r.end_cause) for r in IntervalStore.read(tmp_path / "answers.sqlite", "camera")] == [(1000, "interrupted")]


def test_too_many_questions_stop_before_the_first_frame():
    pytest.importorskip("transformers")
    from vqengine.questions import yes_no
    from vqengine.watch import fit
    tok = type("T", (), {"encode": staticmethod(lambda text, add_special_tokens=False: [1] if len(text) == 1 else text.split())})
    with pytest.raises(ValueError, match="9 questions"):
        fit(tok, {str(i): yes_no(f"Is it {i}?") for i in range(9)})


def test_the_decoder_keeps_no_frame_back(tmp_path):
    """One frame each second. With the default threads of ffmpeg, the first frame comes 3 seconds late on a computer with 4 cores.
    The video has no B-frames, as the stream of a camera, because their order makes a delay of its own."""
    pytest.importorskip("transformers")
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    from vqengine.runtime import now_ms
    from vqengine.source import LiveSource
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "testsrc=s=320x180:r=1:d=6", "-bf", "0", "-pix_fmt", "yuv420p", str(tmp_path / "x.mp4")], check=True)
    source = LiveSource(tmp_path / "x.mp4", loop=False, fps=1)
    start = now_ms()
    source.start()
    first = source.next()
    source.close()
    assert source.proc.stdout.closed
    assert first[0] == 0 and first[1] - start < 2500


@pytest.mark.parametrize("size", ["1920x1080", "640x480"])
def test_a_video_of_any_size_gives_full_frames_and_then_its_end(tmp_path, size):
    pytest.importorskip("transformers")
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    from vqengine.source import Ended, LiveSource
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"color=red:s={size}:r=10:d=1", "-pix_fmt", "yuv420p", str(tmp_path / "x.mp4")], check=True)
    source, n = LiveSource(tmp_path / "x.mp4", loop=False), 0
    source.start()
    with pytest.raises(Ended):
        while True:
            _, _, i, _ = source.next()
            assert source.memory[i][540, 960, 0] > 200 and (source.memory[i][540, 10, 0] < 30) == (size == "640x480")
            source.free.put(i)
            n += 1
    source.close()
    assert source.proc.stdout.closed
    assert n >= 4


def test_decoder_failure_releases_buffers_before_next_attempt(tmp_path):
    """A failed reader must not retain itself and its frame buffers until cyclic GC."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import gc
    import shutil
    import weakref
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    from vqengine.source import LiveSource, SourceFailed

    def attempt():
        camera = LiveSource(tmp_path / "missing.mp4", loop=False, buffers=1, geometry=True)
        try:
            camera.start()
            camera.next()
        except SourceFailed:
            pass
        else:
            pytest.fail("missing input should stop the decoder")
        finally:
            camera.close()
        return weakref.ref(camera)

    enabled = gc.isenabled()
    gc.disable()
    try:
        reader = attempt()
        assert reader() is None
    finally:
        if enabled:
            gc.enable()


def test_frame_source_closes_its_decoder(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import shutil
    import subprocess
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    from vqengine.source import FrameSource
    clip = tmp_path / "sample.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=320x180:r=5:d=1", "-bf", "0", str(clip)], check=True)
    source = FrameSource(clip)
    source.next()
    decoder = source._proc
    source.close()
    source.close()
    assert decoder.stdout.closed and decoder.returncode is not None


def test_closing_an_idle_decoder_wakes_a_waiting_consumer(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import shutil
    import threading
    from concurrent.futures import ThreadPoolExecutor
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    from vqengine.source import Ended, LiveSource

    # With no reader thread yet, no frame or decoder error can notify the caller.
    source = LiveSource(tmp_path / "missing.mp4", loop=False, buffers=1, wait_s=5)
    entered, wait = threading.Event(), source.lock.wait

    def wait_for_frame(seconds):
        entered.set()
        return wait(seconds)

    monkeypatch.setattr(source.lock, "wait", wait_for_frame)
    with ThreadPoolExecutor(max_workers=1) as pool:
        waiting = pool.submit(source.next)
        try:
            assert entered.wait(2)
        finally:
            source.close()
        with pytest.raises(Ended):
            waiting.result(timeout=1)
    source.close()
    assert source.proc.stdout.closed and source.proc.returncode is not None


@pytest.fixture
def played(tmp_path, monkeypatch):
    """`watch` with a real video of 5 seconds, black and then red, and an engine that answers "yes" to a red picture."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import shutil
    import subprocess
    import types
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    from vqengine import watch as module
    from vqengine.questions import yes_no

    class Engine:
        def __init__(self, *_, **__):
            self.fp = types.SimpleNamespace(tok=types.SimpleNamespace(encode=lambda text, add_special_tokens=False: [1] if len(text) == 1 else text.split()))
            self.register = lambda rows: None
            self.reset = lambda: None

        def frame(self, k, picture):
            yes = 0.9 if picture[500, 500, 0] > 100 else 0.05
            return {"p": [torch.tensor([yes, 0.95 - yes, 0.05])], "empty": False, "vector": torch.zeros(768)}
    monkeypatch.setattr(module, "Engine", Engine)
    video = tmp_path / "x.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=black:s=320x180:r=5:d=1.6", "-f", "lavfi", "-i", "color=red:s=320x180:r=5:d=3", "-filter_complex", "concat", "-pix_fmt", "yuv420p", str(video)], check=True)
    return lambda out, **more: module.watch(video, {"Is it red?": yes_no("Is it red?")}, None, Settings(picture_rate=5), tmp_path / "memory", out, **more), tmp_path / "memory"


def test_watch_keeps_the_answers_and_the_pictures_with_the_time_of_day(played):
    import time

    from vqcore.pictures import PictureStore
    run, memory = played
    changes, start = [], time.time() * 1000
    n = run(changes.append)
    done = n.done
    assert not n.lost and done >= 18 and [c.answer for c in changes] == ["no", "yes"]
    end = time.time() * 1000
    stored, times = IntervalStore.read(memory / "answers.sqlite", "camera"), PictureStore(memory, Settings()).times("camera", 0, 10**15)
    assert [(r.value, r.end_cause) for r in stored] == [(False, "value_changed"), (True, "run_ended")]
    assert len(times) >= done - 8 and all(start < t < end for t in [*times, *(r.t_on for r in stored)])
    assert 1200 < stored[1].t_on - times[0] < 2600                                # red starts 1.6 seconds after the first frame, and needs 3 frames


def test_a_stop_waits_for_the_picture_of_an_answer_and_a_second_stop_does_not_break_the_end(played, monkeypatch):
    """The first signal comes when an answer goes out, and before its picture is stored. The second one comes during the end."""
    import signal

    from vqcore.pictures import PictureStore
    from vqengine.source import LiveSource
    from vqengine.watch import Stop
    run, memory = played
    stop, close, changes = Stop(), LiveSource.close, []

    def out(change):
        changes.append(change)
        signal.raise_signal(signal.SIGTERM)

    def closing(source):
        signal.raise_signal(signal.SIGTERM)
        close(source)
    monkeypatch.setattr(LiveSource, "close", closing)
    before = signal.signal(signal.SIGTERM, stop)
    try:
        n = run(out, stop=stop)
    finally:
        signal.signal(signal.SIGTERM, before)
    stored = IntervalStore.read(memory / "answers.sqlite", "camera")
    assert len(changes) == 1 and n.done < 8 and not n.lost
    assert [r.end_cause for r in stored] == ["run_ended"] and stored[0].t_off is not None
    assert PictureStore(memory, Settings()).times("camera", 0, 10**15)[-1] == stored[0].t_off      # the time of the last frame, which gave the answer


def test_a_camera_that_ends_because_of_the_stop_is_no_error(played, monkeypatch):
    """Ctrl-C goes to ffmpeg too, so the source can fail before the watch sees the stop."""
    from vqengine.source import LiveSource, SourceFailed
    from vqengine.watch import Stop
    run, _ = played
    stop = Stop()

    def failing(*_):
        stop()
        raise SourceFailed("the decoder stopped")
    monkeypatch.setattr(LiveSource, "next", failing)
    assert run(print, stop=stop).done == 0


def test_a_second_stop_does_not_give_the_picture_writer_more_time():
    pytest.importorskip("PIL")
    import signal

    from vqengine.picture_writer import STOP_S, stop_soon
    before = signal.getsignal(signal.SIGTERM)
    try:
        stop_soon()
        assert signal.getsignal(signal.SIGTERM) is signal.SIG_IGN and 0 < signal.alarm(0) <= STOP_S
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGTERM, before)


def test_a_second_watch_in_the_same_folder_stops_and_a_later_one_does_not(played):
    from vqengine.memory import alone
    run, memory = played
    lock = alone(memory)
    with pytest.raises(ValueError, match="another spaniel watch"):
        run(print)
    lock.close()
    assert run(lambda c: None, frames=2).done == 2


@pytest.mark.parametrize("name", ["SIGINT", "SIGTERM"])
def test_a_stop_of_all_processes_does_not_lose_the_last_pictures(tmp_path, name):
    """A terminal sends Ctrl-C to all processes of the command, and systemd sends SIGTERM to all processes of a service."""
    torch = pytest.importorskip("torch")
    import os
    import signal

    from vqcore.pictures import PictureStore
    from vqengine.picture_writer import Pictures
    w = Pictures(tmp_path, Settings(picture_rate=5), "camera", (8, 8), 0)
    w.start()
    os.kill(w.process.pid, getattr(signal, name))
    for k in range(3):
        w.take(k * 200, torch.zeros(8, 8, 3, dtype=torch.uint8))
    assert w.close() is None and len(PictureStore(tmp_path, Settings()).times("camera", 0, 10**6)) == 3


def test_a_wrong_path_and_an_empty_memory_give_a_message(tmp_path):
    from vqengine.cli import main
    for command in (["ask", str(tmp_path), "Is there a dog?"], ["history", str(tmp_path)]):
        with pytest.raises(SystemExit, match="spaniel watch VIDEO"):
            main(command)


def test_after_a_crash_a_long_answer_keeps_its_time(tmp_path):
    """One answer was true for six hours, and nothing else changed. The process then stopped with no end."""
    from vqengine.memory import open_answers
    store, hours = open_answers(tmp_path, Settings()), 6 * 3_600_000
    store.write("camera", IntervalRevision("r:q:1", 1, "open", "q", True, 1000, 800), 1000)
    store.mark_seen("camera", hours)
    store.mark_seen("camera", hours - 5)                      # an older time changes nothing
    open_answers(tmp_path, Settings())
    assert [(r.t_off, r.end_cause) for r in IntervalStore.read(tmp_path / "answers.sqlite", "camera")] == [(hours, "interrupted")]


def test_an_answer_becomes_unknown_when_no_frame_comes(tmp_path):
    torch = pytest.importorskip("torch")
    store = IntervalStore(str(tmp_path / "answers.sqlite"))
    a = answers(store)
    for k in range(5):
        a.frame(k * 200, [torch.tensor([0.9, 0.05, 0.05]), torch.eye(10)[2], torch.tensor([0.2, 0.8])])
    assert a.tick(1800) == []
    assert [(c.t, c.answer) for c in a.tick(3500)] == [(2800, None)] * 3 and a.tick(4500) == []
    assert {(r.t_off, r.end_cause) for r in IntervalStore.read(tmp_path / "answers.sqlite", "camera")} == {(2800, "became_unknown")}


def test_a_decoder_that_fails_is_not_the_end_of_the_video(played, monkeypatch):
    from vqengine import watch as module
    from vqengine.source import LiveSource, SourceFailed
    run, memory = played

    class Failing(LiveSource):
        def next(self, tick_s=None):
            got = super().next(tick_s)
            if got and got[0] == 5:
                self.proc.kill()
            return got
    monkeypatch.setattr(module, "LiveSource", Failing)
    with pytest.raises(SourceFailed, match="the decoder stopped"):
        run(lambda c: None)
    assert [r.end_cause for r in IntervalStore.read(memory / "answers.sqlite", "camera")] == ["run_ended"]     # the answers up to that time stay


def test_a_source_that_stops_sending_gives_ticks_and_then_an_error(played, monkeypatch):
    import os
    import signal

    from vqengine import watch as module
    from vqengine.source import LiveSource, SourceFailed
    run, memory = played

    class Silent(LiveSource):
        def __init__(self, *a, **more):
            super().__init__(*a, **more, wait_s=3)

        def next(self, tick_s=None):
            got = super().next(tick_s)
            if got and got[0] == 5:
                os.kill(self.proc.pid, signal.SIGSTOP)        # as a camera that hangs: no frame, and no end
            return got
    monkeypatch.setattr(module, "LiveSource", Silent)
    monkeypatch.setattr(module, "TICK_S", 0.2)
    changes = []
    with pytest.raises(SourceFailed, match="no frame from the source"):
        run(changes.append)
    assert [c.answer for c in changes] == ["no", None]
    assert [r.end_cause for r in IntervalStore.read(memory / "answers.sqlite", "camera")] == ["became_unknown"]


def test_ask_has_no_options_that_it_ignores():
    from vqengine.cli import parser
    for option in (["--low-bit", "fp4"], ["--mode", "none"]):
        with pytest.raises(SystemExit):
            parser().parse_args(["ask", "memory", "x", *option])
        assert parser().parse_args(["watch", "x.mp4", *option])


def test_the_password_of_a_camera_is_in_no_message_and_an_error_still_shows_the_counts(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from vqengine import cli, watch
    from vqengine.models import DECISION
    from vqengine.source import SourceFailed

    def failing(*_, counts, **__):
        counts.done, counts.lost = 7, 3
        raise error
    (tmp_path / DECISION).mkdir()
    monkeypatch.setattr(watch, "watch", failing)
    for error in (SourceFailed("no frame from the source in 30 seconds"), KeyboardInterrupt()):
        try:
            cli.main(["watch", "rtsp://me:secret@camera/stream", "-q", "Is there a dog?", "--models-dir", str(tmp_path), "--device", "cpu"])
        except SystemExit as e:
            assert "secret" not in str(e) and "no frame" in str(e)
        text = capsys.readouterr()
        assert "secret" not in text.out + text.err and "7 frames done" in text.err and "3 pictures lost" in text.err


def test_a_normal_stop_ends_a_watch_that_a_script_started_in_the_background(tmp_path):
    """A shell script that starts a command with `&` makes the command ignore SIGINT."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import os
    import signal
    import subprocess
    import sys
    import time

    from vqengine.models import DECISION
    (tmp_path / DECISION).mkdir()
    code = """if True:
        import signal, sys, time
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        from vqengine import cli, watch
        watch.watch = lambda *_, **__: (print("up", flush=True), time.sleep(20))
        cli.main(["watch", "x.mp4", "-q", "Is there a dog?", "--models-dir", sys.argv[1], "--device", "cpu"])"""
    run = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True,
                           env=os.environ | {"PYTHONPATH": "src"})
    assert run.stdout.readline() == "up\n"
    start = time.monotonic()
    run.send_signal(signal.SIGTERM)
    _, messages = run.communicate(timeout=60)
    # The watch sleeps for 20 seconds, so a stop with no effect takes longer than 15. A loaded computer needs up to 10.
    assert time.monotonic() - start < 15 and run.returncode == 0 and "frames done" in messages


def test_a_watch_stops_when_nobody_reads_its_output(tmp_path):
    """For example, `spaniel watch … | less`: the pipe is full, and the next line waits."""
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import os
    import signal
    import subprocess
    import sys
    import time

    from vqengine.models import DECISION
    (tmp_path / DECISION).mkdir()
    code = """if True:
        import sys
        from vqengine import cli, watch
        def lines(video, questions, setup, settings, memory, out, counts, stop):
            stop.running = True
            while not stop.asked:
                out(watch.Change(0, "Is there a dog?", "yes", 0.9))
                counts.done += 1
        watch.watch, cli.UNREAD_S = lines, 0.2
        cli.main(["watch", "x.mp4", "-q", "Is there a dog?", "--models-dir", sys.argv[1], "--device", "cpu"])"""
    run = subprocess.Popen([sys.executable, "-c", code, str(tmp_path)], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, env=os.environ | {"PYTHONPATH": "src"})
    try:
        run.stdout.read(1)
        time.sleep(1)                                         # the pipe is full now
        for _ in range(100):                                  # more stops do not give the reader more time
            if run.poll() is None:
                run.send_signal(signal.SIGTERM)
                time.sleep(0.1)
        assert run.wait(15) == 0
    finally:
        run.kill()
        run.stdout.close()


def test_a_question_about_the_past_gets_no_answer_from_an_empty_picture(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from vqcore.pictures import PictureStore
    from vqengine.images import stored_picture
    from vqengine.picture_writer import encode
    store, frame = PictureStore(tmp_path, Settings()), torch.full((1080, 1920, 3), 4, dtype=torch.uint8)
    store.add("camera", 0, encode(frame.numpy()))
    frame[300:700, 400:900] = 60                              # one dark object in a dark room
    store.add("camera", 2000, encode(frame.numpy()))
    assert stored_picture(tmp_path, "camera", 0) is None and stored_picture(tmp_path, "camera", 2000).size == (896, 504)


def test_the_messages_of_ffmpeg_do_not_have_the_password(capfd):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import shutil
    if not shutil.which("ffmpeg"):
        pytest.skip("ffmpeg is not installed")
    import time

    from vqengine.source import LiveSource, SourceFailed
    source = LiveSource("rtsp://me:secret@127.0.0.1:9/stream")
    source.start()
    with pytest.raises(SourceFailed, match="the decoder stopped"):
        source.next()
    source.close()
    assert source.proc.stdout.closed and source.proc.stderr.closed
    text = ""
    for _ in range(50):                                       # a thread prints the messages
        text += capfd.readouterr().err
        if "refused" in text and "the camera" in text:       # the reader may deliver these lines separately
            break
        time.sleep(0.05)
    assert "refused" in text and "the camera" in text and "secret" not in text and "me:" not in text


def test_save_edits_changes_only_valid_questions(tmp_path, capsys):
    from vqengine.cli import parser, rows
    from vqengine.questions import choice, count_digits, yes_no
    file = tmp_path / "questions"
    file.write_text("count How many workers?\n")
    args = parser().parse_args(["watch", "camera", "--questions-file", str(file)])
    edits = rows(args)
    current = edits.initial
    assert current == {"How many workers?": count_digits("How many workers?")}
    loaded = []
    assert edits.poll(current, loaded.append) is None
    for content in ("", "yes", "bad text", "choice Color? orange", "yes A?\ncount A?", "choice Color? red, red"):
        file.write_text(content)
        assert edits.poll(current, loaded.append) is None
        assert edits.poll(current, loaded.append) is None
        assert capsys.readouterr().err.count("keeping previous") == 1
    file.unlink()
    assert edits.poll(current, loaded.append) is None
    assert not loaded
    file.write_text("yes On the right?\nchoice Vests? orange, yellow, cannot tell\n")
    expect = {"On the right?": yes_no("On the right?"), "Vests?": choice("Vests?", ["orange", "yellow", "cannot tell"])}
    assert edits.poll(current, loaded.append) == expect
    assert loaded == [expect]
    file.write_text("count Too long?")
    def reject(_):
        raise ValueError("row length")
    assert edits.poll(expect, reject) is None
    assert "row length" in capsys.readouterr().err
    file.write_text("count How many workers?")
    assert edits.poll(expect, loaded.append) == current
    args.count.append("How many?")
    with pytest.raises(ValueError, match="on its own"):
        rows(args)


def test_changes_on_one_continuous_source(played, tmp_path):
    from vqengine.cli import QuestionFile
    run, memory = played
    file = tmp_path / "questions.txt"
    file.write_text("yes Is it red?")
    events = []

    def out(change):
        events.append((change.question, change.answer))
        if len(events) == 1:
            file.write_text("yes Is it bright red?")

    run(out, edits=QuestionFile(file))
    assert events[:2] == [("Is it red?", "no"), ("Is it red?", None)]
    assert events[-1] == ("Is it bright red?", "yes")
    stored = IntervalStore.read(memory / "answers.sqlite", "camera")
    assert stored[0].end_cause == "retired"
    assert all(r.t_off is not None for r in stored)
