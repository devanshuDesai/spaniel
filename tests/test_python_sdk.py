"""Exercise the public package in process, with two independent cameras on one engine."""
import base64
import itertools
import json
import os
import queue
import shutil
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

import spaniel
from spaniel import Filter, Question, Settings


def test_import_does_not_require_engine(tmp_path):
    script = """
import sys
sys.modules['torch'] = None
import spaniel
client = spaniel.Client()
stream = client.watch('input.mp4')
stream.add(spaniel.Question('door', 'Open?'))
stream.add(spaniel.Question('color', 'Color?', 'choice', ['red', 'blue']))
stream.remove('door')
assert stream.questions[0].options == ('red','blue')
assert 'transformers' not in sys.modules
stream.close()
"""
    subprocess.run([sys.executable, "-c", script], check=True, cwd=tmp_path,
                   env=os.environ | {"PYTHONPATH": str(Path(__file__).parents[1] / "src")})


def test_sdk_preflight_without_models(tmp_path):
    with pytest.raises(ValueError, match="at least one"):
        spaniel.connect([])
    with pytest.raises(ValueError, match="network"):
        spaniel.watch("-", "Running?", reconnect=1)
    with pytest.raises(ValueError, match="too short"):
        spaniel.watch("-", Question("idle", "Waiting?", filter=Filter(4, window_ms=300)))
    with pytest.raises(ValueError, match="stored pictures"):
        spaniel.ask(tmp_path, "Who?")
    with pytest.raises(ValueError, match="stored answers"):
        spaniel.history(tmp_path)
    with spaniel.watch("-", "Waiting?") as stream:
        with pytest.raises(KeyError):
            stream.update("closed", "Closed?")
        with pytest.raises(KeyError):
            stream.remove("other")
        with pytest.raises(ValueError):
            stream.remove("q1")
    with pytest.raises(RuntimeError, match="closed"):
        stream.update("q1", "Next?")


@pytest.fixture
def engine(monkeypatch):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from pixel_engine import PixelEngine, picture

    import vqengine.engine
    instance = PixelEngine()
    engines = []
    def load(*args, **kwargs):
        engines.append(instance)
        return instance
    monkeypatch.setattr(vqengine.engine, "Engine", load)
    return instance, engines, picture


def test_interleaved_streams_keep_their_own_frames(engine):
    instance, engines, picture = engine
    client = spaniel.Client()
    with client.connect(Question("pulse", "red changes", "moment")) as a, client.connect(Question("race", "Did red turn on before blue turned off?")) as b:
        for i in range(12):
            packet_a = a.send(picture(230 if i == 3 else 0), time_ms=i * 200)
            packet_b = b.send(picture(200, 210), time_ms=i * 200)
            if i == 3:
                assert packet_a.changes[0].value is True
                assert packet_b.answers["race"].evidence["pair_votes"] == (False, False)
            assert not packet_b.changes
        assert len(engines) == instance.resets == 1
        assert all((earlier[1] == later[1]) for earlier, later in instance.comparisons)
        assert a.close().changes == ()
        end = b.close()
        assert end.changes[0].value is None and end.changes[0].evidence["reason"] == "insufficient_evidence"
        assert b.close() is end
    with pytest.raises(RuntimeError, match="closed"):
        a.send(picture())


def test_timer_ticks_do_not_bridge_a_video_stall(engine):
    from vqengine.input_frame import prepare_frame
    from vqengine.registry import compile_questions
    from vqengine.session import Runtime, Session
    instance, _, picture = engine
    rows = compile_questions([Question("motion", "red changed", "moment"), Question("race", "Did red turn on before blue turned off?")])
    with Session(Runtime(instance, shared=True), rows, Settings()) as s:
        image, shape = prepare_frame(picture())
        for t in (0, 200, 400):
            s.frame(image, t, shape=shape)
        s.tick(5000)
        for t in (5200, 5400, 5600):
            s.frame(image, t, shape=shape)
        assert not instance.comparisons
        packet = s.frame(image, 5800, shape=shape)
        assert len(instance.comparisons) == 2
        assert packet.raw["motion"].evidence["window_ms"] == (5200, 5800)


def test_live_edit_is_atomic_and_history_keeps_named_results(engine, tmp_path):
    _, _, picture = engine
    with spaniel.connect([Question("color", "Is it red?"), Question("total", "How many?", "count")],
                         settings=Settings(picture_memory=False), memory=tmp_path) as s:
        for k in range(3):
            r = s.send(picture(), time_ms=1000 + k * 200)
        assert [e.value for e in r.changes] == [True, 5]
        with pytest.raises(ValueError, match="64 tokens"):
            s.update("color", "This question " * 50)
        with pytest.raises(ValueError, match="too long"):
            s.add(Question("region", "too long", "boxes"))
        assert s.send(picture(), time_ms=1600).changes == ()
        retired = s.update("color", "Is it blue?")
        assert retired.kind == "update" and retired.changes[0].value is None
        assert retired.changes[0].reason == "config_changed"
        for k in range(3):
            r = s.send(picture(), time_ms=1800 + k * 200)
        assert [e.value for e in r.changes] == [False]
        assert [e.id for e in s.disconnect().changes] == ["color", "total"]
        assert not s.send(picture(), time_ms=2400).changes
    color = spaniel.history(tmp_path, id="color")
    assert [(row.question, row.value) for row in color] == [("Is it red?", True), ("Is it blue?", False)]
    assert spaniel.history(tmp_path, id="total")[0].end_cause == "stream_gap"
    assert not (tmp_path / "pictures.db").exists()


def test_images_and_timestamp_rejection_do_not_advance_state(engine):
    _, _, picture = engine
    import torch
    from PIL import Image
    with spaniel.connect("Red?") as s:
        for bad in [b"", b"invalid", b"A" * 4_194_305, np.array([123]), np.zeros((4, 4, 3)), np.zeros((1, 16385, 3), dtype=np.uint8)]:
            with pytest.raises(ValueError):
                s.send(bad)
        for stamp in [True, 1.0, -1, 2**54]:
            with pytest.raises(ValueError):
                s.send(picture(), time_ms=stamp)
        for k, frame in enumerate((picture(), picture(fmt="JPEG"), np.full((5, 4, 3), 255, dtype=np.uint8),
                                   Image.new("RGB", (3, 4), (255, 0, 0)), torch.full((5, 4, 3), 255, dtype=torch.uint8))):
            r = s.send(frame, time_ms=k * 200)
            assert r.seq == k and r.answers["q1"].value is True
        with pytest.raises(ValueError, match="increase"):
            s.send(picture(), time_ms=800)
        with pytest.raises(ValueError, match="every frame"):
            s.send(picture())
        assert s.send(picture(), time_ms=1000).seq == 5


def test_spatial_coordinates_maps_and_per_stream_switching(engine):
    instance, _, picture = engine
    client = spaniel.Client()
    questions = [Question("box", "forklift", "boxes", heatmap=True), Question("pin", "forklift", "points"),
                 Question("strict", "forklift", "boxes", threshold=.9), Question("other", "person", "points", heatmap=True)]
    with client.connect(questions) as a, client.connect(Question("box", "truck", "boxes")) as b:
        for stream in [a, b] * 3:
            r = stream.send(picture())
            assert r.answers["box"].value == [{"x0": 0., "x1": .5, "y0": .1, "y1": 1., "score": .8}]
            if stream is a:
                assert r.answers["strict"].value == []
                assert r.answers["pin"].value == [{"x": 3.5 / 24, "y": 5.5 / 18, "score": .8}]
                assert r.answers["other"].value[0]["score"] == .6
                heat = r.answers["box"].heatmap
                assert heat["w"] == 24 and heat["h"] == 18
                assert base64.b64decode(heat["cells"])[24 * 5 + 3] == 204
                assert heat == json.loads(json.dumps(r.to_dict()))["changes"][0]["heatmap"]
            else:
                assert r.answers["box"].heatmap is None
        assert instance.detections == 6 and instance.detector.calls == 2 and instance.map_encodes == 1


def test_known_heatmap_peak_survives_unpadding():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from vqengine.engine import Heatmap
    from vqengine.spatial import points_for, unpad

    class Vision(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.tokens = torch.nn.Parameter(torch.zeros(1, 2 + 18 * 32, 2), requires_grad=False)
            self.tokens[0, :, 1] = 1
            self.tokens[0, 2 + 7 * 32 + 8] = torch.tensor([1., 0.])

        def forward(self, pixel_values):
            return SimpleNamespace(last_hidden_state=self.tokens)

    heat = Heatmap(Vision(), width=2)
    heat.bank[0, 0] = 1
    heat.back[:, 1] = 1
    maps, _ = heat(None)
    grid = unpad(maps[0], (1080, 1440))
    assert grid.shape == (18, 24)
    assert grid[7, 4] == 255 and grid.sum() == 255
    assert points_for(grid, 1.) == [{"x": 4.5 / 24, "y": 7.5 / 18, "score": 1.}]


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_spatial_stdin_preserves_four_by_three_geometry(tmp_path):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    video = subprocess.check_output([
        "ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=320x240:r=5:d=1", "-bf", "0",
        "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "-",
    ])
    script = """
import spaniel
from pixel_engine import PixelEngine
from vqengine.session import Runtime
with spaniel.Client() as client:
    client._runtime = Runtime(PixelEngine(), shared=True)
    with client.watch("-", spaniel.Question("pin", "gate", "points", heatmap=True), raw=True) as stream:
        readings = [r.answers["pin"] for r in stream if r.kind == "frame"]
        assert readings
        for pin in readings:
            assert (pin.heatmap["w"], pin.heatmap["h"]) == (24, 18)
            assert pin.value == [{"x": 3.5 / 24, "y": 5.5 / 18, "score": .8}]
"""
    root = Path(__file__).resolve().parents[1]
    env = os.environ | {"PYTHONPATH": os.pathsep.join(str(root / p) for p in ("src", "tests"))}
    subprocess.run([sys.executable, "-c", script], input=video, cwd=tmp_path, env=env, timeout=90, check=True)


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
def test_file_source_geometry_edits_and_cleanup(engine, tmp_path):
    video = tmp_path / "gate.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-f", "lavfi", "-i", "color=red:s=320x240:r=5:d=2", "-bf", "0", str(video)], check=True)
    with spaniel.watch(video, raw=True, frames=5) as stream:
        stream.add(Question("box", "gate", "boxes", heatmap=True))
        stream.add(Question("live", "Red?", filter=Filter(1)))
        before = next(stream)
        assert before.answers["box"].heatmap["w"] == 24
        assert before.answers["live"].value is True
        stream.update("live", "Is it blue?")
        with pytest.raises(ValueError, match="64 tokens"):
            stream.update("live", "x " * 200)
        after = next(stream)
        assert after.answers["live"].value is False
        assert [(x.question, x.value) for x in after.changes if x.id == "live"] == [("Red?", None), ("Is it blue?", False)]
        assert len(list(stream)) == 3
        assert stream.counts.done == 5
    with spaniel.watch(video, "Red?") as events:
        event = next(events)
        assert event.id == "q1" and event.value is True
    assert list(events) == []
    with spaniel.watch(video, "Did red turn on before blue turned off?", frames=1, raw=True) as order:
        frame, end = order
        assert frame.kind == "frame" and end.kind == "end"
        assert end.changes[0].value is None
        assert end.changes[0].evidence["reason"] == "insufficient_evidence"


@pytest.mark.parametrize("ext,fmt", [("PNG", "PNG"), ("jpeg", "JPEG")])
def test_still_photo_casts_only_one_vote_and_no_motion(engine, tmp_path, ext, fmt):
    instance, _, picture = engine
    photo = tmp_path / f"sample.{ext}"
    photo.write_bytes(picture(fmt=fmt))
    with spaniel.Client() as client:
        with client.watch(photo, "Red?") as stream:
            assert [e.value for e in stream] == [True]
            assert stream.counts.done == 1
        qs = [Question("crew", "How many?", "count", filter=Filter(votes=2)),
              Question("move", "A person moved", "moment"),
              Question("order", "Did red turn on before blue turned off?")]
        frame, end = client.watch(photo, qs, raw=True)
        assert frame.answers["crew"].value == 5 and not frame.changes
        assert frame.answers["move"].value is None
        assert end.kind == "end" and end.changes[0].evidence["reason"] == "insufficient_evidence"
    assert len(instance.readings) == 2 and not instance.comparisons


def test_multi_picture_jpeg_uses_primary_image_and_animated_png_is_rejected(engine, tmp_path):
    from PIL import Image

    a, b = Image.new("RGB", (20, 16), "red"), Image.new("RGB", (20, 16), "blue")
    photo, animation = tmp_path / "camera.jpg", tmp_path / "animation.png"
    a.save(photo, format="MPO", save_all=True, append_images=[b])
    a.save(animation, format="PNG", save_all=True, append_images=[b])
    with Image.open(photo) as image:
        assert image.format == "MPO" and image.n_frames == 2
    with spaniel.Client() as client:
        frame, = client.watch(photo, "Red?", raw=True)
        assert frame.answers["q1"].value is True
        with pytest.raises(ValueError, match="one still frame"):
            list(client.watch(animation, "Red?"))


def test_network_retry_emits_gap_and_preserves_one_engine(engine, monkeypatch):
    import torch

    import vqengine.watch as driver
    instance, engines, _ = engine
    calls, delays = [], []

    class Camera:
        def __init__(self, *args, **kwargs):
            self.memory = [torch.full((1080, 1920, 3), 204 if not calls else 5, dtype=torch.uint8)]
            self.shapes = [(1080, 1920)]
            self.free = queue.SimpleQueue()
            self.dropped, self.closed = 1, False
            self.packets = iter([0, 1, 3, 4, 5])
            calls.append(self)

        def start(self):
            pass

        def next(self, timeout):
            k = next(self.packets, None)
            if k is None:
                if len(calls) == 1:
                    raise driver.SourceFailed("connection lost")
                raise driver.Ended()
            return k, len(calls) * 1500 + k * 200, 0, 0

        def close(self):
            self.closed = True

    clock = itertools.count(2600, 1500)
    monkeypatch.setattr(driver, "time", SimpleNamespace(time=lambda: next(clock) / 1000))
    monkeypatch.setattr(driver, "event_time", lambda ms: ms)
    monkeypatch.setattr(driver, "_wait", lambda k, stop: delays.append(k))
    monkeypatch.setattr(driver, "LiveSource", Camera)
    with spaniel.watch("rtsp://camera/live", [Question("red", "Red?"), Question("step", "red changed", "moment")], reconnect=1, raw=True) as stream:
        results = list(stream)
    assert [r.kind for r in results] == ["frame"] * 5 + ["gap"] + ["frame"] * 5
    assert results[2].dropped == results[8].dropped == 1
    assert results[5].changes[0].value is None and results[5].changes[0].reason == "stream_gap"
    assert [c.value for packet in results for c in packet.changes] == [True, None, False]
    assert all(source.closed for source in calls) and delays == [0]
    assert stream.counts == spaniel.Counts(done=10, dropped=2, reconnects=1)
    assert len(engines) == 1 and instance.comparisons == []


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="requires FFmpeg")
@pytest.mark.parametrize("has_frames", [False, True])
def test_watch_releases_previous_decoder_before_gap_and_reconnect(engine, monkeypatch, tmp_path, has_frames):
    import gc
    import weakref

    import vqengine.watch as driver

    # File URLs exercise reconnects with real FFmpeg, both on failure and after inference.
    video = tmp_path / "camera.mp4"
    if has_frames:
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=red:s=320x240:r=5:d=0.8",
                        "-c:v", "mpeg4", "-bf", "0", str(video)], check=True)
    readers, buffers, delays = [], [], []
    decoder = driver.LiveSource

    def open_source(*args, **kwargs):
        assert all(reader() is None for reader in readers)
        assert all(buffer() is None for buffer in buffers)
        camera = decoder(*args, **kwargs)
        readers.append(weakref.ref(camera))
        buffers.extend(weakref.ref(tensor) for tensor in camera.memory)
        return camera

    monkeypatch.setattr(driver, "LiveSource", open_source)
    monkeypatch.setattr(driver, "_wait", lambda k, stop: delays.append(k))
    enabled = gc.isenabled()
    gc.disable()
    try:
        with spaniel.watch(video.as_uri(), "Red?", reconnect=1, raw=True) as stream:
            packet = next(stream)
            if has_frames:
                assert packet.kind == "frame" and packet.answers["q1"].value is True
                while packet.kind == "frame":
                    packet = next(stream)
            assert packet.kind == "gap"
            assert len(readers) == 1 and readers[0]() is None
            assert buffers and all(buffer() is None for buffer in buffers)
            if has_frames:
                assert next(stream).kind == "frame"
            else:
                with pytest.raises(driver.SourceFailed):
                    next(stream)
            assert len(readers) == 2 and delays == [0]
    finally:
        if enabled:
            gc.enable()


def test_failed_network_source_respects_reconnect_limit(engine, monkeypatch):
    import vqengine.watch as driver
    calls = []
    def fails(*_):
        raise driver.SourceFailed("lost")
    def source(*args, **kwargs):
        calls.append(1)
        return SimpleNamespace(start=lambda: None, next=fails, dropped=0, close=lambda: None)
    monkeypatch.setattr(driver, "LiveSource", source)
    monkeypatch.setattr(driver, "_wait", lambda *_: None)
    with spaniel.watch("rtsp://camera", "Active?", reconnect=2) as stream:
        with pytest.raises(driver.SourceFailed, match="lost"):
            list(stream)
        assert len(calls) == 3 and stream.counts.reconnects == 2


def test_async_frames_keep_memory_on_one_thread(engine, tmp_path):
    import asyncio
    _, _, picture = engine

    async def run():
        async with spaniel.AsyncClient(settings=Settings(picture_memory=False)) as client:
            async with client.connect("Red?", memory=tmp_path) as stream:
                for k in range(3):
                    r = await stream.send(picture(), time_ms=k * 200)
                assert r.changes[0].value is True
                assert (await stream.update("q1", "Is it blue?")).version == 2
                assert (await stream.send(picture(), time_ms=600)).answers["q1"].value is False
                assert (await stream.add(Question("extra", "Red?"))).version == 3
                assert len(stream.questions) == 2
                assert (await stream.remove("extra")).version == 4
                assert (await stream.disconnect()).kind == "gap"
            assert (await stream.aclose()).kind == "end"
            with pytest.raises(RuntimeError, match="closed"):
                await stream.send(picture())
            async with client.connect("Open?", memory=tmp_path):
                pass  # the previous stream released the writer lock
        assert spaniel.history(tmp_path)[0].end_cause == "config_changed"
    asyncio.run(run())


@pytest.mark.parametrize("operation", ["send", "replace"])
def test_cancelled_manual_operation_ends_stream(engine, tmp_path, monkeypatch, operation):
    import asyncio
    import threading

    instance, _, picture = engine
    entered, release = threading.Event(), threading.Event()

    async def run():
        async with spaniel.AsyncClient(settings=Settings(picture_memory=False)) as client:
            async with client.connect("Red?", memory=tmp_path) as stream:
                for t in (0, 200):
                    await stream.send(picture(), time_ms=t)
                target, name = (instance, "frame") if operation == "send" else (stream._stream, "replace")
                original = getattr(target, name)

                def blocked(*args, **kwargs):
                    entered.set()
                    assert release.wait(5)
                    return original(*args, **kwargs)

                monkeypatch.setattr(target, name, blocked)
                task = asyncio.create_task(stream.send(picture(), time_ms=400) if operation == "send" else stream.replace("Blue?"))
                try:
                    assert await asyncio.to_thread(entered.wait, 5)
                    task.cancel()
                finally:
                    release.set()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(task, 5)
                with pytest.raises(RuntimeError, match="closed"):
                    await stream.send(picture(), time_ms=600)
                end = await stream.aclose()
                assert end.kind == "end" and end.seq == (3 if operation == "send" else 2)
                assert end.version == (1 if operation == "send" else 2)
            async with client.connect("Open?", memory=tmp_path):
                pass
    asyncio.run(run())


@pytest.mark.parametrize("manual", [False, True])
def test_interrupted_async_close_can_be_awaited_again(engine, tmp_path, monkeypatch, manual):
    import asyncio
    import threading

    _, _, picture = engine
    entered, release = threading.Event(), threading.Event()
    calls = []

    async def run():
        async with spaniel.AsyncClient(settings=Settings(picture_memory=False)) as client:
            stream = client.connect("Did red turn on before blue turned off?", memory=tmp_path) if manual else client.watch("-", "Red?")
            async with stream:
                if manual:
                    await stream.send(picture(), time_ms=0)
                inner = stream._stream if manual else stream._watch
                close = inner.close

                def blocked():
                    calls.append(True)
                    entered.set()
                    assert release.wait(5)
                    return close()

                monkeypatch.setattr(inner, "close", blocked)
                first = asyncio.create_task(stream.aclose())
                try:
                    assert await asyncio.to_thread(entered.wait, 5)
                    first.cancel()
                    with pytest.raises(asyncio.CancelledError):
                        await first
                    second = asyncio.create_task(stream.aclose())
                    await asyncio.sleep(0)
                    assert not second.done()
                finally:
                    release.set()
                end = await asyncio.wait_for(second, 5)
                if manual:
                    assert end.kind == "end" and end.changes[0].evidence["reason"] == "insufficient_evidence"
                assert await stream.aclose() is end
            assert len(calls) == 1
            async with client.connect("Open?", memory=tmp_path):
                pass
    asyncio.run(run())


def test_async_watch_cancel_during_camera_stall(engine, monkeypatch):
    import asyncio
    import threading

    import vqengine.watch as driver
    entered, closed = threading.Event(), threading.Event()

    def stall(_):
        entered.set()
        closed.wait(.02)
        return None

    def source(*args, **kwargs):
        return SimpleNamespace(start=lambda: None, next=stall, close=closed.set, dropped=0)
    monkeypatch.setattr(driver, "LiveSource", source)
    async def run():
        async with spaniel.AsyncClient() as client:
            async with client.watch("rtsp://camera", "Running?") as stream:
                job = asyncio.create_task(anext(stream))
                assert await asyncio.to_thread(entered.wait, 5)
                with pytest.raises(RuntimeError, match="previous operation"):
                    await anext(stream)
                await stream.add(Question("another", "Is it red?"))
                assert len(stream.questions) == 2
                await stream.remove("another")
                await stream.update("q1", "Visible?")
                job.cancel()
                with pytest.raises(asyncio.CancelledError):
                    await asyncio.wait_for(job, 2)
            assert closed.is_set()
    asyncio.run(run())


def test_client_context_releases_resources_and_rejects_reuse(engine):
    with spaniel.Client() as client, client.connect("Red?") as s:
        assert s.questions[0].id == "q1"
    with pytest.raises(RuntimeError, match="closed"):
        client.connect("Green?")
    with pytest.raises(RuntimeError, match="closed"):
        client.load()


def test_maps_are_source_relative_and_have_no_flat_background_peaks(engine):
    from vqengine.spatial import boxes_for, points_for, unpad
    grid = np.full((18, 32), 160, dtype=np.uint8)
    assert points_for(grid, .5) == []
    grid[6, 15:17] = 221
    grid[12, 20] = 182
    assert [p["score"] for p in points_for(grid, .5)] == [221 / 255, 182 / 255]
    assert unpad(grid, (1080, 1440)).shape == (18, 24)
    assert unpad(grid, (1080, 1)).shape == (18, 1)
    assert unpad(grid, (1, 1920)).shape == (1, 32)
    boxes = {"text_labels": ["person"] * 5, "scores": [.9, .9, .9, np.nan, .85],
             "boxes": [[0, 0, 1, 1], [10, 9, 0, 0], [np.inf, 0, 1900, 999], [400, 10, 600, 800], [660, 0, 1260, 1080]]}
    assert boxes_for(boxes, "person", .5, (1080, 600)) == [{"x0": 0., "x1": 1., "y0": 0., "y1": 1., "score": .85}]


def test_real_tips_text_tower_matches_full_model_and_keeps_no_vision_copy(monkeypatch, tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import AutoProcessor, Tipsv2Config, Tipsv2Model

    from vqengine.detector import unit
    from vqengine.engine import BACKGROUND
    from vqengine.engine import Engine as RealEngine

    base = dict(hidden_size=32, num_attention_heads=4, num_hidden_layers=1)
    config = Tipsv2Config(text_config=dict(**base, intermediate_size=64, vocab_size=256),
                          vision_config=dict(**base, image_size=28, patch_size=14))
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(23)
        model = Tipsv2Model(config).eval()
        model.save_pretrained(tmp_path / "tipsv2-b14")
        x = dict(input_ids=torch.randint(0, 256, (1 + len(BACKGROUND), 9)),
                 attention_mask=torch.ones(1 + len(BACKGROUND), 9, dtype=torch.long))
        monkeypatch.setattr(AutoProcessor, "from_pretrained", lambda d: lambda **kw: x)
        runtime = SimpleNamespace(setup=SimpleNamespace(models_dir=tmp_path), device="cpu")
        expected = unit(model.get_text_features(**x).pooler_output, -1)
        torch.testing.assert_close(RealEngine.phrase_features(runtime, ["person"]), expected)
        assert not hasattr(runtime._text_model, "vision_model")
        x["input_ids"] = torch.ones(1, 65, dtype=torch.long)
        with pytest.raises(ValueError, match="shorter"):
            RealEngine.phrase_features(runtime, ["person"])


def test_real_omdet_postprocessing_maps_text_labels_and_normalized_boxes():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers.models.omdet_turbo.processing_omdet_turbo import OmDetTurboProcessor

    from vqengine.detector import FixedDetector
    from vqengine.spatial import boxes_for
    detector = object.__new__(FixedDetector)
    detector.proc = object.__new__(OmDetTurboProcessor)
    detector.classes = ["person", "truck"]
    # Padding up to eight detector classes must not shift the second phrase's class ID.
    logits = torch.full((3, 8), -30.)
    logits[0, 1] = 5
    logits[1, 0] = 4
    boxes = torch.tensor([[.5, .5, .25, .5], [.1, .1, .1, .1], [.2, .2, .1, .1]])
    detector.decoder = SimpleNamespace(boxes=boxes, logits=logits)
    detected = detector.select((1080, 1920))
    assert set(detected["text_labels"]) == {"person", "truck"}
    truck, = boxes_for(detected, "truck", .3, (1080, 1920))
    assert [truck[x] for x in ("x0", "y0", "x1", "y1")] == [.375, .25, .625, .75]
