# Python SDK

[Install](install.md) · [Question types](api.md#questions) · [HTTP and WebSocket](api.md) · [TypeScript](../sdk/typescript/README.md)

After [setting up the engine and downloading the models](install.md#set-up-the-engine), start in the checkout with the virtual environment active. The Python package ships with the CLI. No account or service is needed for local inference.

## Watch a recording

```python
from spaniel import Question, watch

questions = [
    Question("crew", "How many workers are visible?", "count"),
    Question("cross", "A worker crossed the tape", "moment"),
]
with watch("docs/media/warehouse.mp4", questions, mode="none") as stream:
    for event in stream:
        print(event.time_ms, event.id, event.value)
print(stream.counts)
```

By default the iterator yields an `Event` on a confirmed change, moment pulse or spatial measurement. A string such as `watch("start.mp4", "Did the car move before the lights went out?")` gets ID `q1`. Pass a `Question` or a list for explicit IDs. The reader accepts the same [files, stdin and FFmpeg addresses](pipes.md) as the CLI. Use `reconnect=3` to retry a network source up to three times per run.

Use a context manager if you might break out of the loop. Call `stream.stop()` from another thread to request shutdown between frames. `stream.counts` tracks processed frames (`done`), decoder drops (`dropped`), missed picture writes (`lost`) and retry attempts (`reconnects`).

For a local photo, try `watch("frame.jpg", "Is the gate open?", raw=True)`. A JPEG or PNG supplies one sample. Without an explicit filter, a single vote can confirm a photo answer. Video inputs keep the default three votes.

## Change the question while the video runs

```python
from spaniel import Filter, Question, watch

crew = Question("crew", "How many workers are visible?", "count",
                filter=Filter(votes=2, hold_ms=500))
with watch("docs/media/warehouse.mp4", crew, raw=True, mode="none") as stream:
    for packet in stream:
        if packet.kind != "frame":
            continue
        print(packet.seq, packet.version, packet.answers["crew"].value)
        if packet.seq == 20:
            stream.update("crew", "How many workers are to the right of the tape?")
        for change in packet.changes:
            print("change", change.question, change.value, change.reason)
```

`raw=True` yields a [Result](api.md#results) on every processed frame. `packet.answers` has typed readings keyed by ID. `packet.changes` includes changes made by the vote filter, including a possible `None` when the old wording retires. Test `value is None` to distinguish unknown from `0` or `False`. Use `.to_dict()` for JSON serialization.

```python
from spaniel import Question, watch

with watch("docs/media/warehouse.mp4", mode="none") as stream:
    stream.add(Question("person", "person", "boxes"))
    stream.add(Question("vest", "orange vest", "points", heatmap=True))
    for event in stream:
        if event.id == "person" and event.value:
            print(event.value[0])
            break
```

- `add(question)` appends one signal. `update(id, text)` changes its wording. `remove(id)` drops it. Keep at least one question active.
- `replace(questions)` changes types, options or the whole set. Unchanged signals retain their votes. A rejected active edit raises `ValueError` and keeps the last good configuration.
- A watch starts on first iteration. Token limits are checked when the model is available. Successful edits between frames take effect together on the next frame. `stream.questions` is the current requested set. See [coordinates and heatmaps](api.md#locations) for the spatial result format.

## Bring your own frames

Use `connect` when you control decoding or need exact capture times. Extract three successive samples at 5 FPS and send their original times.

```bash
mkdir -p out
ffmpeg -v error -ss 5.6 -i docs/media/warehouse.mp4 -vf fps=5 -frames:v 3 out/worker-%02d.jpg
```

```python
from pathlib import Path
from spaniel import Client, Question

with Client(mode="none") as client:
    with client.connect(Question("crew", "How many workers?", "count")) as stream:
        for n, t in enumerate((5600, 5800, 6000), start=1):
            image = Path(f"out/worker-{n:02d}.jpg").read_bytes()
            result = stream.send(image, time_ms=t)
            print(result.answers["crew"].value, result.changes)
        print(stream.update("crew", "How many workers are wearing vests?").changes)
        print(stream.close().changes)
```

`send` accepts JPEG or PNG bytes, a Pillow image, or an RGB `uint8` NumPy array or CPU PyTorch tensor with shape `(height, width, 3)`. OpenCV decoders usually return BGR. Convert to RGB first. [Image limits](api.md#limits-and-errors) apply to local calls too.

Sample at the configured rate. Timestamps in milliseconds must increase. Supply them on every frame or leave them off to use the arrival clock. Use `gap=True` on a frame after a missing sample. Call `disconnect()` to clear state after a source change. `close()` returns a final result so an unresolved before/after question can report insufficient evidence. Manual streams return a result on each operation. They do not run a background expiry timer.

### Reuse the models

`Client()` loads lazily. Call `client.load()` to load weights before opening the first stream. `client.watch(...)` and `client.connect(...)` share one model set. Streams have independent state and serialize access to the engine. Process each stream on one thread, especially with SQLite memory enabled. Close the streams before the client. The top-level `watch` and `connect` helpers each create their own client.

| Client option | Default |
| --- | --- |
| `models_dir` | `"models"` relative to the working directory |
| `decision` | `"Qwen3-VL-4B-Instruct"`. See [smaller model setup](install.md#smaller-model-or-separate-disk). |
| `device` | First CUDA device if available, otherwise CPU |
| `mode` | `"reduce-overhead"` on CUDA. Use `"none"` for a short run. |
| `low_bit` | `"16"`. Experimental formats can download additional kernels. |
| `settings` | `Settings()`, including `frame_rate=5`. Use `Settings.load("settings.toml")` for [file settings](reference.md#settings-file). |

`watch(..., frames=50)` stops after 50 processed frames. `watch` and `connect` also take `memory`. The [question schema](api.md#questions) applies to `Question(id, text, type="yes_no", options=(), filter=None, threshold=None, heatmap=False, cooldown_ms=None)`. Load an existing JSON prompt list with `[Question.from_dict(q) for q in data]`.

## Async applications

```python
import asyncio
from spaniel import AsyncClient

async def main():
    async with AsyncClient(mode="none") as client:
        async with client.watch("docs/media/conveyor.mp4", "Is a pineapple visible?") as stream:
            async for event in stream:
                print(event.id, event.value)
                if event.value is True:
                    break

asyncio.run(main())
```

An async watch runs the blocking decoder and memory writer on a worker thread. Await `stream.add(question)`, `stream.update(id, text)`, `stream.remove(id)` or `stream.replace(questions)`. For an async manual loop use `async with client.connect(questions) as stream` and `await stream.send(image, time_ms=t)`. Await each manual operation before sending another.

Cancelling a watch read or a manual operation closes that stream. A running model call can still finish and record a result before cleanup. Open a new stream to continue. If cleanup itself is interrupted, `await stream.aclose()` again to wait for the same cleanup and retrieve the manual stream’s final result.

## Record and query

```bash
spaniel watch docs/media/warehouse.mp4 --mode none --memory ~/spaniel-demo \
  --count "[crew] How many workers are visible?"
```

```python
from pathlib import Path
from spaniel import ask, history

memory = Path.home() / "spaniel-demo"
for interval in history(memory, id="crew"):
    print(interval.t_on, interval.t_off, interval.question, interval.value)
print(ask(memory, "Is anyone wearing an orange vest?", find="orange vest"))
```

`history(memory, since_ms=0, id=None)` reads saved intervals without loading a model. `ask` runs a separate search on saved pictures with optional `since_ms` and `until_ms`, an exclusive upper bound. Both use Unix milliseconds for camera recordings. A manual stream records the timestamps you provide. Use wall times if you plan to query by age.

Use `memory=...` only when you want recordings. The default saves unencrypted images. In a Python script with picture memory enabled, put the call inside `if __name__ == "__main__":` so the picture writer can start safely. For intervals alone use `Settings(picture_memory=False)`. [Retention and search limits](guide.md#choose-what-to-keep)

## Connect to a resident service

A second process on the same host can install just the base package with `python -m pip install -e .`. Start [`spaniel serve`](api.md#send-your-first-frame) in the engine environment. The consumer needs no model files, PyTorch or FFmpeg when supplying encoded images. A remote stream supports the same `add`, `update`, `remove` and `replace` methods as a local stream.

```python
from pathlib import Path
from spaniel import Remote

client = Remote()
print(client.health())
with client.connect("Is anyone wearing an orange vest?") as stream:
    image = Path("out/worker-01.jpg").read_bytes()
    print(stream.send(image, time_ms=0).answers["q1"].value)
```

`Remote(port=8765, token=None, timeout=120, frame_retries=2)` uses HTTP on loopback and reads `SPANIEL_TOKEN` by default. `RemoteError` exposes `status`, `code` and `details`. A lost frame reply triggers up to two automatic retries with identical bytes and timestamps. Set `frame_retries` from 0 to 8. Transport failures can still raise `OSError` or `http.client.HTTPException`. See [clocks and retries](api.md#clocks-and-retries).

If an edit reply is lost, call `stream.refresh()` and inspect `stream.questions`, `stream.version` and `stream.next_seq` before retrying. Refresh preserves votes on unchanged questions. For a missing frame result, repeat the same `send` first. Refresh advances past an accepted frame without returning its changes.
