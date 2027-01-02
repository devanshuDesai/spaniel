"""Drive one session from a video, stdin or a camera. The CLI and SDK consume the same batches."""
from __future__ import annotations

import time
from contextlib import closing
from pathlib import Path

from vqcore.api import MAX_BYTES, SPATIAL, Counts, Filter, integer
from vqcore.settings import Settings
from vqengine.answers import Answers as Answers
from vqengine.answers import Change as Change
from vqengine.engine import Engine, Setup
from vqengine.images import SIZE
from vqengine.registry import fit as fit
from vqengine.registry import orders
from vqengine.runtime import now_ms
from vqengine.session import Runtime, Session
from vqengine.source import Ended, LiveSource, SourceFailed

TICK_S = 1  # expire stale answers even when a camera stalls


class Stop:
    """During streaming, finish the current frame and close the memory on SIGINT or SIGTERM.
    Before that, for example when the models load, stop the program at once."""

    def __init__(self):
        self.asked = self.running = False

    def __call__(self, *_):
        self.asked = True
        if not self.running:
            raise KeyboardInterrupt


def event_time(first):
    """Wall time of the first byte in milliseconds since 1970."""
    return round(time.time() * 1000 - (now_ms() - first))


def _wait(attempt, stop):
    """Bound reconnect cost and keep Ctrl-C responsive even during backoff."""
    until = time.monotonic() + min(15, .25 * 2 ** min(6, attempt))
    while not stop.asked and (left := until - time.monotonic()) > 0:
        time.sleep(min(left, .1))


def _edit(session, edits, t):
    if hasattr(edits, "apply"):
        return edits.apply(session, t)
    # QuestionFile catches registration errors and leaves the last good program active.
    prepared = None

    def register(rows):
        nonlocal prepared
        prepared = session.prepare(rows)

    updated = edits.poll(session.answers.questions, register)
    return session.replace(prepared, t) if updated else []


def _still(video, questions):
    """A single photo supplies one vote. Never repeat it to simulate a timeline."""
    if "://" in str(video) or Path(video).suffix.lower() not in (".jpg", ".jpeg", ".png") or not Path(video).is_file():
        return None, questions
    from vqengine.input_frame import prepare_frame
    with Path(video).open("rb") as f:
        image = prepare_frame(f.read(MAX_BYTES + 1))
    temporal = orders(questions)
    rows = {k: {**row, "filter": Filter(votes=1)}
            if row["type"] in ("yes_no", "count", "choice") and "filter" not in row and k not in temporal else row
            for k, row in questions.items()}
    return image, rows


def batches(video, questions, setup, settings=Settings(), memory=None, frames=None, counts=None, stop=None, edits=None, *,
            raw=True, reconnect=0, runtime=None):
    """Yield completed frames after releasing the decoder buffer, including any edit and gap events."""
    integer("reconnect", reconnect, 0, 1000)
    if reconnect and "://" not in str(video):
        raise ValueError("reconnect needs a network video source")
    counts, stop = counts or Counts(), stop or Stop()
    still, questions = _still(video, questions)
    editable = edits is not None
    geometry = editable or any(r["type"] in SPATIAL for r in questions.values())
    if runtime is None:
        parts = ("frame", "localization")
        if editable or orders(questions) or any(r["type"] == "moment" for r in questions.values()):
            parts += ("order",)
        runtime = Runtime(Engine(setup, shapes=(1,), parts=parts, fps=settings.frame_rate))

    with Session(runtime, questions, settings, memory) as session:
        session.warmup()
        stop.running = True
        try:
            if still is not None and not stop.asked:
                held, shape = still
                batch = session.frame(held, time.time_ns() // 1_000_000, shape=shape, raw=raw)
                counts.done += 1
                yield batch
                end = session.finish()
                if end.changes:
                    yield end
                return
            while not stop.asked and (frames is None or counts.done < frames):
                source = LiveSource(video, fps=settings.frame_rate, loop=False, **({"geometry": True} if geometry else {}))
                previous = None
                try:
                    source.start()
                    while not stop.asked and (frames is None or counts.done < frames):
                        try:
                            got = source.next(TICK_S)
                        except (Ended, SourceFailed) as error:
                            if not stop.asked and counts.reconnects < reconnect:
                                break
                            if not stop.asked and isinstance(error, SourceFailed):
                                raise
                            end = session.finish()
                            if end.changes:
                                yield end
                            return
                        if got is None:
                            tick = session.tick(max((session.last or 0) + 1, round(time.time() * 1000)))
                            if tick.changes:
                                yield tick
                            continue
                        seq, first, i, _ = got
                        try:
                            dropped = seq if previous is None else max(0, seq - previous[0] - 1)
                            gap = dropped > 0 or (previous is not None and first - previous[1] > 2500 / settings.frame_rate)
                            previous = seq, first
                            t = max((session.last or 0) + 1, event_time(first))
                            retired = _edit(session, edits, t) if editable else []
                            shape = source.shapes[i] if geometry else SIZE
                            batch = session.frame(source.memory[i], t, shape=shape, gap=gap, raw=raw, dropped=dropped)
                            batch.changes[:0] = retired
                            counts.done += 1
                        finally:
                            source.free.put(i)
                        yield batch
                    else:
                        # A processed-frame limit or graceful stop ends the
                        # timeline just like EOF for a pending order question.
                        end = session.finish()
                        if end.changes:
                            yield end
                        return
                finally:
                    source.close()
                    counts.dropped += source.dropped
                    # Release the old reader's pinned buffers before yielding a
                    # gap, waiting for backoff or constructing the next reader.
                    del source
                if not stop.asked:
                    yield session.disconnect(max((session.last or 0) + 1, round(time.time() * 1000)))
                    _wait(counts.reconnects, stop)
                    if not stop.asked:
                        counts.reconnects += 1
        finally:
            if session.pictures:
                counts.lost = session.pictures.lost


def watch(video, questions, setup: Setup, settings: Settings = Settings(), memory=None, out=print, frames=None, counts=None, stop=None, edits=None, *,
          raw=False, reconnect=0):
    """Push stable changes or complete frame results to a consumer, closing the source even on a broken pipe."""
    counts = counts or Counts()
    with closing(batches(video, questions, setup, settings, memory, frames, counts, stop, edits, raw=raw, reconnect=reconnect)) as stream:
        for batch in stream:
            if raw:
                out(batch.public())
            else:
                for change in batch.changes:
                    out(change)
    return counts
