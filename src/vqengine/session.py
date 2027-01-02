"""One serialized inference engine can serve several independent stream sessions."""
from __future__ import annotations

import threading
import time
from collections import deque
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path

import torch

from vqcore.api import SPATIAL, Result
from vqcore.settings import VOTES, Settings
from vqengine.answers import Answers
from vqengine.images import SIZE
from vqengine.memory import STREAM, alone, open_answers
from vqengine.picture_writer import Pictures
from vqengine.registry import fit, frame_rows, spatial_names
from vqengine.spatial import measure

CLEANUP_MS, SEEN_MS = 3_600_000, 10_000


@dataclass
class Batch:
    seq: int
    time_ms: int
    raw: dict
    changes: list
    kind: str = "frame"
    dropped: int = 0
    latency_ms: float | None = None
    version: int = 1

    def public(self):
        return Result(self.seq, self.time_ms, self.raw, tuple(c.event() for c in self.changes), self.kind, self.dropped, self.latency_ms, self.version)


@dataclass(eq=False)
class Program:
    questions: dict
    rows: list
    boxes: tuple
    maps: tuple
    detector_features: object = None
    heat_features: object = None


class Runtime:
    """All operations on the engine's mutable buffers must hold this lock, including question edits."""

    def __init__(self, engine, shared=False):
        self.engine, self.shared = engine, shared
        self.lock = threading.Lock()
        self.active = None
        self.warm = False

    def activate(self, program):
        if self.active is program:
            return
        e, previous = self.engine, self.active
        self.active = None          # if a registration fails, the next frame will rebind the last good program
        if previous is None or previous.rows != program.rows:
            e.register(program.rows)
        if program.boxes and (previous is None or previous.boxes != program.boxes):
            e.detector.load(list(program.boxes), program.detector_features)
        if program.maps and (previous is None or previous.maps != program.maps):
            e.phrases(program.maps, program.heat_features)
        self.active = program

    def prepare(self, rows, period_ms, previous=None):
        with self.lock:
            e = self.engine
            fit(e.fp.tok, rows, period_ms)
            boxes, maps = spatial_names(rows)
            p = Program(rows, frame_rows(rows), boxes, maps)
            if boxes:
                p.detector_features = previous.detector_features if previous and previous.boxes == boxes else e.detector.features(list(boxes))
            if maps:
                p.heat_features = previous.heat_features if previous and previous.maps == maps else e.phrase_features(maps)
            self.activate(p)
            return p

    def warmup(self, program, probes):
        with self.lock:
            if self.warm:
                return
            self.activate(program)
            e = self.engine
            blank = torch.zeros(*SIZE, 3, dtype=torch.uint8)
            pair = next(iter(probes.values()), None)
            for k in range(8):
                e.frame(k, blank)
                if pair and k >= VOTES:
                    e.compare(VOTES, pair)
                if program.boxes:
                    e.detect(.3)
            e.reset()
            self.warm = True


class Session:
    """One timeline, registration, comparison history, and optional memory writer.

    Source drivers own the clock and the buffers. Each session has a single caller.
    Only model operations are serialized across different sessions.
    """

    def __init__(self, runtime: Runtime, rows, settings: Settings, memory=None):
        self.runtime = runtime
        self.period_ms = 1000 / settings.frame_rate
        self.program = runtime.prepare(rows, self.period_ms)
        self.seq, self.last, self.seen, self.cleaned = 0, None, None, None
        self.last_frame = None
        self.version = 1
        self.past = deque(maxlen=VOTES)
        self.store = self.pictures = None
        self.closed = False
        with ExitStack() as stack:
            if memory is not None:
                folder = Path(memory)
                stack.callback(alone(folder).close)
                self.store = open_answers(folder, settings)
                stack.callback(self.store.db.close)
                if settings.picture_memory:
                    self.pictures = Pictures(folder, settings, STREAM, SIZE, 0)
                    stack.callback(self._close_pictures)
                    self.pictures.start()
            self.answers = Answers(rows, self.period_ms, self.store)
            self.stack = stack.pop_all()

    def _close_pictures(self):
        if error := self.pictures.close():
            raise RuntimeError(f"the picture writer stopped: {error}")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def close(self):
        if not self.closed:
            self.closed = True
            self.past.clear()
            with self.stack:
                self.answers.end(self.last or 0)

    def warmup(self):
        self.runtime.warmup(self.program, self.answers.probes)

    def prepare(self, questions):
        return self.runtime.prepare(questions, self.period_ms, self.program)

    def replace(self, program, t=None):
        if list(program.questions.items()) == list(self.answers.questions.items()):
            return []
        t = (self.last or 0) if t is None else t
        self.answers, retired = self.answers.revise(program.questions, t, self.period_ms)
        self.program = program
        self.version += 1
        if not self.answers.probes:
            self.past.clear()
        return retired

    def _step(self, held, t, shape, gap, raw):
        runtime = self.runtime
        with runtime.lock:
            runtime.activate(self.program)
            engine = runtime.engine
            result = engine.frame(self.seq, held, shape=shape) if shape != SIZE else engine.frame(self.seq, held)
            spatial = measure(engine, self.program.questions, result, shape) if self.program.boxes or self.program.maps else None
            compare = None
            if self.answers.probes:
                compare = engine.compare
                if runtime.shared:
                    # Other streams can overwrite the ring between calls. Retain only this
                    # stream's last three feature tensors, never another stream's pixels.
                    if gap or result["empty"]:
                        self.past.clear()
                    compare = lambda lag, probes: engine.compare(lag, probes, earlier=self.past[-lag])
            changes = self.answers.frame(t, result["p"], result["empty"], compare, gap, raw=raw, spatial=spatial)
            if runtime.shared and self.answers.probes and not result["empty"]:
                self.past.append(engine.feature())
            return changes, result.get("vector")

    def frame(self, held, t, *, shape=SIZE, gap=False, raw=True, dropped=0):
        start = time.perf_counter()
        if self.closed:
            raise RuntimeError("stream is closed")
        if self.last is not None and t <= self.last:
            raise ValueError("frame timestamps must increase")
        # An expiry tick advances the clock without supplying a sample.
        if self.last_frame is not None:
            gap = gap or t - self.last_frame > 2.5 * self.period_ms
        # A rejected input above is retryable. After inference has begun even a
        # ValueError can mean partially updated votes or model buffers. Treat it
        # as a processing failure, never as a client error with a public message.
        self.last = self.last_frame = t
        try:
            changes, vector = self._step(held, t, shape, gap, raw)
        except Exception as exc:
            self.close()
            raise RuntimeError("frame processing failed") from exc
        if self.pictures:
            # Per-frame coordinates must not turn every frame into a stored event.
            self.pictures.take(t, held, event=any(c.type not in SPATIAL for c in changes), vector=vector)
        if self.store and (self.seen is None or t - self.seen >= SEEN_MS):
            self.store.mark_seen(STREAM, t)
            self.seen = t
        if self.store and (self.cleaned is None or t - self.cleaned >= CLEANUP_MS):
            self.store.cleanup(STREAM, t, t)
            self.cleaned = t
        packet = Batch(self.seq, t, self.answers.raw, changes, dropped=dropped,
                       latency_ms=round((time.perf_counter() - start) * 1000, 3), version=self.version)
        self.seq += 1
        return packet

    def tick(self, t):
        self.last = t
        return Batch(self.seq, t, {}, self.answers.tick(t), "tick", version=self.version)

    def disconnect(self, t):
        self.past.clear()
        self.last_frame = None
        if self.last is not None:
            self.last = t
        self.answers, changes = self.answers.revise(self.answers.questions, t, self.period_ms, disconnect=True)
        return Batch(self.seq, t, {}, changes, "gap", version=self.version)

    def finish(self):
        t = self.last or 0
        return Batch(self.seq, t, {}, self.answers.unresolved(t) if self.seq else [], "end", version=self.version)
