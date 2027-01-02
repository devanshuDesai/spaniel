"""In-process clients. Importing this module or constructing a Client doesn't load torch."""
from __future__ import annotations

import threading
import time
from collections.abc import Generator, Iterable, Iterator
from contextlib import closing
from dataclasses import replace
from os import PathLike
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Generic, Literal, Self, TypedDict, TypeVar, Unpack, overload

from vqcore.api import Counts, Event, Question, Result, integer
from vqcore.settings import Settings
from vqengine.models import DECISION, LOW_BIT_MODES
from vqengine.registry import compile_questions, validate

if TYPE_CHECKING:
    from vqengine.session import Runtime

Pathish = str | PathLike[str]
Questions = str | Question | Iterable[Question]


class Options(TypedDict, total=False):
    models_dir: Pathish
    decision: str
    device: str | None
    low_bit: str
    mode: str
    settings: Settings


def normalize(questions: Questions) -> tuple[Question, ...]:
    if isinstance(questions, str):
        return (Question("q1", questions),)
    if isinstance(questions, Question):
        return (questions,)
    return tuple(questions)


class Client:
    """Lazily load one local model set. Each watch/connect has independent prompts and history."""

    def __init__(self, *, models_dir: Pathish = "models", decision: str = DECISION, device: str | None = None,
                 low_bit: str = "16", mode: str = "reduce-overhead", settings: Settings = Settings()):
        if low_bit not in LOW_BIT_MODES:
            raise ValueError(f"low_bit must be one of {LOW_BIT_MODES}")
        self.models_dir, self.decision, self.device = Path(models_dir), decision, device
        self.low_bit, self.mode, self.settings = low_bit, mode, settings
        self._runtime: Runtime | None = None
        self._lock = threading.Lock()
        self._closed = False

    def __enter__(self) -> Self:
        if self._closed:
            raise RuntimeError("client is closed")
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        """Release the client's model reference. Close child streams first."""
        with self._lock:
            self._closed = True
            self._runtime = None

    def load(self) -> Client:
        """Load weights now, for example before accepting connections on a local port."""
        with self._lock:
            if self._closed:
                raise RuntimeError("client is closed")
            if self._runtime is None:
                import torch

                from vqengine.engine import Engine, Setup
                from vqengine.session import Runtime
                device = torch.device(self.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
                mode = self.mode if device.type == "cuda" else "none"
                setup = Setup(self.models_dir, device, self.decision, self.low_bit, mode)
                engine = Engine(setup, shapes=(1,), parts=("frame", "localization", "order"), fps=self.settings.frame_rate)
                self._runtime = Runtime(engine, shared=True)
        return self

    def _get_runtime(self) -> Runtime:
        self.load()
        runtime = self._runtime
        if runtime is None:
            raise RuntimeError("client is closed")
        return runtime

    def _compile(self, questions: tuple[Question, ...]) -> dict:
        if self._closed:
            raise RuntimeError("client is closed")
        rows = compile_questions(questions)
        validate(rows, 1000 / self.settings.frame_rate)
        return rows

    def connect(self, questions: Questions, *, memory: Pathish | None = None) -> FrameStream:
        return FrameStream(self, normalize(questions), memory)

    @overload
    def watch(self, video: Pathish, questions: Questions = (), *, raw: Literal[False] = False, memory: Pathish | None = None,
              reconnect: int = 0, frames: int | None = None) -> Watch[Event]: ...

    @overload
    def watch(self, video: Pathish, questions: Questions = (), *, raw: Literal[True], memory: Pathish | None = None,
              reconnect: int = 0, frames: int | None = None) -> Watch[Result]: ...

    def watch(self, video: Pathish, questions: Questions = (), *, raw: bool = False, memory: Pathish | None = None,
              reconnect: int = 0, frames: int | None = None) -> Watch[Any]:
        return Watch(self, video, normalize(questions), raw, memory, reconnect, frames)


Edit = TypeVar("Edit")


class _Editable(Generic[Edit]):
    def __init__(self, questions: tuple[Question, ...]):
        self._questions = questions
        self._lock = threading.RLock()
        self._closed = False

    @property
    def questions(self) -> tuple[Question, ...]:
        return self._questions

    def _check(self) -> None:
        if self._closed:
            raise RuntimeError("stream is closed")

    def replace(self, questions: Questions) -> Edit:
        """Replace the complete set atomically. A rejected edit leaves the previous set in place."""
        raise NotImplementedError

    def add(self, question: Question) -> Edit:
        with self._lock:
            self._check()
            return self.replace((*self._questions, question))

    def update(self, id: str, text: str) -> Edit:
        """Edit just the wording, preserving the type, options and filter."""
        with self._lock:
            self._check()
            if not any(q.id == id for q in self._questions):
                raise KeyError(id)
            return self.replace(replace(q, text=text) if q.id == id else q for q in self._questions)

    def remove(self, id: str) -> Edit:
        with self._lock:
            self._check()
            if not any(q.id == id for q in self._questions):
                raise KeyError(id)
            return self.replace(q for q in self._questions if q.id != id)

    def __enter__(self) -> Self:
        self._check()
        return self

    def close(self) -> Result | None:
        raise NotImplementedError

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        self.close()


class FrameStream(_Editable[Result]):
    """A synchronous request/response stream. Call send for each sampled RGB image."""

    def __init__(self, client: Client, questions: tuple[Question, ...], memory: Pathish | None):
        super().__init__(questions)
        self._client = client
        rows = client._compile(questions)
        from vqengine.session import Session
        self._session = Session(client._get_runtime(), rows, client.settings, memory)
        self._end: Result | None = None
        self._explicit: bool | None = None
        try:
            self._session.warmup()
        except BaseException:
            self._session.close()
            raise

    def send(self, frame: object, *, time_ms: int | None = None, gap: bool = False) -> Result:
        """Send JPEG/PNG bytes, a Pillow image, or an HWC RGB uint8 array. Use one clock per stream."""
        from vqengine.input_frame import prepare_frame
        with self._lock:
            self._check()
            explicit = time_ms is not None
            if self._explicit is not None and explicit != self._explicit:
                raise ValueError("supply time_ms on every frame or on none")
            if time_ms is not None:
                integer("time_ms", time_ms, 0, 2**53 - 1)
            else:
                time_ms = max((self._session.last or 0) + 1, time.time_ns() // 1_000_000)
            if type(gap) is not bool:
                raise ValueError("gap must be a boolean")
            held, shape = prepare_frame(frame)
            batch = self._session.frame(held, time_ms, shape=shape, gap=gap)
            self._explicit = explicit
            return batch.public()

    def replace(self, questions: Questions) -> Result:
        with self._lock:
            self._check()
            new = normalize(questions)
            session = self._session
            prepared = session.prepare(self._client._compile(new))
            changes = tuple(c.event() for c in session.replace(prepared))
            self._questions = new
            return Result(session.seq, session.last or 0, changes=changes, kind="update", version=session.version)

    def disconnect(self) -> Result:
        """Invalidate the current state before switching or reconnecting the source."""
        with self._lock:
            self._check()
            return self._session.disconnect(self._session.last or 0).public()

    def close(self) -> Result:
        """End the timeline and report any unresolved before/after question once in the final result."""
        with self._lock:
            if self._end is None:
                self._closed = True
                self._end = self._session.finish().public()
                try:
                    self._session.close()
                finally:
                    del self._session, self._client
            return self._end


Item = TypeVar("Item", Event, Result)


class Watch(_Editable[None], Iterator[Item]):
    """Single-consumer iterator. An edit takes effect immediately before the next frame."""

    def __init__(self, client: Client, video: Pathish, questions: tuple[Question, ...], raw: bool, memory: Pathish | None,
                 reconnect: int, frames: int | None):
        super().__init__(questions)
        self._client = client
        integer("reconnect", reconnect, 0, 1000)
        if reconnect and "://" not in str(video):
            raise ValueError("reconnect needs a network video source")
        if frames is not None:
            integer("frames", frames, 1, 2**53 - 1)
        if questions:
            self._client._compile(questions)
        self.video, self.raw, self.memory = video, raw, memory
        self.reconnect, self.frames, self.counts = reconnect, frames, Counts()
        self._running = False
        self._stop = SimpleNamespace(asked=False, running=False)
        self._pending: Any = None
        self._iter = self._run()

    def replace(self, questions: Questions) -> None:
        with self._lock:
            self._check()
            new = normalize(questions)
            rows = self._client._compile(new)
            if self._running:
                self._pending = self._client._get_runtime().prepare(rows, 1000 / self._client.settings.frame_rate)
            self._questions = new

    def apply(self, session: Any, t: int) -> list:
        """Apply only the latest successful edit when the next frame arrives."""
        with self._lock:
            prepared, self._pending = self._pending, None
            return [] if prepared is None else session.replace(prepared, t)

    def _run(self) -> Generator[Any, None, None]:
        try:
            with self._lock:
                rows = self._client._compile(self._questions)
                self._running = True
            from vqengine.watch import batches
            with closing(batches(self.video, rows, None, self._client.settings, self.memory, self.frames, self.counts,
                                 stop=self._stop, edits=self, raw=self.raw, reconnect=self.reconnect, runtime=self._client._get_runtime())) as packets:
                for batch in packets:
                    if self.raw:
                        yield batch.public()
                    else:
                        for change in batch.changes:
                            yield change.event()
        finally:
            self._closed = True
            self._pending = None
            del self._client

    def __next__(self) -> Item:
        return next(self._iter)

    def stop(self) -> None:
        """Request a graceful stop, including from another thread while waiting for a camera."""
        self._stop.asked = True

    def close(self) -> None:
        self._iter.close()
        if not self._closed:
            del self._client
        self._closed = True


def connect(questions: Questions, *, memory: Pathish | None = None, **options: Unpack[Options]) -> FrameStream:
    """Start a local frame-by-frame stream. Use Client.connect to reuse weights across streams."""
    return Client(**options).connect(questions, memory=memory)


@overload
def watch(video: Pathish, questions: Questions = (), *, raw: Literal[False] = False, memory: Pathish | None = None, reconnect: int = 0,
          frames: int | None = None, **options: Unpack[Options]) -> Watch[Event]: ...


@overload
def watch(video: Pathish, questions: Questions = (), *, raw: Literal[True], memory: Pathish | None = None, reconnect: int = 0,
          frames: int | None = None, **options: Unpack[Options]) -> Watch[Result]: ...


def watch(video: Pathish, questions: Questions = (), *, raw: bool = False, memory: Pathish | None = None, reconnect: int = 0,
          frames: int | None = None, **options: Unpack[Options]) -> Watch[Any]:
    """Watch a video, JPEG/PNG photo, FFmpeg address or '-' for stdin. Use a context manager when stopping early."""
    return Watch(Client(**options), video, normalize(questions), raw, memory, reconnect, frames)
