"""Async front end for local inference. Keep decoding, SQLite and shutdown on the owning thread."""
from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from typing import Any, Generic, Literal, Self, TypeVar, Unpack, overload

from spaniel.client import Client, FrameStream, Item, Options, Pathish, Questions, Watch
from vqcore.api import Counts, Event, Question, Result

T = TypeVar("T")
End = TypeVar("End")


class _Worker(Generic[End]):
    def __init__(self) -> None:
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spaniel-stream")
        self._closing: asyncio.Future[End] | None = None
        self._busy = False

    @property
    def _closed(self) -> bool:
        return self._closing is not None

    async def _call(self, func: Callable[..., T], *args: Any, **kwargs: Any) -> T:
        if self._closed:
            raise RuntimeError("stream is closed")
        if self._busy:
            raise RuntimeError("await the previous operation first")
        self._busy = True
        try:
            return await asyncio.get_running_loop().run_in_executor(self._pool, partial(func, *args, **kwargs))
        except asyncio.CancelledError:
            # A running worker may have committed a change the caller will never see.
            # Queue cleanup behind it before allowing any more operations.
            await self.aclose()
            raise
        finally:
            self._busy = False

    def _close(self) -> End:
        raise NotImplementedError

    async def aclose(self) -> End:
        """Every waiter observes the same cleanup, even if another waiter was cancelled."""
        if self._closing is None:
            self._closing = asyncio.get_running_loop().run_in_executor(self._pool, self._close)
            self._pool.shutdown(wait=False)
        return await asyncio.shield(self._closing)


class AsyncWatch(_Worker[None], AsyncIterator[Item]):
    """Use async with when breaking early. Each next call pulls exactly one output."""

    def __init__(self, stream: Watch[Item]):
        super().__init__()
        self._watch: Watch[Item] = stream

    @property
    def counts(self) -> Counts:
        return self._watch.counts

    @property
    def questions(self) -> tuple[Question, ...]:
        return self._watch.questions

    async def __aenter__(self) -> Self:
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def __anext__(self) -> Item:
        if self._closed:
            raise StopAsyncIteration
        if self._busy:
            raise RuntimeError("await the previous operation first")
        try:
            item = await self._call(next, self._watch, None)
        except Exception:
            await self.aclose()
            raise
        if item is None:
            await self.aclose()
            raise StopAsyncIteration
        return item

    async def update(self, id: str, text: str) -> None:
        # A paused or quiet stream may be waiting for a change on the reader thread.
        await asyncio.to_thread(self._watch.update, id, text)

    async def replace(self, questions: Questions) -> None:
        await asyncio.to_thread(self._watch.replace, questions)

    async def add(self, question: Question) -> None:
        await asyncio.to_thread(self._watch.add, question)

    async def remove(self, id: str) -> None:
        await asyncio.to_thread(self._watch.remove, id)

    async def aclose(self) -> None:
        if not self._closed:
            self._watch.stop()
        await super().aclose()

    def _close(self) -> None:
        self._watch.close()


class AsyncFrameStream(_Worker[Result | None]):
    """Use async with client.connect(...) to start and release a manual image stream."""

    def __init__(self, client: Client, questions: Questions, memory: Pathish | None):
        super().__init__()
        self._start = partial(client.connect, questions, memory=memory)
        self._stream: FrameStream | None = None

    async def __aenter__(self) -> Self:
        if self._closed or self._stream is not None:
            raise RuntimeError("open a new stream for another context")
        def start() -> None:
            self._stream = self._start()
        try:
            await self._call(start)
        except BaseException:
            await self.aclose()
            raise
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    def _active(self) -> FrameStream:
        if self._stream is None:
            raise RuntimeError("use async with client.connect(...)")
        return self._stream

    @property
    def questions(self) -> tuple[Question, ...]:
        return self._active().questions

    async def send(self, frame: object, *, time_ms: int | None = None, gap: bool = False) -> Result:
        return await self._call(self._active().send, frame, time_ms=time_ms, gap=gap)

    async def update(self, id: str, text: str) -> Result:
        return await self._call(self._active().update, id, text)

    async def replace(self, questions: Questions) -> Result:
        return await self._call(self._active().replace, questions)

    async def add(self, question: Question) -> Result:
        return await self._call(self._active().add, question)

    async def remove(self, id: str) -> Result:
        return await self._call(self._active().remove, id)

    async def disconnect(self) -> Result:
        return await self._call(self._active().disconnect)

    def _close(self) -> Result | None:
        # Resolve _stream inside the worker. Cancellation can race model startup.
        return self._stream.close() if self._stream else None


class AsyncClient:
    """Share a local engine across async watches and frame loops."""

    def __init__(self, **options: Unpack[Options]):
        self._client = Client(**options)

    async def __aenter__(self) -> Self:
        self._client.__enter__()
        return self

    async def __aexit__(self, *_: object) -> None:
        await self.aclose()

    async def aclose(self) -> None:
        await asyncio.to_thread(self._client.close)

    def connect(self, questions: Questions, *, memory: Pathish | None = None) -> AsyncFrameStream:
        return AsyncFrameStream(self._client, questions, memory)

    @overload
    def watch(self, video: Pathish, questions: Questions = (), *, raw: Literal[False] = False, memory: Pathish | None = None,
              reconnect: int = 0, frames: int | None = None) -> AsyncWatch[Event]: ...

    @overload
    def watch(self, video: Pathish, questions: Questions = (), *, raw: Literal[True], memory: Pathish | None = None,
              reconnect: int = 0, frames: int | None = None) -> AsyncWatch[Result]: ...

    def watch(self, video: Pathish, questions: Questions = (), *, raw: bool = False, memory: Pathish | None = None,
              reconnect: int = 0, frames: int | None = None) -> AsyncWatch[Any]:
        if raw:
            return AsyncWatch(self._client.watch(video, questions, raw=True, memory=memory, reconnect=reconnect, frames=frames))
        return AsyncWatch(self._client.watch(video, questions, memory=memory, reconnect=reconnect, frames=frames))
