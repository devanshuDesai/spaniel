"""Writes the small pictures of the picture memory in a process of its own, so the worker of the engine does not wait for it.

The worker copies a frame into a free buffer of shared memory (`take`) and continues. The process makes the frame smaller, encodes it as
WebP, and gives it to `vqcore.pictures` with its vector for the search. If no buffer is free, the picture is lost and counted: the frame job is more important.

A thread is not sufficient. With 5 pictures each second, a thread made the 99th percentile of the frame job longer, because the two
threads share one Python interpreter.
"""
import ctypes
import io
import multiprocessing as mp
import os
import signal
import time
import warnings
from collections import deque

import numpy as np
from PIL import Image

from vqcore.pictures import PictureStore

SIZE = (504, 896)                      # height and width
QUALITY = 80
CLEANUP_S = 3600
STOP_S = 30                            # after a SIGTERM, the time to write the last pictures
MEASURED = 20_000                      # the times and sizes of the newest pictures, for the benchmark. A camera runs for months, so the list has a limit


def encode(frame) -> bytes:
    """`frame`: an array of (height, width, 3), 8-bit."""
    out = io.BytesIO()
    Image.fromarray(frame).resize(SIZE[::-1], Image.Resampling.BILINEAR).save(out, "WEBP", quality=QUALITY)
    return out.getvalue()


def stop_soon(*_):
    """The engine sends the end after the last picture. The limit is for an engine that sends no end, and a second SIGTERM does not move it."""
    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    signal.alarm(STOP_S)


def write(folder, settings, shorter, stream, shape, memory, work, free, done, cores):
    """The process. It sends "ready" when the store is open, and at the end the number of pictures, the times, the sizes, and the text of an error or None."""
    signal.signal(signal.SIGINT, signal.SIG_IGN)              # Ctrl-C goes to this process too. The engine then sends the end, after the last picture
    signal.signal(signal.SIGTERM, stop_soon)                  # systemd sends it to all processes
    ms, sizes, cleaned, error = deque(maxlen=MEASURED), deque(maxlen=MEASURED), None, None
    written = 0
    try:
        if cores:
            os.sched_setaffinity(0, cores)
        os.nice(10)
        frames = [np.frombuffer(m, np.uint8).reshape(*shape, 3) for m in memory]
        store = PictureStore(folder, settings, shorter)
        done.send("ready")
        while (item := work.get()) is not None:
            i, t, event, vector = item
            start = time.perf_counter()
            data = encode(frames[i])
            free.put(i)
            store.add(stream, t, data, event, vector)
            ms.append((time.perf_counter() - start) * 1000), sizes.append(len(data))
            written += 1
            if cleaned is None or t - cleaned >= CLEANUP_S * 1000:
                cleaned = t
                store.cleanup({stream: t})
        store.db.close()
    except Exception as e:
        error = f"{type(e).__name__}: {e}"
        free.put(error)
    done.send((written, list(ms), list(sizes), error))


class Pictures:
    def __init__(self, folder, settings, stream, shape, start_ms, cores=None, buffers=4, shorter=False):
        """`start_ms`: the event time of the time 0 of the stream. `cores`: the cores for the process."""
        import torch
        ctx = mp.get_context("spawn")                         # a fork of a process with a CUDA context is not safe
        memory = [ctx.RawArray(ctypes.c_uint8, shape[0] * shape[1] * 3) for _ in range(buffers)]
        self.memory = [torch.frombuffer(m, dtype=torch.uint8).view(*shape, 3) for m in memory]
        self.free, self.work = ctx.SimpleQueue(), ctx.SimpleQueue()
        for i in range(buffers):
            self.free.put(i)
        self.done, self.end = ctx.Pipe(duplex=False)
        self.process = ctx.Process(target=write, daemon=True, args=(folder, settings, shorter, stream, shape, memory, self.work, self.free, self.end, cores))
        self.start_ms, self.period, self.place = start_ms, 1000 / settings.picture_rate, None
        self.lost, self.written, self.ms, self.bytes, self.error = 0, None, [], [], None        # `written`: None until the end

    def start(self):
        """Returns when the store is open. A store that refuses the settings gives an error here."""
        self.process.start()
        self.end.close()                                      # so a process that stops ends the wait
        if self._receive(60) != "ready":
            raise RuntimeError(f"the picture writer did not start: {self.error}")

    def _receive(self, wait_s):
        try:
            if not self.done.poll(wait_s):
                self.error = self.error or "no result in time"
            elif (got := self.done.recv()) == "ready":
                return got
            else:
                self.written, self.ms, self.bytes, error = got
                self.error = self.error or error
        except (EOFError, OSError):
            self.error = self.error or "the process stopped"

    def take(self, t, frame, event=False, vector=None):
        """The worker calls this for each frame. `t`: the time in the stream, in ms. `vector`: the numbers of the picture encoder."""
        if self.error is not None:
            raise RuntimeError(f"the picture writer stopped: {self.error}")
        place = int((self.start_ms + t) // self.period)
        due = place != self.place
        if not due and not event:
            return
        self.place = place
        if self.process.exitcode is not None:                 # for example, the system stopped it because the memory was full
            self._receive(0)
            raise RuntimeError(f"the picture writer stopped: {self.error}")
        if self.free.empty():
            self.lost += 1
            if self.lost == 1:
                warnings.warn("a picture is not in the memory, because the disk or the CPU was late", stacklevel=2)
            return
        i = self.free.get()
        if isinstance(i, str):
            self.error = i
            raise RuntimeError(f"the picture writer stopped: {i}")
        self.memory[i].copy_(frame)
        self.work.put((i, self.start_ms + t, event, None if vector is None else np.asarray(vector, np.float16).tobytes()))

    def close(self):
        """Waits until all pictures are on disk. Returns the text of an error, or None."""
        if self.process.pid is not None:
            self.work.put(None)
            if self.written is None:
                self._receive(30)
            self.process.join(10)
            if self.process.is_alive():
                self.process.kill()
        return self.error
