"""The vectors of the picture memory: one plain file for each stream and day, with records of a fixed size.

A late question reads all vectors of its time range, so the speed of a long read is what counts. A record has the event time in ms and
768 numbers in 16-bit. Ten years of one stream are about 16 GB at the default picture rate, and the disk limit of the pictures also limits
the vectors. There is no smaller index in front: a 1-bit form of the vectors lost the pictures that fit best.

A removed record becomes zeros in its place, with the time -1. When half of the records of a file are gone, the file is written again
without them. A stop of the computer can leave a part of a record at the end of a file: the next write removes it, and a read ignores it.
"""
import os
from pathlib import Path

import numpy as np

from .settings import DAY_MS

WIDTH = 768
RECORD = np.dtype([("t", "<i8"), ("v", "<f2", (WIDTH,))])


class VectorFiles:
    def __init__(self, folder):
        self.folder = Path(folder)

    def path(self, stream: str, day: int) -> Path:
        return self.folder / stream / f"{day}.vec"

    def days(self, stream: str, t0: int, t1: int) -> list[int]:
        """The days with a file that can have times in [t0, t1)."""
        return sorted(d for p in (self.folder / stream).glob("*.vec") if t0 // DAY_MS <= (d := int(p.stem)) and d * DAY_MS < t1)

    def add(self, stream: str, t: int, vector: bytes) -> None:
        if len(vector) != 2 * WIDTH:
            raise ValueError(f"a vector has {2 * WIDTH} bytes, and this one has {len(vector)}")
        path = self.path(stream, t // DAY_MS)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "ab") as f:
            if (part := f.tell() % RECORD.itemsize):
                f.truncate(f.tell() - part)
            f.write(np.int64(t).tobytes() + vector)

    def read(self, stream: str, t0: int, t1: int):
        """One array of records for each day with vectors in [t0, t1), in the order of the days."""
        for day in self.days(stream, t0, t1):
            try:
                with open(self.path(stream, day), "rb") as f:
                    x = np.fromfile(f, RECORD, os.fstat(f.fileno()).st_size // RECORD.itemsize)
            except FileNotFoundError:
                continue                                      # the engine removed it after the list was made
            keep = (x["t"] >= max(t0, 0)) & (x["t"] < t1)
            if keep.any():
                yield x if keep.all() else x[keep]

    def remove(self, stream: str, t0: int, t1: int, times=None) -> None:
        """Remove the vectors in [t0, t1), or only those of `times` in this range."""
        for day in self.days(stream, t0, t1):
            path = self.path(stream, day)
            x = np.memmap(path, RECORD, "r+", shape=(path.stat().st_size // RECORD.itemsize,)) if path.stat().st_size >= RECORD.itemsize else ()
            if len(x):
                gone = (x["t"] >= t0) & (x["t"] < t1)
                if times is not None:
                    gone &= np.isin(x["t"], np.asarray(times, np.int64))
                dead = np.zeros((), RECORD)
                dead["t"] = -1
                x[gone] = dead
                x.flush()
            live = np.array(x[x["t"] >= 0]) if len(x) else ()
            if not len(live):
                path.unlink()
            elif 2 * len(live) <= len(x):
                part = path.with_suffix(".part")
                live.tofile(part)
                os.replace(part, path)
