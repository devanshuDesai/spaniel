"""The picture memory: small pictures on disk, for questions that arrive late.

This module stores the pictures with their vectors, and obeys the settings of the user.
`vqcore.search` reads the store and answers the late questions.

  - `picture_rate` says how many pictures each second go to disk. One more picture comes at each event.
  - `memory_window` says how long a picture stays.
  - All pictures stay for 60 days. Then every second picture goes each time the age doubles. A picture of an event goes one step later.
  - `picture_disk_limit_gb`: above this limit, the thinning starts earlier. If this is not sufficient, the oldest pictures go.

The index and the files must agree after a crash, and no picture may stay on disk without a row in the index: a delete call would miss
it. So the row comes first and the file second, and a delete removes the file first and the row second. A row can therefore have no
file, and `read` then returns None. The vector comes last, so a search finds only a picture that is on disk, and it goes before the row. A
delete of a time range removes all vectors of the range, also one with no row.
"""
import os
import re
import sqlite3
from pathlib import Path

from .settings import DAY_MS, FULL_DAYS, HOUR_MS, Settings, keep_window
from .vectors import RECORD, VectorFiles

SHORTEST_FULL_MS = DAY_MS              # with a full disk, the thinning starts at this age at the earliest


def picture_path(folder, stream: str, t: int) -> Path:
    return Path(folder) / stream / str(t // DAY_MS) / str(t % DAY_MS // HOUR_MS) / f"{t}.webp"


class PictureStore:
    """One folder with the index `pictures.db` and one WebP file for each picture. The times are event times in ms."""

    def __init__(self, folder, settings: Settings, shorter: bool = False):
        """`shorter=True` confirms a memory window that is shorter than the last one of this store."""
        if settings.disk_gb(1) > settings.picture_disk_limit_gb:
            raise ValueError(f"one day of pictures at picture_rate {settings.picture_rate} needs {settings.disk_gb(1):.1f} GB, and "
                             f"picture_disk_limit_gb is {settings.picture_disk_limit_gb}. Use a lower rate or a higher limit")
        self.folder, self.window_ms = Path(folder), settings.window_ms
        self.vectors = VectorFiles(self.folder / "vectors")
        self.period_ms, self.limit = 1000 / settings.picture_rate, int(settings.picture_disk_limit_gb * 1e9)
        self.folder.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(self.folder / "pictures.db", timeout=30)
        self.db.execute("PRAGMA journal_mode=WAL")            # a search can read while the engine writes
        self.db.execute("PRAGMA synchronous=NORMAL")          # a stop of the computer can lose the last rows, and does not damage the file
        keep_window(self.db, self.window_ms, shorter)
        self.db.execute("CREATE TABLE IF NOT EXISTS pictures(stream TEXT, t INTEGER, n INTEGER, event INTEGER, bytes INTEGER,"
                        " PRIMARY KEY(stream, t)) WITHOUT ROWID")
        self.bytes = self.db.execute("SELECT coalesce(sum(bytes), 0) FROM pictures").fetchone()[0]
        self.last = {}                 # stream: (place in the schedule, number) of the newest picture of the schedule

    # ---- writes ----

    def due(self, stream: str, t: int) -> bool:
        """True for the first frame of each period of `picture_rate`."""
        return self._last(stream)[0] != int(t // self.period_ms)

    def _last(self, stream):
        if stream not in self.last:
            t, n = self.db.execute("SELECT max(t), max(n) FROM pictures WHERE stream=? AND event=0", (stream,)).fetchone()
            self.last[stream] = (None, -1) if t is None else (int(t // self.period_ms), n)
        return self.last[stream]

    def path(self, stream: str, t: int) -> Path:
        return picture_path(self.folder, stream, t)

    def add(self, stream: str, t: int, data: bytes, event: bool = False, vector: bytes | None = None) -> None:
        """Store one picture. `bytes` of its row is the disk space for the picture and its vector. A picture of the schedule and a picture of an event can have the same time: it then counts as an event.

        `vector`: the output of the picture encoder, as 16-bit numbers. The search does not find a picture without a vector.
        """
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", stream) or stream == "vectors":
            raise ValueError(f"the stream name {stream!r} is not permitted in a folder name")
        place, n = self._last(stream)
        if not event:
            place, n = int(t // self.period_ms), n + 1
        old = self.db.execute("SELECT bytes, event FROM pictures WHERE stream=? AND t=?", (stream, t)).fetchone() or (0, 0)
        size = len(data) + (RECORD.itemsize if vector is not None else 0)
        with self.db:
            self.db.execute("INSERT OR REPLACE INTO pictures VALUES(?,?,?,?,?)", (stream, t, max(0, n), int(event or old[1]), size))
        self.last[stream] = (place, n)
        self.bytes += size - old[0]
        path = self.path(stream, t)
        path.parent.mkdir(parents=True, exist_ok=True)
        part = path.with_suffix(".part")
        part.write_bytes(data)
        os.replace(part, path)
        if vector is not None:
            if old[0]:
                self.vectors.remove(stream, t, t + 1)
            self.vectors.add(stream, t, vector)

    # ---- reads ----

    def times(self, stream: str, t0: int, t1: int) -> list[int]:
        """The times of the pictures in [t0, t1)."""
        return [t for t, in self.db.execute("SELECT t FROM pictures WHERE stream=? AND t >= ? AND t < ? ORDER BY t", (stream, t0, t1))]

    def read(self, stream: str, t: int) -> bytes | None:
        try:
            return self.path(stream, t).read_bytes()
        except FileNotFoundError:
            return None

    # ---- the limits ----

    def _remove(self, stream: str, where: str, args: tuple) -> int:
        rows = self.db.execute(f"SELECT t, bytes FROM pictures WHERE stream=? AND {where}", (stream, *args)).fetchall()
        folders = set()
        for t, _ in rows:
            path = self.path(stream, t)
            path.unlink(missing_ok=True)
            path.with_suffix(".part").unlink(missing_ok=True)
            folders.add(path.parent)
        if rows:
            times = [t for t, _ in rows]
            self.vectors.remove(stream, min(times), max(times) + 1, times)
        with self.db:
            self.db.executemany("DELETE FROM pictures WHERE stream=? AND t=?", ((stream, t) for t, _ in rows))
        self.bytes -= sum(b for _, b in rows)
        for f in folders:
            for empty in (f, f.parent):                       # the folder of the hour, and then the folder of the day
                try:
                    empty.rmdir()
                except OSError:
                    break                                     # it still has a picture, or it is gone
        return len(rows)

    def delete(self, stream: str, t_from: int, t_to: int) -> int:
        """A delete call of the user for the time range [t_from, t_to)."""
        self.vectors.remove(stream, t_from, t_to)
        return self._remove(stream, "t >= ? AND t < ?", (t_from, t_to))

    def _thin(self, stream: str, now: int, full: int) -> int:
        """The band `level` has the ages from full * 2**(level - 1) to full * 2**level, and it keeps one picture of each 2**level."""
        oldest = self.db.execute("SELECT min(t) FROM pictures WHERE stream=?", (stream,)).fetchone()[0]
        removed, level = 0, 1
        while oldest is not None and now - oldest >= full * 2 ** (level - 1):
            young, old = now - full * 2 ** (level - 1), now - full * 2 ** level
            for event in (0, 1):                              # for an event, the band of the same level is one step older
                a, b = (young, old) if not event else (old, now - full * 2 ** (level + 1))
                removed += self._remove(stream, "event=? AND t <= ? AND t > ? AND n % ? != 0", (event, a, b, 2 ** level))
            level += 1
        return removed

    def cleanup(self, now: dict[str, int]) -> dict:
        """Apply the memory window, the thinning, and the disk limit. `now` has the present event time of each stream.

        `full_days` in the result is the time for which all pictures stay. Below 60, the disk limit made it shorter, and the user
        gets a warning. `over_limit` is the number of pictures that went although the memory window includes them.
        """
        out = {"window": 0, "thinned": 0, "over_limit": 0}
        if self.window_ms is not None:
            for s, t in now.items():
                out["window"] += self._remove(s, "t < ?", (t - self.window_ms,))
        full = FULL_DAYS * DAY_MS
        while True:
            for s, t in now.items():
                out["thinned"] += self._thin(s, t, full)
            if self.bytes <= self.limit or full <= SHORTEST_FULL_MS:
                break
            full = max(SHORTEST_FULL_MS, full // 2)
        out["full_days"] = full / DAY_MS
        while self.bytes > self.limit:                        # still too much: the oldest hour goes first
            stream, t = self.db.execute("SELECT stream, min(t) FROM pictures GROUP BY stream ORDER BY min(t) LIMIT 1").fetchone()
            out["over_limit"] += self._remove(stream, "t < ?", (t - t % HOUR_MS + HOUR_MS,))
        return out
