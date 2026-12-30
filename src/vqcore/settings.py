"""The settings that a user selects: how long the memory reaches back, and how many frames each second the system looks at.

  memory_window   The answers and the pictures of this time stay. "unlimited" is the default. The minimum is 24 hours.
  frame_rate      Frames each second that get answers. A higher rate finds shorter events, and it costs GPU time.
  picture_rate    Pictures each second that go to disk for questions that arrive late. A higher rate finds shorter past events,
                  and it costs disk space.

A shorter window deletes stored history. The stores therefore refuse to open with a shorter window than before, until the user
confirms it (`keep_window`).
"""
import math
import re
import sqlite3
import tomllib
from dataclasses import dataclass, fields
from pathlib import Path

HOUR_MS = 3_600_000
DAY_MS = 24 * HOUR_MS
MIN_WINDOW_MS = DAY_MS
UNITS = {"h": HOUR_MS, "d": DAY_MS, "w": 7 * DAY_MS, "y": 365 * DAY_MS}
MIN_FRAME_RATE, MAX_FRAME_RATE = 5, 30
MIN_PICTURE_RATE = 0.1
VOTES = 3                              # the votes that a change of an answer needs (see `answer_state`)
PICTURE_BYTES = 42_000                 # the mean of the 20 clips of the hands-on trial, 896 by 504 pixels in WebP
FULL_DAYS = 60                         # all pictures stay for this time. Then every second one goes each time the age doubles
BUSY_LIMIT = 0.70                      # the largest share of time in which the worker can be busy
FRAME_SHARE = 0.75                     # the share of a frame period that one frame job can use: 150 ms of 200 ms at 5 frames per second


def window_ms(text) -> int | None:
    """"24h", "7d", "2w", or "1y" in milliseconds. None means that the window has no limit."""
    if text is None or str(text).strip().lower() == "unlimited":
        return None
    m = re.fullmatch(r"(\d+)\s*([hdwy])", str(text).strip().lower())
    if not m:
        raise ValueError(f'memory_window is "{text}". Use "unlimited" or a number with h, d, w, or y, for example "24h" or "30d"')
    ms = int(m[1]) * UNITS[m[2]]
    if ms < MIN_WINDOW_MS:
        raise ValueError(f'memory_window is "{text}", and the minimum is 24h')
    return ms


def window_text(ms: int | None) -> str:
    if ms is None:
        return "unlimited"
    unit = next(u for u in ("y", "w", "d", "h") if ms % UNITS[u] == 0) if ms % HOUR_MS == 0 else None
    return f"{ms // UNITS[unit]}{unit}" if unit else f"{ms} ms"


@dataclass(frozen=True)
class Settings:
    memory_window: str = "unlimited"
    frame_rate: int = 5
    picture_memory: bool = True
    picture_rate: float = 0.5
    picture_disk_limit_gb: float = 500

    def __post_init__(self):
        window_ms(self.memory_window)
        if isinstance(self.frame_rate, bool) or not isinstance(self.frame_rate, int) or not MIN_FRAME_RATE <= self.frame_rate <= MAX_FRAME_RATE:
            raise ValueError(f"frame_rate is {self.frame_rate}. Use a whole number from {MIN_FRAME_RATE} to {MAX_FRAME_RATE}")
        if not MIN_PICTURE_RATE <= self.picture_rate <= self.frame_rate:
            raise ValueError(f"picture_rate is {self.picture_rate}. Use a number from {MIN_PICTURE_RATE} to frame_rate ({self.frame_rate})")
        if not self.picture_disk_limit_gb > 0:
            raise ValueError(f"picture_disk_limit_gb is {self.picture_disk_limit_gb}. Use a number above 0")
        if not isinstance(self.picture_memory, bool):
            raise ValueError("picture_memory is true or false")

    @staticmethod
    def load(path) -> "Settings":
        """Read a TOML file. A name that does not exist is an error, so a typing error does not pass in silence."""
        values = tomllib.loads(Path(path).read_text())
        unknown = set(values) - {f.name for f in fields(Settings)}
        if unknown:
            raise ValueError(f"{path}: unknown settings: {', '.join(sorted(unknown))}")
        return Settings(**values)

    @property
    def window_ms(self) -> int | None:
        return window_ms(self.memory_window)

    @property
    def shortest_event_ms(self) -> int:
        """A live question finds an event that is visible for this time or longer, if the model is right on each frame of it."""
        return math.ceil(VOTES * 1000 / self.frame_rate)

    @property
    def shortest_past_event_ms(self) -> int:
        """A late question finds an event that is visible for this time or longer: at least one picture shows it. This is for the
        pictures of the first `FULL_DAYS` days."""
        return math.ceil(1000 / self.picture_rate)

    def disk_gb(self, days: int) -> float:
        """The size of the pictures after `days` days, with the window and the thinning and without the disk limit (a calculation)."""
        kept = days if self.window_ms is None else min(days, math.ceil(self.window_ms / DAY_MS))
        each_day = 86_400 * self.picture_rate * PICTURE_BYTES / 1e9
        return sum(each_day / 2 ** thinning(d * DAY_MS) for d in range(kept)) if self.picture_memory else 0.0


def thinning(age_ms: int, full_ms: int = FULL_DAYS * DAY_MS) -> int:
    """0: all pictures stay. n: one picture of each 2**n stays."""
    return 0 if age_ms < full_ms else 1 + int(math.log2(age_ms / full_ms))


def busy(frame_ms: float, gap_ms_each_second: float, frame_rate: float) -> float:
    """The share of time in which the worker of the engine is busy. The gap jobs have a period in seconds, so only the frame jobs
    become more with the rate."""
    return (frame_ms * frame_rate + gap_ms_each_second) / 1000


def highest_rate(frame_ms: float, gap_ms_each_second: float, longest_stage_ms: float, guard_ms: float = 10.0) -> int:
    """The highest frame rate that fits on a GPU, from its measured times. 0 means that 5 frames per second does not fit.

    Three limits apply. The worker is busy for 70% of the time at most. A frame job uses 75% of a period at most. The longest stage
    of a gap job fits between two frame jobs, because the scheduler does not start a stage that does not fit.
    """
    for rate in range(MAX_FRAME_RATE, MIN_FRAME_RATE - 1, -1):
        period = 1000 / rate
        if (busy(frame_ms, gap_ms_each_second, rate) <= BUSY_LIMIT and frame_ms <= FRAME_SHARE * period
                and frame_ms + longest_stage_ms + guard_ms <= period):
            return rate
    return 0


def keep_window(db: sqlite3.Connection, ms: int | None, shorter: bool = False) -> None:
    """Remember the window of a store. A shorter window needs `shorter=True`, because the next cleanup then deletes history."""
    db.execute("CREATE TABLE IF NOT EXISTS memory_window(one INTEGER PRIMARY KEY CHECK(one = 1), ms INTEGER)")
    row = db.execute("SELECT ms FROM memory_window").fetchone()
    if row is not None and not shorter and ms is not None and (row[0] is None or ms < row[0]):
        raise ValueError(f"the store has a memory window of {window_text(row[0])}. A window of {window_text(ms)} deletes older history. "
                         "Confirm the shorter window, or keep the old one")
    with db:
        db.execute("INSERT INTO memory_window VALUES(1, ?) ON CONFLICT(one) DO UPDATE SET ms=excluded.ms", (ms,))
