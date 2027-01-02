"""The folder of a memory: `answers.sqlite`, `pictures.db`, the pictures, and their vectors. `spaniel watch` writes it, and `spaniel ask` and `spaniel history` read it."""
import fcntl
import os
import time
from pathlib import Path

from vqcore.intervals import IntervalStore

STREAM = "camera"                                             # one folder has one stream
ANSWERS, PICTURES = "answers.sqlite", "pictures.db"


def open_answers(memory, settings):
    """The answers on disk. An interval that a stopped process left open ends at the last time that the store has."""
    store = IntervalStore(str(Path(memory) / ANSWERS), window_ms=settings.window_ms)
    store.interrupt_open(STREAM, store.last_time(STREAM) or 0, round(time.time() * 1000))
    return store


def alone(memory):
    """Two engines in one folder would close the events of each other. The lock ends with the process, also after a crash."""
    os.makedirs(memory, exist_ok=True)
    lock = open(Path(memory) / "lock", "w")
    try:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError:
        lock.close()
        raise ValueError(f"another spaniel watch uses the folder {memory}") from None
    return lock
