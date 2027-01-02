"""Live answer history and retrospective search. Querying stored intervals requires no engine."""
from __future__ import annotations

import time
from os import PathLike
from pathlib import Path

from vqcore.api import integer
from vqcore.intervals import IntervalRevision, IntervalStore
from vqcore.temporal import parse_order
from vqengine.memory import ANSWERS, PICTURES, STREAM
from vqengine.models import DECISION


def history(memory: str | PathLike[str], *, since_ms: int = 0, id: str | None = None) -> list[IntervalRevision]:
    """Read stored intervals, optionally filtered by the stable ID across prompt edits."""
    integer("since_ms", since_ms, 0, 2**53 - 1)
    path = Path(memory) / ANSWERS
    if not path.is_file():
        raise ValueError(f"{memory} has no stored answers. `spaniel watch VIDEO -q … --memory {memory}` makes them")
    return [r for r in IntervalStore.read(path, STREAM, since_ms) if id is None or r.question_id == id]


def ask(memory: str | PathLike[str], question: str, *, find: str | None = None, since_ms: int = 0, until_ms: int | None = None,
        models_dir: str | PathLike[str] = "models", decision: str = DECISION, device: str | None = None) -> dict:
    """Ask a new question about pictures saved locally. Times are Unix milliseconds, end exclusive."""
    end = time.time_ns() // 1_000_000 if until_ms is None else until_ms
    integer("since_ms", since_ms, 0, 2**53 - 1)
    integer("until_ms", end, since_ms, 2**53 - 1)
    if not (Path(memory) / PICTURES).is_file():
        raise ValueError(f"{memory} has no stored pictures. `spaniel watch VIDEO -q … --memory {memory}` makes them")
    import torch
    backend = torch.device(device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    return search(Path(memory), question, find, since_ms, end, Path(models_dir), decision, backend)


def search(memory, question, find, start, end, folder, decision, device, verifier=None):
    import torch

    from vqengine.ask import Asker, ask_order, served
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    order = parse_order(question)
    if order:
        if find or verifier:
            raise ValueError("before/after questions use chronological picture pairs and cannot use --find or --second-url")
        return ask_order(memory, STREAM, folder, decision, device, dtype, order, start, end)
    asker = Asker(memory, STREAM, folder, decision, device, dtype)
    second = served(asker, verifier) if verifier else None
    answer, _, ms = asker.ask(question, find, start, end, second=second)
    said = "yes" if answer.found else "not found" if answer.looked else "unknown"
    return {"answer": said, "events": [{"from": e.first, "to": e.last, "p": round(e.p, 3)} for e in answer.events],
            "pictures_in_range": answer.pictures, "pictures_looked_at": answer.looked, "longest_gap_s": answer.longest_gap_ms / 1000, "ms": ms}
