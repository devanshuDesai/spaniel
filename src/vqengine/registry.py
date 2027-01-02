"""Compile public question descriptions into the rows used by the shared video loop."""
from __future__ import annotations

from collections.abc import Iterable

from vqcore.api import MAX_MAPS, MAX_QUESTIONS, SPATIAL, Filter, Question
from vqcore.temporal import parse_order
from vqengine.questions import choice, count_digits, order_rows, tokens, yes_no


def row_for(question: Question, *, named=True) -> dict:
    q = question
    if q.type in SPATIAL:
        row = {"type": q.type, "heatmap": q.heatmap}
    elif q.type == "moment":
        row = {**yes_no(q.text), "type": "moment", "cooldown_ms": 1000 if q.cooldown_ms is None else q.cooldown_ms}
    elif q.type == "count":
        row = count_digits(q.text)
    elif q.type == "choice":
        row = choice(q.text, list(q.options))
    else:
        row = yes_no(q.text)
    if named:
        row.update(id=q.id, text=q.text)
    if q.filter is not None:
        row["filter"] = q.filter
    if q.threshold is not None:
        row["threshold"] = q.threshold
    return row


def compile_questions(questions: Iterable[Question]) -> dict:
    rows = {}
    for question in questions:
        if not isinstance(question, Question):
            raise ValueError("use a list of Question objects")
        if question.id in rows:
            raise ValueError(f"duplicate question ID {question.id!r}")
        rows[question.id] = row_for(question)
    validate(rows)
    return rows


def prompt(key, row):
    return row.get("text", key)


def orders(rows):
    return {k: order for k, row in rows.items() if row["type"] == "yes_no" and (order := parse_order(prompt(k, row)))}


def moment_rows(text):
    return [yes_no(f"Image 1 is earlier. Did this event occur between images 1 and 2? {text} Ignore camera motion. Choose C if unclear.", abstain=True)]


def frame_rows(rows):
    # Spatial and temporal probes use other heads. The frame pass still populates the visual ring.
    return [row for row in rows.values() if row["type"] not in SPATIAL] or [yes_no("Is the scene visible?")]


def spatial_names(rows):
    boxes, maps = {}, {}
    for k, row in rows.items():
        if row["type"] == "boxes":
            boxes[prompt(k, row)] = None
        if row["type"] == "points" or row.get("heatmap"):
            maps[prompt(k, row)] = None
    return tuple(boxes), tuple(maps)


def validate(rows, period_ms=None):
    if not rows:
        raise ValueError("give at least one question")
    if len(rows) > MAX_QUESTIONS:
        raise ValueError(f"{len(rows)} questions exceed the limit of {MAX_QUESTIONS} per stream")
    if len(spatial_names(rows)[1]) > MAX_MAPS:
        raise ValueError(f"points and heatmaps support at most {MAX_MAPS} distinct phrases together")
    if period_ms is not None:
        for row in rows.values():
            if isinstance(row.get("filter"), Filter):
                row["filter"].debounce(period_ms)


def fit(tok, questions, period_ms=None):
    """Check prompt budgets before mutating any live configuration."""
    validate(questions, period_ms)
    probes = [order_rows(order) for order in orders(questions).values()]
    probes += [moment_rows(prompt(k, row)) for k, row in questions.items() if row["type"] == "moment"]
    for pair in probes:
        if max(map(len, tokens(tok, pair)[0])) > 64:
            raise ValueError("a temporal clause exceeds 64 tokens including the comparison prompt")
    size = [len(x) for x in tokens(tok, frame_rows(questions))[0]]
    if max(size) > 64 or sum(size) > 512:
        raise ValueError("the limits are 64 tokens per question and 512 together, including prompt formatting")
