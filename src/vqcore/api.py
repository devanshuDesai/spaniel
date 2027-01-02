"""Shared public request and result types. Importing these never loads a model or torch."""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Literal, Self

from vqcore.answer_state import Debounce
from vqcore.temporal import parse_order

Kind = Literal["yes_no", "count", "choice", "moment", "boxes", "points"]
Value = bool | int | str | list[dict[str, float]] | None
SPATIAL = ("boxes", "points")
MAX_QUESTIONS = 8
MAX_MAPS = 4
MAX_BYTES = 4 * 1024 * 1024
ID = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_.-]{0,63}")


def integer(name: str, value: int, lo: int, hi: int) -> None:
    if type(value) is not int or not lo <= value <= hi:
        raise ValueError(f"{name} must be an integer between {lo} and {hi}")


@dataclass(frozen=True)
class Filter:
    """Votes to accept a value, lookback, minimum hold and expiry without a valid vote."""

    votes: int = 3
    window_ms: int | None = None
    hold_ms: int = 1000
    ttl_ms: int = 2000

    def __post_init__(self) -> None:
        integer("votes", self.votes, 1, 1000)
        if self.window_ms is not None:
            integer("window_ms", self.window_ms, 1, 60_000)
        integer("hold_ms", self.hold_ms, 0, 86_400_000)
        integer("ttl_ms", self.ttl_ms, 1, 86_400_000)

    def debounce(self, period_ms: float) -> Debounce:
        window = self.window_ms or int(max(5, self.votes) * period_ms)
        if window <= (self.votes - 1) * period_ms:
            raise ValueError("window_ms is too short for this many votes at the selected frame rate")
        if self.votes > 1 and self.ttl_ms <= period_ms:
            raise ValueError("ttl_ms must span more than one sample period when multiple votes are required")
        return Debounce(window, self.votes, self.ttl_ms, self.hold_ms)


@dataclass(frozen=True)
class Question:
    """Identify a signal independently of its prompt. Spatial prompts are short noun phrases."""

    id: str
    text: str
    type: Kind = "yes_no"
    options: tuple[str, ...] = ()
    filter: Filter | None = None
    threshold: float | None = None
    heatmap: bool = False
    cooldown_ms: int | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.id, str) or not ID.fullmatch(self.id):
            raise ValueError("id must be 1–64 letters, digits, underscores, dots or dashes, starting with a letter, digit or underscore")
        if not isinstance(self.text, str) or not self.text.strip() or len(self.text) > 2048 or not _valid_text(self.text):
            raise ValueError("text must be a nonempty question of at most 2048 characters")
        if self.type not in ("yes_no", "count", "choice", "moment", *SPATIAL):
            raise ValueError("type must be yes_no, count, choice, moment, boxes or points")
        if not isinstance(self.options, (tuple, list)):
            raise ValueError("options must be an array of strings")
        object.__setattr__(self, "options", tuple(self.options))
        if self.type == "choice":
            if not 2 <= len(self.options) <= 16 or any(not isinstance(x, str) or not x.strip() or len(x) > 256 or "; " in x or not _valid_text(x) for x in self.options):
                raise ValueError("a choice needs 2–16 nonempty options without semicolon separators")
            if len(set(self.options)) != len(self.options) or " Options: " in self.text:
                raise ValueError("use distinct choices and keep options separate from the question")
        elif self.options:
            raise ValueError("only choice questions accept options")
        if type(self.heatmap) is not bool or (self.heatmap and self.type not in SPATIAL):
            raise ValueError("heatmap must be a boolean and is available for boxes and points")
        if self.cooldown_ms is not None:
            if self.type != "moment":
                raise ValueError("only moment questions accept cooldown_ms")
            integer("cooldown_ms", self.cooldown_ms, 0, 86_400_000)
        if self.filter is not None and (not isinstance(self.filter, Filter) or self.type not in ("yes_no", "choice", "count")):
            raise ValueError("filter must be a Filter on a yes_no, choice or count question")
        if self.threshold is not None:
            low = 0.5 if self.type in ("yes_no", "moment") else 0.0
            if type(self.threshold) not in (int, float) or not low < self.threshold <= 1:
                raise ValueError(f"threshold must be greater than {low} and at most 1")
        if self.type == "yes_no" and parse_order(self.text) and (self.filter or self.threshold is not None):
            raise ValueError("before/after comparisons use fixed confirmation rules")

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        if not isinstance(data, dict):
            raise ValueError("each question must be an object")
        fields = dict(data)
        try:
            if isinstance(fields.get("filter"), dict):
                fields["filter"] = Filter(**fields["filter"])
            return cls(**fields)
        except TypeError as e:
            raise ValueError(f"invalid question fields: {e}") from None

    def to_dict(self) -> dict:
        data = {k: v for k, v in asdict(self).items() if v is not None}
        data["options"] = list(self.options)
        return data


def _valid_text(text):
    return not re.search(r"[\x00\ud800-\udfff]", text)


@dataclass(frozen=True)
class Event:
    """One typed measurement. Confidence describes the model reading, never a calibrated guarantee."""

    id: str
    question: str
    type: Kind
    value: Value
    time_ms: int
    confidence: float | None = None
    evidence: dict | None = None
    heatmap: dict | None = None
    reason: str | None = None

    def to_dict(self) -> dict:
        data = {"id": self.id, "question": self.question, "type": self.type, "value": self.value,
                "time_ms": self.time_ms, "confidence": self.confidence}
        for key in ("evidence", "heatmap", "reason"):
            if (extra := getattr(self, key)) is not None:
                data[key] = extra
        return data


@dataclass(frozen=True)
class Result:
    """Raw readings keyed by signal ID, plus changes confirmed at this step."""

    seq: int
    time_ms: int
    answers: dict[str, Event] = field(default_factory=dict)
    changes: tuple[Event, ...] = ()
    kind: Literal["frame", "gap", "tick", "end", "update"] = "frame"
    dropped: int = 0
    latency_ms: float | None = None
    version: int = 1

    def to_dict(self) -> dict:
        return {"kind": self.kind, "seq": self.seq, "time_ms": self.time_ms, "dropped": self.dropped,
                "latency_ms": self.latency_ms, "version": self.version,
                "answers": {k: v.to_dict() for k, v in self.answers.items()}, "changes": [v.to_dict() for v in self.changes]}

    @classmethod
    def from_dict(cls, data: dict) -> Self:
        answers = {k: Event(**v) for k, v in data["answers"].items()}
        changes = tuple(Event(**v) for v in data["changes"])
        return cls(data["seq"], data["time_ms"], answers, changes, data["kind"], data["dropped"], data.get("latency_ms"), data.get("version", 1))


@dataclass
class Counts:
    done: int = 0
    dropped: int = 0
    lost: int = 0
    reconnects: int = 0
