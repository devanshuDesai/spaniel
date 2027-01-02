"""Wire-level validation and idempotency, independent of HTTP and WebSocket framing."""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
from typing import Any

from spaniel.client import FrameStream
from vqcore.api import MAX_BYTES, MAX_QUESTIONS, Question, integer

MAX_JSON = 128 * 1024
MAX_MESSAGE = ((MAX_BYTES + 2) // 3) * 4 + 2048
MAX_SAFE = 2**53 - 1
DEFAULT_PORT = 8765


class Problem(Exception):
    def __init__(self, status: int, code: str, message: str, **details: Any):
        super().__init__(message)
        self.status = status
        self.body = {"error": {"code": code, "message": message, **details}}


def fields(data: dict, *names: str) -> None:
    if not isinstance(data, dict) or data.keys() - set(names):
        raise ValueError(f"expected an object with only these fields: {', '.join(names)}")


def parse(data: bytes | str) -> dict:
    def unique(pairs):
        out = dict(pairs)
        if len(out) != len(pairs):
            raise ValueError("duplicate JSON keys")
        return out

    try:
        parsed = json.loads(data, object_pairs_hook=unique)
    except (ValueError, RecursionError) as exc:
        raise ValueError("expected valid JSON with distinct keys") from exc
    if not isinstance(parsed, dict):
        raise ValueError("expected a JSON object")
    return parsed


def spec(data: dict) -> tuple[Question, ...]:
    questions = data.get("questions")
    if not isinstance(questions, list) or not 1 <= len(questions) <= MAX_QUESTIONS:
        raise ValueError(f"questions must be an array of 1–{MAX_QUESTIONS} items")
    return tuple(Question.from_dict(q) for q in questions)


class Channel:
    """One request at a time. The last result and a digest are enough to retry a lost frame reply."""

    def __init__(self, stream: FrameStream):
        self.stream = stream
        self.seq = 0
        self.version = 1
        self._last: tuple[tuple, dict] | None = None

    def metadata(self) -> dict:
        return {"next_seq": self.seq, "version": self.version, "questions": [q.to_dict() for q in self.stream.questions]}

    def run(self, command: dict, image: bytes | None = None) -> dict:
        op = command.get("op")
        if op == "end":
            fields(command, "op")
            return self.stream.close().to_dict()
        if "version" in command:
            integer("version", command["version"], 1, MAX_SAFE)
            if command["version"] != self.version:
                raise Problem(409, "version_conflict", "prompt version changed", version=self.version)
        if op == "frame":
            return self._frame(command, image)
        if op == "questions":
            fields(command, "op", "version", "questions")
            result = self.stream.replace(spec(command))
            if result.version != self.version:
                self._last = None
            self.version = result.version
            return result.to_dict()
        if op == "gap":
            fields(command, "op", "version")
            self._last = None
            return self.stream.disconnect().to_dict()
        raise ValueError("op must be frame, questions, gap or end")

    def _frame(self, command: dict, image: bytes | None) -> dict:
        fields(command, "op", "seq", "time_ms", "gap", "data", "version")
        seq = command.get("seq", self.seq)
        integer("seq", seq, 0, MAX_SAFE)
        if "time_ms" in command:
            integer("time_ms", command["time_ms"], 0, MAX_SAFE)
        if type(command.get("gap", False)) is not bool:
            raise ValueError("gap must be a boolean")
        if image is None:
            if not isinstance(command.get("data"), str):
                raise ValueError("frame data must be a base64 string")
            try:
                image = base64.b64decode(command["data"], validate=True)
            except (binascii.Error, ValueError) as exc:
                raise ValueError("invalid base64 image") from exc
        if len(image) > MAX_BYTES:
            raise Problem(413, "frame_too_large", "encoded frames must fit in 4 MiB")
        at, gap = command.get("time_ms"), command.get("gap", False)
        fingerprint = (at, gap, hashlib.sha256(image).digest())
        if seq != self.seq:
            if seq == self.seq - 1 and self._last is not None and fingerprint == self._last[0]:
                return self._last[1]
            raise Problem(409, "sequence_conflict", "unexpected frame sequence", next_seq=self.seq)
        reply = self.stream.send(image, time_ms=at, gap=gap).to_dict()
        self._last = (fingerprint, reply)
        self.seq += 1
        return reply
