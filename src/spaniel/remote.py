"""Small, dependency-free client for spaniel serve. Connects directly to loopback, ignoring proxies."""
from __future__ import annotations

import http.client
import json
import os
import time
from contextlib import closing
from urllib.parse import urlencode

from spaniel.client import Questions, _Editable, normalize
from spaniel.protocol import DEFAULT_PORT, MAX_SAFE
from vqcore.api import MAX_BYTES, Question, Result, integer
from vqengine.registry import compile_questions


class RemoteError(Exception):
    """A structured refusal from the local service. Transport failures raise OSError."""

    def __init__(self, status: int, error: dict):
        self.status, self.code, self.details = status, error["code"], error
        super().__init__(error["message"])


def _spec(questions: Questions) -> dict:
    qs = normalize(questions)
    compile_questions(qs)
    return {"questions": [q.to_dict() for q in qs]}


class Remote:
    """Use a resident local service from a process without the model dependencies."""

    def __init__(self, *, port: int = DEFAULT_PORT, token: str | None = None, timeout: float = 120, frame_retries: int = 2):
        integer("port", port, 1, 65535)
        integer("frame_retries", frame_retries, 0, 8)
        self.port, self.timeout, self.frame_retries = port, timeout, frame_retries
        self._token = os.getenv("SPANIEL_TOKEN") if token is None else token

    def _request(self, method: str, path: str, data: dict | bytes | None = None) -> dict:
        headers = {"Authorization": f"Bearer {self._token}"} if self._token else {}
        if isinstance(data, bytes):
            headers["Content-Type"] = "image/png" if data.startswith(b"\x89PNG") else "image/jpeg"
            body = data
        elif data is not None:
            headers["Content-Type"] = "application/json"
            body = json.dumps(data, allow_nan=False).encode()
        else:
            body = b""
        with closing(http.client.HTTPConnection("127.0.0.1", self.port, timeout=self.timeout)) as conn:
            conn.request(method, path, body, headers)
            response = conn.getresponse()
            payload = json.loads(response.read())
            if response.status >= 400:
                raise RemoteError(response.status, payload["error"])
            return payload

    def health(self) -> dict:
        return self._request("GET", "/health")

    def connect(self, questions: Questions) -> RemoteStream:
        return RemoteStream(self, self._request("POST", "/v1/streams", _spec(questions)))

    def _frame(self, path: str, data: bytes) -> dict:
        # Only frames carry replay keys. Retrying a create, edit or reset could
        # allocate a second stream or erase evidence observed in the meantime.
        for attempt in range(self.frame_retries + 1):
            try:
                return self._request("POST", path, data)
            except RemoteError as exc:
                if not attempt or exc.code != "busy" or attempt >= self.frame_retries:
                    raise
            except (OSError, http.client.IncompleteRead):
                if attempt >= self.frame_retries:
                    raise
            time.sleep(min(1., .1 * 2**attempt))
        raise AssertionError("invalid retry count")


class RemoteStream(_Editable[Result]):
    def __init__(self, remote: Remote, created: dict):
        super().__init__(tuple(Question.from_dict(q) for q in created["questions"]))
        self._remote, self.id = remote, created["id"]
        self._path = f"/v1/streams/{self.id}"
        self._end: Result | None = None
        self.version: int = created["version"]
        self.next_seq: int = created["next_seq"]

    def __exit__(self, exc_type: object, exc: object, tb: object) -> None:
        try:
            self.close()
        except (RemoteError, OSError, http.client.HTTPException):
            if exc_type is None:
                raise

    def send(self, frame: bytes, *, time_ms: int | None = None, gap: bool = False) -> Result:
        """Send encoded JPEG/PNG bytes. On a lost response retry the identical call."""
        if not isinstance(frame, bytes) or not 0 < len(frame) <= MAX_BYTES:
            raise ValueError("send 1 byte to 4 MiB of encoded JPEG or PNG")
        if type(gap) is not bool:
            raise ValueError("gap must be a boolean")
        with self._lock:
            self._check()
            params = {"seq": self.next_seq, "version": self.version}
            if time_ms is not None:
                integer("time_ms", time_ms, 0, MAX_SAFE)
                params["time_ms"] = time_ms
            path = f"{self._path}/frames?{urlencode(params)}" + ("&gap=true" if gap else "")
            result = Result.from_dict(self._remote._frame(path, frame))
            self.next_seq = result.seq + 1
            return result

    def refresh(self) -> None:
        """Adopt the server's questions, version and sequence. Skips any unacknowledged result."""
        with self._lock:
            self._check()
            data = self._remote._request("GET", self._path)
            questions = tuple(Question.from_dict(q) for q in data["questions"])
            self._questions, self.version, self.next_seq = questions, data["version"], data["next_seq"]

    def replace(self, questions: Questions) -> Result:
        with self._lock:
            self._check()
            new = normalize(questions)
            payload = {**_spec(new), "version": self.version}
            result = Result.from_dict(self._remote._request("PUT", self._path + "/questions", payload))
            self._questions, self.version, self.next_seq = new, result.version, result.seq
            return result

    def disconnect(self) -> Result:
        with self._lock:
            self._check()
            result = Result.from_dict(self._remote._request("POST", f"{self._path}/gap?version={self.version}"))
            self.next_seq = result.seq
            return result

    def close(self) -> Result:
        with self._lock:
            if self._end is None:
                self._end = Result.from_dict(self._remote._request("DELETE", self._path))
                self._closed = True
            return self._end
