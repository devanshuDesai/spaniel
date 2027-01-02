"""Clients for ready-made model servers, with the questions of this project.

Four kinds of servers answer a question about a picture with probabilities:

  chat    Ollama with a normal vision model. One request for each question. The answer is the first token, and the server gives the
          probabilities of the 20 best tokens.
  openai  A server with the API of OpenAI, for example the server of llama.cpp. The rest is as for `chat`.
  images  Ollama with a decision model (`/v1/systemone`). One request has the picture and all questions.
  media   Flide with a decision model (`/v1/systemone`). The same, with another place for the picture.

`ask(picture, rows)` returns one list of probabilities for each row, in the order of the options, as our own pass does.
"""
import base64
import http.client
import io
import json
import math
import time
from urllib.parse import urlsplit

from PIL import Image

from vqengine.questions import LETTERS, SYSTEM, TOKEN_SIZES, options

STATE = "One frame of a video from a camera."
LARGEST = 8 << 20                      # bytes. A result has some kilobytes


def words(row):
    """The question of a row without the parts of our prompt."""
    text = row["suffix"].removeprefix("Question: ").removesuffix(" Answer:")
    return text.split(" Options: ")[0].removesuffix(" Reply with one digit.")


def names(row):
    return [str(i) for i in range(10)] if row["type"] == "count" else options(row)


def typed(row):
    """A row as a question of `/v1/systemone`. A yes/no question of these models has no "cannot tell"."""
    if row["type"] == "yes_no":
        return {"type": "noul", "instructions": words(row)}
    return {"type": "choice", "instructions": words(row), "criteria": {f"o{i}": x for i, x in enumerate(names(row))}}


def probabilities(row, answer):
    if row["type"] == "yes_no":
        return [answer["noul"], 1 - answer["noul"], 0.0]
    return [answer["probabilities"].get(f"o{i}", 0.0) for i in range(row["n"])]


def first_token(row, top):
    """The probabilities of the options from the best tokens: [{"token", "logprob"}, ...]. An option that is not in the list gets 0."""
    keys = [str(i) for i in range(10)] if row["type"] == "count" else list(LETTERS[:row["n"]])
    p = dict.fromkeys(keys, 0.0)
    for x in top:
        if (key := x["token"].strip()) in p:
            p[key] += math.exp(x["logprob"])
    total = sum(p.values())
    return [v / total if total else 1 / len(p) for v in p.values()]


class Server:
    def __init__(self, url, kind, model, timeout=600):
        """`timeout`: in seconds, for one request with its result."""
        at = urlsplit(url)
        if at.scheme not in ("http", "https") or not at.hostname or at.path not in ("", "/") or at.query or at.username:
            raise ValueError(f"the address of a server is http://HOST:PORT or https://HOST:PORT, and not {url!r}")
        self.at, self.kind, self.model, self.timeout, self.link = at.netloc, kind, model, timeout, None
        self.connect = http.client.HTTPSConnection if at.scheme == "https" else http.client.HTTPConnection

    def close(self):
        """Release the persistent connection. The next request opens a new one."""
        if self.link is not None:
            self.link.close()
            self.link = None

    def post(self, path, body):
        """One connection for all requests, so the time has no new connection in it. A server closes a connection that has no request for some
        time (Flide: 75 seconds). The request then goes out again, one time, on a new connection."""
        old = self.link is not None
        self.link = self.link or self.connect(self.at, timeout=self.timeout)
        end = time.monotonic() + self.timeout
        try:
            self.link.request("POST", path, json.dumps(body), {"Content-Type": "application/json"})
            r = self.link.getresponse()
            data = b""
            while part := r.read1(1 << 16):                   # the timeout of the socket is for one read. A slow server could send for ever
                data += part
                if time.monotonic() > end:
                    raise TimeoutError(f"{self.at}{path}: no complete result in {self.timeout} seconds")
                if len(data) > LARGEST:
                    raise http.client.HTTPException(f"{self.at}{path}: the result is too large")
        except (OSError, http.client.HTTPException) as e:
            self.close()
            if old and isinstance(e, ConnectionError):        # not for a timeout: the server had the request
                return self.post(path, body)
            raise
        if r.status != 200:
            raise RuntimeError(f"{self.at}{path}: {r.status} {data[:500]!r}")
        return json.loads(data)

    @staticmethod
    def packed(picture):
        """PNG, so the server sees the same pixels as our pass."""
        b = io.BytesIO()
        picture.save(b, "PNG", compress_level=1)
        return base64.b64encode(b.getvalue()).decode()

    def ask(self, picture, rows):
        """`picture`: a PIL image, or the result of `packed`."""
        data = picture if isinstance(picture, str) else self.packed(picture)
        if self.kind in ("chat", "openai"):
            return [getattr(self, self.kind)(data, r) for r in rows]
        body = {"model": self.model, "questions": {f"q{i}": typed(r) for i, r in enumerate(rows)}}
        if self.kind == "images":
            body |= {"state": STATE, "images": [data], "keep_alive": -1}
        else:
            body |= {"state": {"about": STATE, "frame": "<image:1>"}, "media": [{"type": "image", "data": "data:image/png;base64," + data}]}
        answers = self.post("/v1/systemone", body)["answers"]
        return [probabilities(r, answers[f"q{i}"]) for i, r in enumerate(rows)]

    def chat(self, data, row):
        body = {"model": self.model, "stream": False, "logprobs": True, "top_logprobs": 20, "keep_alive": -1,
                "options": {"num_predict": 1, "temperature": 0, "num_ctx": 2048},
                "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": row["suffix"], "images": [data]}]}
        return first_token(row, self.post("/api/chat", body)["logprobs"][0]["top_logprobs"])

    def openai(self, data, row):
        body = {"model": self.model, "max_tokens": 1, "temperature": 0, "logprobs": True, "top_logprobs": 20,
                "messages": [{"role": "system", "content": SYSTEM},
                             {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "data:image/png;base64," + data}},
                                                          {"type": "text", "text": row["suffix"]}]}]}
        return first_token(row, self.post("/v1/chat/completions", body)["choices"][0]["logprobs"]["content"][0]["top_logprobs"])


def small(frame):
    return frame.resize(TOKEN_SIZES[144], Image.BILINEAR)
