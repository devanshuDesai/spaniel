"""The clients for ready-made servers, against a small server that answers like the real ones."""
import base64
import io
import json
import math
import threading
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from PIL import Image

from vqengine.questions import choice, count_digits, yes_no
from vqengine.servers import Server, first_token, names, typed, words

ROWS = [yes_no("Is a person visible?"), choice("What is the weather?", ["clear", "rain", "cannot tell"]), count_digits("How many cars are there?")]


@pytest.fixture
def server():
    seen = []

    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            seen.append((self.path, body))
            if self.path == "/api/chat":
                out = {"logprobs": [{"top_logprobs": [{"token": "B", "logprob": math.log(0.6)}, {"token": " A", "logprob": math.log(0.2)}, {"token": "The", "logprob": -3}]}]}
            elif self.path == "/v1/chat/completions":
                out = {"choices": [{"logprobs": {"content": [{"top_logprobs": [{"token": "B", "logprob": math.log(0.6)}, {"token": "A", "logprob": math.log(0.2)}]}]}}]}
            elif body["model"] == "broken":
                self.send_error(500, "no such model")
                return
            else:
                out = {"answers": {k: {"type": "noul", "noul": 0.9} if q["type"] == "noul" else
                                   {"type": "choice", "probabilities": {o: 0.7 if o == "o1" else 0.1 for o in q["criteria"]}} for k, q in body["questions"].items()}}
            data = json.dumps(out).encode()
            self.send_response(200)
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def log_message(self, *a):
            pass

    with HTTPServer(("127.0.0.1", 0), Handler) as s:
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            yield f"http://127.0.0.1:{s.server_port}", seen
        finally:
            s.shutdown()


def test_the_question_has_no_part_of_our_prompt():
    assert [words(r) for r in ROWS] == ["Is a person visible?", "What is the weather?", "How many cars are there?"]
    assert names(ROWS[2]) == list("0123456789")
    assert typed(ROWS[1])["criteria"] == {"o0": "clear", "o1": "rain", "o2": "cannot tell"}


@pytest.mark.parametrize("kind", ["images", "media"])
def test_a_decision_model_gets_one_request_for_all_questions(server, kind):
    url, seen = server
    with closing(Server(url, kind, "m")) as client:
        p = client.ask(Image.new("RGB", (64, 32), "red"), ROWS)
    assert len(seen) == 1 and p[0] == [0.9, pytest.approx(0.1), 0.0] and p[1] == [0.1, 0.7, 0.1] and len(p[2]) == 10 and p[2][1] == 0.7
    body = seen[0][1]
    data = body["images"][0] if kind == "images" else body["media"][0]["data"].split(",")[1]
    assert Image.open(io.BytesIO(base64.b64decode(data))).getpixel((0, 0)) == (255, 0, 0)
    assert kind == "images" or "<image:1>" in body["state"]["frame"]


@pytest.mark.parametrize("kind, path", [("chat", "/api/chat"), ("openai", "/v1/chat/completions")])
def test_a_chat_model_gets_one_request_for_each_question(server, kind, path):
    url, seen = server
    with closing(Server(url, kind, "m")) as client:
        p = client.ask(Image.new("RGB", (64, 32)), ROWS)
    assert [x for x, _ in seen] == [path] * 3
    assert p[0] == [pytest.approx(0.25), pytest.approx(0.75), 0.0]


def test_a_first_token_that_is_no_option_gives_no_preference():
    assert first_token(ROWS[0], [{"token": "The", "logprob": -0.1}]) == [1 / 3] * 3


def test_an_error_of_the_server_is_an_error_here(server):
    with closing(Server(server[0], "images", "broken")) as client, pytest.raises(RuntimeError, match="500"):
        client.ask(Image.new("RGB", (64, 32)), ROWS)


@pytest.mark.parametrize("fails", [False, True])
def test_ask_releases_its_optional_verifier(tmp_path, monkeypatch, server, fails):
    from vqengine import cli, recall

    (tmp_path / cli.PICTURES).touch()
    monkeypatch.setattr(cli, "models_and_device", lambda _: (tmp_path, "cpu", "test"))
    connections = []

    def search(*args):
        verifier = args[-1]
        verifier.ask(Image.new("RGB", (64, 32)), ROWS)
        assert verifier.link.sock is not None
        connections.append((verifier, verifier.link))
        if fails:
            raise RuntimeError("interrupted search")
        return {"events": []}

    monkeypatch.setattr(recall, "search", search)
    args = cli.parse_args(["ask", str(tmp_path), "Is it red?", "--second-url", server[0]])
    if fails:
        with pytest.raises(RuntimeError, match="interrupted search"):
            cli.do_ask(args)
    else:
        cli.do_ask(args)
    (verifier, link), = connections
    with closing(link):
        assert verifier.link is None and link.sock is None


def closing_server(answers):
    """A server that answers one request on each connection and then closes it with no message, as after a long time without requests.
    It has an answer for the first `answers` connections only."""
    import socket
    s, seen = socket.create_server(("127.0.0.1", 0)), []

    def run():
        while True:
            try:
                link, _ = s.accept()
            except OSError:
                return
            with link:
                seen.append(link.recv(65536))
                if len(seen) <= answers:
                    link.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 2\r\n\r\n{}")
    threading.Thread(target=run, daemon=True).start()
    return s, seen


def test_a_connection_that_the_server_closed_is_opened_again():
    s, seen = closing_server(3)
    c = Server(f"http://127.0.0.1:{s.getsockname()[1]}", "media", "m", timeout=5)
    assert [c.post("/x", {}) for _ in range(3)] == [{}] * 3 and len(seen) == 3
    with pytest.raises(OSError):                              # no answer on the new connection also: one more try, and then an error
        c.post("/x", {})
    assert len(seen) == 4
    s.close()


def test_a_second_model_that_does_not_start_gives_a_message(tmp_path, monkeypatch):
    from benchmarks import with_second_model
    (tmp_path / "bad").write_text("#!/bin/sh\nexit 3\n")
    (tmp_path / "bad").chmod(0o755)
    monkeypatch.setattr(with_second_model, "SERVER", ["bad"])
    with pytest.raises(SystemExit, match="exit code 3.*server.log"):
        with_second_model.main(["--server-dir", str(tmp_path), "--", "--late-store", "x", "--out", "x"])


def test_a_stop_from_outside_also_stops_the_server(tmp_path):
    import os
    import signal
    import subprocess
    import sys
    import time
    code = f"""
import sys
from pathlib import Path
from benchmarks import with_second_model as r
r.SERVER = ["server.sh"]
r.main(["--server-dir", {str(tmp_path)!r}, "--", "--late-store", "x", "--out", "x"])
"""
    script = tmp_path / "server.sh"
    script.write_text(f"#!/bin/sh\necho $$ > {tmp_path}/pid\nexec sleep 60\n")
    script.chmod(0o755)
    run = subprocess.Popen([sys.executable, "-c", code], env=os.environ | {"PYTHONPATH": "src:."})
    pid = tmp_path / "pid"
    for _ in range(300):
        if pid.exists() and pid.read_text().strip():
            break
        time.sleep(0.1)
    server = int(pid.read_text())
    run.send_signal(signal.SIGTERM)
    assert run.wait(20) != 0
    try:
        os.kill(server, 0)
        alive = open(f"/proc/{server}/stat").read().split()[2] != "Z"
    except (ProcessLookupError, FileNotFoundError):
        alive = False
    assert not alive


def test_an_address_is_never_read_in_another_way():
    import http.client
    assert Server("https://127.0.0.1:9", "media", "m").connect is http.client.HTTPSConnection and Server("http://127.0.0.1:9/", "media", "m").connect is http.client.HTTPConnection
    for wrong in ("127.0.0.1:8000", "ftp://127.0.0.1", "http://127.0.0.1:8000/v1", "http://"):
        with pytest.raises(ValueError, match="the address of a server"):
            Server(wrong, "media", "m")


def test_a_server_that_sends_slowly_does_not_hold_the_engine():
    """Each part comes inside the timeout of the socket, and the full result does not."""
    import time

    class Slow(BaseHTTPRequestHandler):
        def do_POST(self):
            self.send_response(200)
            self.end_headers()
            try:
                for _ in range(40):
                    self.wfile.write(b" ")
                    self.wfile.flush()
                    time.sleep(0.05)
            except OSError:
                pass

        def log_message(self, *a):
            pass

    with HTTPServer(("127.0.0.1", 0), Slow) as s:
        threading.Thread(target=s.serve_forever, daemon=True).start()
        try:
            start = time.monotonic()
            with pytest.raises(TimeoutError, match="no complete result"):
                Server(f"http://127.0.0.1:{s.server_port}", "media", "m", timeout=0.2).post("/", {})
            assert time.monotonic() - start < 1
        finally:
            s.shutdown()


def test_the_second_model_needs_questions_about_the_past(tmp_path):
    from benchmarks import with_second_model
    with pytest.raises(SystemExit):
        with_second_model.main(["--server-dir", str(tmp_path), "--", "--out", "x"])
