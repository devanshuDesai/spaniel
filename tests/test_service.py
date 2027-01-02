"""Real loopback HTTP and WebSocket tests against a resident scripted engine."""
import asyncio
import base64
import threading
from io import BytesIO

import pytest

aiohttp = pytest.importorskip("aiohttp")
pytest.importorskip("torch")
pytest.importorskip("transformers")

from aiohttp.test_utils import TestClient, TestServer
from pixel_engine import PixelEngine, picture

from spaniel import Client
from spaniel.server import create_app
from vqengine.session import Runtime

BASE = "/v1/streams"
RED = {"questions": [{"id": "signal", "text": "Is it red?", "filter": {"votes": 1}}]}
BLUE = {"questions": [{"id": "signal", "text": "Is it blue?", "filter": {"votes": 1}}]}
PNG = {"Content-Type": "image/png"}
BEARER = {"Authorization": "Bearer test-token"}
ORIGIN = "http://localhost:3000"


def scenario(run, **kwargs):
    async def wrapped():
        engine = PixelEngine()
        client = Client()
        client._runtime = Runtime(engine, shared=True)
        async with TestClient(TestServer(create_app(client, **kwargs))) as http:
            await run(http, engine)
    asyncio.run(wrapped())


async def reply(response, status=200, code=None):
    assert response.status == status, await response.text()
    body = await response.json()
    if code:
        assert body["error"]["code"] == code
    return body


def test_frames_edits_and_retry():
    async def run(http, engine):
        assert (await reply(await http.get("/health")))["capacity"] == 1
        created = await reply(await http.post(BASE, json=RED), 201)
        path = BASE + "/" + created["id"]
        assert created["next_seq"] == 0 and created["version"] == 1
        assert await reply(await http.get(path)) == created
        await reply(await http.post(BASE, json=BLUE), 429, "capacity")

        async def frame(params, data=None):
            return await http.post(path + "/frames?" + params, data=data if data is not None else picture(), headers=PNG)

        first = await reply(await frame("seq=0&time_ms=0&version=1"))
        assert first["answers"]["signal"]["value"] is True and first["changes"][0]["value"] is True
        assert first["latency_ms"] >= 0
        assert first == await reply(await frame("seq=0&time_ms=0"))
        await reply(await frame("seq=0&time_ms=0", picture(1)), 409, "sequence_conflict")
        await reply(await frame("seq=0&time_ms=10"), 409, "sequence_conflict")
        await reply(await frame("seq=7"), 409, "sequence_conflict")
        assert len(engine.readings) == 1
        await reply(await http.put(path + "/questions", json={"questions": []}), 400, "invalid_request")
        assert (await reply(await http.get(path)))["version"] == 1
        edit = await reply(await http.put(path + "/questions", json={**BLUE, "version": 1}))
        assert edit["changes"][0]["value"] is None and edit["version"] == 2 and edit["kind"] == "update"
        await reply(await http.put(path + "/questions", json={**RED, "version": 1}), 409, "version_conflict")
        await reply(await frame("seq=0&time_ms=0"), 409, "sequence_conflict")
        await reply(await frame("seq=1&time_ms=200&version=1"), 409, "version_conflict")
        await reply(await frame("seq=1&time_ms=0"), 400, "invalid_request")
        answer = await reply(await frame("seq=1&time_ms=200&version=2"))
        assert answer["answers"]["signal"]["value"] is False and answer["version"] == 2
        gap = await reply(await http.post(path + "/gap"))
        assert gap["kind"] == "gap" and gap["changes"][0]["reason"] == "stream_gap"
        end = await reply(await http.delete(path))
        assert end["kind"] == "end" and end["seq"] == 2
        await reply(await http.get(path), 404, "stream_not_found")
        await reply(await http.post(BASE, json=BLUE), 201)
        assert engine.resets == 1
    scenario(run, capacity=1)


def test_validation_and_boundaries():
    async def run(http, engine):
        for bad in (None, [], {"questions": "not a list"}, {"questions": [{}]}, {"questions": [*RED["questions"], *RED["questions"]]},
                    {**RED, "path": "/does/not/exist"}, {**RED, "video": "http://localhost"}, {"questions": [{"id": "a", "text": "a", "type": "b"}]}):
            if bad is None:
                await reply(await http.post(BASE, data='{"questions":[],"questions":[]}', headers={"Content-Type": "application/json"}), 400, "invalid_request")
            else:
                await reply(await http.post(BASE, json=bad), 400, "invalid_request")
        await reply(await http.post(BASE, data=b"bad"), 415, "content_type")
        await reply(await http.post(BASE, data=b" " * 131073, headers={"Content-Type": "application/json"}), 413, "too_large")
        stream = await reply(await http.post(BASE, json=RED), 201)
        path = BASE + "/" + stream["id"] + "/frames"
        for bad in ("seq=-1", "time_ms=1.0", "unknown=true", "seq=0&seq=1", "gap=0", "seq=9007199254740992", "version=0"):
            await reply(await http.post(path + "?" + bad, data=picture(), headers=PNG), 400, "invalid_request")
        await reply(await http.post(path, data=picture()), 415, "content_type")
        await reply(await http.post(path, data=b"bad", headers=PNG), 400, "invalid_request")
        with BytesIO(b"0" * 4194305) as oversized:
            await reply(await http.post(path, data=oversized, headers=PNG), 413, "too_large")
        assert (await reply(await http.post(path, data=picture(), headers=PNG)))["seq"] == 0
        assert len(engine.readings) == 1
    scenario(run)


def test_websocket_single_writer_resume_and_end():
    async def run(http, engine):
        created = await reply(await http.post(BASE, json=RED), 201)
        path = BASE + "/" + created["id"]
        ws_url = created["ws_path"]
        data = {"op": "frame", "seq": 0, "time_ms": 0, "data": base64.b64encode(picture()).decode()}
        async with http.ws_connect(ws_url) as ws:
            assert (await ws.receive_json())["kind"] == "ready"
            await reply(await http.post(path + "/frames", data=picture(), headers=PNG), 409, "busy")
            with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
                await http.ws_connect(ws_url)
            assert refused.value.status == 409
            for bad in ({"op": "nope"}, {"op": "frame", "data": "not base64"}, {"op": "questions", "questions": []}):
                await ws.send_json(bad)
                assert (await ws.receive_json())["error"]["code"] == "invalid_request"
            await ws.send_json(data)
            first = await ws.receive_json()
            assert first["seq"] == 0
        async with http.ws_connect(ws_url) as resumed:
            assert (await resumed.receive_json())["next_seq"] == 1
            await resumed.send_json(data)
            assert (await resumed.receive_json()) == first
            assert len(engine.readings) == 1
            await resumed.send_json({"op": "questions", **BLUE})
            assert (await resumed.receive_json())["version"] == 2
            await resumed.send_json({"op": "refresh"})
            current = await resumed.receive_json()
            assert current["kind"] == "ready" and current["next_seq"] == 1 and current["version"] == 2
            assert current["questions"][0]["text"] == "Is it blue?"
            await resumed.send_json({**data, "time_ms": 250, "seq": 1})
            assert (await resumed.receive_json())["answers"]["signal"]["value"] is False
            await resumed.send_json({"op": "end"})
            assert (await resumed.receive_json())["kind"] == "end"
            assert (await resumed.receive()).type == aiohttp.WSMsgType.CLOSE
        await reply(await http.get(path), 404)
    scenario(run)


def test_auth_browser_origins_and_binary_frames():
    async def run(http, engine):
        await reply(await http.get("/health"), 401, "unauthorized")
        await reply(await http.get("/health?token=test-token"), 401, "unauthorized")
        await reply(await http.get("/health", headers={**BEARER, "Host": "invalid.example"}), 403, "host")
        await reply(await http.get("/health", headers={**BEARER, "Origin": "https://other.example"}), 403, "origin")
        options = await http.options(BASE, headers={"Origin": ORIGIN})
        assert options.status == 204 and options.headers["Access-Control-Allow-Origin"] == ORIGIN
        stream = await reply(await http.post(BASE, headers={**BEARER, "Origin": ORIGIN}, json=RED), 201)
        assert "ws_ticket" in stream and "test-token" not in str(stream)
        with pytest.raises(aiohttp.WSServerHandshakeError) as refused:
            await http.ws_connect(stream["ws_path"], origin=ORIGIN)
        assert refused.value.status == 401
        async with http.ws_connect(stream["ws_path"], protocols=["spaniel.v1", "stream." + stream["ws_ticket"]], origin=ORIGIN) as ws:
            assert ws.protocol == "spaniel.v1"
            assert "ws_ticket" not in await ws.receive_json()
            await ws.send_bytes(picture())
            assert (await ws.receive_json())["changes"][0]["id"] == "signal"
            await ws.send_json({"op": "gap"})
            assert (await ws.receive_json())["kind"] == "gap"
    scenario(run, token="test-token", origins=[ORIGIN])


def test_slow_frame_rejects_overlap_but_health_stays_live():
    async def run(http, engine):
        created = await reply(await http.post(BASE, json=RED), 201)
        path = BASE + "/" + created["id"]
        entered, release = threading.Event(), threading.Event()
        original = engine.frame
        def slow(*args, **kwargs):
            entered.set()
            assert release.wait(5)
            return original(*args, **kwargs)
        engine.frame = slow
        task = asyncio.create_task(http.post(path + "/frames", data=picture(), headers=PNG))
        try:
            assert await asyncio.to_thread(entered.wait, 3)
            assert (await reply(await http.get("/health")))["streams"] == 1
            await reply(await http.delete(path), 409, "busy")
            await reply(await http.put(path + "/questions", json=BLUE), 409, "busy")
            await reply(await http.post(path + "/frames", data=picture(), headers=PNG), 409, "busy")
        finally:
            release.set()
        assert (await reply(await task))["seq"] == 0
    scenario(run)


def test_idle_streams_are_reaped():
    async def run(http, engine):
        stream = await reply(await http.post(BASE, json=RED), 201)
        async with http.ws_connect(stream["ws_path"]) as ws:
            assert (await ws.receive_json())["kind"] == "ready"
            msg = await asyncio.wait_for(ws.receive(), timeout=4)
            assert msg.type == aiohttp.WSMsgType.CLOSE
        assert (await reply(await http.get("/health")))["streams"] == 0
    scenario(run, idle_seconds=1)


def test_model_failure_stops_only_the_failed_stream():
    async def run(http, engine):
        first, second = [BASE + "/" + (await reply(await http.post(BASE, json=questions), 201))["id"]
                         for questions in (RED, BLUE)]
        original = engine.frame

        def fail(*args, **kwargs):
            raise ValueError("private model path")

        engine.frame = fail
        failed = await reply(await http.post(first + "/frames", headers=PNG, data=picture()), 500, "engine_error")
        assert "private" not in str(failed)
        await reply(await http.get(first), 404)
        engine.frame = original
        result = await reply(await http.post(second + "/frames", headers=PNG, data=picture()))
        assert result["seq"] == 0 and result["answers"]["signal"]["value"] is False
        assert (await reply(await http.get("/health")))["streams"] == 1
    scenario(run)


def test_concurrent_cameras_keep_independent_questions_votes_and_clocks():
    async def run(http, engine):
        async def open_stream(index):
            spec = BLUE if index % 2 else RED
            return BASE + "/" + (await reply(await http.post(BASE, json=spec), 201))["id"]

        paths = await asyncio.gather(*(open_stream(i) for i in range(8)))
        await reply(await http.post(BASE, json=RED), 429, "capacity")

        async def camera(index, path):
            for seq in range(6):
                if seq == 3:
                    spec = RED if index % 2 else BLUE
                    edit = await reply(await http.put(path + "/questions", json={**spec, "version": 1}))
                    assert edit["changes"][0]["value"] is None
                version = 1 if seq < 3 else 2
                at = 100000 * index + seq * 200
                url = path + f"/frames?seq={seq}&time_ms={at}&version={version}"
                data = picture()
                result = await reply(await http.post(url, data=data, headers=PNG))
                assert result == await reply(await http.post(url, data=data, headers=PNG))
                assert result["seq"] == seq and result["time_ms"] == at
                assert result["answers"]["signal"]["value"] is ((index % 2 == 0) == (version == 1))
                assert len(result["changes"]) == (seq % 3 == 0)
            assert (await reply(await http.delete(path)))["seq"] == 6

        await asyncio.gather(*(camera(i, path) for i, path in enumerate(paths)))
        assert (await reply(await http.get("/health")))["streams"] == 0
        assert engine.resets == 1 and len(engine.readings) == 48
    scenario(run)


@pytest.mark.parametrize("options", [{"origins": ["*"]}, {"origins": [ORIGIN + "/path"]}, {"idle_seconds": 0}, {"token": ""}, {"capacity": 0}])
def test_invalid_options(options):
    with pytest.raises(ValueError):
        create_app(Client(), **options)


def test_light_python_client_over_real_http(monkeypatch):
    from spaniel import Question, Remote, RemoteError
    async def run(http, engine):
        monkeypatch.setenv("SPANIEL_TOKEN", "test-token")
        def caller():
            client = Remote(port=http.port)
            with pytest.raises(RemoteError) as denied:
                Remote(port=http.port, token="bad").health()
            assert denied.value.code == "unauthorized" and denied.value.status == 401
            assert client.health()["streams"] == 0
            with client.connect("Is it red?") as stream:
                assert stream.send(picture(), time_ms=0).answers["q1"].value is True
                with pytest.raises(RemoteError):
                    stream.send(b"not a jpeg", time_ms=200)
                assert stream.next_seq == 1
                assert stream.update("q1", "Is it blue?").version == 2
                assert stream.send(picture(), time_ms=200).answers["q1"].value is False
                assert stream.add(Question("total", "How many?", "count")).version == 3
                assert stream.remove("q1").version == 4
                with pytest.raises(ValueError):
                    stream.remove("total")
                assert stream.version == 4 and len(stream.questions) == 1
                assert stream.send(picture(), time_ms=400).answers["total"].value == 5
                assert stream.disconnect().kind == "gap"
            assert client.health()["streams"] == 0
            assert stream.close().kind == "end"
        await asyncio.to_thread(caller)
    scenario(run, token="test-token")


@pytest.mark.parametrize("action", ["retry", "refresh", "gap", "edit"])
def test_remote_recovers_after_all_replies_to_a_frame_are_lost(monkeypatch, action):
    from spaniel import Remote, RemoteError

    async def run(http, engine):
        def caller():
            remote = Remote(port=http.port, frame_retries=0)
            with remote.connect("Is it red?") as stream:
                request = remote._request

                def lose_once(*args):
                    request(*args)
                    monkeypatch.setattr(remote, "_request", request)
                    raise OSError("lost frame reply")

                monkeypatch.setattr(remote, "_request", lose_once)
                with pytest.raises(OSError, match="lost frame"):
                    stream.send(picture(), time_ms=0)
                assert stream.next_seq == 0
                with pytest.raises(RemoteError) as error:
                    stream.send(picture(0), time_ms=200)
                assert error.value.code == "sequence_conflict"
                if action == "retry":
                    assert stream.send(picture(), time_ms=0).seq == 0
                elif action == "refresh":
                    stream.refresh()
                elif action == "gap":
                    assert stream.disconnect().seq == 1
                else:
                    assert stream.update("q1", "Is it blue?").seq == 1
                assert stream.next_seq == 1
                assert stream.send(picture(), time_ms=200).seq == 1
                last = stream.send(picture(), time_ms=400)
                assert bool(last.changes) == (action in ("refresh", "retry"))
            with pytest.raises(RuntimeError, match="closed"):
                stream.refresh()
        await asyncio.to_thread(caller)
        assert len(engine.readings) == 3
    scenario(run)


def test_remote_refresh_after_unacknowledged_edit(monkeypatch):
    from spaniel import Filter, Question, Remote, RemoteError

    async def run(http, engine):
        def caller():
            remote = Remote(port=http.port)
            with remote.connect("Is it red?") as stream:
                stream.send(picture(), time_ms=0)
                request = remote._request
                replacement = Question("color", "Is it blue?", filter=Filter(votes=1))

                def lose_once(*args):
                    request(*args)
                    monkeypatch.setattr(remote, "_request", request)
                    raise OSError("lost edit reply")

                monkeypatch.setattr(remote, "_request", lose_once)
                with pytest.raises(OSError):
                    stream.replace([*stream.questions, replacement])
                assert stream.version == 1 and len(stream.questions) == 1
                for operation in (lambda: stream.send(picture(), time_ms=200), stream.disconnect):
                    with pytest.raises(RemoteError) as error:
                        operation()
                    assert error.value.code == "version_conflict"
                stream.refresh()
                assert stream.version == 2 and stream.next_seq == 1 and stream.questions[-1] == replacement
                second = stream.send(picture(), time_ms=200)
                assert second.answers["color"].value is False
                assert stream.send(picture(), time_ms=400).changes[0].id == "q1"
        await asyncio.to_thread(caller)
        assert len(engine.readings) == 3
    scenario(run)


@pytest.mark.parametrize("local", [True, False])
def test_public_gap_preserves_moment_cooldown(local):
    from spaniel import Question, Remote

    async def run(http, engine):
        def caller():
            if local:
                client = Client()
                client._runtime = Runtime(engine, shared=True)
            else:
                client = Remote(port=http.port)
            with client.connect(Question("change", "Red changed", "moment", cooldown_ms=2400)) as stream:
                pulses = []
                for i, red in enumerate([0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 1]):
                    if i == 4:
                        assert stream.disconnect().kind == "gap"
                    packet = stream.send(picture(red * 255), time_ms=200 * i)
                    if i in (3, 7, 11, 15):
                        assert packet.answers["change"].value is True
                    pulses.extend(change.time_ms for change in packet.changes)
                assert pulses == [600, 3000]
        await asyncio.to_thread(caller)
    scenario(run)


def test_lost_close_reply_cannot_be_replayed(monkeypatch):
    from spaniel import Remote, RemoteError

    async def run(http, engine):
        def caller():
            client = Remote(port=http.port)
            stream = client.connect("Did red turn on before blue turned off?")
            stream.send(picture(), time_ms=0)
            request = client._request

            def lose_once(*args):
                end = request(*args)
                assert end["kind"] == "end" and end["changes"][0]["evidence"]["reason"] == "insufficient_evidence"
                monkeypatch.setattr(client, "_request", request)
                raise OSError("lost final reply")

            monkeypatch.setattr(client, "_request", lose_once)
            with pytest.raises(OSError):
                stream.close()
            with pytest.raises(RemoteError) as error:
                stream.close()
            assert error.value.status == 404 and client.health()["streams"] == 0
        await asyncio.to_thread(caller)
    scenario(run)


def test_openapi_matches_all_six_types_and_responses():
    import json
    from pathlib import Path

    schema = pytest.importorskip("jsonschema")
    yaml = pytest.importorskip("yaml")
    validate_spec = pytest.importorskip("openapi_spec_validator").validate
    root = Path(__file__).parents[1]
    doc = yaml.safe_load((root / "docs/openapi.yaml").read_text())
    validate_spec(doc)
    def check(name, response):
        schema.Draft202012Validator({"$ref": f"#/components/schemas/{name}", "components": doc["components"]}).validate(response)
    questions = json.loads((root / "examples/questions.json").read_text())
    questions.append({"id": "order", "text": "Did red turn on before blue went out?"})
    check("Questions", questions)
    async def run(http, engine):
        check("Health", await reply(await http.get("/health")))
        created = await reply(await http.post(BASE, json={"questions": questions}), 201)
        check("Stream", created)
        path = BASE + "/" + created["id"]
        for k in range(5):
            frame = await reply(await http.post(path + f"/frames?seq={k}&time_ms={200*k}", data=picture(240 if k == 3 else 10), headers=PNG))
            check("Result", frame)
            assert set(frame["answers"]) == {q["id"] for q in questions}
            if k == 3:
                assert frame["answers"]["cross"]["evidence"]["window_ms"] == [0, 600]
                assert frame["answers"]["order"]["evidence"]["pair_votes"] == [True, False]
        check("Failure", await reply(await http.put(path + "/questions", json={"questions": []}), 400))
        check("Result", await reply(await http.post(path + "/gap")))
        check("Result", await reply(await http.put(path + "/questions", json=RED)))
        check("Result", await reply(await http.delete(path)))
    scenario(run)


def test_curl_walkthrough():
    import re
    import shutil
    from pathlib import Path
    if any(not shutil.which(cmd) for cmd in ("curl", "jq", "ffmpeg", "bash")):
        pytest.skip("requires Bash, curl, jq and FFmpeg")
    root = Path(__file__).parents[1]
    script = re.findall(r"```bash\n(.*?)```", (root / "docs/api.md").read_text(), re.S)[1]
    async def run(http, engine):
        task = await asyncio.create_subprocess_exec("bash", "-c", script.replace("127.0.0.1:8765", f"127.0.0.1:{http.port}"), cwd=root,
                                                    stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        stdout, stderr = await asyncio.wait_for(task.communicate(), 40)
        assert task.returncode == 0, stderr
        assert stdout.count(b'"count":') == 3 and b'"kind": "end"' in stdout
        assert len(engine.readings) == 3
        assert (await reply(await http.get("/health")))["streams"] == 0
    scenario(run)


def test_remote_retries_the_same_frame_after_a_lost_reply(monkeypatch):
    import http.client

    from spaniel import Remote, RemoteError

    async def run(local, engine):
        def caller():
            client = Remote(port=local.port)
            with client.connect("Is it red?") as stream:
                request = client._request
                sent = []

                def lose(method, path, data=None):
                    if "/frames" in path:
                        sent.append((path, data))
                    result = request(method, path, data)
                    if len(sent) == 1:
                        raise http.client.RemoteDisconnected("reply lost")
                    return result

                monkeypatch.setattr(client, "_request", lose)
                assert not stream.send(picture(), time_ms=0).changes
                assert len(sent) == 2 and sent[0] == sent[1]
                assert stream.next_seq == 1
                with pytest.raises(RemoteError, match="valid JPEG"):
                    stream.send(b"bad image", time_ms=200)
                assert len(sent) == 3
                assert not stream.send(picture(), time_ms=200).changes
                assert stream.send(picture(), time_ms=400).changes[0].value is True
        await asyncio.to_thread(caller)
        assert len(engine.readings) == 3

    scenario(run)
