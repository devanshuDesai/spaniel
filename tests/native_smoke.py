"""Run the compiled client examples against one loopback server. See sdk/README.md."""
import argparse
import asyncio
import json
import os
import shlex
import tempfile
from pathlib import Path

from aiohttp import web
from pixel_engine import PixelEngine, picture

from spaniel import Client, Remote
from spaniel.server import create_app
from vqengine.session import Runtime


async def verify(command, port, images, invalid):
    async def run(*inputs, token="fixture-token", error=None):
        proc = await asyncio.create_subprocess_exec(
            *shlex.split(command), *inputs, env=os.environ | {"SPANIEL_PORT": str(port), "SPANIEL_TOKEN": token},
            stdout=asyncio.subprocess.PIPE, stderr=asyncio.subprocess.PIPE)
        try:
            stdout, stderr = await asyncio.wait_for(proc.communicate(), timeout=30)
        finally:
            if proc.returncode is None:
                proc.kill()
                await proc.wait()
        if error:
            assert proc.returncode != 0 and error.encode() in stderr, (command, stderr)
        else:
            assert proc.returncode == 0, (command, stderr)
        return [json.loads(line) for line in stdout.splitlines()]

    await run(images[0], token="bad", error="unauthorized")
    await run(images[0], invalid, error="invalid_request")
    packets = await run(*images)
    assert [r["kind"] for r in packets] == ["frame"] * 3 + ["update"] + ["frame"] * 3 + ["end"]
    for i, packet in enumerate(packets):
        packet.pop("latency_ms")
        assert packet["version"] == (1 if i < 3 else 2)
    frames = [p for p in packets if p["kind"] == "frame"]
    for seq, result in enumerate(frames):
        assert (result["seq"], result["time_ms"]) == (seq, seq * 200)
        assert result["answers"]["crew"]["value"] == (5 if seq < 3 else 0)
    assert frames[2]["changes"][0]["value"] == 5
    assert packets[3]["changes"][0]["reason"] == "config_changed"
    assert packets[3]["changes"][0]["value"] is None
    assert frames[5]["changes"][0]["value"] == 0
    assert "orange vests" in frames[5]["answers"]["crew"]["question"]
    print(shlex.split(command)[0], "passed")
    return packets


async def recover(command, port, frame, losses, engine):
    # Lose the first reply and its successor, an edit, then two more frames.
    # The client retries the first, refreshes, resets and edits respectively.
    losses.extend([("frame", 0), ("frame", 1), ("update", 2), ("frame", 3), ("frame", 5)])
    before = len(engine.readings)
    env = os.environ | {"SPANIEL_PORT": str(port), "SPANIEL_TOKEN": "fixture-token", "SPANIEL_TEST_FRAME": str(frame)}
    proc = await asyncio.create_subprocess_exec(*shlex.split(command), env=env)
    try:
        assert await asyncio.wait_for(proc.wait(), timeout=90) == 0, command
    finally:
        if proc.returncode is None:
            proc.kill()
            await proc.wait()
    assert not losses, (command, losses)
    assert len(engine.readings) - before == 7, command
    print(shlex.split(command)[0], "recovered lost results")


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("commands", nargs="+", help="quoted client commands, omitting input files")
    parser.add_argument("--recovery", nargs="+", default=[], help="optional per-language recovery tests")
    args = parser.parse_args()
    losses = []

    @web.middleware
    async def truncate(request, handler):
        response = await handler(request)
        if losses and response.status == 200:
            body = json.loads(response.body)
            if (body.get("kind"), body.get("seq")) == losses[0]:
                # The service already committed the operation. Only the reply is damaged.
                losses.pop(0)
                return web.Response(body=b"{", content_type="application/json")
        return response

    client = Client()
    engine = PixelEngine()
    client._runtime = Runtime(engine, shared=True)
    app = create_app(client, token="fixture-token")
    app.middlewares.append(truncate)
    runner = web.AppRunner(app, access_log=None)
    await runner.setup()
    try:
        await web.TCPSite(runner, "127.0.0.1", 0).start()
        port = runner.addresses[0][1]
        with tempfile.TemporaryDirectory() as folder:
            images = []
            for i in range(6):
                frame = Path(folder) / f"frame {i}.{'jpg' if i % 2 else 'png'}"
                frame.write_bytes(picture(red=220 if i < 3 else 10, fmt="JPEG" if i % 2 else "PNG"))
                images.append(frame)
            invalid = Path(folder) / "invalid.jpg"
            invalid.write_bytes(b"not an image")
            results = await asyncio.gather(*(verify(command, port, images, invalid) for command in args.commands))
            assert all(packets == results[0] for packets in results)
            assert len(engine.readings) == 7 * len(args.commands)
            for command in args.recovery:
                await recover(command, port, images[0], losses, engine)
        health = await asyncio.to_thread(Remote(port=port, token="fixture-token").health)
        assert health["streams"] == 0
        print("All clients agree. No open streams.")
    finally:
        await runner.cleanup()
        client.close()


if __name__ == "__main__":
    asyncio.run(main())
