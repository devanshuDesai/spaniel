"""Run the compiled client examples against one loopback server. See sdk/README.md."""
import asyncio
import json
import os
import shlex
import sys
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


async def main(commands):
    if not commands:
        raise SystemExit("pass a quoted command per client, omitting the input files")
    client = Client()
    engine = PixelEngine()
    client._runtime = Runtime(engine, shared=True)
    runner = web.AppRunner(create_app(client, token="fixture-token"), access_log=None)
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
            results = await asyncio.gather(*(verify(command, port, images, invalid) for command in commands))
        assert all(packets == results[0] for packets in results)
        assert len(engine.readings) == 7 * len(commands)
        health = await asyncio.to_thread(Remote(port=port, token="fixture-token").health)
        assert health["streams"] == 0
        print("All clients agree. No open streams.")
    finally:
        await runner.cleanup()
        client.close()


if __name__ == "__main__":
    asyncio.run(main(sys.argv[1:]))
