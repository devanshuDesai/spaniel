"""Loopback server with a scripted engine for cross-language contract tests only."""
import asyncio
import signal

from aiohttp import web
from pixel_engine import PixelEngine

from spaniel import Client
from spaniel.server import create_app
from vqengine.session import Runtime


async def main():
    client = Client()
    client._runtime = Runtime(PixelEngine(), shared=True)
    runner = web.AppRunner(create_app(client, token="fixture-token"), access_log=None)
    await runner.setup()
    try:
        site = web.TCPSite(runner, "127.0.0.1", port=0)
        await site.start()
        event = asyncio.Event()
        for name in (signal.SIGINT, signal.SIGTERM):
            asyncio.get_running_loop().add_signal_handler(name, event.set)
        print(runner.addresses[0][1], flush=True)
        await event.wait()
    finally:
        await runner.cleanup()


if __name__ == "__main__":
    asyncio.run(main())
