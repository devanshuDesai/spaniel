"""Local HTTP and WebSocket adapters. Only sampled image bytes cross this boundary."""
from __future__ import annotations

import asyncio
import hmac
import os
import re
import secrets
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from dataclasses import dataclass
from urllib.parse import urlsplit

from aiohttp import WSMsgType, web

from spaniel.client import Client
from spaniel.protocol import DEFAULT_PORT, MAX_JSON, MAX_MESSAGE, Channel, Problem, fields, parse, spec
from vqcore.api import MAX_BYTES, integer

ROUTE = "/v1/streams/{sid:[a-f0-9]{32}}"


@dataclass
class Slot:
    channel: Channel
    ticket: str
    idle_since: float
    socket: web.WebSocketResponse | None = None
    busy: bool = False


def _error(exc):
    if isinstance(exc, Problem):
        return exc
    if isinstance(exc, ValueError):
        return Problem(400, "invalid_request", str(exc))
    if isinstance(exc, web.HTTPException):
        return Problem(exc.status, "http_error", exc.reason)
    # Model and decoder errors may contain private input, paths or device details.
    return Problem(500, "engine_error", "the stream stopped during processing")


def _frame_parameters(query):
    out = {}
    for name, value in query.items():
        if name not in ("seq", "time_ms", "version", "gap") or name in out:
            raise ValueError("use seq, time_ms, version and gap at most once each")
        if name == "gap":
            if value not in ("true", "false"):
                raise ValueError("gap must be true or false")
            out[name] = value == "true"
        else:
            if not re.fullmatch(r"[0-9]{1,16}", value):
                raise ValueError(f"{name} must be a nonnegative integer")
            out[name] = int(value)
    return out


async def _read(request, limit):
    if request.headers.get("Content-Encoding", "identity") != "identity":
        raise Problem(415, "encoding", "send an uncompressed HTTP body")
    if (request.content_length or 0) > limit:
        raise Problem(413, "too_large", f"request exceeds {limit} bytes")
    data = bytearray()
    async for chunk in request.content.iter_chunked(65536):
        if len(data) + len(chunk) > limit:
            raise Problem(413, "too_large", f"request exceeds {limit} bytes")
        data.extend(chunk)
    return bytes(data)


async def _json(request):
    if request.content_type != "application/json":
        raise Problem(415, "content_type", "send application/json")
    return parse(await _read(request, MAX_JSON))


class Service:
    """One inference thread owns the resident models. Stream admission bounds the work queue."""

    def __init__(self, client, capacity, idle, token, origins):
        self.client, self.capacity, self.idle = client, capacity, idle
        self.token, self.origins = token, origins
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="spaniel")
        self.slots: dict[str, Slot] = {}
        self.starting = 0

    async def work(self, func, *args):
        # A disconnected transport must not release its slot while a GPU call is still running.
        task = asyncio.get_running_loop().run_in_executor(self.pool, func, *args)
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            with suppress(Exception):
                await task
            raise

    async def lifecycle(self, app):
        try:
            await self.work(self.client.load)
        except BaseException:
            self.pool.shutdown(wait=True)
            raise
        sweep = asyncio.create_task(self.expire())
        try:
            yield
        finally:
            sweep.cancel()
            with suppress(asyncio.CancelledError):
                await sweep
            for sid in tuple(self.slots):
                await self.drop(sid)
            self.pool.shutdown(wait=True)

    async def stop_sockets(self, app):
        for slot in list(self.slots.values()):
            if slot.socket is not None:
                await slot.socket.close(code=1001, message=b"service shutting down")

    async def expire(self):
        while True:
            await asyncio.sleep(min(5., self.idle / 2))
            for sid, slot in list(self.slots.items()):
                if not slot.busy and time.monotonic() - slot.idle_since >= self.idle:
                    await self.drop(sid)

    async def drop(self, sid):
        slot = self.slots.pop(sid, None)
        if slot:
            if slot.socket is not None:
                await slot.socket.close(code=1001, message=b"stream ended")
            with suppress(Exception):
                await self.work(slot.channel.stream.close)

    def authorized(self, request):
        if not self.token:
            return True
        auth = request.headers.get("Authorization", "").encode()
        if hmac.compare_digest(auth, b"Bearer " + self.token):
            return True
        # Browsers cannot set an Authorization header on a WebSocket upgrade. Accept a
        # scoped ticket as a second offered protocol, never in the URL or as the selected protocol.
        slot = self.slots.get(request.match_info.get("sid"))
        if slot and request.path.endswith("/ws"):
            protocols = request.headers.get("Sec-WebSocket-Protocol", "").split(",")
            return "spaniel.v1" in [x.strip() for x in protocols] and any(
                hmac.compare_digest(x.strip().encode(), b"stream." + slot.ticket.encode()) for x in protocols)
        return False

    @web.middleware
    async def guard(self, request, handler):
        origin = request.headers.get("Origin")
        try:
            if not re.fullmatch(r"(?:127\.0\.0\.1|localhost)(?::\d+)?", request.headers.get("Host", "")):
                raise Problem(403, "host", "use the loopback address")
            if origin is not None and origin not in self.origins:
                raise Problem(403, "origin", "browser origin not allowed")
            if request.method == "OPTIONS" and origin:
                response = web.Response(status=204)
            elif not self.authorized(request):
                raise Problem(401, "unauthorized", "a valid bearer token is required")
            else:
                response = await handler(request)
        except Exception as exc:
            error = _error(exc)
            response = web.json_response(error.body, status=error.status)
        if not response.prepared:
            response.headers["Cache-Control"] = "no-store"
            if origin and origin in self.origins:
                response.headers.update({"Access-Control-Allow-Origin": origin, "Vary": "Origin",
                                         "Access-Control-Allow-Headers": "Content-Type, Authorization",
                                         "Access-Control-Allow-Methods": "GET, POST, PUT, DELETE, OPTIONS"})
        return response

    async def health(self, request):
        return web.json_response({"status": "ok", "api": "v1", "streams": len(self.slots), "capacity": self.capacity,
                                  "frame_rate": self.client.settings.frame_rate, "max_image_bytes": MAX_BYTES})

    async def create(self, request):
        data = await _json(request)
        fields(data, "questions")
        questions = spec(data)
        if len(self.slots) + self.starting >= self.capacity:
            raise Problem(429, "capacity", "no free stream slots")
        self.starting += 1
        try:
            stream = await self.work(self.client.connect, questions)
        finally:
            self.starting -= 1
        sid = secrets.token_hex(16)
        slot = self.slots[sid] = Slot(Channel(stream), secrets.token_urlsafe(24), time.monotonic())
        response = self.describe(sid, slot)
        if self.token:
            response["ws_ticket"] = slot.ticket
        return web.json_response(response, status=201, headers={"Location": f"/v1/streams/{sid}"})

    def describe(self, sid, slot):
        return {"id": sid, "ws_path": f"/v1/streams/{sid}/ws", "idle_seconds": self.idle,
                "frame_rate": self.client.settings.frame_rate, **slot.channel.metadata()}

    def get(self, sid, *, socket=None):
        slot = self.slots.get(sid)
        if slot is None:
            raise Problem(404, "stream_not_found", "the stream does not exist or has expired")
        if slot.busy or (slot.socket is not None and slot.socket is not socket):
            raise Problem(409, "busy", "wait for the previous result or detach the WebSocket")
        return slot

    async def command(self, sid, command, image=None, socket=None):
        slot = self.get(sid, socket=socket)
        slot.busy = True
        try:
            reply = await self.work(slot.channel.run, command, image)
            if reply["kind"] == "end":
                self.slots.pop(sid, None)
            return reply
        except (Problem, ValueError):
            raise
        except Exception:
            self.slots.pop(sid, None)
            with suppress(Exception):
                await self.work(slot.channel.stream.close)
            raise
        finally:
            slot.idle_since, slot.busy = time.monotonic(), False

    async def http(self, request):
        sid = request.match_info["sid"]
        slot = self.get(sid)
        if request.method == "GET":
            return web.json_response(self.describe(sid, slot))
        image = None
        if request.method == "DELETE":
            command = {"op": "end"}
        elif request.method == "PUT":
            data = await _json(request)
            fields(data, "questions", "version")
            command = {"op": "questions", **data}
        elif request.path.endswith("/gap"):
            command = {"op": "gap", **_frame_parameters(request.query)}
        else:
            if request.content_type not in ("image/jpeg", "image/png"):
                raise Problem(415, "content_type", "send image/jpeg or image/png")
            command = {"op": "frame", **_frame_parameters(request.query)}
            image = await _read(request, MAX_BYTES)
        return web.json_response(await self.command(sid, command, image))

    async def ws(self, request):
        sid = request.match_info["sid"]
        slot = self.get(sid)
        ws = web.WebSocketResponse(max_msg_size=MAX_MESSAGE, compress=False, heartbeat=20, protocols=("spaniel.v1",))
        slot.socket = ws
        try:
            await ws.prepare(request)
            await ws.send_json({"kind": "ready", **self.describe(sid, slot)})
            async for message in ws:
                try:
                    if message.type == WSMsgType.BINARY:
                        reply = await self.command(sid, {"op": "frame"}, message.data, ws)
                    elif message.type == WSMsgType.TEXT:
                        cmd = parse(message.data)
                        if cmd.get("op") != "frame" and len(message.data) > MAX_JSON:
                            raise Problem(413, "too_large", "control message too large")
                        if cmd.get("op") == "refresh":
                            fields(cmd, "op")
                            reply = {"kind": "ready", **self.describe(sid, self.get(sid, socket=ws))}
                        else:
                            reply = await self.command(sid, cmd, socket=ws)
                    else:
                        break
                except Exception as exc:
                    error = _error(exc)
                    await ws.send_json(error.body)
                    if error.status in (404, 500):
                        await ws.close(code=1011)
                        break
                    continue
                await ws.send_json(reply)
                if reply["kind"] == "end":
                    await ws.close()
                    break
        finally:
            slot.socket = None
        return ws


def create_app(client, *, capacity=8, idle_seconds=60, token=None, origins=()):
    """Build the loopback app. A supplied client can be shared or scripted in integration tests."""
    integer("capacity", capacity, 1, 64)
    integer("idle_seconds", idle_seconds, 1, 86400)
    for origin in origins:
        url = urlsplit(origin)
        if url.scheme not in ("http", "https") or not url.hostname or url.username or "*" in origin or origin != f"{url.scheme}://{url.netloc}":
            raise ValueError("use an exact browser origin such as http://localhost:5173")
    if token is not None and (not token or not token.isascii() or not token.isprintable() or token != token.strip()):
        raise ValueError("SPANIEL_TOKEN must contain printable ASCII with no surrounding spaces")
    service = Service(client, capacity, idle_seconds, token.encode() if token else None, frozenset(origins))
    app = web.Application(middlewares=[service.guard], client_max_size=MAX_BYTES + 1, handler_args={"auto_decompress": False})
    app.cleanup_ctx.append(service.lifecycle)
    app.on_shutdown.append(service.stop_sockets)
    app.add_routes([web.get("/health", service.health), web.post("/v1/streams", service.create),
                    web.get(ROUTE, service.http), web.delete(ROUTE, service.http),
                    web.put(ROUTE + "/questions", service.http), web.post(ROUTE + "/frames", service.http),
                    web.post(ROUTE + "/gap", service.http), web.get(ROUTE + "/ws", service.ws)])
    return app


def run(client: Client, *, port=DEFAULT_PORT, **options):
    integer("port", port, 1, 65535)
    app = create_app(client, token=os.getenv("SPANIEL_TOKEN"), **options)
    web.run_app(app, host="127.0.0.1", port=port, access_log=None, print=lambda s: print(s, flush=True))
