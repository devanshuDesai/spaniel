"""A stand-in for an API process and its clients, for `benchmarks.live_load`. The project has no real API yet. This stand-in has
the parts that can disturb the engine on the same computer:

  - It gets each frame result as a MessagePack message with a length prefix on a Unix socket.
  - It writes one JSON message with inline heatmaps (base64) for each client. A slow client gets the newest message only.
  - It takes a calibration upload (100 MB), writes it to the disk, and fits a temperature and offsets on 400 frames.

The clients are in a second process. They measure the time from the first byte of a frame in the engine to the complete
message in the client. All processes read the same monotonic clock.
"""
import asyncio
import base64
import json
import multiprocessing as mp
import os
import queue
import shutil
import struct
import tempfile
import time

from vqengine.runtime import now_ms

HOST = "127.0.0.1"


def fit():
    """A calibration fit on 400 frames with 8 options: a temperature and one offset for each option."""
    import numpy as np
    rng = np.random.default_rng(1)
    z, y = rng.normal(size=(400, 8)) * 3, rng.integers(0, 8, 400)
    t, b = 1.0, np.zeros(8)
    for _ in range(4000):
        q = z * t + b
        p = np.exp(q - q.max(1, keepdims=True))
        p /= p.sum(1, keepdims=True)
        p[np.arange(400), y] -= 1
        t -= 0.01 * float((p * z).sum(1).mean())
        b -= 0.01 * p.mean(0)
    return t


def frame_json(m):
    answers = {}
    for i, a in enumerate(m["answers"]):
        answers[f"q{i}"] = {"type": a["type"], "value": a["value"], "p": a["p"], "stable": a["stable"], "abstain": a["abstain"],
                            "as_of_frame": m["seq"], "calibration": "uncalibrated", "question_version": 1}
    where = [{"track": t["id"], "xyxy": t["box"], "score": t["score"], "state": "visible" if t["score"] > 0 else "occluded",
              "heatmap": base64.b64encode(t["map"]).decode()} for t in m["tracks"]]
    return json.dumps({"stream": "bench", "seq": m["seq"], "t0": m["t0"], "answers": answers, "boxes": where,
                       "heatmaps": [base64.b64encode(h).decode() for h in m["maps"]]}).encode() + b"\n"


def pin(cpus):
    if cpus:
        os.sched_setaffinity(0, cpus)


def api_main(path, ports, folder, stats, cpus):
    import msgpack
    pin(cpus)
    fits = []

    async def main():
        waiting, end = [], asyncio.Event()

        async def client(reader, writer):
            slot = {"event": asyncio.Event(), "data": None}
            waiting.append(slot)
            try:
                while not end.is_set() or slot["data"] is not None:
                    await slot["event"].wait()
                    slot["event"].clear()
                    data, slot["data"] = slot["data"], None
                    if data:
                        writer.write(data)
                        await writer.drain()
            except (ConnectionError, OSError):
                pass
            writer.close()

        async def upload(reader, writer):
            t = now_ms()
            with tempfile.NamedTemporaryFile(dir=folder) as f:
                n = 0
                while block := await reader.read(1 << 20):
                    await asyncio.to_thread(f.write, block)
                    n += len(block)
                await asyncio.to_thread(lambda: (f.flush(), os.fsync(f.fileno())))
            t1 = now_ms()
            await asyncio.to_thread(fit)
            end_ms = now_ms()
            fits.append({"mib": round(n / 2**20), "upload_ms": round(t1 - t), "fit_ms": round(end_ms - t1), "start": t, "end": end_ms})
            writer.close()

        async def engine(reader, writer):
            try:
                while True:
                    size, = struct.unpack("<I", await reader.readexactly(4))
                    m = msgpack.unpackb(await reader.readexactly(size))
                    data = frame_json(m) if "answers" in m else json.dumps(m).encode() + b"\n"
                    for slot in waiting:
                        slot["data"] = data
                        slot["event"].set()
            except asyncio.IncompleteReadError:
                end.set()
                for slot in waiting:
                    slot["event"].set()
        a = await asyncio.start_server(client, HOST, 0)
        b = await asyncio.start_server(upload, HOST, 0)
        await asyncio.start_unix_server(engine, path)
        ports.put((a.sockets[0].getsockname()[1], b.sockets[0].getsockname()[1]))
        await end.wait()
        await asyncio.sleep(1)
        stats.put({"uploads": fits})
    asyncio.run(main())


def clients_main(ports, n, upload_s, upload_mib, stats, cpus):
    pin(cpus)
    frames_port, upload_port = ports
    seen = [[] for _ in range(n)]

    async def main():
        async def one(k):
            reader, writer = await asyncio.open_connection(HOST, frames_port, limit=1 << 24)
            while line := await reader.readline():
                t = now_ms()
                m = json.loads(line)
                if "seq" in m:
                    seen[k].append((m["seq"], t - m["t0"]))

        async def uploads():
            block = os.urandom(1 << 20)
            while True:
                await asyncio.sleep(upload_s)
                reader, writer = await asyncio.open_connection(HOST, upload_port)
                for _ in range(upload_mib):
                    writer.write(block)
                    await writer.drain()
                writer.write_eof()
                await reader.read()
                writer.close()
        extra = asyncio.create_task(uploads()) if upload_s else None
        await asyncio.gather(*(one(k) for k in range(n)))
        if extra:
            extra.cancel()
    asyncio.run(main())
    stats.put({"clients": seen})


class Clients:
    def __init__(self, folder, n=3, upload_s=300, upload_mib=100, cpus=None):
        """`upload_s`: the pause before each upload. `cpus`: the CPU cores of the two processes. A new process gets the cores of its parent."""
        import socket
        ctx = mp.get_context("spawn")                         # a fork of a process with a CUDA context is not safe
        self.stats, ports = ctx.Queue(), ctx.Queue()
        self.path = os.path.join(tempfile.mkdtemp(prefix="vq-bench-"), "engine.sock")
        self.socket, self.processes = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM), []
        try:
            self.start(ctx, api_main, self.path, ports, folder, self.stats, cpus)
            got = ports.get(timeout=60)
            self.start(ctx, clients_main, got, n, upload_s, upload_mib, self.stats, cpus)
            self.socket.connect(self.path)
        except BaseException:
            self.stop(0)
            raise
        time.sleep(1)

    def start(self, ctx, f, *args):
        self.processes.append(ctx.Process(target=f, args=args, daemon=True))
        self.processes[-1].start()

    def stop(self, wait_s=10):
        self.socket.close()
        for p in self.processes:
            p.join(wait_s)
            if p.is_alive():
                p.terminate()
                p.join(5)
        shutil.rmtree(os.path.dirname(self.path), ignore_errors=True)

    def send(self, data: bytes):
        self.socket.sendall(struct.pack("<I", len(data)) + data)

    def close(self):
        """Returns what the two processes counted. The part of a process that stopped or gives no result is missing."""
        self.socket.close()
        out, end = {}, time.monotonic() + 60
        while len(out) < 2 and time.monotonic() < end:
            codes = [p.exitcode for p in self.processes]      # a process sends its result before it stops
            try:
                out.update(self.stats.get(timeout=2))
            except queue.Empty:
                if any(codes) or None not in codes:
                    break
        self.stop()
        return out
