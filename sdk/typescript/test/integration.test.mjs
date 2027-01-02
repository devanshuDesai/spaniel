import assert from "node:assert/strict";
import { spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";
import { fileURLToPath } from "node:url";
import { Spaniel, SpanielError } from "@spaniel/client";
import { Spaniel as NodeClient } from "@spaniel/client/node";

const png = Buffer.from("iVBORw0KGgoAAAANSUhEUgAAAEAAAAAwCAIAAAAuKetIAAAAUUlEQVR4nO3PMQ0AIADAMODGvyZkIYKjIVkVbPPs8bWlA141oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgNaA1oDWgXeYsATQqnIMoAAAAAElFTkSuQmCC", "base64");
const base = fileURLToPath(new URL("../../..", import.meta.url));
let server, options, dir;

before(async () => {
  dir = await mkdtemp(join(tmpdir(), "spaniel-node-"));
  server = spawn(process.env.PYTHON || "python", ["tests/serve_fixture.py"], {
    cwd: base, env: { ...process.env, PYTHONPATH: join(base, "src") }, stdio: ["ignore", "pipe", "inherit"],
  });
  const port = await Promise.race([
    once(server.stdout, "data").then(([chunk]) => Number(chunk.toString().trim())),
    once(server, "exit").then(() => { throw new Error("Service exited before listening"); }),
  ]);
  options = { port, token: "fixture-token", timeoutMs: 10000 };
}, { timeout: 60000 });

after(async () => {
  if (server && server.exitCode === null) {
    const exited = once(server, "exit");
    server.kill();
    await exited;
  }
  if (dir) await rm(dir, { recursive: true });
});

for (const transport of ["http", "websocket"]) {
  test(transport + " sends, edits, returns errors, and closes", async () => {
    const client = new Spaniel(options);
    const stream = await client.connect([{ id: "red", text: "Is it red?", filter: { votes: 1 } }], { transport });
    try {
      const first = stream.send(png, { timeMs: 0 });
      await assert.rejects(stream.send(png), /Await/);
      const result = await first;
      assert.equal(result.answers.red.value, true);
      assert.equal(result.changes[0].value, true);
      await assert.rejects(stream.send(new Uint8Array([1,2,3]), { timeMs: 200 }), error => error instanceof SpanielError && error.code === "invalid_request");
      assert.equal(stream.nextSeq, 1);
      const changed = await stream.update("red", "Is it blue?");
      assert.equal(changed.changes[0].value, null);
      assert.equal(changed.version, 2);
      const second = await stream.send(new Blob([png]), { timeMs: 200 });
      assert.equal(second.answers.red.value, false);
      assert.equal(second.seq, 1);
      await assert.rejects(stream.replace([]), SpanielError);
      assert.equal(stream.version, 2);
      assert.equal((await stream.add({ id: "n", type: "count", text: "How many?" })).version, 3);
      assert.equal((await stream.remove("red")).version, 4);
      await assert.rejects(stream.remove("n"), SpanielError);
      assert.deepEqual(stream.questions.map(q => q.id), ["n"]);
      assert.equal((await stream.send(png, { timeMs: 400 })).answers.n.value, 5);
      assert.equal((await stream.disconnect()).kind, "gap");
      assert.equal((await stream.close()).kind, "end");
      await assert.rejects(stream.send(png), /closed/);
    } finally {
      await stream.close();
    }
    assert.equal((await client.health()).streams, 0);
  });
}

test("authentication and iterator cleanup", async () => {
  await assert.rejects(new Spaniel({ port: options.port }).health(), { status: 401 });
  const client = new Spaniel(options);
  for await (const r of client.watchFrames([png, png], "Red?")) {
    assert.equal(r.answers.q1.value, true);
    break;
  }
  assert.equal((await client.health()).streams, 0);
});

test("Node reads a still and a real video with FFmpeg", async () => {
  const client = new NodeClient(options);
  const still = join(dir, "gate.png");
  await writeFile(still, png);
  let frames = 0;
  for await (const packet of client.watch(still, "Red?")) {
    assert.equal(packet.answers.q1.value, true);
    frames++;
  }
  assert.equal(frames, 1);
  const file = join(dir, "gate.mp4");
  const make = spawn("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=red:s=320x180:r=5:d=1", "-bf", "0", file]);
  assert.equal((await once(make, "exit"))[0], 0);
  const times = [];
  for await (const packet of client.watch(file, "Red?", { transport: "websocket" })) {
    assert.equal(packet.answers.q1.value, true);
    times.push(packet.time_ms);
  }
  assert.deepEqual(times, [0, 200, 400, 600, 800]);
  await assert.rejects(client.watch(join(dir, "missing.mp4"), "Red?").next(), /FFmpeg/);
  assert.equal((await client.health()).streams, 0);
});

for (const transport of ["http", "websocket"]) {
  test(transport + " replays a lost frame reply without voting twice", async () => {
    const client = new Spaniel(options);
    const fetch = globalThis.fetch;
    const WebSocket = globalThis.WebSocket;
    let drop = true;
    if (transport === "http") {
      globalThis.fetch = async (url, init) => {
        const response = await fetch(url, init);
        if (drop && String(url).includes("/frames?")) {
          assert.equal((await response.json()).seq, 0);
          drop = false;
          throw new TypeError("reply lost");
        }
        return response;
      };
    } else {
      globalThis.WebSocket = class extends WebSocket {
        constructor(...args) {
          super(...args);
          this.addEventListener("message", e => {
            if (drop && JSON.parse(e.data).kind === "frame") {
              drop = false;
              e.stopImmediatePropagation();
              this.close();
            }
          });
        }
      };
    }
    try {
      const stream = await client.connect({ id: "red", text: "Is it red?", filter: { votes: 2 } }, { transport });
      try {
        const bytes = new Uint8Array(png);
        const pending = stream.send(bytes, { timeMs: 0 });
        bytes.fill(0);
        const first = await pending;
        assert.equal(drop, false);
        assert.equal(first.seq, 0);
        assert.equal(first.changes.length, 0);
        assert.equal(stream.nextSeq, 1);
        const next = await stream.send(png, { timeMs: 200 });
        assert.equal(next.seq, 1);
        assert.equal(next.changes[0].value, true);
      } finally {
        await stream.close();
      }
    } finally {
      globalThis.fetch = fetch;
      globalThis.WebSocket = WebSocket;
    }
  });
}

test("cleanup preserves the frame error after a stream has been retired", async () => {
  const client = new NodeClient(options);
  const still = join(dir, "cleanup.png");
  await writeFile(still, png);
  let releases = 0;
  client.connect = async () => ({
    frameRate: 5, nextSeq: 0,
    async send() { throw new SpanielError({ code: "engine_error", message: "processing failed" }, 500); },
    async close() { releases++; throw new SpanielError({ code: "stream_not_found", message: "gone" }, 404); },
  });
  for (const iterator of [client.watchFrames([png], "Red?"), client.watch(still, "Red?")]) {
    await assert.rejects(iterator.next(), { code: "engine_error", status: 500 });
  }
  assert.equal(releases, 2);
});
