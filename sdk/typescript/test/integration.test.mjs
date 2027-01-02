import assert from "node:assert/strict";
import { execFileSync, spawn } from "node:child_process";
import { once } from "node:events";
import { mkdtemp, rm, writeFile } from "node:fs/promises";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { after, before, test } from "node:test";
import { setTimeout as delay } from "node:timers/promises";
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

test("latest keeps one waiting frame, reports skipped samples and breaks comparisons", async t => {
  const source = join(dir, "live.mp4");
  const make = spawn("ffmpeg", ["-v", "error", "-f", "lavfi", "-i", "color=red:s=320x180:r=5:d=2", "-bf", "0", source]);
  assert.equal((await once(make, "exit"))[0], 0);
  const client = new NodeClient(options);
  const { fetch } = globalThis;
  t.after(() => { globalThis.fetch = fetch; });
  const gaps = [];
  globalThis.fetch = async (url, init) => {
    const response = await fetch(url, init);
    if (String(url).includes("/frames?")) {
      gaps.push(new URL(url).searchParams.get("gap") === "true");
      if (gaps.length === 1) await delay(1100); // slow first inference
    }
    return response;
  };
  const packets = [];
  const q = { type: "moment", id: "move", text: "Red changed" };
  for await (const packet of client.watch(source, q, { sampling: "latest" })) packets.push(packet);
  assert.equal(packets[0].time_ms, 0);
  assert.ok(packets.length >= 2 && packets.length < 10);
  assert.equal(packets.reduce((n, r) => n + r.dropped + 1, 0), 10);
  assert.deepEqual(gaps, packets.map(r => r.dropped > 0));
  for (const [i, r] of packets.entries()) {
    assert.equal(r.seq, i);
    if (i) assert.ok(r.time_ms > packets[i - 1].time_ms);
    if (r.dropped) assert.equal(r.answers.move.evidence, undefined);
  }
  assert.equal((await client.health()).streams, 0);

  const abort = new AbortController();
  const live = client.watch(source, q, { sampling: "latest", signal: abort.signal });
  assert.equal((await live.next()).value.seq, 0);
  abort.abort();
  await assert.rejects(live.next(), { name: "AbortError" });
  for await (const _packet of client.watch(source, q, { sampling: "latest" })) break;
  await assert.rejects(client.watch(join(dir, "missing.mp4"), q, { sampling: "latest" }).next(), /FFmpeg/);
  assert.equal((await client.health()).streams, 0);
});

test("latest drains buffered stdin and catches up to the live edge", async () => {
  // One fragment per sample. Deliver seven seconds at once, then one at camera speed.
  const mp4 = execFileSync("ffmpeg", [
    "-v", "error", "-f", "lavfi", "-i", "color=red:s=320x180:r=5:d=6",
    "-f", "lavfi", "-i", "color=blue:s=320x180:r=5:d=2",
    "-filter_complex", "concat=n=2", "-g", "1", "-bf", "0",
    "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "-",
  ]);
  const offsets = [];
  for (let i = mp4.indexOf("moof"); i !== -1; i = mp4.indexOf("moof", i + 4)) offsets.push(i - 4);
  assert.equal(offsets.length, 40);
  const script = [
    'import { Spaniel } from "@spaniel/client/node";',
    'const client = new Spaniel(JSON.parse(process.argv[1]));',
    'const samples = [];',
    'for await (const p of client.watch("-", "Red?", {sampling: "latest"})) {',
    '  samples.push([p.time_ms, p.dropped, p.answers.q1.value]);',
    '  if (samples.length === 1) await new Promise(resolve => setTimeout(resolve, 300));',
    '}',
    'console.log(JSON.stringify(samples));',
  ].join("\n");
  const child = spawn(process.execPath, ["--input-type=module", "-e", script, JSON.stringify(options)],
    { stdio: ["pipe", "pipe", "inherit"] });
  const done = once(child, "close");
  let output = "";
  child.stdout.on("data", data => { output += data; });
  child.stdin.write(mp4.subarray(0, offsets[35]));
  for (let i = 35; i < 40; i++) {
    await delay(200);
    child.stdin.write(mp4.subarray(offsets[i], offsets[i + 1]));
  }
  child.stdin.end();
  assert.equal((await done)[0], 0);
  const samples = JSON.parse(output);
  assert.equal(samples[0][2], true);
  assert.equal(samples.at(-1)[2], false);
  assert.equal(samples.reduce((count, [, dropped]) => count + dropped + 1, 0), 40);
  assert.ok(samples.at(-1)[0] < 5000 && samples.length < 30, output);
  assert.equal((await new Spaniel(options).health()).streams, 0);
});

// Let the real server finish the operation, then lose its reply at the caller.
function loseReply(t, transport, kind) {
  const { fetch, WebSocket } = globalThis;
  let lost;
  t.after(() => {
    globalThis.fetch = fetch;
    globalThis.WebSocket = WebSocket;
  });
  if (transport === "http") {
    globalThis.fetch = async (url, init) => {
      const response = await fetch(url, init);
      if (!lost && (kind === "frame" ? String(url).includes("/frames?") : init.method === "PUT")) {
        lost = await response.json();
        throw new TypeError("reply lost");
      }
      return response;
    };
  } else {
    globalThis.WebSocket = class extends WebSocket {
      constructor(...args) {
        super(...args);
        this.addEventListener("message", e => {
          if (!lost && JSON.parse(e.data).kind === kind) {
            lost = JSON.parse(e.data);
            e.stopImmediatePropagation();
            this.close();
          }
        });
      }
    };
  }
  return () => lost;
}

for (const transport of ["http", "websocket"]) {
  test(transport + " replays a lost frame reply without voting twice", async t => {
    const lost = loseReply(t, transport, "frame");
    const stream = await new Spaniel(options).connect({ id: "red", text: "Is it red?", filter: { votes: 2 } }, { transport });
    try {
      const bytes = new Uint8Array(png);
      const pending = stream.send(bytes, { timeMs: 0 });
      bytes.fill(0);
      const first = await pending;
      assert.deepEqual(first, lost());
      assert.equal(first.seq, 0);
      assert.equal(first.changes.length, 0);
      assert.equal(stream.nextSeq, 1);
      const next = await stream.send(png, { timeMs: 200 });
      assert.equal(next.seq, 1);
      assert.equal(next.changes[0].value, true);
    } finally {
      await stream.close();
    }
  });

  test(transport + " explicitly refreshes a lost edit and preserves unchanged votes", async t => {
    const lost = loseReply(t, transport, "update");
    const stream = await new Spaniel(options).connect("Is it red?", { transport });
    try {
      await stream.send(png, { timeMs: 0 });
      await assert.rejects(stream.add({ id: "blue", text: "Is it blue?" }));
      assert.equal(lost().version, 2);
      assert.equal(stream.version, 1);
      await assert.rejects(stream.send(png, { timeMs: 200 }), { code: "version_conflict" });
      await assert.rejects(stream.disconnect(), { code: "version_conflict" });
      await stream.refresh();
      assert.equal(stream.version, 2);
      assert.equal(stream.questions[1].text, "Is it blue?");
      assert.equal(stream.nextSeq, 1);
      const next = await stream.send(png, { timeMs: 200 });
      assert.equal(next.answers.blue.value, false);
      assert.equal((await stream.send(png, { timeMs: 400 })).changes[0].id, "q1");
    } finally {
      await stream.close();
    }
    await assert.rejects(stream.refresh(), /closed/);
  });

  for (const action of ["refresh", "disconnect", "replace"]) {
    test(transport + " recovers the next sequence via " + action, async t => {
      const lost = loseReply(t, transport, "frame");
      const stream = await new Spaniel({ ...options, frameRetries: 0 }).connect("Red?", { transport });
      try {
        await assert.rejects(stream.send(png, { timeMs: 0 }));
        assert.equal(lost().seq, 0);
        assert.equal(stream.nextSeq, 0);
        await assert.rejects(stream.send(png, { timeMs: 200 }), { code: "sequence_conflict" });
        if (action === "replace") await stream.replace("Blue?");
        else await stream[action]();
        assert.equal(stream.nextSeq, 1);
        assert.equal((await stream.send(png, { timeMs: 200 })).seq, 1);
      } finally {
        await stream.close();
      }
    });
  }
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
