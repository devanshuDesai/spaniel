# Spaniel for TypeScript

[Playground](../../examples/studio/README.md) · [HTTP and WebSocket guide](../../docs/api.md) · [Python](../../docs/python.md)

Ask a live question from Node or a browser. The client sends sampled images to `127.0.0.1`. The engine, models and footage stay on your machine. The package has no runtime dependencies.

## Set up

Follow the [engine installation](../../docs/install.md) and [start the local service](../../docs/api.md#send-your-first-frame). Then use Node 22.4+ and npm from the repo root in a second terminal.

```bash
cd sdk/typescript
npm ci
npm run build
```

The package is built from this checkout. To use it in another project, run `npm install /absolute/path/to/spaniel/sdk/typescript` in that project after building. There’s no registry publish step.

## Watch a video in Node

Save this as `watch.mjs` in `sdk/typescript` and run `node watch.mjs`. FFmpeg must be on your PATH.

```js
import { Spaniel } from "@spaniel/client/node";

const client = new Spaniel({ token: process.env.SPANIEL_TOKEN });
for await (const result of client.watch("../../docs/media/warehouse.mp4", [
  { id: "crew", type: "count", text: "How many workers are visible?" },
  { id: "tape", type: "moment", text: "A worker crossed the tape" }
])) {
  for (const change of result.changes) {
    console.log(change.time_ms, change.id, change.value);
  }
}
```

`watch(source, questions, { transport, signal })` reads a local video, FFmpeg address, `"-"` for stdin or a JPEG/PNG file. Video timestamps start at zero and advance at the server’s configured sample rate. For exact camera timestamps, use `send`. Breaking the loop closes the stream and decoder. An `AbortSignal` can interrupt the local decoder. Process errors omit the source address.

## Supply frames and edit in place

```js
import { readFile } from "node:fs/promises";
import { Spaniel } from "@spaniel/client";

const client = new Spaniel({ port: 8765, token: process.env.SPANIEL_TOKEN });
const stream = await client.connect(
  { id: "crew", type: "count", text: "How many workers are visible?" },
  { transport: "websocket" }
);
try {
  for (let n = 1; n <= 3; n++) {
    const image = await readFile("../../out/worker-0" + n + ".jpg");
    const packet = await stream.send(image, { timeMs: 5600 + (n - 1) * 200 });
    console.log(packet.answers.crew.value);
  }
  const update = await stream.update("crew", "How many workers are wearing vests?");
  console.log(update.version, update.changes);
} finally {
  const end = await stream.close();
  console.log(end.changes);
}
```

Create the sample JPEGs using the [FFmpeg example](../../docs/python.md#bring-your-own-frames). `transport` defaults to `"http"`. `"websocket"` uses a persistent connection. The client sends sequence numbers and versions on both. Await each call before the next one. A missing frame response triggers up to two retries. After a WebSocket disconnect each retry attempts to reattach to the same stream. Version and sequence conflicts are explicit errors. Edits are never automatically replayed.

| Call | Behavior |
| --- | --- |
| `new Spaniel({ port, token, timeoutMs, frameRetries })` | Optional port, bearer token, request timeout and 0–8 frame retries. Defaults to loopback port 8765, 120 seconds and two retries. |
| `client.health()` | Read capacity and nominal FPS. |
| `client.connect(questions, options)` | Pass a string for `q1`, one question, or an array of [questions](../../docs/api.md#questions). |
| `client.watchFrames(images, questions, options)` | Consume an iterable or async iterable of encoded images using arrival time. |
| `stream.send(image, { timeMs, gap })` | Analyze a JPEG or PNG `Blob` or `Uint8Array`. Times are optional and must increase if provided. |
| `stream.update(id, text)` | Edit just the wording of one signal. |
| `stream.add(question)` and `stream.remove(id)` | Add or retire one signal. Keep 1–8 questions active. |
| `stream.replace(questions)` | Change types, options, thresholds or the whole set. |
| `stream.disconnect()` | Clear votes and temporal evidence after a source interruption. |
| `stream.close()` | Finish and retrieve unresolved results. Subsequent closes return the same result. |

Read `result.answers[id]` for raw measurements, `result.changes` for transitions, pulses and locations. An answer can be `null`. Narrow by `answer.type` before using `answer.value`. `SpanielError` carries `code` and `problem`. HTTP responses also have `status`. See the [result format](../../docs/api.md#results).

## Browser

Use the `@spaniel/client` entry point with a bundler or import `dist/index.js` as an ES module. Keep `dist/types.js` and `dist/socket.js` beside it. Start the service with the exact origin of the browser app allowed. Keep private tokens out of bundled code. The [local playground](../../examples/studio/README.md) is a working example with video seeking, live edits, heatmap rendering and JSONL export.

## Verify

Run `npm test` in this directory with FFmpeg on PATH and the Python environment for `.[engine,server]` active. The tests start a temporary loopback service with a scripted engine. No weights or API credentials are needed.
