# Spaniel local API

[Python](python.md) · [TypeScript](../sdk/typescript/README.md) · [Go, Rust, Java and C++](../sdk/README.md) · [Browser playground](../examples/studio/README.md) · [OpenAPI 3.1](openapi.yaml) · [CLI](reference.md)

Load the models once, then send images from several programs. Each stream gets its own questions, votes, event comparisons and clock. Change a question without closing the stream. A single engine processes the requests in turn.

Use `spaniel watch` or [Python](python.md) to open files, URLs, cameras and stdin directly. The service accepts JPEG and PNG bytes only. The caller chooses which frames to send. It never asks the server to open a file or fetch a URL.

## Send your first frame

Complete the [Linux and model installation](install.md) first. From the checkout, activate the virtual environment and start the optional server.

```bash
source .venv/bin/activate
python -m pip install -e ".[engine,server]"
spaniel models --check
spaniel serve --mode none
```

Keep that terminal open. In a second terminal at the repo root, run this example with Bash, FFmpeg, curl and jq. It samples three frames from the included warehouse clip.

```bash
set -euo pipefail
base=http://127.0.0.1:8765
curl -fsS "$base/health" | jq
id=$(curl -fsS "$base/v1/streams" -H 'Content-Type: application/json' \
  -d '{"questions":[{"id":"crew","type":"count","text":"How many workers are visible?"}]}' |
  jq -er .id)
stream="$base/v1/streams/$id"
for i in 0 1 2; do
  t=$((5200 + i * 200))
  ffmpeg -v error -ss "${t}ms" -i docs/media/warehouse.mp4 \
    -frames:v 1 -c:v mjpeg -f image2pipe - |
    curl -fsS -H 'Content-Type: image/jpeg' --data-binary @- \
      "$stream/frames?seq=$i&time_ms=$t" |
    jq '{seq, count: .answers.crew.value, changes}'
done
curl -fsS -X DELETE "$stream" | jq
```

The first count is a raw reading. The median can appear in `changes` once three samples arrive. A single still image can be useful even without enough votes. Read `answers` for that case.

### Local access

- The server listens on `127.0.0.1:8765`. Other processes on the same computer can reach it. Use it on a trusted host. Keep the port off the public network.
- To require authentication, set `SPANIEL_TOKEN` in the environment before starting the server. Send `Authorization: Bearer <token>` on every request, including health checks. Keep tokens out of URLs and saved logs. The shell example assumes the default unauthenticated service.
- Browser requests are blocked unless you pass an exact origin, for example `--origin http://127.0.0.1:5173`. Allow only an app you trust to submit frames. An origin rule does not authenticate other local processes.
- The service writes no recordings. Questions, model buffers and the latest result can stay in memory. For durable answer history and picture search, use the [in-process Python SDK](python.md#record-and-query) or `watch --memory`.

## HTTP lifecycle

Paths below follow `/v1/streams`. Use `Content-Type: application/json` for question bodies. The default budget is eight open streams, configurable with `--max-streams`. Check capacity with `GET /health`. Model warmup can make the first create request slow.

| Request | Body or query | Successful reply |
| --- | --- | --- |
| `POST /v1/streams` | `{"questions":[…]}` | `201` with `id`, `ws_path`, `questions`, `version`, `next_seq`, `frame_rate` and `idle_seconds` |
| `GET /v1/streams/{id}` | None | Current configuration and next frame number |
| `POST /v1/streams/{id}/frames` | JPEG or PNG body, optional `seq`, `time_ms`, `version` and `gap` query parameters | A frame result |
| `PUT /v1/streams/{id}/questions` | Entire `questions` array in an object, optional `version` | An update result with any retired answers |
| `POST /v1/streams/{id}/gap` | Optional `version` query parameter | A gap result that clears votes, known values and partial comparisons |
| `DELETE /v1/streams/{id}` | None | An end result, including unresolved before/after verdicts |

Wait for a response before sending the next request on that stream. Another active writer gets `409 busy`. A stream expires after `--idle-seconds` of inactivity, 60 seconds by default. Reading metadata does not keep it alive. Explicitly close the stream to collect the final verdict.

### Clocks and retries

- Sample at `frame_rate`, 5 FPS by default. With recorded media pass the capture time in milliseconds, such as `0, 200, 400`. It must strictly increase. Omit `time_ms` on every frame to use the server clock. Choose one clock per stream.
- `seq` counts **processed frames**, starting at zero. Omit it to use the next number. Send it explicitly for safe retries. If a response is lost, resend the same sequence, image bytes, timestamp and gap flag. The server caches the most recent response until the next frame, changed configuration or reset. A retry never casts a second vote.
- The Python HTTP and TypeScript clients automatically retry a frame up to twice after a transport failure. Configure `frame_retries` in Python or `frameRetries` in TypeScript from 0 to 8. They retain one in-flight frame, back off from 100 ms to one second and never replay an edit or create a replacement stream automatically.
- A missed sample can hide an event. Use `gap=true` on the next frame to clear partial comparisons. A delay greater than 2.5 sample periods does this automatically. To invalidate stable answers and restart before/after questions as well, post to `/gap`. A reset retains the clock, prompt version and frame counter.
- Gaps, blank frames and reconnects preserve a moment’s cooldown. Two consecutive negative comparisons make it ready to fire again. A break or an uncertain comparison interrupts a run of one negative but leaves a completed pair intact.
- Pass the current `version` to reject stale frames, edits and resets. A change increments the version, leaving unchanged questions intact. A rejected edit keeps the previous set.

**When a reply goes missing**, first decide whether you need the original result.

1. For a frame, retry the identical call to recover the cached result. Do this before editing, resetting or advancing the sequence.
2. For an edit, read `GET /v1/streams/{id}` or send `{"op":"refresh"}` over the attached WebSocket. Compare the returned `questions` with the intended change before deciding whether to edit again.
3. To move on, adopt `questions`, `version` and `next_seq` together. In the Python and TypeScript clients, call `stream.refresh()`. If `next_seq` advanced, the server accepted a frame. Move the capture clock forward too. Refresh preserves server-side history but skips any unacknowledged result, including its changes.

Closing releases the stream immediately. If the final reply is lost and another close returns `404`, the end result is unavailable. Treat any unresolved before/after question as unknown.

## Questions

The service, [Python objects](python.md) and CLI `--questions-file` share the same fields. A CLI JSON file contains the array itself. See [a working six-question set](../examples/questions.json).

```json
{
  "questions": [
    {"id":"start","text":"Did the car move before the lights went out?"},
    {"id":"lights","type":"count","text":"How many red lights are on?","filter":{"votes":2,"hold_ms":0}},
    {"id":"motion","type":"moment","text":"The car started moving","cooldown_ms":1500},
    {"id":"track","type":"choice","text":"Track surface?","options":["dry","wet","cannot tell"]},
    {"id":"car","type":"boxes","text":"race car","threshold":0.35},
    {"id":"lamp","type":"points","text":"red starting light","heatmap":true}
  ]
}
```

| Type | Raw `value` | What appears in `changes` |
| --- | --- | --- |
| `yes_no`, the default | Boolean | A stable value after voting |
| `yes_no` with a [before/after question](guide.md#ask-which-happened-first) | Verdict when both events are confirmed | One verdict, or an unknown with evidence when the order is unclear |
| `count` | Integer 0–9, with 9 meaning nine or more | Lower median of valid votes |
| `choice` | One string from `options` | A majority choice. The literal label `cannot tell` casts no vote. |
| `moment` | Boolean comparing two samples, or `null` while collecting evidence | A `true` pulse on the first positive pair. Two consecutive negative pairs and the cooldown are needed before another pulse. |
| `boxes` or `points` | An array of locations | Locations for every sample |

Use one to eight unique IDs. Each takes 1–64 ASCII letters, digits, underscores, dots or dashes and starts with a letter, digit or underscore. `text` is required. Keep prompts within the [token limits](reference.md#watch-and-pipe). Use 2–16 distinct choice labels.

Optional `filter` fields are `votes`, `window_ms`, `hold_ms` and `ttl_ms`. `threshold` is a top-level question field. The [tuning table](reference.md#tune-the-signal) gives the defaults and ranges. A multi-vote filter needs a TTL longer than one sample period. Before/after questions use fixed rules. Changing any option on a question resets its state even if the words stay the same.

## Results

This example shows an illustrative first reading of zero. No stable change has fired.

```json
{
  "kind":"frame", "seq":0, "time_ms":5200, "version":1, "dropped":0, "latency_ms":42.1,
  "answers":{"crew":{
    "id":"crew","question":"How many workers are visible?","type":"count",
    "value":0,"time_ms":5200,"confidence":0.91
  }},
  "changes":[]
}
```

Use `answers[id]` to read each measurement and `changes` to update application state. A value of `null` is unknown. Zero, `false` and `[]` are valid readings. `confidence` describes a raw model reading and can be `null`. A vote that triggers a median or majority can disagree with the final answer. [What the score means](guide.md#read-a-change)

`kind` is `frame`, `gap`, `update` or `end`. CLI and Python camera readers can also emit `tick` on expiry when a camera stalls. Non-frame packets carry the next sequence number and empty `answers`. `latency_ms` measures the local frame step including inference and result processing. It excludes image decoding, waiting for the service worker, delivery and the time to collect votes. `dropped` counts skipped source frames when a reader can detect them. It is zero for manually submitted images.

A changed or removed signal can emit `value: null` with its **old wording** and a `reason` such as `config_changed` or `retired`. Moment evidence contains `window_ms: [earlier, later]`. Order evidence records `left_ms`, `right_ms`, `relation` and a reason. Raw readings also include `pair_votes` when a comparison ran. Both events can fall inside one uncertainty interval. An overlapping result stays unknown.

### Locations

- `boxes` uses open-vocabulary detections with `x0,y0` at the top left and `x1,y1` at the bottom right. Each has a `score`.
- `points` reports local peaks in the phrase map as `x,y,score`. A point estimates where a phrase is strongest. It has no anatomical meaning or cross-frame identity.
- Coordinates run from 0 to 1 across the original visible image, starting at the top left. Multiply x by the image width and y by the height. Black padding added by Spaniel is excluded.
- Set `heatmap: true` on either spatial type for `{w,h,cells}`. Base64-decode `cells` into `w × h` unsigned bytes in row-major order. Divide by 255 for a relative phrase score. The full 16:9 grid is 32 × 18. The cropped grid varies with aspect ratio. The heatmap and detector use different models, so their scores need not agree.

## WebSocket

Create the stream over HTTP, then open `ws://127.0.0.1:8765` plus the returned `ws_path`. Only one socket can attach. Detach before resuming HTTP operations. The first message has `kind: "ready"` and the stream metadata, including `next_seq`.

Use the same bearer header for the upgrade. Browsers can offer `["spaniel.v1", "stream." + created.ws_ticket]` as subprotocols instead. An authenticated create returns that stream-scoped ticket once. The selected protocol is `spaniel.v1`. Keep the ticket private.

Send a complete JPEG or PNG in a binary message to use the server clock and sequence numbers. For replay or supplied timestamps, send a JSON text message with `op: "frame"`, base64 `data` and optional `seq`, `time_ms`, `gap` and `version`. Wait for the result before the next message. Use `op: "questions"` with `questions` and optional `version` to edit, `op: "gap"` to reset and `op: "end"` to receive the final result and close.

A disconnected socket leaves the session available until the idle timeout. Reattach to the same path, check `next_seq` and retry the most recent unacknowledged frame with its original sequence. On an open socket, `{"op":"refresh"}` returns a fresh `ready` message without modifying the stream. A service restart releases all streams.

## Limits and errors

Errors have `{"error":{"code":"…","message":"…"}}` on both transports. Sequence and version conflicts include `next_seq` or `version`. Frames must fit in 4 MiB encoded, 16,777,216 decoded pixels and 16,384 pixels per side. Use a single still image per message. Spaniel reads the primary view of a multi-picture JPEG (MPO) and rejects animated PNGs. Keep HTTP question bodies under 128 KiB.

| HTTP | Action |
| --- | --- |
| 400 or 415 | Check the image, media type, question schema and timestamps. A rejected frame does not consume a sequence. |
| 401 or 403 | Check bearer authentication, loopback host and browser origin. |
| 404 | Start a new stream if the old one expired. |
| 409 | Wait for the active writer or reconcile the sequence and prompt version. |
| 413 | Resize the image or reduce the request body. |
| 429 | Release a stream or wait for a slot. |
| 500 | Processing stopped. Check the local engine before opening another stream. |
