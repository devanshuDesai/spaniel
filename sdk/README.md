# Connect an application

Use the interface that matches where you already have video. The clients in this checkout all support live prompt edits, all six [question types](../docs/api.md#questions) and before/after verdicts.

| Application | Start here | Input |
| --- | --- | --- |
| Shell pipelines | [CLI](../docs/pipes.md) | Files, camera URLs, stdin |
| Python or asyncio | [Python SDK](../docs/python.md) | Video or raw images in process, JPEG/PNG over HTTP |
| Node and browser | [TypeScript SDK](typescript/README.md) | JPEG/PNG over HTTP or WebSocket, plus Node video decoding with FFmpeg |
| Go, Rust, Java or C++ | [Frame clients below](#try-an-edit-on-six-frames) | JPEG/PNG over HTTP |
| Other languages | [OpenAPI 3.1](../docs/openapi.yaml) and [protocol](../docs/api.md) | JPEG/PNG over HTTP or WebSocket |

## Try an edit on six frames

Start the [local service](../docs/api.md#send-your-first-frame) at 5 FPS. Open another terminal at the repository root. Extract six frames from the warehouse clip.

```bash
mkdir -p out
ffmpeg -v error -y -ss 5.6 -i docs/media/warehouse.mp4 -vf fps=5 \
  -frames:v 6 out/worker-%02d.jpg
```

Pick one client below. Each program sends those images in order, using capture times relative to the start of the sample. The first three frames ask **How many workers are visible?** The next three ask **How many workers are wearing orange vests?** Watch the same `crew` ID change from version 1 to 2. If a count was confirmed, the update clears it before counting votes for the new question.

Inspect the JSON Lines directly or add this filter to the end of the command that runs your client.

```bash
# Example with Go and jq
out/measure-go out/worker-0{1..6}.jpg |
  jq -c '{kind, version, seq, count: .answers.crew.value, changes}'
```

The examples read `SPANIEL_PORT` (default `8765`) and `SPANIEL_TOKEN`. If the server requires a token, set the same variable in the client environment. The clients use loopback directly and do not follow redirects. Each client builds from source here. No separate Spaniel registry package is needed.

### Go

Go 1.22+ and the standard library. [Client](go/spaniel.go) · [Example](go/cmd/measure/main.go)

```bash
(cd sdk/go && go build -o ../../out/measure-go ./cmd/measure)
out/measure-go out/worker-0{1..6}.jpg
```

Use `spaniel.New(port, token).Connect(ctx, questions)`. Results have typed fields. `result.Answers["crew"].Value` is a `json.RawMessage`. Decode a nullable count into `*int` with `json.Unmarshal` so zero and unknown stay distinct. Handle `*spaniel.APIError` with `errors.As`. Close with `stream.Close(ctx)`.

### Rust

Use a current stable Rust toolchain and Cargo. [Client](rust/src/lib.rs) · [Example](rust/examples/measure.rs)

```bash
cargo build --locked --manifest-path sdk/rust/Cargo.toml --example measure
sdk/rust/target/debug/examples/measure out/worker-0{1..6}.jpg
```

Use `spaniel_client::Stream::open(port, token, &questions)`. Questions and responses use `serde_json::Value`. Read `result["answers"]["crew"]["value"].as_u64()`. Downcast service errors to `spaniel_client::ApiError`. Call `stream.close()` even when frame processing fails.

### Java

Use a JDK 17+ and Gson. The example uses the Ubuntu package path. [Client](java/Spaniel.java) · [Example](java/Measure.java)

```bash
sudo apt install default-jdk libgoogle-gson-java
javac --release 17 -cp /usr/share/java/gson.jar -d out sdk/java/*.java
java -cp out:/usr/share/java/gson.jar Measure out/worker-0{1..6}.jpg
```

Use `new Spaniel(port, token, questions)` inside try-with-resources. Questions use `JsonArray` and results use `JsonObject`. Check `isJsonNull()` before reading the integer. Catch `Spaniel.ApiError` for a server refusal. Use `stream.finish()` if you need the final result before leaving the block.

### C++

Use C++17 with libcurl and nlohmann/json. [Header](cpp/spaniel.hpp) · [Example](cpp/measure.cpp)

```bash
sudo apt install g++ pkg-config libcurl4-openssl-dev nlohmann-json3-dev
g++ -std=c++17 sdk/cpp/measure.cpp -o out/measure-cpp $(pkg-config --cflags --libs libcurl)
out/measure-cpp out/worker-0{1..6}.jpg
```

Initialize libcurl before constructing `spaniel::stream camera(questions, port, token)`. Results are `nlohmann::json`. Read `result.at("answers").at("crew").at("value")` and test `is_null()`. Catch `spaniel::api_error` for HTTP errors. Call `camera.close()` before cleaning up libcurl.

## Frame client contract

- Use a single writer per stream. Wait for each reply. The clients submit sequence and version numbers. If a frame reply is lost, resend the **same bytes, time and gap flag** before changing anything else.
- `send` accepts one JPEG or PNG, an optional timestamp in milliseconds and a gap flag. For a camera, omit timestamps consistently to use arrival time. For files, supply strictly increasing capture times. Sample at the configured rate.
- `replace` submits the whole question list. Unchanged IDs with identical settings retain their history. `disconnect` clears votes and partial comparisons while preserving the stream clock and moment cooldowns. Go exports these methods with capital initials.
- After a lost edit reply, call `stream.refresh()` or `stream.Refresh(ctx)` in Go. This returns the active questions, version and next sequence, and updates the client’s counters. Check whether your edit landed before retrying. A refresh skips results for frames the server has processed. To recover a frame reply, retry that exact frame first. [Recovery guide](../docs/api.md#clocks-and-retries)
- Read `answers` for raw measurements, `changes` for confirmed events. Closing the stream collects pending order verdicts. See [the result format](../docs/api.md#results) and [limits and errors](../docs/api.md#limits-and-errors).

These four clients handle image requests. Your application owns capture, sampling and retry decisions. Use the [Python reader](../docs/python.md) or [CLI](../docs/reference.md) for automatic camera retries.

## Check the clients without models

Install the [development dependencies](../CONTRIBUTING.md#set-up) and activate the virtual environment. Create `out` and build the four programs above. Skip the service, FFmpeg extraction and sample invocations. The test starts a temporary loopback server with scripted inference, generates both JPEG and PNG files and checks authorization, failed requests, edits, readings and cleanup.

```bash
python tests/native_smoke.py out/measure-go sdk/rust/target/debug/examples/measure \
  "java -cp out:/usr/share/java/gson.jar Measure" out/measure-cpp
```

To check recovery, use the commands below with the same build and a Java 17+ JDK. Each client loses five replies after the service processes its requests. The fixture checks for duplicate votes, stale prompts and leaked streams.

```bash
javac --release 17 -cp out:/usr/share/java/gson.jar -d out tests/native/Recovery.java
g++ -std=c++17 -I sdk/cpp tests/native/recovery.cpp -o out/recover-cpp $(pkg-config --cflags --libs libcurl)
python tests/native_smoke.py out/measure-go sdk/rust/target/debug/examples/measure \
  "java -cp out:/usr/share/java/gson.jar Measure" out/measure-cpp --recovery \
  "go -C sdk/go test -count=1 -run TestRecovery ." \
  "cargo test --locked --manifest-path sdk/rust/Cargo.toml --test recovery -- --ignored" \
  "java -ea -cp out:/usr/share/java/gson.jar Recovery" out/recover-cpp
```
