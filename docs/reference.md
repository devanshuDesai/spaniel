# Spaniel command reference

[Install from scratch](install.md) · [Camera and livestream recipes](pipes.md) · [How answers settle](guide.md#read-a-change) · [Settings](#settings-file)

| I want to… | Command | Output |
| --- | --- | --- |
| See downloads and sizes | `spaniel models --list` | Model inventory |
| Watch a file, URL or stdin | `spaniel watch VIDEO -q "Is the door open?"` | JSON Lines by default |
| Check one photo | `spaniel watch frame.jpg --count "How many workers?"` | One reading when the model can answer |
| Feed a shell script | `spaniel pipe --output=int "How many people are waiting?"` | One digit per stable change |
| Inspect each sample | `spaniel watch VIDEO --raw --boxes "[van] delivery van"` | One JSON packet per processed frame |
| Share one model set | `spaniel serve --mode none` | [Local HTTP and WebSocket](api.md) |
| Read answers already recorded | `spaniel history MEMORY --last 1h` | JSON Lines of intervals |
| Ask a new question later | `spaniel ask MEMORY "Is a white truck visible?"` | One JSON object |

`-h` or `--help` works at the top level and after each command. `VIDEO` is a local path, a direct media URL such as RTSP or HLS, or `-` for video bytes on stdin. `MEMORY` is the directory selected with `--memory`. A `watch` process reads one stream. Use separate memory directories for different cameras.

## Watch and pipe

A local `.jpg`, `.jpeg` or `.png` file supplies a single sample. The CLI and Python reader use one vote for a photo unless you set a filter. The usual score thresholds and [image limits](api.md#limits-and-errors) apply. Use `--raw` to inspect uncertain answers. A photo cannot trigger a moment or establish the order of two events.

```bash
spaniel watch docs/media/warehouse.mp4 --mode none \
  --count "How many workers are visible?" \
  -q "Are both workers right of the tape?" \
  --choice "What color are their vests? orange, yellow, no vest, cannot tell"
```

| Question option | Answer | Limits |
| --- | --- | --- |
| `-q` or `--question` | `"yes"` or `"no"` | A visible condition or a [two-event before/after question](guide.md#ask-which-happened-first) |
| `--count` | `"0"` through `"9"` | `"9"` means nine or more |
| `--choice` | Selected option text | End the question with `?` and supply 2–16 comma-separated options. The exact option `cannot tell` casts no vote. |
| `--moment` | A `"yes"` pulse when an event occurs | Compare samples three frames apart. Use a change such as `"A box fell off the belt"`. |
| `--boxes` | Array of `{x0,y0,x1,y1,score}` | Short noun phrase such as `"forklift"`. Runs a detector on every sampled frame. |
| `--points` | Array of `{x,y,score}` | Local peaks on a coarse phrase map. Useful for approximate locations. |
| `--questions-file` | A mixture of the above | Use instead of question flags. Reloads on save. |

Repeat flags to combine measurements. Use a unique `[id]` before the text to track a signal across edits. An unnamed CLI question uses its text as its key. IDs take 1–64 ASCII letters, digits, underscores, dots and dashes, starting with a letter, digit or underscore.

Use up to eight questions per stream. The frame model accepts 64 tokens per row including formatting, 512 total. Each generated before/after or moment comparison prompt also has to fit 64 tokens. Keep spatial prompts short. The detector fits a combined 32-token task. At most four distinct phrases can use points or heatmaps together.

A text question file contains a type and question per line. Blank lines are ignored. Unchanged questions retain their votes when you save. A rejected edit keeps the previous set active and logs a diagnostic to stderr.

```text
yes [stopped] Has the belt stopped?
count [load] How many boxes are on the belt?
choice [lane] Which side is blocked? left, right, both, neither
yes [order] Did the box fall before the belt stopped?
moment [spill] A box fell off the belt
boxes [parcel] cardboard box
points [label] shipping label
```

For per-question settings, give `--questions-file` a [JSON array](../examples/questions.json). It uses the same [question schema](api.md#questions) as the service. Set filters, thresholds, cooldowns and heatmaps inside that file. The flags below apply to prompts on the command line or in a text file.

### Tune the signal

```bash
spaniel watch docs/media/warehouse.mp4 --mode none \
  --count "[crew] How many workers are visible?" --votes 2 --hold-ms 500 --ttl-ms 1500

spaniel watch docs/media/conveyor.mp4 --mode none --raw \
  --moment "[crossing] A pineapple crossed the center of the frame" \
  --boxes "[fruit] pineapple" --heatmap
```

| Option | Default | Behavior |
| --- | --- | --- |
| `--votes` | `3` | Minimum matching votes for a yes/no or choice, or samples for the count median. Range 1–1,000. |
| `--window-ms` | Five sampling periods, expanded for more votes | Rolling vote window, 1–60,000 ms. At 5 FPS, three samples span 400 ms, so use more than 400 ms. |
| `--hold-ms` | `1000` | Minimum time before switching known values. Set to 0 for immediate transitions once votes agree. Maximum one day. |
| `--ttl-ms` | `2000` | Time without a valid vote before the answer becomes unknown. From 1 ms to one day. Must exceed one sample period when several votes are needed. |
| `--threshold` | Depends on question | Minimum score. Yes/no and moments default to 0.6 and accept values above 0.5 through 1. Counts and choices have no score floor by default. Boxes default to 0.3 and points to 0.5. These four accept values above 0 through 1. |
| `--cooldown-ms` | `1000` | Minimum interval between moment pulses, from 0 to one day. A repeat also needs two consecutive negative comparisons. A gap, blank frame or reconnect preserves the cooldown and any completed pair of negatives. |
| `--heatmap` | Off | Include a [base64 patch map](api.md#locations) on every box and point reading. |
| `--reconnect` | `0` | Total retry budget for a network URL, 0–1,000. Backoff starts at 250 ms and caps at 15 s. Each retry clears stale answers and temporal evidence. Stdin and files do not reconnect. |

Vote, window, hold and expiry settings apply to frame-level yes/no, count and choice questions. The filter compares the full score before rounding it for display. A score of `0.59997` can display as `0.6` and still fall below `--threshold 0.6`. Before/after comparisons keep their own confirmation rules. For mixed sets, flags apply only to compatible questions.

### Choose an output

| `--output` | Allowed questions | What goes to stdout |
| --- | --- | --- |
| `json` | Any combination in `watch`. Default. | One JSON object per change, including unknowns |
| `binary` | One yes/no question, including before/after, or one `--moment` | `1` for yes and `0` for no. Moments emit only `1` on a pulse. |
| `int` | Exactly one count | A single decimal digit, capped at 9 |

Numeric outputs are newline-delimited text. They skip unknowns. The first stable zero is printed too. Consecutive identical readings don’t produce lines. A known value can appear again after an unknown. Keep stderr separate from stdout when processing answers.

**`--raw`** requires JSON. It writes a [result packet](api.md#results) for each processed frame. `answers` is keyed by ID and carries native booleans, numbers, strings, locations or `null`. `changes` contains confirmed transitions, moment pulses and spatial measurements. A gap, timeout or unresolved end verdict can produce a packet without a frame. Use `jq -c '.answers.crew.value'` to inspect raw counts for `[crew]`.

`spaniel pipe` takes one positional question and requires `--output=binary` or `--output=int`. Put `--output` first to omit `pipe`. Both forms read stdin. For JSON or multiple questions on stdin, use `spaniel watch -`.

```bash
cat docs/media/conveyor.mp4 |
  spaniel --output=binary "Has the pineapple reached the left half?" --mode none

cat docs/media/warehouse.mp4 |
  spaniel pipe --output=int "How many workers are visible?" --mode none

cat docs/media/warehouse.mp4 |
  spaniel watch - --questions-file examples/questions.txt --mode none
```

### Read the output

Example single-frame change from `watch`, with illustrative values.

```json
{"time":"2026-12-29T14:05:03.000+00:00","question":"How many workers are visible?","answer":"2","p":0.94}
```

- `time` is the host timestamp with UTC offset at playback or capture. It can differ from the source video timestamp.
- `answer` is a stable string or `null` when unknown. By default a yes/no answer needs three votes. Counts use the lower median. Choices need a majority.
- `p` is the raw frame score or `null`. The current frame can disagree with the stable answer. [Scoring details](guide.md#read-a-change)
- A before/after question gives a single verdict. `p` is `null`. `evidence` holds `relation`, `left_ms` and `right_ms` as time ranges in Unix milliseconds or `null` if missing, plus `reason` (`ordered`, `overlap` or `insufficient_evidence`). Both events must be confirmed to emit a number. At 5 FPS a comparison spans about 600 ms.

Named changes include `id` and `type`. A prompt edit can emit a final `null` for the old wording before the new measurement starts. Moment evidence includes `window_ms`, the two sample times. Spatial answers arrive on every processed frame with coordinates in [0, 1] relative to the original image. An empty list means no matches passed the threshold. An unusable frame returns `null`. Open-ended captions and identity tracking remain outside this interface.

## Share a local engine

```bash
python -m pip install -e ".[engine,server]"
spaniel serve --mode none
```

`spaniel serve` listens on `127.0.0.1`. Applications send JPEG or PNG frames. The server serializes inference across streams and keeps no recording. Set `SPANIEL_TOKEN` before starting it to require bearer authentication. Keep the port private. See [requests, errors and replay](api.md) and [clients by language](../sdk/README.md).

| Option | Default | Behavior |
| --- | --- | --- |
| `--port` | `8765` | TCP port, 1–65,535 |
| `--max-streams` | `8` | Concurrent session limit, 1–64. This is an admission limit. Benchmark your hardware for throughput. |
| `--idle-seconds` | `60` | Release an inactive stream after 1–86,400 seconds |
| `--origin` | None | Repeat to allow exact browser origins such as `http://localhost:5173`. A wildcard is rejected. |

## Runtime options

| Option | Commands | Default and behavior |
| --- | --- | --- |
| `--models-dir` | `models`, `watch`, `pipe`, `serve`, `ask` | `./models` relative to the current working directory. Absolute paths work. |
| `--decision` | `watch`, `pipe`, `serve`, `ask` | `Qwen3-VL-4B-Instruct`. Use `Qwen3-VL-2B-Instruct` with the [smaller installation](install.md#smaller-model-or-separate-disk). |
| `--device` | `watch`, `pipe`, `serve`, `ask` | First CUDA GPU if available, otherwise CPU. Examples include `cuda:0`, `cuda:1` and `cpu`. |
| `--memory` | `watch`, `pipe` | Omit for transient analysis. A directory enables answer intervals and, by default, unencrypted pictures and search vectors. |
| `--settings` | `watch`, `pipe`, `serve` | Path to a TOML file. See below for defaults. |
| `--mode` | `watch`, `pipe`, `serve` | CUDA defaults to `reduce-overhead`. Use `none` to skip compilation for short clips. Other [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) modes include `default`, `max-autotune` and `max-autotune-no-cudagraphs`. CPU always uses `none`. |
| `--low-bit` | `watch`, `pipe`, `serve` | Default `16`. Experimental modes include `fp8`, `fp4`, `fp4_text`, `fp4_text_fp8_vision` and `fp4_mlp_fp8_rest`. |

Low-bit modes change which layers use lower precision. On CUDA they target Blackwell GPUs such as the RTX 50 series and [download and run additional FlashRT kernels](../SECURITY.md). On CPU the engine simulates the rounding. Accuracy and memory use vary. Start with the default.

## Settings file

Copy [settings.example.toml](../settings.example.toml) and pass the copy with `--settings`. All keys are optional. Unknown keys cause an error.

| Key | Default | Effect |
| --- | --- | --- |
| `frame_rate` | `5` | Integer from 5 to 30 sampled frames per second. Higher rates need more GPU time. Check dropped frames. |
| `memory_window` | `"unlimited"` | Retain answers and pictures for at least 24 hours. Accepts `h`, `d`, `w` or `y`, for example `"7d"`. Use a fresh directory for a shorter window. |
| `picture_memory` | `true` | Set to `false` to write only answer intervals in a new memory. |
| `picture_rate` | `0.5` | From 0.1 to `frame_rate` pictures per second, plus pictures at events. The default is roughly 1.8 GB per day. |
| `picture_disk_limit_gb` | `500` | Positive size in decimal GB for picture retention. Older pictures thin out earlier as disk use rises. |

Only `frame_rate` affects a run without `--memory`. Settings load at startup. Live editing applies to question files.

```bash
spaniel watch docs/media/warehouse.mp4 --settings settings.example.toml \
  --memory ~/warehouse --mode none --count "How many workers are visible?"
spaniel history ~/warehouse --last 30m
spaniel ask ~/warehouse "Is anyone wearing orange?" --find "orange vest" --last 30m
```

## History and search

Both commands accept `--last` followed by an integer and `m`, `h`, `d`, `w` or `y`, such as `90m`. The window ends now. Without this option the commands use the available history, subject to search limits.

Use `spaniel history MEMORY --id crew` to follow the same named signal across edits. The `--id` filter keeps each interval’s original wording. A moment is an instant with equal `from` and `to` times and a `window_start`. Save spatial results from stdout if you need them later. They are per-frame measurements and have no stored intervals.

**`spaniel history MEMORY`** reads the saved intervals without loading models. Each JSON line has `from`, `to`, `question`, `value` and `end`. Open intervals have `null` for `to` and `end`. Here `value` is a JSON boolean, integer or choice string. An interval that began earlier but overlaps the requested window is included.

**`spaniel ask MEMORY QUESTION`** needs stored pictures. Ask a yes/no question about a single image, or ask about the order of two events. This command emits one formatted JSON object.

| Option | Use |
| --- | --- |
| `--find` | Short search phrase for the image index, such as `"white van"`. Defaults to the question. |
| `--second-url` | Optional confirmation server such as `http://127.0.0.1:8000`. **Sends selected pictures and the question to that server.** Omit for local inference only. |
| `--second-kind` | `media` (default, Flide), `images` (Ollama decision model), `chat` (Ollama) or `openai` (compatible chat server). |
| `--second-model` | Model identifier supplied to the server. Defaults to the empty string. |

Single-image search checks up to 64 selected pictures. The output has `answer` (`yes`, `not found` or `unknown`), `events` with `from`, `to` and `p`, `pictures_in_range`, `pictures_looked_at`, `longest_gap_s` and `ms` by stage. A short event can fall between pictures.

Before/after search reads the newest 64 pictures in the window in chronological order. It returns `yes`, `no` or `unknown` with `evidence`, both picture counters, `longest_gap_s` and `range_truncated`. It cannot use `--find` or `--second-url`. [How to interpret the evidence](guide.md#check-the-order-in-memory)

## Models

```bash
spaniel models --list
spaniel models
spaniel models --check
```

| Option | Use |
| --- | --- |
| `--list` | Print model keys, sizes and paths without network access. Includes optional models unless filtered. |
| `--only` | Comma-separated keys, for example `decision_small,heatmap,detector,tracker` for a complete 2B watch setup. |
| `--check` | Verify the selected files offline by size and SHA-256. Exits unsuccessfully on missing or mismatched files. Mutually exclusive with `--list`. |

With no action flag, the command downloads and verifies the selected models, reusing correct files. Default keys are `decision`, `heatmap`, `detector` and `tracker`. The alternative `decision_small` replaces `decision`. Use the same selection and `--models-dir` when checking a custom installation.
