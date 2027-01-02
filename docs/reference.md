# Spaniel command reference

[Install from scratch](install.md) · [Camera and livestream recipes](pipes.md) · [How answers settle](guide.md#read-a-change) · [Settings](#settings-file)

| I want to… | Command | Output |
| --- | --- | --- |
| See downloads and sizes | `spaniel models --list` | Model inventory |
| Watch a file, URL or stdin | `spaniel watch VIDEO -q "Is the door open?"` | JSON Lines by default |
| Feed a shell script | `spaniel pipe --output=int "How many people are waiting?"` | One digit per stable change |
| Read answers already recorded | `spaniel history MEMORY --last 1h` | JSON Lines of intervals |
| Ask a new question later | `spaniel ask MEMORY "Is a white truck visible?"` | One JSON object |

`-h` or `--help` works at the top level and after each command. `VIDEO` is a local path, a direct media URL such as RTSP or HLS, or `-` for video bytes on stdin. `MEMORY` is the directory selected with `--memory`. Run one process per stream and use a separate memory directory for each camera.

## Watch and pipe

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
| `--questions-file` | A mixture of the above | Use instead of question flags. Reloads on save. |

Repeat question flags to combine measurements. Use distinct prompts and stay within eight rows, 64 tokens per row including prompt formatting and 512 total. Each generated before/after comparison prompt also has to fit 64 tokens. A question file contains a type and question per line, separated by a space. Blank lines are ignored. Unchanged questions retain their votes when you edit the file.

```text
yes Has the belt stopped?
count How many boxes are on the belt?
choice Which side is blocked? left, right, both, neither
yes Did the box fall before the belt stopped?
```

### Choose an output

| `--output` | Allowed questions | What goes to stdout |
| --- | --- | --- |
| `json` | Any combination in `watch`. Default. | One JSON object per change, including unknowns |
| `binary` | Exactly one yes/no question, including before/after | `1` for yes and `0` for no |
| `int` | Exactly one count | A single decimal digit, capped at 9 |

Numeric outputs are newline-delimited text. They skip unknowns. The first stable zero is printed too. Consecutive identical readings don’t produce lines. A known value can appear again after an unknown. Keep stderr separate from stdout when processing answers.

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
- `answer` is a stable string or `null` when unknown. A yes/no answer needs three votes. Counts use the lower median. Choices need a majority.
- `p` is the raw frame score or `null`. The current frame can disagree with the stable answer. [Scoring details](guide.md#read-a-change)
- A before/after question gives a single verdict. `p` is `null`. `evidence` holds `relation`, `left_ms` and `right_ms` as time ranges in Unix milliseconds or `null` if missing, plus `reason` (`ordered`, `overlap` or `insufficient_evidence`). Both events must be confirmed to emit a number. At 5 FPS a comparison spans about 600 ms.

The CLI doesn’t emit captions, arbitrary text, bounding boxes, IDs or heatmaps. Some of those capabilities exist in the [benchmark engine](architecture.md).

## Runtime options

| Option | Commands | Default and behavior |
| --- | --- | --- |
| `--models-dir` | `models`, `watch`, `pipe`, `ask` | `./models` relative to the current working directory. Absolute paths work. |
| `--decision` | `watch`, `pipe`, `ask` | `Qwen3-VL-4B-Instruct`. Use `Qwen3-VL-2B-Instruct` with the [smaller installation](install.md#smaller-model-or-separate-disk). |
| `--device` | `watch`, `pipe`, `ask` | First CUDA GPU if available, otherwise CPU. Examples include `cuda:0`, `cuda:1` and `cpu`. |
| `--memory` | `watch`, `pipe` | Omit for transient analysis. A directory enables answer intervals and, by default, unencrypted pictures and search vectors. |
| `--settings` | `watch`, `pipe` | Path to a TOML file. See below for defaults. |
| `--mode` | `watch`, `pipe` | CUDA defaults to `reduce-overhead`. Use `none` to skip compilation for short clips. Other [torch.compile](https://docs.pytorch.org/docs/stable/generated/torch.compile.html) modes include `default`, `max-autotune` and `max-autotune-no-cudagraphs`. CPU always uses `none`. |
| `--low-bit` | `watch`, `pipe` | Default `16`. Experimental modes include `fp8`, `fp4`, `fp4_text`, `fp4_text_fp8_vision` and `fp4_mlp_fp8_rest`. |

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
