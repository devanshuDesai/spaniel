# CLI guide

[Install](install.md) · [Every flag and output](reference.md) · [Unix pipelines](pipes.md) · [Try a demo](../examples/README.md) · [Settings](../settings.example.toml) · [Architecture](architecture.md)

Start with a recording you can replay. Find one moment that should trigger your rule and another that looks similar but shouldn’t. Compare the answers before leaving a camera running.

## Video on stdin

Use `spaniel --output=binary "Is the door open?"` or `spaniel --output=int "How many people are waiting?"` with video bytes on standard input. For multiple questions use `spaniel watch -` and the usual flags. The same numeric formats work on a file or RTSP URL with `spaniel watch VIDEO --output=int --count "How many workers?"`. [Examples, output rules and video formats](pipes.md)

## Choose an answer type

```bash
spaniel watch docs/media/warehouse.mp4 --mode none \
  -q "Is anyone wearing an orange vest?" \
  --count "How many workers are visible?" \
  --choice "What color are the hard hats? yellow, white, no hats, cannot tell"
```

| Flag | Good for | Output |
| --- | --- | --- |
| `-q` | A visible condition like an open garage door | `"yes"` or `"no"` |
| `--count` | A few distinct objects near the camera | Digit string. `"9"` means nine or more |
| `--choice` | A fixed list of mutually exclusive answers | The chosen text. End the question with `?` and give 2–16 comma-separated options |
| `--moment` | A visible transition such as a package landing | One pulse on the first confident positive comparison. Use `--cooldown-ms` to space repeats. |
| `--boxes` | The area occupied by a named object | One list of detected rectangles per frame |
| `--points` | A rough location for a short phrase | One list of phrase-map peaks per frame. Add `--heatmap` for the grid. |

A single-frame answer can become `null` when evidence goes stale. Give each prompt a different ID or text. There’s room for eight questions and 512 tokens total, with 64 tokens per row including prompt text. Keep the choices short.

Try `spaniel watch docs/media/warehouse.mp4 --raw --questions-file examples/questions.json --mode none` to see all six measurement types together. [Read the JSON schema](api.md#results) or use the [playground](../examples/studio/README.md) to see spatial results on the original image.

**Try these on your own footage**

- Sourdough camera — “Is the top of the dough above the blue tape on the jar?”
- 3D printer — “Is loose filament piled beside the print?” Keep the nozzle and bed in view.
- Backyard feeder — “What is on the feeder? squirrel, bird, empty, cannot tell”

These are ideas to test. Check dark scenes, reflections, obstructions and close calls. Avoid relying on predictions for safety.

## Ask which happened first

```bash
spaniel watch start.mp4 --mode none -q "Did the car move before the lights went out?"
spaniel watch dock.mp4 --mode none -q "Did the gate close after the truck left?"
```

Use **Did … before …?** or **Did … after …?** with two visible changes. You can also ask “Before the lights went out, did the car move?” Name the subject on each side. If several cars are visible, try “Did the car on the left move before the red lights went out?” The same wording works with `yes` in a live question file and [binary output](pipes.md#combine-two-signals).

Spaniel compares an earlier image with a later one for each change. It waits for a pair showing neither change, then requires three consecutive positive comparisons per event. Start the clip with at least four clear samples before either event and let it play past both. A blank frame, a dropped sample or a long pause clears partial evidence.

| What the camera shows | JSON `answer` | Binary stdout |
| --- | --- | --- |
| Both changes, in the requested order | `"yes"` | `1` |
| Both changes, in the opposite order | `"no"` | `0` |
| Overlapping time ranges or insufficient evidence at end of input | `null` | No line |

One question gives one verdict. To evaluate another start, use a fresh clip or remove and re-add the question. While the stream is open, a missing event keeps the question pending. The JSON `time` marks confirmation, `p` is `null`, and `evidence.left_ms` and `evidence.right_ms` bound the first positive comparison for each clause in Unix milliseconds, in question order. A missing bound is `null`. The reason is `ordered`, `overlap` or `insufficient_evidence`.

**Timing matters.** At 5 FPS a comparison spans about 600 ms. In a [settings file](../settings.example.toml), `frame_rate = 15` shortens that to about 200 ms if the source and GPU keep up. Check the drop count. The model can mistake a pan for movement or miss a brief change. This experimental feature covers the first confirmed pair of changes. Durations, repeated sequences and exact start-line timing are outside its scope.

## Change questions while watching

Start with the supplied one-line file and a camera address you control.

```bash
spaniel watch rtsp://camera/stream --questions-file examples/questions.txt
```

Edit the text file while the camera runs. The first word on each line selects the answer format. Everything after it is the prompt, including the comma-separated options for a choice. For example, a bakery camera might start with a count and switch to a readiness check.

```text
count How many jars are on the shelf?
yes Is the dough above the blue tape on the left jar?
choice What shape is the dough surface? domed, flat, sunken, cannot tell
```

- Save a complete UTF-8 file. Use a separate copy per stream. Use `--questions-file` by itself in place of the question flags.
- Spaniel checks the file before each incoming frame. It reuses the loaded engine and camera. The first use of a larger token budget can incur compilation time.
- An unchanged question keeps its votes and interval. Removing or replacing a known answer emits `null` and closes its interval. Revised questions gather fresh votes. At 5 FPS, three consecutive votes span 400 ms.
- An invalid initial file stops startup. After startup, empty files, invalid edits and questions over budget leave the last valid set running and produce a diagnostic on stderr. Use an atomic save for multi-line updates.
- For a listener that survives wording changes, use `count [jars] How many jars are on the shelf?` and match the `id` field `jars`. Use a [JSON file](../examples/questions.json) to set different thresholds and vote windows per question.

For a replay without a GPU, open [the preset viewer](../examples/README.md#replay). It can also build a local command for a new question.

## Read a change

```json
{"time":"2026-12-29T02:13:07.800+00:00","question":"Is anyone wearing an orange vest?","answer":"yes","p":0.94}
```

This is a sample `spaniel watch` line. Standard output carries JSON, one change per line. Diagnostics and final drop counts go to standard error. Use `python3 -u` or flush your output if your own listener buffers it.

- **time** follows the host clock at playback or capture. It can differ from the moment an event first became visible.
- **answer** is stable. Yes/no changes require three votes. At 5 FPS the first and third consecutive frames are 400 ms apart. A one-second hold after a change can add delay. Counts use the lower median of recent valid readings. Choices need a majority.
- **p** describes the raw frame decision. The default yes/no path divides the larger yes or no weight by their sum, ignoring “cannot tell”. For weights 0.009, 0.001 and 0.99 this gives 0.90. It can disagree with the stable answer. Avoid using it as a calibrated probability.

The default JSON format records unknowns as `null`. Numeric output skips them. Keep the last stable answer for each frame question. Moment pulses and per-frame spatial locations are separate measurements. Reset your state after a stream restart. The [example listener](../examples/alerts.py) shows how.

To inspect a flickering signal, use `--raw` and compare `answers` with `changes`. Adjust the [filter parameters](reference.md#tune-the-signal) on a clip that includes both true and false cases. Faster confirmation increases the risk of reacting to an isolated bad prediction.

## Choose what to keep

Leave out `--memory` for live answers alone. Use one private folder per camera. With `--memory`, Spaniel writes answers, small pictures and search vectors. They are unencrypted. By default it saves a picture every two seconds plus event pictures. Budget roughly 1.8 GB/day at the default rate. Actual use depends on content and events.

For a short trial, create a new memory with a 24-hour window and a 10 GB picture budget.

```bash
printf 'memory_window = "24h"\npicture_disk_limit_gb = 10\n' > trial.toml
spaniel watch docs/media/warehouse.mp4 --settings trial.toml --memory ~/spaniel-trial \
  -q "Is there a worker in view?" --mode none
```

The default retention window is unlimited. Older pictures thin out after 60 days or sooner near the 500 GB picture limit. Use a fresh folder when testing shorter windows. Set `picture_memory = false` to keep answer history alone on a new run.

| Command | What it reads |
| --- | --- |
| `spaniel history ~/spaniel-trial --last 1h` | Existing intervals, including the start and end of each stable answer |
| `spaniel ask ~/spaniel-trial "Is there an orange vest?" --find "an orange vest"` | An index of stored images, followed by visual checks of up to 64 pictures |

A single-picture search with `ask` can return `yes`, `not found` or `unknown`. A search can miss events, split a long stay or confuse two similar objects. A positive result can include false matches. To check a long history, use a tighter `--last` window. Use a noun phrase with `--find` and a present-tense question about a single picture.

### Check the order in memory

```bash
spaniel ask ~/dock "Did the gate close after the truck left?" --last 2m
```

Spaniel reads the newest 64 pictures in the requested window in chronological order. `range_truncated` tells you if older pictures were excluded. Missing pictures or gaps over five seconds reset the comparison. The result is `yes`, `no` or `unknown` with the same evidence fields as live output. The default two seconds between stored pictures makes short events easy to miss. Run `spaniel watch` directly on the original recording for close calls. Options `--find` and `--second-url` apply only to single-picture searches.

## Troubleshooting

| Symptom | First check |
| --- | --- |
| Models missing | Run `spaniel models` from the project directory. Use the same `--models-dir` for later commands. |
| Long wait before playback | Default startup compiles the models. Use `--mode none` for a short experiment. |
| Dropped frames | Check the summary on stderr. Close other GPU jobs and use the default compiled mode and 5 FPS. |
| Memory error while asking | Stop the watcher first or add `--device cpu` to `spaniel ask`. Concurrent GPU search needs about 9 GB extra. CPU search is much slower. |
| No alerts | Run without the pipe. Check the exact question text and whether the answer changed. Check the listener’s expected question in `examples/alerts.py`. |
| Lost camera | Add `--reconnect 3` to retry a direct camera URL. A gap resets the answers. If a pipe producer dies, restart the whole pipeline. |
| Search misses a short event | Check the picture rate and try a closer crop. A higher rate only helps future recordings. |

[Privacy and optional network requests](../SECURITY.md) · [Settings and limits](../settings.example.toml) · [Report a problem](../CONTRIBUTING.md)
