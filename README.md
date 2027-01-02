<p align="center">
  <img src="docs/media/spaniel.png" alt="Spaniel mascot" width="116">
</p>

<h1 align="center">Spaniel</h1>

<p align="center">
  <strong>Pipe in video. Ask in plain English. Pipe out the answer.</strong><br>
  Real-time video analysis for the command line. Local, private by default, and open source.
</p>

<p align="center">
  <a href="#try-the-replay"><strong>Try it</strong></a> &nbsp;·&nbsp;
  <a href="#quickstart">Quickstart</a> &nbsp;·&nbsp;
  <a href="docs/reference.md">CLI reference</a> &nbsp;·&nbsp;
  <a href="https://github.com/devanshuDesai/spaniel/wiki">Docs</a> &nbsp;·&nbsp;
  <a href="#performance">Benchmarks</a>
</p>

**Which happened first?**

```bash
spaniel watch start.mp4 \
  -q "Did the car move before the lights went out?"
```

With a clear view of both events, Spaniel reports `yes`, `no` or `null` with the time range for each. Change the question to “Did the gate close after the truck left?” and use the same command on a loading dock. [How before and after work →](docs/guide.md#ask-which-happened-first)

**Ping the cashier when more than three people are in line.**

```bash
curl -fsSL "$CAMERA_URL" |
  spaniel --output=int \
    "How many people are in line?" |
  while read -r n; do
    if [ "$n" -gt 3 ]; then
      notify-send "$n people waiting"
    fi
  done
```

After [setup](#quickstart), set `CAMERA_URL` to a streamable video URL. Spaniel prints each stable count change. The shell decides when to send a Linux desktop notification.

[![One warehouse feed. The question changes from counting two workers to checking their orange vests to watching both cross the tape. The last answer changes from no to yes.](docs/media/watch.webp)](#try-the-replay)

### What can I ask?

| Question | Use | Stable answer |
| --- | --- | --- |
| Is the gate closed? | `-q` | yes / no |
| Did the gate close after the truck left? | `-q` | yes / no, with timing evidence in JSON |
| How many trucks are waiting? | `--count` | 0–9, where 9 means nine or more |
| Which lane is blocked? | `--choice "Which lane is blocked? left, right, both, neither"` | One of your labels |

### Choose your output

- **JSON Lines** · `spaniel watch - --questions-file examples/questions.txt` reports changes with a timestamp, question, answer and frame score when available. Unknown answers are `null`.
- **Binary** · `spaniel --output=binary "Is a cat on the counter?"` prints `1` for yes and `0` for no.
- **Integer** · `spaniel --output=int "How many workers are visible?"` prints one digit per change.

All three examples take video on stdin. Numeric modes skip unknowns. Diagnostics go to stderr.

[All commands and settings](docs/reference.md) · [YouTube, RTSP and webcams](docs/pipes.md#connect-a-livestream) · [Automate alerts](docs/pipes.md#send-one-alert-per-crossing)

### Why Spaniel?

- **Change the rule midstream.** Edit a text file to switch from counting workers to checking which side of a line they’re on. The camera keeps running.
- **Ask something you missed.** Enable local memory and search yesterday’s pictures for a question you only thought of today.
- **Keep footage private.** After setup, the default models run locally. No API key or hosted inference service required. You choose whether to save images.

## Try the replay

**No installation or GPU required.** [Download the project ZIP](https://github.com/devanshuDesai/spaniel/archive/refs/heads/main.zip), unzip it, and open `examples/replay.html` in your browser.

Pause **Warehouse** at **5.6 s**. Switch between the three questions below the video. Two workers, orange vests, one on each side of the tape. Press play and see the last answer flip at **8.2 s**.

[![Two CPU replays measure how long a red car stays in frame and the interval between two pineapple crossings.](docs/media/measure.webp)](examples/README.md#replay)

| Try next | What you can measure |
| --- | --- |
| [Parking lot](examples/README.md#replay) | Follow the red car through three zones and time how long it stays in view. |
| [Conveyor](examples/README.md#replay) | Measure the time between two passes. The pineapple signal fires twice, 5.4 seconds apart. |
| [Race start](examples/README.md#starting-grid) | Mark lights out and first movement on an F1 onboard. Try the same question on your own footage. |

The animations and seven replay presets use [real recordings](docs/licenses.md#demo-footage), camera-specific pixel rules and Spaniel’s answer filter. To ask your own questions, run the vision model below. You can load its answers in the same viewer.

## Quickstart

**Starting from an empty machine?** [Install from scratch](docs/install.md) covers system packages, drivers, an optional CPU test and a smaller model download. No existing models or API key needed.

For your own questions, start with Linux, an NVIDIA GPU and driver, Python 3.11+ with `venv`, Git and FFmpeg. The default weights alone use 10.19 GB on disk. The project benchmarks use an RTX 5090. A 16 GB card is still unverified.

```bash
git clone https://github.com/devanshuDesai/spaniel.git
cd spaniel
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -e ".[engine]"
spaniel models --list
spaniel models
```

`spaniel models` fetches all four required models into `./models` and verifies the files. Run `spaniel models --check` to check them offline. In a new shell, return to the checkout and activate the environment again.

### 1. Watch a recording

Run the model on the included 13-second warehouse clip. `--mode none` skips startup compilation for a short test. The [pipeline guide](docs/pipes.md#try-it-without-a-gpu) has a CPU-only version.

```bash
spaniel watch docs/media/warehouse.mp4 --mode none \
  --count "How many workers are visible?" \
  --memory ~/spaniel-warehouse | tee warehouse.jsonl
```

A change looks like this. Counts are strings, and `null` means the current answer is unknown.

```json
{"time":"2026-12-29T14:05:03.000+00:00","question":"How many workers are visible?","answer":"2","p":0.94}
```

Select **Warehouse → Load run** in the viewer to compare `warehouse.jsonl` with the footage. [How to interpret the frame score and timestamps](docs/guide.md#read-a-change)

### 2. Ask about the past

You counted workers. Were any wearing orange? `history` reads the counts you recorded. `ask` searches saved pictures for the new question.

```bash
spaniel history ~/spaniel-warehouse
spaniel ask ~/spaniel-warehouse "Is anyone wearing an orange vest?" --find "an orange safety vest"
```

`--memory` saves unencrypted pictures and answers locally. Leave it off for live answers alone. Search samples the pictures and can miss events. [Retention and privacy](docs/guide.md#choose-what-to-keep)

### 3. Edit the question live

Replace the RTSP address with your own camera. Open [examples/questions.txt](examples/questions.txt) in an editor while this runs.

```bash
spaniel watch rtsp://camera/stream --questions-file examples/questions.txt
```

For a camera watching a sourdough starter, replace the file contents with the first line below. Add the next two and save while the camera runs.

```text
count How many jars are on the shelf?
yes Is the dough above the blue tape on the left jar?
choice What shape is the dough surface? domed, flat, sunken, cannot tell
```

Spaniel checks the file before each frame. The count keeps its history while the new questions collect votes. You can watch up to eight questions per stream within the [prompt limits](docs/guide.md#change-questions-while-watching).

## Performance

| Project measurement | Result |
| --- | --- |
| [Live inference](https://github.com/devanshuDesai/spaniel/wiki/Speed-on-an-RTX-5090) | **32 ms median, 39 ms p99** from frame arrival to answers. Four questions per frame, 5 FPS, 2,950 frames, RTX 5090, Qwen3-VL-4B in 16-bit. |
| [Search during that run](benchmarks/README.md) | **1.3 s median**, 3.0 s longest over 922 pictures. |
| [Separate 24-hour search trial](https://github.com/devanshuDesai/spaniel/wiki/Search-accuracy) | At least one correct event on 48/55 positive questions. False positives on 14/165 negatives, or 18/171 including ambiguous cases. |

These measurements exclude the experimental before/after comparisons.

**Alert timing.** At 5 FPS, three consecutive votes span 400 ms before processing and delivery. Brief events can slip through. The CLI accepts one stream per process and exits on disconnect.

**Search quality.** The 24-hour trial used a second model on CPU. Claude wrote and graded the questions without human review. One label is known to be wrong. Even successful searches can include false matches. [How to test your camera](https://github.com/devanshuDesai/spaniel/wiki/Field-notes)

## Explore the project

[Installation](docs/install.md) · [CLI reference](docs/reference.md) · [Pipelines](docs/pipes.md) · [CLI guide](docs/guide.md) · [Camera recipes](examples/README.md) · [Architecture](docs/architecture.md) · [Span-03 comparison](docs/comparison.md) · [Contributing](CONTRIBUTING.md)

[Apache 2.0](LICENSE) covers the code. [Models, recordings and fonts](docs/licenses.md) have their own terms. Spaniel is independent of Respan.
