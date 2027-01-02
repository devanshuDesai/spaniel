# Video examples

[Pipe video through the shell](../docs/pipes.md) · [Compare seven questions](#replay) · [Run your own](#vision-model) · [Review an F1 start](#starting-grid)

Pause the warehouse camera at **5.6 s**. There are two workers in orange vests, one on each side of the tape. Switch questions without moving the playhead, then hit play to see when both reach the right side. Run the commands below from the repository root.

| Try it with | What you can change |
| --- | --- |
| [Offline replay](#replay) | Switch between seven prebuilt measurements without models or a server. |
| [Local playground](studio/README.md) | Edit the prompt, choose a result type and inspect points, boxes and heatmaps from the local engine. |
| [Six questions in one JSON file](questions.json) | Run `spaniel watch docs/media/warehouse.mp4 --raw --questions-file examples/questions.json --mode none`. Edit the file and save during playback. |
| [Python](../docs/python.md) or [TypeScript](../sdk/typescript/README.md) | Drive an application with each reading or only confirmed changes. |

## Replay

[Download the project](https://github.com/devanshuDesai/spaniel/archive/refs/heads/main.zip) and unzip it, or use your checkout. Open `examples/replay.html` in a browser with H.264 support. Keep the checkout intact so the page can read the recordings and `samples.js`. Playback runs locally without a model download.

![CPU measurements for a passing car and pineapples crossing a conveyor.](../docs/media/measure.webp)

| Camera | What to check | CPU replay |
| --- | --- | --- |
| [Warehouse](../docs/media/warehouse.mp4?raw=true) | Count workers, check vest color or follow the tape crossing. | The count reaches two at 3.0 s. Both are on the right again at 8.2 s. |
| [Parking lot](../docs/media/parking.mp4?raw=true) | Follow the red car through the frame. | Bottom at 2.4 s, middle at 3.8 s, top at 4.8 s. |
| [Conveyor](../docs/media/conveyor.mp4?raw=true) | Compare first sighting with arrival in the left half. | The crossing times are 5.2 s and 10.6 s, a gap of 5.4 s. |

Select a timestamp to pause on the corresponding frame. The brackets mark pixels used by the CPU filter. The bars show the stable answer every 200 ms. You can see an object before the answer changes while Spaniel collects votes.

## CPU baseline

This path only needs Python 3.11+, NumPy 2+ and FFmpeg. To run in a fresh environment after cloning the repo:

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .
python examples/replay.py all
```

Try a Unix pipeline before downloading any weights. This counts the number of times the conveyor signal turns on. The sample should print `2`.

```bash
python examples/replay.py conveyor --output=binary | grep -cx 1
```

For each clip, [replay.py](replay.py) decodes five frames per second, extracts a signal and feeds it into [Spaniel’s answer filter](../src/vqcore/answer_state.py). For example, the parking clip produces these changes, in milliseconds from the start of playback.

```json
{"scene":"parking","question":"Is a red car in view?","ms":400,"answer":"no"}
```
```json
{"scene":"parking","question":"Is a red car in view?","ms":2400,"answer":"yes"}
```
```json
{"scene":"parking","question":"Is a red car in view?","ms":6400,"answer":"no"}
```

The detectors count separated yellow helmets as workers, look for orange vest pixels, divide the parking view into thirds, and follow the leading edge of a tall pineapple crown. The tape rule estimates foot position from helmet height using this shot’s perspective. It can be wrong near the boundary or when shoes leave the image. `--samples` includes the other answers in the same order as the buttons below each video. They only work for these particular shots. Another red object could trigger the car rule. The results demonstrate the timing and filtering logic. They say nothing about Qwen’s accuracy.

| Command | Result |
| --- | --- |
| `python examples/replay.py parking --samples` | Every sample, including the pixel bounds at 480 × 270 |
| `python examples/replay.py all --refresh` | Rebuild the included `samples.js` |
| `python examples/replay.py all --bundle out` | Rebuild the samples and create a portable `out/spaniel-replay.html` with embedded clips |

## Vision model

[Install the engine and download the models](../README.md#quickstart). Pick **Ask your own question on your GPU** in the viewer. Enter a prompt, choose the answer format and select **Build command**. Copy the command into a terminal. Edit the printed file path during playback to change the measurement. Only the local CLI interprets new text. [Live editing guide](../docs/guide.md#change-questions-while-watching)

For the count and two presence presets, run one command at a time.

```bash
spaniel watch docs/media/warehouse.mp4 --mode none --count "How many workers are visible?" > warehouse.jsonl
spaniel watch docs/media/parking.mp4 --mode none -q "Is a red car in view?" > parking.jsonl
spaniel watch docs/media/conveyor.mp4 --mode none -q "Is there a pineapple on the belt?" > conveyor.jsonl
```

In the viewer, select the matching camera and exact question, then **Load run**. Pick the corresponding JSONL file. Each question must match exactly. The page uses the changes in that file and hides the CPU regions. **Reset** restores the original replay.

`spaniel watch` writes wall times. The viewer estimates that the first change occurred at 0.4 s, the earliest third consecutive vote at 5 FPS. Adjust the first-answer offset if needed. This alignment is approximate, especially with dropped frames. The file stays in your browser.

## Home camera

To receive one alert per visit, run this on the home GPU server. Change the RTSP address and the private [ntfy](https://docs.ntfy.sh/) topic. Subscribe on your phone. Omit `--ntfy` for terminal output only.

```bash
set -o pipefail
spaniel watch rtsp://camera/stream --memory ~/spaniel-home \
  -q "Is a cat on the kitchen counter?" | python3 examples/alerts.py kitchen \
  --ntfy https://ntfy.home.example/kitchen
```

The [listener](alerts.py) waits for a clear `no` before sending another notification. A temporary unknown answer leaves it disarmed. It posts only the alert text to the topic and exits if delivery fails. Protect the memory folder and check [camera privacy](../SECURITY.md).

## Starting grid

### Watch an onboard start

Open [start.html](start.html) from your checkout or choose **Onboard** in the viewer. The example links to [Alex Albon’s official helmet-camera recording at Spa](https://www.youtube.com/watch?v=o_g9IyVZNnU). YouTube loads only on request. To try the embedded player, serve the example directory locally and open [the review page](http://127.0.0.1:8765/start.html).

```bash
python3 -m http.server 8765 --bind 127.0.0.1 --directory examples
```

1. Pick a car with an unobstructed reference on the track. Pause at lights out and click **Lights out**. Mark **First movement** the same way. Either order works.
2. If embedding is unavailable or you opened the HTML directly, watch on YouTube and type the times in seconds. You can also open a local file and play it at quarter speed.
3. Export the two manual observations as JSON. A negative difference means you marked movement earlier. Skip the result if the lights, video cuts or camera motion make the order unclear.

### Ask about first movement

```bash
spaniel watch onboard.mp4 --mode none -q "Did the car move before the lights went out?"
```

Use your own steady recording with a clear view of the lights, the car and a little footage before either changes. Compare the two [time ranges](../docs/guide.md#ask-which-happened-first) against your manual marks. Overlapping ranges give `null`. At 5 FPS each comparison spans about 600 ms, so close starts are hard to resolve.

### Run the onboard rule locally

Use a recording you’re authorized to process. The player above is for manual review. Spaniel never reads the YouTube stream. The [two prompts](onboard.txt) need a clear view of the red lights and the front tire of the car ahead on the left relative to its grid line.

```bash
spaniel watch onboard.mp4 --mode none --questions-file examples/onboard.txt | python3 examples/alerts.py onboard
```

For a different angle, change the question and the matching `ONBOARD` text in [alerts.py](alerts.py) together. This rule detects a **line crossing**, which may happen well after first movement. Even three consecutive votes at 5 FPS span 400 ms. A missing flag cannot establish a clean start.

### Fixed trackside angle

With a fixed shot you’re authorized to process, this listener can flag a moment for a paper trading simulation. The camera must show the lights and the wheel together, with the car moving to the right.

```bash
spaniel watch start.mp4 --mode none \
  -q "Are the red start lights on?" \
  -q "Is the front wheel to the right of the white line?" \
  | python3 examples/alerts.py grid > review.jsonl
```

Keep both prompts in this order. Within five seconds of the red answer, the wheel answer must change from no to yes while red still holds. The script emits a `possible_jump_start` event for review. No exchange connection or order placement is included. Camera angle, timing, cuts and stabilization can all reverse the apparent sequence. Only race officials determine a violation.

[CLI reference](../docs/guide.md) · [Source recordings and licenses](../docs/licenses.md#demo-footage)
