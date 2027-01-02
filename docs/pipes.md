# Video as a Unix filter

Send video bytes to standard input. Read a line when an answer changes. Spaniel handles the video and the question. Your shell decides what happens next.

[Install the engine](install.md) · [Livestreams](#connect-a-livestream) · [All flags](reference.md) · [CPU example](#try-it-without-a-gpu) · [Camera alerts](#send-one-alert-per-crossing) · [Race starts](#combine-two-signals)

## Try it without a GPU

From a checkout with Python 3.11+, FFmpeg and the base package installed (`python -m pip install -e .`), run the bundled CPU replay.

```bash
python examples/replay.py warehouse --output=int | tee counts.log
python examples/replay.py conveyor --output=binary | grep -cx 1
```

The first prints `0`, `1`, `2`, `1`, `0` on separate lines and saves them. The second prints `2` at the end of the recording. These presets use [camera-specific filters](../examples/README.md#cpu-baseline). Replace the replay with `spaniel` to ask your own question on your GPU.

## Connect a livestream

Spaniel reads the video frames that your FFmpeg build can decode. It ignores audio. A watch page is HTML. A direct media URL points to video or a playlist. Use streams you have permission to process.

| Source | Route |
| --- | --- |
| Local MP4, MOV, MKV or WebM | `spaniel watch recording.mp4 -q "Is the line moving?"`. A file path lets FFmpeg seek. |
| RTSP camera or direct HLS playlist | `spaniel watch "$STREAM_URL" --count "How many people are waiting?"` |
| YouTube watch page | Let `yt-dlp` select a stream and write media to stdout. |
| Webcam, screen capture or custom decoder | Encode a streamable container and pass it to `spaniel watch -`. |

### YouTube with yt-dlp

Install [yt-dlp](https://github.com/yt-dlp/yt-dlp#installation) in your active environment. Set `YOUTUBE_URL` to a public livestream you can access. Some sites also need a [supported JavaScript runtime](https://github.com/yt-dlp/yt-dlp/wiki/EJS). Use Bash so `pipefail` reports upstream errors.

```bash
python -m pip install -U "yt-dlp[default]"
set -o pipefail
yt-dlp --no-playlist -f 'bv*[protocol^=m3u8]/bv*' --hls-use-mpegts -o - "$YOUTUBE_URL" |
  spaniel --output=binary "Did the car move before the lights went out?" --mode none
```

This prefers a single HLS video stream and falls back to another video format. `-o -` sends video bytes through the pipe. For JSON and timing evidence, replace the last line with `spaniel watch - -q "Did the car move before the lights went out?" --mode none`. For multiple measurements, use `spaniel watch - --questions-file examples/questions.txt`.

Playlist segments, network buffering, model warmup and the source’s own broadcast delay can add seconds. Direct URLs can expire. A platform can restrict access or require authentication. Expect to restart a disconnected pipeline. DRM-protected video is outside this workflow.

### Linux webcam

```bash
ffmpeg -hide_banner -loglevel error -f v4l2 -i /dev/video0 \
  -an -c:v libx264 -preset ultrafast -tune zerolatency -f mpegts - |
  spaniel watch - --count "How many chairs are occupied?" --mode none
```

Change the device path for your machine. This example requires FFmpeg with Video4Linux2 and libx264. If your input is already encoded, you can often remux to MPEG-TS with `-c:v copy` to save CPU time.

## Choose what flows through the pipe

```bash
cat docs/media/warehouse.mp4 |
  spaniel --output=int "How many workers are visible?" --mode none |
  tee counts.log
```

```bash
cat docs/media/conveyor.mp4 |
  spaniel --output=binary "Has the pineapple reached the left half?" --mode none |
  grep -cx 1
```

| Format | What reaches stdout |
| --- | --- |
| `--output=int` | A count in decimal. `9` means nine or more. |
| `--output=binary` | A text line containing `1` for yes or `0` for no. |
| `spaniel watch -` | One JSON object per change, including the question, time, answer and frame score. |

The first stable answer is emitted even if it is zero. **Each later line is a change**, so summing counts won’t give you a total number of distinct people. A running process flushes each line. `grep -c` prints its total only at EOF. Use a `while read` loop for a live response.

Numeric modes skip unknowns. A known value can appear twice if it became unknown in between. Use JSON for a heartbeat-sensitive application and have your listener handle silence and disconnections. JSON reports unknown transitions as `null`. Diagnostics go to stderr. Keep stderr separate from the data pipe.

`spaniel --output=int "…"` is short for `spaniel pipe --output=int "…"`. Put `--output` first in the shorthand. Use `spaniel watch VIDEO` to open a file or RTSP feed directly. The same output modes work with a single compatible question.

```bash
spaniel watch docs/media/warehouse.mp4 --count "How many workers are visible?" --output=int --mode none
spaniel watch rtsp://camera/stream -q "Is the loading bay blocked?" --output=binary
```

## Send one alert per crossing

Give `CAMERA_URL` a streamable HTTP video URL. If your camera is in Home Assistant, use its authorized video stream or an exporter that writes video to stdout. A dashboard URL returns a page that FFmpeg can’t decode.

This Bash example prints a message when the toy count first goes above three and rearms at three or below. It’s a counting demo. Never rely on model output for infant safety.

```bash
set -o pipefail
curl -fsSL "$CAMERA_URL" |
  spaniel --output=int "How many toys are in the crib?" |
  (
    above=0
    while IFS= read -r n; do
      if [ "$n" -gt 3 ]; then
        if [ "$above" -eq 0 ]; then printf 'Toy cleanup time (%s)\n' "$n"; fi
        above=1
      else
        above=0
      fi
    done
  )
```

Replace `printf` with your own notification command. For example, use `notify-send "Toy cleanup time ($n)"` on Linux or pipe the result to your own messaging process. Only the count needs to leave the GPU machine. The [home server recipe](../examples/README.md#home-camera) also shows how to send fixed alert text to a private ntfy topic.

## Combine two signals

For a single decision, put the two events in the same question.

```bash
curl -fsSL "$ONBOARD_URL" |
  spaniel --output=binary "Did the car move before the lights went out?" --mode none
```

The first confirmed pair gives `1` for movement first or `0` for lights out first. Overlapping times or missing evidence produce no number. Use `spaniel watch start.mp4 -q "Did the car move before the lights went out?"` to see the [time ranges and any uncertainty](guide.md#ask-which-happened-first). Include a steady view before the start. At 5 FPS the compared frames are about 600 ms apart. Use this to find footage for review.

### Write a custom grid-line rule

For a different measurement, flag a tire crossing a line while the lights are still red. The following pipeline also saves the two underlying signals so you can rerun your own rule. Use an authorized onboard clip with the lights and the car ahead on the left visible.

```bash
set -o pipefail
curl -fsSL "$ONBOARD_URL" |
  spaniel watch - --questions-file examples/onboard.txt --mode none |
  tee start.jsonl |
  python3 examples/alerts.py onboard |
  tee review.jsonl
```

The [question file](../examples/onboard.txt) asks about the red lights and the front tire relative to a grid line. The [listener](../examples/alerts.py) needs a transition from behind the line to past it while the last light signal is red, within five seconds of seeing red. It emits a paper-only review event. Replay the listener with `python3 examples/alerts.py onboard < start.jsonl` without running inference again.

Line crossing can come later than first movement. Three votes at 5 FPS already span 400 ms. Camera motion, perspective, answer delay and the order in which two answers settle can all change the apparent order. [Review the original frames](../examples/README.md#starting-grid) before drawing conclusions. This pipeline places no orders.

## Handle real streams

- Use a streamable container such as MPEG-TS, fragmented MP4 or MP4 with its metadata up front. For an MP4 with metadata at the end, pass the file path to `spaniel watch` so FFmpeg can seek.
- The engine warms up before consuming input. A live producer may buffer or time out. For a live RTSP source, prefer the direct URL so the decoder connects after warmup.
- The CLI paces stdin in real time, including recorded video downloaded faster than playback. This can leave a live pipe behind if it starts with a backlog. Prefer a direct live URL when possible. The [Node reader](../sdk/typescript/README.md#watch-a-video-in-node) can drain buffered stdin with `sampling: "latest"`. A slow model or consumer can drop samples. Check the CLI summary on stderr or the Node result’s `dropped` count.
- For multiple measurements, use `spaniel watch - --questions-file examples/questions.txt` and [edit the file while it runs](guide.md#change-questions-while-watching). Numeric output accepts one question of the selected type. A mismatched edit leaves the last valid question active.
- Use `set -o pipefail` in Bash to surface upstream errors. For a direct camera URL add `--reconnect 3`. It clears stale signals and retries with bounded backoff. If the camera comes through a pipe, restart the producer and consumer together.

## Inspect each sample

With `jq` installed, follow the same ID while editing the count question in [questions.json](../examples/questions.json).

```bash
spaniel watch docs/media/warehouse.mp4 --mode none --questions-file examples/questions.json --raw |
  jq --unbuffered -c 'select(.kind == "frame") | {t: .time_ms, count: .answers.crew.value, version}'
```

For a low-volume signal use a moment as a pulse. A new crossing prints one line. A quiet frame prints nothing.

```bash
cat docs/media/warehouse.mp4 |
  spaniel watch - --mode none --moment "A worker crossed the tape" --output=binary |
  while read -r pulse; do printf 'Review this crossing\n'; done
```
