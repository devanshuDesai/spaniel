# Local video playground

Change the question while the clip is running. Watch individual frame readings settle into a stable count, switch to a moment detector or inspect locations on the image. This example uses the [TypeScript SDK](../../sdk/typescript/README.md) and your local model.

![Spaniel’s video playground paused on two warehouse workers before inference starts](../../docs/media/playground.jpg)

## Run

Start in the repo root after [installing the engine and models](../../docs/install.md). You need Node 22.4+ and a browser with H.264 support. The browser and Spaniel should run on the same computer.

```bash
source .venv/bin/activate
python -m pip install -e ".[engine,server]"
spaniel models --check
spaniel serve --mode none --origin http://127.0.0.1:5173
```

In another terminal at the repo root, build the SDK and start the example.

```bash
cd sdk/typescript
npm ci
npm run studio
```

Open [127.0.0.1:5173](http://127.0.0.1:5173). Use **Local engine** to check the port or enter the optional bearer token for this tab. Keep both services on loopback. The static server exposes only the app, SDK modules, three sample videos, font and logo. Stop both processes with Ctrl-C.

## Try one clip three ways

1. Select **Warehouse** and press **Run**. Watch **Frame** for the current count and **Stable** for the filtered answer.
2. Without restarting, pick **Yes / no** and apply the suggested question about the tape. The prompt version advances. The new question collects its own votes.
3. Pick **Boxes**, use `person` and click **Apply change**. Enable the heatmap to see where the phrase scores highly. The boxes and map come from separate models.

Try **Before / after** on **Parking lot** from the start. The suggested question asks whether the red car entered the bottom third before it reached the top third. The two time ranges follow the clauses in the question. Overlap or a missing event gives an unknown verdict. This preset uses the same [yes/no event ordering](../../docs/guide.md#ask-which-happened-first) as the CLI.

**Open video** uses a file from your device. The page resizes frames to a maximum long edge of 1,600 pixels and sends JPEGs to the local service. Playback steps through samples at the configured rate or as fast as the model permits. It can lag wall time. A paused stream may expire. Press Run again to open a fresh stream if that happens.

If you edit during a frame, the playground applies the latest submitted change after the frame finishes, even if you pause. A lost reply pauses playback while the app checks which question and frame the engine accepted. Review the status, then apply your draft or resume. A missing frame result leaves a gap in the export. Earlier results stay available. If the engine processed the final frame, the playground collects the end result before offering Replay.

**Save JSONL** exports up to the most recent 5,000 result packets, including the question text and readings. Save before seeking, restarting or changing clips, which clears the session log. The service does not store a recording. [How to interpret the results](../../docs/api.md#results)

If you don’t have the model or GPU yet, try the [offline replay](../README.md#replay) with the same clips and a fixed set of CPU measurements.
