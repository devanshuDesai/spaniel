# Changes

The format is [Keep a Changelog](https://keepachangelog.com/en/1.1.0/). The versions follow [Semantic Versioning](https://semver.org).

## [Unreleased]

### Changed

- The command is now `spaniel`. Reinstall the package to refresh the executable and update existing pipelines.

### Added

- [Python and async clients](docs/python.md), a loopback [HTTP and WebSocket API](docs/api.md), and [clients for TypeScript, Go, Rust, Java and C++](sdk/README.md). Edit questions without interrupting the video. Retry the last frame or refresh a stream after a lost edit reply.
- A [local playground](examples/studio/README.md) for trying prompts on real clips, inspecting evidence and exporting JSON Lines.
- [Moment pulses, boxes, points and heatmaps](docs/api.md#questions), per-question filters, raw frame results and opt-in camera retries. Node readers can keep the latest waiting sample and report drops.
- [Installation from scratch](docs/install.md), a [CLI reference](docs/reference.md), and livestream recipes.
- `spaniel models --list` prints download sizes. `spaniel models --check` verifies local files offline. The installer fetches only missing or mismatched files.

- [Before and after questions](docs/guide.md#ask-which-happened-first) in `spaniel watch`, binary pipes and `spaniel ask`, with time ranges for both events.

- [Unix filters](docs/pipes.md) for video on stdin, one binary value or count per stable change, and JSON Lines for multiple questions.

- `spaniel watch --questions-file` reloads plain-text questions during playback. Unchanged questions keep their votes.
- Seven replay presets, an interactive race-start review and an onboard listener for authorized recordings.

- Three real camera recordings, animated README examples and an [offline viewer](examples/README.md) for CPU examples and local model logs.
- A [CLI guide](docs/guide.md) covering change events, history and troubleshooting.

- The `spaniel` command includes `models`, `watch`, `pipe`, `serve`, `ask` and `history`.
- The package `vqengine`, with the engine, and the package `vqcore`, with the rules and the stores.
- `benchmarks` for speed, and `evals` for accuracy. The [wiki](../../wiki) has the results.
- Video of any size. Before, the engine needed 1920 by 1080.
- License, rules for contributors, and automatic tests.

### Corrected

- Expired votes can no longer confirm an answer during a stall. Custom score thresholds use the original score before display rounding.
- Gaps and reconnects preserve moment cooldowns. Timing out a manual async operation closes its stream and allows the caller to await cleanup again.
- The playground keeps the latest submitted edit while paused and recovers the next frame position after a lost reply.
- Closing the decoder releases its pipes and clears references to old frame buffers before the next connection.
- A video that the CPU decodes had a delay of one frame for each core. It has no such delay now.
- `spaniel ask` needs the package `protobuf`, and the installation did not include it.
- After a crash, an answer that stayed the same for hours keeps its time. Before, its time could become zero.
- The answers become unknown when a camera stops to send frames, and a decoder that fails gives an error. Before, both looked like the end of the video.
- A search does not join two events across a picture with the answer "no", and a backfill does not join two events across a time that the user deleted.
- A picture without content, for example from a covered camera, has no answer to any question. Before, this was true for yes/no questions only, and not for `spaniel ask`.
- The end of `spaniel watch` shows the number of lost pictures, also after Ctrl-C.
- A stop of the process that writes the pictures gives an error at the next picture.
- A normal stop (SIGTERM) ends `spaniel watch` also when a shell script started it in the background, and it does not lose the last pictures.
- A stop of `spaniel watch` waits for the end of the current frame. Before, Ctrl-C could lose the picture of the last answer, and a second Ctrl-C could leave an answer without an end.
- An address with `https://` uses an encrypted connection. Before, `https://` was ignored.
