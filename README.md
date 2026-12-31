# Spaniel

[![tests](../../actions/workflows/tests.yml/badge.svg)](../../actions/workflows/tests.yml)
[![License: Apache 2.0](https://img.shields.io/badge/license-Apache--2.0-blue.svg)](LICENSE)

The open, local alternative to Span-03. Spaniel watches live video on your own GPU, answers questions in plain English, and remembers what it saw.

- **Live:** "Is there a person at the door?" gets a running answer, on 5 or more frames each second.
- **Past:** "Was there a white truck?" searches stored pictures, also for a question that nobody asked at that time.
- **Local:** by default, the video stays on your computer. [SECURITY.md](SECURITY.md) names the exceptions.
- **Free and open source:** the code and the default models have the Apache License 2.0.

[Span-03](https://www.respan.ai/blog/introducing-span-3) is a closed model of Respan. Spaniel has no connection to Respan.

> **State: alpha.** The engine works on an RTX 5090. No one has tested it on a card with 16 GB. There is no server, no API, and no user interface yet, only the command `vq`.

## Start

You need Linux, an NVIDIA GPU, Python 3.11 or later, and `ffmpeg`. The models need 10.2 GB of disk.

```bash
git clone https://github.com/devanshuDesai/spaniel && cd spaniel
```

```bash
python -m venv .venv && . .venv/bin/activate
```

```bash
pip install -e ".[engine]"
```

```bash
vq models
```

Watch a file or a camera. Each start compiles the models, which takes one to two minutes on an RTX 5090. `--mode none` starts faster and runs slower.

```bash
vq watch rtsp://camera/stream -q "Is there a person at the door?" --count "How many cars are there?" --memory ~/vq-memory
```

The folder of `--memory` has pictures from your camera. Keep it outside the repository.

Each change of an answer is one line:

```json
{"time": "2026-12-29T09:14:02.400-08:00", "question": "Is there a person at the door?", "answer": "yes", "p": 0.97}
```

Ask about the past, also while `vq watch` runs. This command loads its own copy of the models in 16-bit, so it needs about 9 GB more GPU memory. With `--device cpu` it needs none, and it is much slower. The answer is `yes`, `not found`, or `unknown`, and never `no`: the search looks at some of the pictures, and not at all of them.

```bash
vq ask ~/vq-memory "Is there a white truck?" --find "a white truck" --last 24h
```

```bash
vq history ~/vq-memory --last 24h
```

`vq watch --help` shows the other options, for example questions with a list of answers.

## Settings

Copy [settings.example.toml](settings.example.toml), and give it to `vq watch` with `--settings`.

- **Memory:** no time limit by default. You can set a window of 24 hours or more. Old pictures become fewer after 60 days, or when the disk limit (500 GB by default) comes near.
- **Frame rate:** 5 to 30 frames each second. An event must be visible in 3 frames, which is 0.6 seconds at 5 frames each second. A higher rate finds shorter events.

## Results

Measured on one RTX 5090 with Qwen3-VL-4B in 16-bit, at 5 frames each second. All functions ran at the same time: 4 questions on each frame, tracks, questions about the past, short texts, and a second model that confirms events.

| | |
| --- | --- |
| From a frame to its answers, median / 99th percentile | 32 / 39 ms |
| Time that the engine is busy | 37% |
| Answer to a question about the past, median / longest | 1.3 / 3.0 s |

A separate test asked about 24 hours of stored pictures, on a CPU:

- For 48 of 55 questions about things that occurred, the search found one correct event or more. The same answer can also have wrong events.
- For 14 of 165 things that never occurred, it gave a wrong "yes", or for 18 of 171 if the unclear results count as wrong.
- An AI model (Claude) wrote the questions and judged the answers. No person checked them, and one of the 55 has a wrong label.

The [wiki](../../wiki) has all results with their conditions, also the experiments that failed. [benchmarks](benchmarks/README.md) and [evals](evals/README.md) have the scripts. [docs/comparison.md](docs/comparison.md) compares the features with Span-03. No fair test of the two systems exists.

## Known limits

- **A card with 16 GB:** by estimate, only the experimental 4-bit mode is fast enough for the frames, and the time for questions about the past is short.
- **`vq watch` does less than the engine can do.** Tracks, windows of several frames, short texts, and questions about the past inside the live run work only in the benchmarks today.
- **`vq ask` uses a second model only with `--second-url`.** The results above used one. Without it, there are more wrong events.
- **`vq ask` can show one long event as several short ones.** A search looks at 64 pictures at most. A thing that stays for a long time, for example a parked bus, can use all of them.
- **Small, dark, or distant things** are often missed. Counts of distant persons are weak.
- **`vq watch` stops when a camera disconnects.** It does not connect again by itself.
- **One stream for each process.** Nobody tested two streams on one GPU.

## Help wanted

These have the most value for users. Open an issue before you start a large one.

1. A result from another GPU, most of all from a card with 16 GB. `benchmarks/README.md` has the command.
2. A new connection after a camera disconnects.
3. The functions of the engine that `vq watch` does not have yet.
4. A local API, so that other programs can get the answers.

[CONTRIBUTING.md](CONTRIBUTING.md) explains how to set up the tests and what a change needs. Read [SECURITY.md](SECURITY.md) before you use a real camera.

## How it works

One frame goes to the GPU one time. A vision-language model answers all questions together, a picture encoder makes the search vector, and a small set of rules makes a stable answer from several frames. All programs have fixed shapes and are compiled, so each frame needs the same time. [docs/architecture.md](docs/architecture.md) explains the parts.

| Folder | Content |
| --- | --- |
| `src/vqcore` | The rules and the stores, without a model: stable answers, events, pictures, search, scheduler |
| `src/vqengine` | The engine with the models, and the command `vq` |
| `benchmarks` | Tests of speed, and equality tests against the original models |
| `evals` | Tests of accuracy, with their questions |
| `docs` | Architecture, comparison, and licenses of the models |

## The name

A spaniel is a dog that watches your home and lives with you. Ours is called Argos, after two figures in Greek myth: the giant with a hundred eyes, and the dog that recognized Odysseus after 20 years.

## License

[Apache License 2.0](LICENSE). `vq models` downloads the models from their own repositories, and each one has its own license. The default models all have Apache-2.0. [docs/licenses.md](docs/licenses.md) has the list. This is not legal advice.

The engine uses [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL), [TIPSv2](https://github.com/google-deepmind/tips), [OmDet-Turbo](https://github.com/om-ai-lab/OmDet), and [EdgeTAM](https://github.com/facebookresearch/EdgeTAM).
