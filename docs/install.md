# Install Spaniel from scratch

[README](../README.md) · [Command reference](reference.md) · [Connect a livestream](pipes.md#connect-a-livestream) · [Troubleshooting](#if-setup-stops)

Choose where to start. The sample videos come with the checkout. You can run the first two options without downloading any model.

| Goal | What you need | First step |
| --- | --- | --- |
| See the answers change | A browser that plays H.264 | [Download the ZIP](https://github.com/devanshuDesai/spaniel/archive/refs/heads/main.zip), extract it and open `examples/replay.html` |
| Test video decoding and shell pipelines | Linux, Python 3.11+ and FFmpeg | [Prepare Linux](#prepare-a-linux-machine), then [run the CPU replay](#run-the-cpu-replay) |
| Ask your own questions | Linux, an NVIDIA GPU with a compatible driver, Python 3.11+, FFmpeg and internet for setup | [Prepare Linux](#prepare-a-linux-machine), then [set up the engine](#set-up-the-engine) |
| Build a local app | Same engine setup. Node 22.4+ for the TypeScript examples | [Enable the SDKs and service](#enable-the-sdks-and-service) |

The benchmarks use an RTX 5090. We haven’t established a minimum VRAM requirement or verified a 16 GB card. The default model files take **10.19 GB on disk**. Allow extra space for PyTorch, installation caches and any pictures you save. The smaller model set takes **5.57 GB**. These sizes don’t predict GPU memory use.

## Prepare a Linux machine

The commands below use Bash. On Ubuntu 24.04, install the system tools first.

```bash
sudo apt update
sudo apt install git python3 python3-venv python3-pip ffmpeg build-essential
python3 --version
ffmpeg -version
```

On other distributions, install the equivalents and check that Python is at least 3.11. If you downloaded the ZIP, open a terminal in the extracted folder and skip the clone.

```bash
git clone https://github.com/devanshuDesai/spaniel.git
cd spaniel
```

Create a private Python environment inside the checkout. Run the remaining commands from this folder. In a new terminal, return here and run `source .venv/bin/activate` again.

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
```

## Run the CPU replay

Optional. This checks Python, the command installation and FFmpeg on a real warehouse clip. The replay uses fixed pixel rules for the bundled recordings. The engine in the next step accepts new questions.

```bash
python -m pip install -e .
spaniel models --list
python examples/replay.py warehouse --output=int
```

Expect five lines containing `0`, `1`, `2`, `1` and `0`. Try the [other six presets](../examples/README.md#cpu-baseline) or continue in the same environment.

## Set up the engine

Check that `nvidia-smi` shows the GPU. If it’s missing, follow the [NVIDIA Linux driver instructions](https://docs.nvidia.com/datacenter/tesla/driver-installation-guide/) for your distribution first. For a rented GPU, choose a Linux image with a working NVIDIA driver.

```bash
nvidia-smi
python -m pip install -e ".[engine]"
python -m pip check
spaniel --help
python -c 'import torch; print(torch.__version__, torch.version.cuda); print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CUDA unavailable")'
```

Look for the GPU name. If you get `CUDA unavailable`, check the driver and use the [PyTorch installation selector](https://pytorch.org/get-started/locally/) to install a matching CUDA build of PyTorch and torchvision in this environment. Spaniel requires PyTorch 2.13 or newer. Repeat the checks before downloading the weights. CPU inference can fall behind a live camera.

### Download the models

Stay in the checkout. Spaniel creates `./models`, gets the pinned public revisions from Hugging Face and verifies each file against the [bundled SHA-256 checksums](../src/vqengine/models.lock.json). No manual weight selection or hosted inference account is required.

```bash
spaniel models --list
spaniel models
```

Wait for four lines ending in `is correct`. The default set includes Qwen3-VL-4B, the picture encoder, detector and tracker. The optional 2B model appears in the inventory and downloads only when selected. Run `spaniel models --check` anytime to verify local files offline. Run `spaniel models` again to fetch missing or damaged files.

### Ask your first question

```bash
spaniel watch docs/media/warehouse.mp4 --mode none \
  --count "How many workers are visible?"
```

The first stable count and later changes appear as [JSON Lines](reference.md#read-the-output). The end-of-run summary on stderr reports frames processed, dropped frames and lost pictures. Answers may differ from the CPU replay. No camera, API key or memory folder is needed for this run.

Try changing just the question. This time the pipe receives one number per stable change.

```bash
cat docs/media/warehouse.mp4 |
  spaniel --output=binary "Are both workers right of the tape?" --mode none
```

For long streams, omit `--mode none` to enable compilation on CUDA. See [live edits](guide.md#change-questions-while-watching), [YouTube and webcams](pipes.md#connect-a-livestream) and [saving answers](guide.md#choose-what-to-keep).

## Smaller model or separate disk

Use this **instead of the default download** for the smaller set. `--only` takes model keys. `--decision` takes the actual folder name. Keep both the model root and decision selection consistent for `watch`, `pipe`, `serve` and `ask`.

```bash
MODEL_DIR="$HOME/spaniel-models"
spaniel models --models-dir "$MODEL_DIR" --only decision_small,heatmap,detector,tracker
spaniel watch docs/media/warehouse.mp4 --mode none \
  --models-dir "$MODEL_DIR" --decision Qwen3-VL-2B-Instruct \
  -q "Is anyone wearing an orange vest?"
```

For an offline machine, install the engine and transfer the complete model directory from a connected installation of the same revision. For the 2B set, verify with `spaniel models --models-dir "$MODEL_DIR" --only decision_small,heatmap,detector,tracker --check`. Use the default precision on an offline host. Experimental low-bit kernels require a separate download.

## Enable the SDKs and service

The [in-process Python client](python.md) is included in `.[engine]`. Run the next commands from the checkout with the environment active if you want to share the loaded models across applications.

```bash
python -m pip install -e ".[engine,server]"
spaniel serve --mode none
```

In another terminal, run `curl -fsS http://127.0.0.1:8765/health`. Check for `"status": "ok"`. The first stream warms the models. Try the [HTTP walkthrough](api.md), [TypeScript package](../sdk/typescript/README.md) or [Go, Rust, Java and C++ examples](../sdk/README.md). A second Python process that only submits images needs the base package, `python -m pip install -e .`.

For the [local playground](../examples/studio/README.md), stop the service and relaunch with `--origin http://127.0.0.1:5173`. This permits that browser app to send frames. You can still use the CLI and in-process Python without running a service.

## If setup stops

| Symptom | What to do |
| --- | --- |
| `spaniel: command not found` | Activate the environment in the repo root, then reinstall with `python -m pip install -e ".[engine]"`. Reinstall after upgrading from the previous command name too. |
| `No matching distribution` | Check Python and Linux architecture, upgrade pip and check that your package index supplies the [required versions](../pyproject.toml). |
| Download stops or returns 403 | Check disk space and access to Hugging Face and its file servers. Rerun the same model command. A blocked network requires a connected machine for the download. |
| A model is missing after setup | Check `pwd` and `spaniel models --list`. The default is relative to the working directory. Use the same `--models-dir` every time. |
| Missing FFmpeg or an unsupported codec | Check `ffmpeg -version` and `ffmpeg -decoders`. Try passing the file path directly if playback from stdin fails. |
| Little or no output | Run the local warehouse clip first. Check stderr for dropped frames, try the smaller model and see [runtime troubleshooting](guide.md#troubleshooting). |
