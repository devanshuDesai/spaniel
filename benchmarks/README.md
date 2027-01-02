# Benchmarks

These scripts measure the speed of the engine, and they compare its compiled programs with the original models. The [wiki](../../../wiki/Speed-on-an-RTX-5090) has the results.

## Measure your GPU

You need the packages (`pip install -e ".[engine,dev]"`), the models (`spaniel models`), and an `ffmpeg` with the decoder `h264_cuvid` and the encoder `libx264`. Make the test video first. It downloads five videos and needs about 2 GB of disk.

```bash
bash benchmarks/get_test_video.sh
```

```bash
python -m benchmarks.live_load --video data/test_video.mp4 --frames 3000 --out out/live.json
```

The run takes about 10 minutes and the start. `T0` in the result says if your GPU is fast enough: 99% of the frame jobs take 150 ms or less, the engine is busy for 70% of the time or less, and 99% of the other jobs are in time.

Please send the result file with the issue template "Result on your GPU".

## Scripts

`python -m benchmarks.NAME --help` shows the options.

| Script | What it answers |
| --- | --- |
| `live_load` | Does the engine keep up in real time, with all functions? |
| `with_second_model` | The same, with a second model that confirms the events. `get_second_model.sh` gets it |
| `check_equal` | Do the compiled programs give the answers of the original models? |
| `check_tracker`, `check_low_bit` | The same question for the masks of the tracker, and for 4-bit and 8-bit |
| `bench_frame_job`, `bench_gap_jobs` | How long does each part take? |
| `eager` | How long does each part take without compiled programs? |
| `make_low_bit_ranges` | Makes the numbers that 4-bit needs, for a new model |

`clients` and `late_list` are parts of `live_load`.

## The live run with all functions

`--late-store` is a picture memory. [evals](../evals/README.md) tells how to make one.

```bash
bash benchmarks/get_second_model.sh second_model
```

```bash
python -m benchmarks.with_second_model --server-dir second_model -- \
  --video data/test_video.mp4 --frames 2950 --late-store data/search_new/store --late-questions evals.search.questions_new \
  --backfill "Does a person in a purple coat stand at a bus stop?" \
  --open-phrase "Is there a person? What is the person doing?" --out out/live.json
```

`--low-bit fp4` uses 4-bit products. This is an experiment. It fails our test of equal answers: for 7% of the answers for single frames, another option has the highest probability, and 4% of the answers that a user sees change. It needs an RTX 50 GPU and the PyTorch version of its kernels:

```bash
pip install torch==2.13.0 torchvision==0.28.0 --index-url https://download.pytorch.org/whl/cu130
```
