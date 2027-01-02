# Evals

These scripts measure how often the answers are right. The wiki has the results for [the search](../../../wiki/Search-accuracy) and for [the live answers](../../../wiki/Hands-on-trial).

The questions and their known answers are in this folder. The videos are not: the scripts download them. Some of these videos have no open license, so use them for your own test only. [docs/licenses.md](../docs/licenses.md) has the details.

**An AI model (Claude) wrote the questions and set the known answers from the pictures.** No person has checked them all. If you find a wrong one, please open an issue.

## Questions about the past

You need the packages (`pip install -e ".[engine,dev]"`), the models (`spaniel models`), and `ffmpeg`. Get the videos of the question set `questions_new`. This is about 1 GB:

```bash
bash evals/search/get_new_videos.sh data/search_new
```

Make a picture memory from them:

```bash
python -m evals.search.check_search --part build --questions evals.search.questions_new --clips data/search_new/clips --store data/search_new/store
```

Ask all questions and grade the answers:

```bash
python -m evals.search.check_search --part ask --questions evals.search.questions_new --store data/search_new/store --out out/search_new.json
```

This is one short set, without a second model. The numbers in the README of the project come from the longer test below.

### The test with 24 hours

It needs both sets of known videos and 24 hours of other camera video. The history is about 45,000 pictures. On a CPU, each question takes more than a minute.

1. Make the clips of the first set (see "Live answers" below: the test video, and then `make_clips`). Then make its picture memory:

   ```bash
   python -m evals.search.check_search --part build --store data/search_first
   ```

2. Get the history, and put the known videos into it:

   ```bash
   python -m evals.search.get_history --models-dir models --out data/history
   ```

   ```bash
   python -m evals.search.long_history --part build --history data/history --known data/search_first data/search_new/store --store data/long
   ```

3. Ask the questions. Do this for each of the five question sets. The published test ran on a CPU. Without `--device cpu`, the scripts use the GPU, and some answers can differ:

   ```bash
   python -m evals.search.check_search --part ask --questions evals.search.questions_third --store data/long --device cpu --out out/third.json
   ```

4. Let the second model confirm the events. `benchmarks/get_second_model.sh` gets it:

   ```bash
   python -m evals.search.check_confirm --result out/third.json --model second_model/onejev-4b --store data/long --device cpu --out out/third_confirm.json
   ```

5. **Look at the pictures of each event from step 3,** also of the events that the second model removes. For the sets `questions_controls`, `questions_third`, and `questions_fourth`, the count `false_yes_on_controls` is not the result:
   - The 20 questions of `SEEN` in the third and the fourth set are about things that do occur. They have their own count.
   - If a thing really occurs in the history, its question leaves the count.
   - If the pictures cannot decide a question, it is unclear. There were 6 such questions, and 4 of them had a "yes" after step 4. Without them, the result is 14 of 165. With them, and each "yes" as wrong, it is 18 of 171.

The wiki has our judgments in `results/search/long/*_judged.json`.

| File in `evals/search` | What it does |
| --- | --- |
| `check_search` | Asks questions with known answers, and questions about things that never occur |
| `check_confirm` | Lets a second model confirm the events that the first one found |
| `check_backfill` | Compares counts and durations with the known values |
| `get_history`, `long_history` | Put the known videos into 24 hours of other camera video |
| `questions`, `questions_new` | Two sets with known events |
| `questions_controls`, `questions_third`, `questions_fourth` | Three sets for the test with 24 hours. The rules in their first lines are from before the run |
| `text_questions` | Questions with a short text as the answer |

## Live answers

20 short clips go through the engine in real time. `score` compares each answer with the known one. The scripts need `curl` and an `ffmpeg` with the encoder `libx264`.

```bash
bash benchmarks/get_test_video.sh
```

```bash
python -m evals.trial.make_clips --out data/demo
```

```bash
python -m evals.trial.run --out out/trial
```

```bash
python -m evals.trial.score out/trial
```

`evals.trial.replay` applies changed rules to a stored run in seconds. `evals.trial.short_events` measures how short an event can be at each frame rate.
