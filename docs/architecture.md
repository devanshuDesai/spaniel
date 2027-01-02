# How Spaniel watches video

[Try the CLI](guide.md) · [Live load test](../benchmarks/README.md) · [Accuracy tests](../evals/README.md)

The same frame can answer several questions. Spaniel computes its visual features once for the decision model and isolates each question with an attention mask. Changing the question text within the token budget preserves the compiled tensor shapes.

The diagram shows the full benchmark engine. The CLI runs the live path in `spaniel watch` and loads separate models in `spaniel ask`. Tracking, short text and scheduling historical jobs between frames are available in the benchmarks.

```mermaid
flowchart LR
  V[Video] --> S[source] --> E[engine: frame job]
  E --> A[answer state] --> I[(interval store)]
  E --> W[picture writer] --> P[(pictures and vectors)]
  E -. free time between two frames .-> G[gap jobs]
  P --> G
  Q[question about the past] --> G --> R[answer with times]
```

## The two packages

`vqcore` has the rules and the stores. It uses the standard library and numpy, so its tests need no GPU. `vqengine` has the models. It imports `vqcore`, and `benchmarks` and `evals` import both. No import goes in the other direction. `tests/test_watch.py` checks this.

## One frame

1. `source` reads frames from ffmpeg in real time. The engine takes the newest frame, and a frame that waits too long is dropped.
2. `engine.Engine.frame` copies the frame to the GPU one time. `images` makes the inputs of all models there.
3. `fixed_pass` answers the single-frame questions in one pass. The picture and the system text come first, and each question is a row after them. The rows do not see each other. The answer is the probability of each option, so the model writes no text.
4. The picture encoder gives a heatmap for each phrase and the vector for the search. The tracker follows the known objects.
5. One copy brings all results to the CPU.
6. `vqcore.answer_state` makes the stable answer. A yes/no answer or a choice needs 3 frames that agree, and a choice also needs more than half of the votes. A count is the middle value of the last frames, from 3 frames or more. An answer without new evidence becomes "not known".
7. `vqcore.intervals` stores each stable answer with its start and its end. `picture_writer` stores a small picture and its vector, in a process of its own.

The frame passes have fixed shapes. The CLI warms the initial question budget before opening the source. With [live edits](guide.md#change-questions-while-watching), the engine reuses those tensors for new text. A switch to a different budget may need a first compilation. The stream keeps running. Unchanged rows retain their answer state and interval trackers.

### Event order

For a [before/after question](guide.md#ask-which-happened-first), `watch.Answers` ignores the single-frame vote. `Engine.compare` takes the cached visual tokens and deep-stack features from the frame three samples back and the current frame. One extra text pass per pending question scores two independent prompts against both images in chronological order. Each yes or no vote needs at least 0.6 of the three-option probability. `vqcore.temporal.EventOrder` keeps the time range of the first positive comparison in each confirmed run. It compares the two ranges only after both runs reach three votes. No joint probability is inferred.

`spaniel ask` uses the same rule on pairs of saved pictures. It bypasses the similarity index because the order of the samples matters. Neither this scan nor the extra live text passes are included in the single-frame benchmarks.

## The time between two frames

`vqcore.scheduler` runs other work there, in stages of a few milliseconds. The scheduler starts a stage when its estimated duration fits before the next frame with 10 ms to spare. An overrun can still delay the next frame. The jobs are: a window of several frames, the detector, the start of a track, short texts, and questions about the past (`late_jobs`, `late_questions`).

## A question about the past

1. `encoder` makes a vector from the question or from the phrase.
2. `vqcore.search` compares it with the vectors of all pictures in the time range, and selects up to 40 pictures of different moments.
3. The decision model looks at them. A "yes" needs a probability of 0.6 or more, and the picture before or after it must also have a "yes". A picture with no other picture within 5 seconds needs 0.9 or more. The model then looks for the start and the end of each event. It looks at 64 pictures at most for one question.
4. A second model, if there is one, looks at the first and the last picture of each event. Without it, there are more wrong events.

A count or a duration needs all pictures of the range and not only the best ones. `vqcore.backfill` does this.

## Modules

| `vqcore` | Function |
| --- | --- |
| `answer_state` | From raw answers to one stable answer. Also the stable text of an open phrase |
| `intervals` | The events, their store, and the questions about it: count, duration, first, last, before, during |
| `pictures`, `vectors` | The pictures on disk with their rate, window, and disk limit. The vectors in one plain file for each day |
| `search`, `backfill` | Events of the past from a few pictures, and counts from all pictures |
| `scheduler` | Which stage runs in the free time, and what happens under load |
| `objects` | Which boxes are the object, when a track starts and ends, and its direction |
| `settings` | The settings of the user, and the highest frame rate for a GPU |
| `recorder`, `records`, `journal`, `recordslog`, `slots`, `stats`, `timemodel` | The records for other programs. The benchmarks use them, and no server sends them yet |

| `vqengine` | Function |
| --- | --- |
| `cli`, `watch`, `ask`, `memory` | The command `spaniel`, and the folder of a memory |
| `engine` | The frame job and the gap jobs, with all compiled programs |
| `questions` | The text of each type of question, and how to read its answer |
| `library` | The models as the library `transformers` runs them. The compiled programs start from these |
| `fixed_pass`, `staged_pass`, `short_text` | The decision model with fixed shapes, in stages, and for short texts |
| `low_bit`, `low_bit_ranges` | The 4-bit and 8-bit products, and the numbers that they need for each model |
| `detector`, `tracker`, `live_tracks`, `encoder`, `images` | The other models, and the pictures for them |
| `source`, `picture_writer`, `servers` | ffmpeg, the disk, and the client for a second model |
| `late_jobs`, `late_questions` | Questions about the past inside the live run |
| `startup` | Checks at the start: the compiled programs must give the stored answers |
| `models`, `lock` | The models, their licenses, and their checksums |
| `runtime` | The clock, the compile step, and counters |

## Rules of the records

These rules decide rare cases of the records log and the interval store. `api` is the process that will send the records to other programs. The tests have one case or more for each rule.

- A count and a choice need the same minimum number of votes as a yes/no answer.
- The end of a hold time is examined one time. A change from unknown to a known value also waits for it.
- A deletion in the records log removes the record types that hold measured data: observation, event, interval,
  statistics, and audit sample. The records of the structure stay.
- The time range of a deletion is half-open. An interval is in the scope as a whole, with each revision. The engine
  closes each open interval at the end of the range with the end cause `deleted`, and it starts a new interval there.
- A store can find an interval open at the time of a deletion, with a start before the range. The store keeps that
  interval out of each result and decides when the end is known. The end is the closing revision. With no closing
  revision, it is the end of the run, and for a run that ended with a loss, that is the time of its last committed
  record. An interval with no length is one moment.
- The engine handles a deletion for a range that ends in the future when its time reaches the end of the range,
  and only in the run that was live at the time of the deletion. A run that starts later is not covered.
- The interval store uses the rule of the log for a covered run. `api` tells the store the host time of each run
  start. The store treats a run with no known start as covered.
- A call with a used operation ID and a different stream or time range is refused.
- The end of a run that ended with a loss is the time of the last record that `api` accepted. A record that a
  deletion dropped at once counts also.
- When a cleanup removes a gap row, the boundary "history is complete from" moves to the end of that gap.
- A stored row of the records log holds the body and a few numbers. The envelope fields that repeat are stored one
  time for each combination. The JSON form of a record is 1,024 bytes or less. A stream name and a question ID have
  64 bytes at most in UTF-8.
- A change of the system configuration closes no interval. It ends the fragments and writes one `config` record.
- A gap record is written when the gap ends. A second gap inside 2 seconds extends the record that waits. A slot in
  a gap has the reason `stale_evidence`.
- The journal keeps the records of a run that ended until `api` confirms them. A run with no committed record gets no
  loss record.
- A backward step of the camera clock of 2 seconds or less gives no gap record. The event time continues above the
  highest time, and the uncertainty is the total offset at least. A larger jump gives a gap, also across a reconnect.
  A larger backward step gives a gap record with no length, because the event time continues.
- A gap record starts at the start of its run at the earliest.
- A question with a detector source or a window source gives the period of that source. The limit for old evidence
  uses it.
