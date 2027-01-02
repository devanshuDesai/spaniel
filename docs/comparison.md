# Spaniel and Span-03

**Choose Spaniel if you want to keep camera footage on your own GPU server and build around a shell pipeline.** Respan’s Span-03 offers a managed streaming service with SDKs, structured location results and hosted infrastructure. Spaniel is an independent project.

[Try a local camera replay](../examples/README.md) · [Respan overview](https://www.respan.ai/docs/span-03/overview) · [Camera-trap trial](https://github.com/devanshuDesai/spaniel/wiki/Comparison-with-Span-03)

## What can I use today?

| Task | Spaniel CLI | Span-03 public documentation |
| --- | --- | --- |
| Watch live | One file or RTSP stream per process. Edit questions while watching. Stable changes as JSON lines. A disconnect ends the run. | SDK or WebSocket. Raw results per processed frame with optional filters. Eight concurrent streams by default. |
| Ask questions | Yes/no, [before and after](guide.md#ask-which-happened-first), count up to 9+ and multiple choice. | Yes/no, count, moment, choice, points and boxes. Optional heatmaps. |
| Investigate later | `spaniel history` for existing answers. `spaniel ask` for new questions over saved pictures. | Respan describes context carried through a stream. Its API fixes questions at stream creation. We have not verified an equivalent retrospective search. |
| Run and pay | Apache-2.0 code and default models. Bring hardware, power and storage. | Cloud. Advertised $0.20 per camera-hour at 5 FPS, 480p and one question. |
| Build an integration | [Pipe changes into Python](../examples/alerts.py). No bundled service or API. | Six SDKs and a streaming API. |

Respan sources include the [announcement and pricing example](https://www.respan.ai/blog/introducing-span-3), [questions](https://www.respan.ai/docs/span-03/questions), [limits](https://www.respan.ai/docs/span-03/errors-and-limits) and [sampling settings](https://www.respan.ai/docs/span-03/parameters). A demo in the announcement can use additional tools. Check the API types before building around it.

Spaniel’s benchmark engine also supports tracks, boxes, heatmaps, general multi-frame questions, short text and historical work between live frames. `spaniel watch` does not expose those features yet. The demo brackets come from the CPU color filters in [replay.py](../examples/replay.py).

## What does “memory” buy you?

Suppose you watched a delivery entrance yesterday. Asking when the door was open uses saved intervals if you asked about it live. Asking whether a white truck appeared uses the image index, even if nobody thought of trucks yesterday.

Recognizing the **same** driver hours later or understanding a sequence of handoffs is a harder problem. Spaniel has no demonstrated long-term identity matching. Its default search checks at most 64 selected pictures. Respan’s claim of whole-stream context does not establish accuracy on these tasks either.

## How fast and how accurate?

We don’t have a controlled head-to-head test. The following numbers describe Spaniel only.

- **Live.** A 16-bit, four-question run on an RTX 5090 at 5 FPS measured 32 ms median and 39 ms p99 from frame arrival to answers. Alert stabilization adds delay. A lighter workload met the limits at 10 FPS and passed two of three runs at 15 FPS. Respan accepts sampling targets up to 30 FPS for uploaded video. Neither a sampling setting nor a frame time establishes sustained alert throughput.
- **Search.** During the live run, retrospective questions over 922 pictures took 1.3 s median and 3.0 s at most. With 24 hours built from repeated videos the times were 1.5 s and 8.5 s. [Speed measurements](https://github.com/devanshuDesai/spaniel/wiki/Speed-on-an-RTX-5090)
- **Accuracy.** A separate CPU search over 24 hours of different video with a second verifier found at least one correct event for 48 of 55 positives. False positives affected 14 of 165 negative questions or 18 of 171 including ambiguous cases. A hit can have extra wrong events. Claude supplied the labels without human review, including one known mistake. [Search measurements](https://github.com/devanshuDesai/spaniel/wiki/Search-accuracy)

## Where to test before committing

- **Size and light.** In 50 camera-trap clips, Spaniel named the animal in 53/55 clear pictures and 4/46 difficult pictures using a choice list. The mix of clear and difficult subjects in Respan’s sample is unknown.
- **Spatial detail.** A parked black car can satisfy “black car on the road.” Include the distinction that matters, such as “driving in the traffic lane.”
- **Repetition.** Many similar events can fill the search budget. Try shorter time windows. An internal backfill test got 42/49 event counts right. Five of seven mistakes involved distant people and vehicles.

For a fair trial, use identical clips, questions and frame times. Label starts, ends and negative periods by hand. Compare missed events, false alerts per hour and time to the first stable alert. Report resolution, hardware and cost for the same number of questions.
