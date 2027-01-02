# Spaniel and Span-03

**Choose Spaniel if you want private inference, editable questions, shell pipelines or local search.** Choose Respan’s Span-03 if you prefer a hosted engine, managed streaming infrastructure or richer streaming SDKs across languages. Spaniel is an independent project.

[Try a local camera replay](../examples/README.md) · [Respan overview](https://www.respan.ai/docs/span-03/overview) · [Camera-trap trial](https://github.com/devanshuDesai/spaniel/wiki/Comparison-with-Span-03)

## What can I use today?

| Task | Spaniel | Span-03 public documentation |
| --- | --- | --- |
| Watch live | Files, FFmpeg addresses or stdin. Opt-in network retries. One shared local engine can serve multiple callers. The service admits eight streams by default and runs inference serially. | Hosted streaming. Eight concurrent streams by default. |
| Ask questions | Yes/no, [before and after](guide.md#ask-which-happened-first), counts up to 9+, choice, moment, boxes, approximate points and optional heatmaps. | Yes/no, count, moment, choice, points and boxes. Optional heatmaps. |
| Edit prompts | Stable IDs. Replace one prompt or the set without reopening the stream. Unchanged rows keep their votes. | Questions fixed at stream creation. |
| Read results | Default CLI changes or scalar pipes. `--raw` and manual clients deliver typed readings alongside filtered events. Per-question thresholds, vote windows, hold and expiry. | Raw results per processed frame by default, optional SDK filters. |
| Send frames | HTTP and WebSocket with JPEG/PNG. One in-flight request per stream. Python HTTP and TypeScript clients automatically retry the latest frame on a lost response. | WebSocket with VP9 or images, bidirectional acknowledgements and buffered replay across disconnects. |
| Investigate later | `spaniel history` for existing answers. `spaniel ask` for new questions over saved pictures. | Respan describes context carried through a stream. Its API fixes questions at stream creation. We have not verified an equivalent retrospective search. |
| Run and pay | Apache-2.0 code and default models. Bring hardware, power and storage. | Cloud. Advertised $0.20 per camera-hour at 5 FPS, 480p and one question. |
| Build an integration | [Python, including async](python.md), [TypeScript](../sdk/typescript/README.md), [HTTP frame clients for Go, Rust, C++ and Java](../sdk/README.md), [OpenAPI](openapi.yaml) and [Unix tools](pipes.md). | Python, TypeScript, Go, Rust, C++ and Java SDKs. |

Respan sources include the [announcement and pricing example](https://www.respan.ai/blog/introducing-span-3), [questions](https://www.respan.ai/docs/span-03/questions), [limits](https://www.respan.ai/docs/span-03/errors-and-limits) and [sampling settings](https://www.respan.ai/docs/span-03/parameters). A demo in the announcement can use additional tools. Check the API types before building around it.

See Respan’s [SDKs](https://www.respan.ai/docs/span-03/sdks) and [streaming protocol](https://www.respan.ai/docs/span-03/streaming-protocol) alongside [Spaniel’s protocol](api.md). The wire formats differ. A similar answer shape does not establish matching accuracy or throughput.

Spaniel’s points are peaks in a coarse text-conditioned map. They do not establish anatomical landmarks. Moment detection compares two samples and can miss an event that begins and ends between them. The [live playground](../examples/studio/README.md) uses the models. The [offline replay](../examples/replay.py) uses camera-specific color filters. Tracks, general multi-frame prompts and short text remain benchmark features.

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
