# This project and Span-03

This page is from December 30, 2026. It compares features. **No fair test of the two systems exists.** Span-03 runs only in the cloud of Respan, in early access. Respan published small tests without a list of the clips.
[One review](https://theindependentai.com/news/2026-12-10/span-03-real-time-vision-hype) says that there is no technical report and no definition of "unlimited memory".

The column for Span-03 comes from [the page of Respan](https://www.respan.ai/blog/introducing-span-3). The column for this project comes from our tests with the default model in 16-bit. **The tests had different conditions,** and the table names them. The [wiki](../../../wiki) has the details.

| | Span-03 (its own claims) | This project |
| --- | --- | --- |
| Code and weights | Closed | Open, with permissive licenses |
| Where it runs | Cloud of Respan | One local GPU. By default, the video does not leave the computer |
| Price | $0.20 per hour for one camera at 5 frames per second, 480p, and one question | No price for each hour. The GPU and its power cost money |
| Time from a frame to its answers | Not published | 32 ms median, 39 ms for the 99th percentile. RTX 5090, 5 frames per second, all functions |
| Higher frame rates | Not published | RTX 5090, without questions about the past, short texts, and the second model: 10 frames per second met the limits. 15 met them in two of three runs |
| Time for a question about the past | Not published | RTX 5090, all functions. 922 stored pictures: 1.3 s median, 3.0 s longest. 24 hours of pictures, made from repeated short videos: 1.5 s and 8.5 s |
| Test of the memory | Not published | CPU, 24 hours of different videos, with a second model. For 48 of 55 questions about known events, the search found one correct event or more, and sometimes wrong ones too. 14 of 165 questions about things that never occur got a wrong "yes", or 18 of 171 with the unclear ones as wrong. No person checked the labels |
| Questions | Yes/no, number, choice, short text, click position | Yes/no, number, choice, short text. **No click position** |
| Where in the picture | Box and heatmap | Box, track, and heatmap |
| Memory | "Unlimited", with no definition | No time limit by default. All pictures stay for 60 days. After that, or when the disk limit comes near, older pictures become fewer. A search finds events of the past, with their times |

The command `vq watch` does not have all of these functions yet: boxes, tracks, heatmaps, and short texts work only in the benchmarks.

## What Span-03 has and this project does not have

1. A hosted API.
2. The position and the time of a mouse click in a screen recording.
3. A model that keeps its own memory state. Our memory is a store of pictures with an index, and a question about a long process can fail.

## Known weaknesses of this project

1. **Questions with a place,** for example "a black car on the road" while a black car is parked next to it. Write what the place means: "driving on the road, and not parked".
2. **Small and dark animals.** In a test with 50 camera-trap clips, the model named the animal in 53 of 55 clear pictures, and in 4 of 46 pictures where the animal was small, hidden, or blurred.
3. **All events of a frequent type.** A search looks at 64 pictures at most. If a thing occurs many times, the answer has some of the events and not all.
4. **Counts of small, distant persons.** A backfill counts events in all stored pictures. It gave the correct count for 42 of 49 pairs of a question and a video, and 5 of the 7 mistakes were in videos with distant persons and cars.

The [wiki](../../../wiki/Comparison-with-Span-03) has the camera-trap test next to the published numbers of Respan, and the attempts to correct these weaknesses.
