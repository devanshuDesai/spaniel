"""How short can an event be, at each frame rate? The real model answers, and the real vote rule decides.

Three cameras of the test video have a time with nobody and a time with the person of the question. The script shows the empty time, and it puts
in a short piece of the other time: from 0.1 to 1 second, at different positions between two frames. An event counts as found if the
stable answer becomes yes for it. The test counts each other yes as a false alarm. The change of the picture is a hard cut, so this
measures the frame rate and the votes, and not a difficult event.

No tracker and no gap job runs, and the frames come as fast as the GPU permits. `benchmarks.live_load` measures the load in real time.

Usage: python -m evals.trial.short_events --out out/short_events.json       (about 4 minutes on an RTX 5090)
"""
import argparse
import json
import subprocess
import time
from pathlib import Path

import torch

from evals.trial.ideas import IDEAS
from evals.trial.make_clips import CUTS
from vqcore.answer_state import AnswerState, Debounce
from vqengine.engine import Engine, Setup
from vqengine.images import SIZE
from vqengine.models import DECISION
from vqengine.questions import readout
from vqengine.runtime import stats

CASES = [("stairs", "person", (0, 16), (21.5, 27)), ("visit", "red", (0, 13), (20.5, 32)), ("parking", "vests", (0, 27), (29.8, 33))]   # clip, question, empty time, time of the person
LENGTHS = (100, 200, 300, 400, 600, 1000)                     # ms
POSITIONS = (0, 53, 117, 171)                                 # ms after a frame of the rate of 5
SPACE = 3000                                                  # ms between two events
KEPT = 10                                                     # stored frames for each second of a piece


def piece(video, start, seconds):
    """Frames of the video in memory, 10 for each second."""
    cmd = ["ffmpeg", "-v", "error", "-ss", str(start), "-i", str(video), "-t", str(seconds), "-vf", f"fps={KEPT},scale={SIZE[1]}:{SIZE[0]}", "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    return torch.frombuffer(bytearray(raw), dtype=torch.uint8).view(-1, *SIZE, 3)


def events():
    """(start, length) of each event of a case, in ms."""
    out = [(SPACE * (1 + i) + p, n) for i, (n, p) in enumerate((n, p) for p in POSITIONS for n in LENGTHS)]
    return out, SPACE * (len(out) + 1)


def judge(intervals, planted, period):
    """The planted events with a yes, and the number of other times with a yes. `intervals`: the first frame of the votes of each yes."""
    found = [any(t - period <= on <= t + n + period for on in intervals) for t, n in planted]
    other = sum(not any(t - period <= on <= t + n + period for t, n in planted) for on in intervals)
    return found, other


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--video", default="data/test_video.mp4", type=Path)
    ap.add_argument("--models-dir", default="models", type=Path)
    ap.add_argument("--decision", default=DECISION)
    ap.add_argument("--rates", default="5,10,15")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mode", default="reduce-overhead")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    e = Engine(Setup(a.models_dir, device, a.decision, mode=a.mode), "L4", parts=("frame", "localization"))
    pin = (lambda x: x.pin_memory()) if device.type == "cuda" else (lambda x: x)
    if a.mode != "none":
        e.warm([pin(torch.randint(0, 255, (*SIZE, 3), dtype=torch.uint8)) for _ in range(2)])
    print("WARM", flush=True)
    planted, end = events()
    result = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "decision": a.decision, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "lengths_ms": LENGTHS, "rates": {}}
    for clip, qid, empty, there in CASES:
        row = IDEAS[clip]["rows"][qid][0]
        nobody, person = (pin(piece(a.video, CUTS[clip] + t0, t1 - t0)) for t0, t1 in (empty, there))
        e.phrases(IDEAS[clip]["heat"])
        for rate in map(int, a.rates.split(",")):
            e.reset()
            e.register([row])
            s, period, yes, wrong, ms = AnswerState("yes_no", Debounce.for_inference_period(1000 / rate)), 1000 / rate, [], [0, 0], []
            for k in range(end * rate // 1000):
                t = round(k * period)
                event = next(((t0, n) for t0, n in planted if t0 <= t < t0 + n), None)
                at = t * KEPT // 1000
                start = time.perf_counter()
                out = e.frame(k, nobody[at % len(nobody)] if event is None else person[(event[0] // 100 + (t - event[0]) // 100) % len(person)])
                ms.append((time.perf_counter() - start) * 1000)
                vote = readout(row, out["p"][0], out["empty"])[0]
                wrong[event is not None] += vote is not (event is not None)
                yes += [tr.t_onset for tr in s.update(t, vote) if tr.new is True]
            found, other = judge(yes, planted, period)
            r = result["rates"].setdefault(rate, {"found": {n: [] for n in LENGTHS}, "false_alarms": 0, "frames": 0, "wrong_votes": [0, 0], "minutes": 0, "frame_ms": []})
            for (_, n), f in zip(planted, found):
                r["found"][n].append(f)
            r["false_alarms"] += other
            r["frames"], r["minutes"] = r["frames"] + len(ms), r["minutes"] + end / 60_000
            r["wrong_votes"] = [x + y for x, y in zip(r["wrong_votes"], wrong)]
            r["frame_ms"] += ms
            print(clip, qid, rate, {n: sum(f for (_, m), f in zip(planted, found) if m == n) for n in LENGTHS}, "of", len(POSITIONS), "false", other, "wrong votes", wrong, flush=True)
    for r in result["rates"].values():
        r["found"] = {n: f"{sum(v)} of {len(v)}" for n, v in r["found"].items()}
        r["frame_ms"] = stats(r["frame_ms"])
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps(result["rates"]), flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
