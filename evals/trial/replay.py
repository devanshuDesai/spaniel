"""Applies the present rules of the engine to the stored probabilities of a run, and calculates the stable answers and the memory again.

No model runs, so this shows the effect of a changed rule in seconds. The boxes of the detector stay as they are in the run. A stored track
stays from the time when the present rules start it until they end it. A track that is not in the run cannot come back.

Usage: python -m evals.trial.replay out/2b --out out/2b_again
"""
import argparse
import json
from pathlib import Path

import torch

from evals.trial.ideas import IDEAS
from evals.trial.run import MOTION, PERIOD, recorder, remember, stored
from vqcore.objects import COVER, Tracks, iou, motion
from vqengine.questions import label, raw_value, readout


def follow(find, result):
    """The tracks of the run that the present rules also have, and the direction of motion from them."""
    frames, life, live, after = result["frames"], Tracks(), set(), {}
    for x in result["found"]:
        k = x["frame"]
        if k >= len(frames):
            continue
        mine = [i for i, name in enumerate(x["labels"]) if name == find]
        boxes, scores, take = ([x[key][i] for i in mine] for key in ("boxes", "scores", "take"))
        start, end = life.see(boxes, scores, take, x["present"], {n: b for n, b in frames[k]["tracks"].items() if n in live})
        for i in start:                                       # the run started the track of this box in one of the next frames
            live |= next((new for f in frames[k:k + 6] if (new := {n for n, b in f["tracks"].items() if iou(b, boxes[i]) > COVER})), set())
        live -= set(end)
        after[k + 1] = set(live)
    now = set()
    for k, f in enumerate(frames):
        now = after.get(k, now)
        f["tracks"] = {n: b for n, b in f["tracks"].items() if n in now}
        if "motion" in f:
            f["motion"] = motion(frames[k - MOTION]["tracks"] if k >= MOTION else {}, f["tracks"])


def replay(name, result):
    d = IDEAS[name]
    if any("present" in x for x in result.get("found", ())):
        follow(result["find"], result)
    rows, windows, motions = ({q: r for q, (r, _) in d.get(part, {}).items()} for part in ("rows", "window", "motion"))
    if "motion" not in result["frames"][0]:
        motions = {}
    rec, journal = recorder(rows, windows, motions)
    rec.start_run(0, 0, 0)
    empty, late = [f.get("empty", False) for f in result["frames"]], {}
    for w in result["window"]:                                # the answer of a window comes after its frame, with the next frame
        late.setdefault(w["frame"] + 1, {})[w["q"]] = readout(windows[w["q"]], torch.tensor(w["p"]), empty[w["frame"]])
    for k, f in enumerate(result["frames"]):
        at = round(k * PERIOD)
        answers = {q: readout(r, torch.tensor(f["p"][q]), empty[k]) for q, r in rows.items()}
        for q, r in motions.items():
            v = None if f["motion"] is None else raw_value(r, f["motion"])
            answers[q] = (v, v, None)
        rec.frame(at, at, {**answers, **late.get(k, {})})
        f["stable"] = {q: label(r, rec.q[q].state.stable) for q, r in {**rows, **windows, **motions}.items()}
    last = round(len(result["frames"]) * PERIOD)
    rec.end_run(last, last)
    result["memory"] = remember(stored(journal), d, last + 1)
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("run", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    for name in IDEAS:
        if (a.run / f"{name}.json").exists():
            (a.out / f"{name}.json").write_text(json.dumps(replay(name, json.loads((a.run / f"{name}.json").read_text()))))


if __name__ == "__main__":
    main()
