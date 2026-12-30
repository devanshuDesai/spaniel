"""Compares the answers of `evals.trial.run` with the known answers.

Usage: python -m evals.trial.score out/2b out/4b

`raw` is the best answer on each frame. `stable` is the answer that the product shows, after the votes of the last second. A stable
answer needs time for these votes, so its score starts 1.2 seconds after each change of the known answer. For the window questions,
`raw` is the answer of each window. A question on motion has no answer while no object has a track, and this counts as wrong.

`objects` counts the accepted boxes of each detector run. `tracks` counts the objects that the tracker follows on each frame, which is what a
user sees. A new object needs time for two detection frames, so the score of the tracks starts 2.4 seconds after each change.
"""
import argparse
import json
from pathlib import Path

import torch

from evals.trial.ideas import IDEAS, SETS
from vqengine.questions import label, readout

SETTLE, SETTLE_TRACKS = 1.2, 2.4
PARTS = {"rows": "MEAN frame questions", "window": "MEAN window questions", "motion": "MEAN motion questions"}


def rate(result):
    """The frames per second of a run. The runs before 2026-12-25 do not say it: they had 5."""
    return result.get("about", {}).get("frame_rate", 5)


def known(row, spans, t):
    """The accepted answers at the time t as texts, and the time since the last change. None: there is no known answer."""
    for a, b, v in spans:
        if a <= t < b:
            many = v if isinstance(v, tuple) else (v,)
            return [x if row["type"] == "choice" else str(x) if row["type"] == "count" else {True: "yes", False: "no", None: "cannot tell"}[x] for x in many], t - a
    return None


def said(row, p, empty=False):
    """The best answer as a text, with the rules of the engine. None: no answer."""
    if row["type"] == "choice":
        return label(row, f"o{p.index(max(p))}")
    return label(row, readout(row, torch.tensor(p), empty)[1])


def question(row, spans, frames, qid, window=None, moves=False, fps=5):
    raw, stable = [], []
    for k, f in enumerate(frames):
        good = known(row, spans, k / fps)
        if good and window is None:
            raw.append((f["motion"] if moves else said(row, f["p"][qid], f.get("empty", False)) or "cannot tell") in good[0])
            if good[1] >= SETTLE:
                stable.append((f["stable"][qid] or "cannot tell") in good[0])
    for w in window or ():
        good = known(row, spans, w["frame"] / fps)
        if w["q"] == qid and good:
            raw.append((said(row, w["p"], frames[w["frame"]].get("empty", False)) or "cannot tell") in good[0])
    share = lambda v: round(sum(v) / len(v), 3) if v else None
    return {"raw": share(raw), "n": len(raw), "stable": share(stable), "n_stable": len(stable)}


def idea(name, result, ideas=IDEAS):
    d, frames, fps = ideas[name], result["frames"], rate(result)
    out = {q: question(row, spans, frames, q, fps=fps) for q, (row, spans) in d["rows"].items()}
    out.update({q: question(row, spans, frames, q, result["window"], fps=fps) for q, (row, spans) in d.get("window", {}).items()})
    if "motion" in frames[0]:                                 # the first runs have no answer for these questions
        out.update({q: question(row, spans, frames, q, moves=True, fps=fps) for q, (row, spans) in d.get("motion", {}).items()})
    return out


def objects(name, result):
    """The share of the detector runs with the right number of accepted boxes. Each number of objects counts the same, so a
    long time with no object does not hide a miss."""
    right, fps = {}, rate(result)
    for f in result["found"]:
        n = next((v for a, b, v in IDEAS[name].get("there", ()) if a <= f["frame"] / fps < b), None)
        if n is not None:
            right.setdefault(n, []).append(sum(f.get("take") or [y >= 0.6 for y in f["yes"] or []]) == n)
    return round(sum(sum(v) / len(v) for v in right.values()) / len(right), 3) if right else None


def tracks(name, frames, fps=5):
    """The share of the frames with the right number of tracks. Each number of objects counts the same."""
    right = {}
    for k, f in enumerate(frames):
        n = next((v for a, b, v in IDEAS[name].get("there", ()) if a + SETTLE_TRACKS <= k / fps < b), None)
        if n is not None:
            right.setdefault(n, []).append(len(f["tracks"]) == n)
    return round(sum(sum(v) / len(v) for v in right.values()) / len(right), 3) if right else None


def folder(path):
    out = {}
    for name in IDEAS:
        f = Path(path) / f"{name}.json"
        if f.exists():
            result = json.loads(f.read_text())
            out[name] = {"questions": idea(name, result), "objects": objects(name, result), "tracks": tracks(name, result["frames"], rate(result)), "memory": result["memory"], "latency_ms": result["latency_ms"], "about": result["about"]}
    return out


def mean(scores, key, part=None):
    """The mean over the questions, so a long clip does not count more than a short one."""
    v = [q[key] for name, s in scores.items() for qid, q in s["questions"].items() if q[key] is not None and (part is None or qid in IDEAS[name].get(part, {}))]
    return round(sum(v) / len(v), 3) if v else None


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("folders", nargs="+")
    a = ap.parse_args(argv)
    all_ = {Path(f).name: folder(f) for f in a.folders}
    show = lambda x: "   -" if x is None else f"{100 * x:4.0f}"
    names = [n for n in IDEAS if any(n in s for s in all_.values())]
    print(f"{'':32s}" + "".join(f"{n:>16s}" for n in all_) + "      (raw % / stable %)")
    for name in names:
        for qid in [q for part in PARTS for q in IDEAS[name].get(part, {})]:
            cells = [s.get(name, {}).get("questions", {}).get(qid) for s in all_.values()]
            print(f"{name + '.' + qid:32s}" + "".join(f"{(show(c['raw']) + ' /' + show(c['stable'])) if c else '-':>16s}" for c in cells))
    for name in names:
        if "there" in IDEAS[name]:
            print(f"{IDEAS[name]['find']:32s}"[:32] + "".join(f"{show(s.get(name, {}).get('objects')) + ' /' + show(s.get(name, {}).get('tracks')):>16s}" for s in all_.values()) + "      (objects / tracks)")
    of = lambda s, key: (lambda v: sum(v) / len(v) if v else None)([x[key] for x in s.values() if x[key] is not None])
    for title, group in SETS.items():
        sets = [{n: s[n] for n in group if n in s} for s in all_.values()]
        if any(sets):
            print(title.upper())
            for part, text in PARTS.items():
                print(f"{text:32s}" + "".join(f"{show(mean(s, 'raw', part)) + ' /' + show(mean(s, 'stable', part)):>16s}" for s in sets))
            print(f"{'MEAN objects / tracks':32s}" + "".join(f"{show(of(s, 'objects')) + ' /' + show(of(s, 'tracks')):>16s}" for s in sets))
            right = [[x["right"] for v in s.values() for x in v["memory"]] for s in sets]
            print(f"{'MEMORY':32s}" + "".join(f"{f'{sum(r)} of {len(r)}':>16s}" for r in right))
    for n, s in all_.items():
        m = [x for v in s.values() for x in v["memory"]]
        print(f"MEMORY {n}: {sum(x['right'] for x in m)} of {len(m)}")
        for x in m:
            print("   ", "right" if x["right"] else "WRONG", x["question"], "->", x["answer"], "expected", x["expected"])


if __name__ == "__main__":
    main()
