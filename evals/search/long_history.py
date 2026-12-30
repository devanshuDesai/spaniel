"""Late questions in a long history: the known videos of `evals.search.check_search` are at random places in hours of other camera video (`evals.search.get_history`).

  --part rank    the place of the first true picture in the list of the index, for more and more hours. No decision model
  --part build   one picture memory with the history and the known videos of both sets. `evals.search.check_search --part ask` then asks the questions

  --part repeat  a picture memory of many hours with copies of the known videos. It is for the time of a question only, and needs no other video

The two sets of questions have their known videos in the same history. One minute without pictures is between two videos, as in `check_search`.
The other video can also show a thing of a question, for example a person with a backpack. Such an event is correct, but it is not at a known time.

Usage: python -m evals.search.long_history --part rank --history data/history --known A/store B/store --out out/long_rank.json
"""
import argparse
import importlib
import json
import random
from pathlib import Path

import numpy as np

from evals.search.check_search import BETWEEN_MS, STREAM
from vqcore.pictures import PictureStore, picture_path
from vqcore.search import Index
from vqcore.settings import Settings
from vqcore.vectors import RECORD, VectorFiles

EACH = 2000
QUESTIONS = ("evals.search.questions", "evals.search.questions_new")


def known_videos(store, prefix=""):
    """[name, records with times from 0, function that reads the picture of a record]"""
    starts = sorted(json.loads((store / "starts.json").read_text()).items(), key=lambda x: x[1])
    records = np.concatenate(list(VectorFiles(store / "vectors").read(STREAM, 0, 10**15)))
    records = records[np.argsort(records["t"])]
    for (name, a), b in zip(starts, [x for _, x in starts[1:]] + [10**15]):
        x = records[(records["t"] >= a) & (records["t"] < b)].copy()
        x["t"] -= a
        yield name, x, lambda i, x=x, a=a: picture_path(store, STREAM, a + int(x["t"][i])).read_bytes()


def history_videos(folder, n):
    names = json.loads((folder / "selected.json").read_text())
    for k in range(len(names)):
        path = folder / f"{k:04d}.npz"
        if n <= 0:
            return
        if not path.exists():
            continue
        n -= 1
        with np.load(path) as f:
            v = f["v"]
        x = np.zeros(len(v), RECORD)
        x["t"], x["v"] = np.arange(len(v)) * EACH, v

        def read(i, path=path, keep={}):  # noqa: B006  (a memory of one file for this function)
            if path not in keep:
                keep.clear()
                with np.load(path) as f:
                    keep[path] = f["bytes"], f["ends"]
            data, ends = keep[path]
            return data[ends[i - 1] if i else 0:ends[i]].tobytes()
        yield names[k].split("/")[-1].removesuffix(".r13.avi"), x, read


def mixed(a, clips):
    """All videos in one order, with a start time for each one."""
    videos = list(history_videos(a.history, clips))
    known = [v for store in a.known for v in known_videos(store)]
    r = random.Random(a.seed)
    places = sorted(r.randrange(len(videos) + 1) for _ in known)
    r.shuffle(known)
    for place, v in reversed(list(zip(places, known))):
        videos.insert(place, v)
    t, out = 0, []
    for name, x, read in videos:
        out.append((name, t, x, read))
        t += int(x["t"][-1]) + EACH + BETWEEN_MS
    return out


class Memory:
    """The records of a store in memory, for `Index`."""

    def __init__(self, records):
        self.records = records

    def read(self, stream, t0, t1):
        yield self.records


def rank(a):
    from vqengine.encoder import Encoder
    encoder = Encoder(a.models_dir / "tipsv2-b14", "cpu")
    questions = [(m, q, encoder.text(q[0]).numpy()) for m in QUESTIONS for q in importlib.import_module(m).TRUE]
    out = {"questions": [q[1] for _, q, _ in questions], "hours": {}}
    for hours in a.hours:
        videos = mixed(a, round(hours * 12))
        starts = {name: t for name, t, _, _ in videos}
        parts = []
        for _, t, x, _ in videos:
            x = x.copy()
            x["t"] += t
            parts.append(x)
        index = Index(".", STREAM)
        index.files, places = Memory(np.concatenate(parts)), []
        for _, q, text in questions:
            order, every = index.best(text, 0, 10**15, 1000)
            spans = [(starts[s] + 1000 * x, starts[s] + 1000 * y) for s, x, y in q[2]]
            places.append(next((i + 1 for i, t in enumerate(order) if any(x <= t <= y for x, y in spans)), None))
        out["hours"][str(hours)] = {"pictures": len(every), "places": places}
        print(hours, "hours,", len(every), "pictures:", {n: sum(p is not None and p <= n for p in places) for n in (3, 8, 40, 64, 100, 200, 400)}, "of", len(places), flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))


def build(a):
    store, starts = PictureStore(a.store, Settings()), {}
    for name, t, x, read in mixed(a, round(a.hours[-1] * 12)):
        starts[name] = t
        for i in range(len(x)):
            store.add(STREAM, t + int(x["t"][i]), read(i), vector=x["v"][i].tobytes())
    (a.store / "starts.json").write_text(json.dumps(starts))
    print(len(starts), "videos")


def repeat(a):
    store, starts, t, n = PictureStore(a.store, Settings()), {}, 0, 0
    videos = [v for s in a.known for v in known_videos(s)]
    while n < a.hours[-1] * 3600_000 / EACH:
        for name, x, read in videos:
            starts[name if name not in starts else f"{name}@{t}"] = t
            for i in range(len(x)):
                store.add(STREAM, t + int(x["t"][i]), read(i), vector=x["v"][i].tobytes())
            t, n = t + int(x["t"][-1]) + EACH + BETWEEN_MS, n + len(x)
    (a.store / "starts.json").write_text(json.dumps(starts))
    print(len(starts), "videos,", n, "pictures")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["rank", "build", "repeat"], required=True)
    ap.add_argument("--history", type=Path)
    ap.add_argument("--known", type=Path, nargs="+", required=True, help="the store of `evals.search.questions` and the store of `evals.search.questions_new`")
    ap.add_argument("--hours", type=float, nargs="+", default=[0, 1, 3, 6, 12, 24])
    ap.add_argument("--store", type=Path)
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=Path("out/long_rank.json"))
    a = ap.parse_args()
    {"rank": rank, "build": build, "repeat": repeat}[a.part](a)


if __name__ == "__main__":
    main()
