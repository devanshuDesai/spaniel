"""Test of the late questions on the videos of `evals.search.questions`: a picture memory with known events, and controls that never occur.

  --part build    decode the videos, and write a real picture memory: one picture each 2 seconds with its vector
  --part ask      ask each question, and grade the answer

The grades:
  - `place`: the place of the first true picture in the list of the index. The model looks at the first 40 places.
  - `right`: an event of the answer overlaps a known time. For the controls: the answer is "not found".
  - `other`: events outside the known times. The labels do not cover all the video, so a person must look at these pictures.

Usage: python -m evals.search.check_search --part build --store data/search_store
       python -m evals.search.check_search --part ask --store data/search_store --out out/search.json
"""
import argparse
import importlib
import json
import subprocess
import time
from pathlib import Path

import numpy as np
import torch

from vqcore.pictures import PictureStore
from vqcore.settings import Settings
from vqengine.picture_writer import encode

STREAM, BETWEEN_MS = "test", 60_000    # one minute without pictures between two videos


def video(a, name):
    return a.long if name == "test_video" else a.clips / f"{name}.mp4"


def frames(path, rate, size=(1080, 1920)):
    n = size[0] * size[1] * 3
    p = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-vf", f"fps={rate}:round=up,format=rgb24", "-f", "rawvideo", "-"], stdout=subprocess.PIPE)
    while len(b := p.stdout.read(n)) == n:
        yield np.frombuffer(b, np.uint8).reshape(*size, 3)
    if p.wait():
        raise RuntimeError(f"ffmpeg gave an error for {path}")


def build(a):
    from vqengine.encoder import Encoder
    encoder = Encoder(a.models_dir / "tipsv2-b14", a.device, torch.float16 if a.device.startswith("cuda") else torch.float32)
    settings = Settings()
    store, start, starts, each = PictureStore(a.store, settings), 0, {}, round(1000 / settings.picture_rate)
    for name in importlib.import_module(a.questions).SOURCES:
        starts[name], k = start, 0
        for frame in frames(video(a, name), settings.picture_rate):
            store.add(STREAM, start + k * each, encode(frame), vector=encoder.picture(torch.from_numpy(frame.copy())).numpy().astype(np.float16).tobytes())
            k += 1
        start += k * each + BETWEEN_MS
        print(name, k, flush=True)
    (a.store / "starts.json").write_text(json.dumps(starts))


def grade(question, answer, candidates, starts, first):
    """`question`: an entry of TRUE or FALSE. Returns the row of the result."""
    spans = [(starts[s] + 1000 * x, starts[s] + 1000 * y) for s, x, y in question[2]] if len(question) > 2 else []
    true = lambda x, y: any(x <= b and y >= a for a, b in spans)
    where = lambda t: next(f"{s} {(t - x) / 1000:.0f}" for s, x in sorted(starts.items(), key=lambda i: -i[1]) if t >= x)
    good, other = [e for e in answer.events if true(e.first, e.last)], [e for e in answer.events if not true(e.first, e.last)]
    row = {"question": question[1], "right": bool(good) if spans else not answer.found, "looked": answer.looked,
           "events": [[where(e.first), where(e.last), round(e.p, 3)] for e in answer.events], "single": [where(t) for t in answer.single]}
    if spans:
        row["longest_s"] = max((b - a) / 1000 for a, b in spans)
        row["place"] = next((i + 1 for i, t in enumerate(candidates) if true(t, t)), None)
        row["other"] = [where(e.first) for e in other]
        row["single_true"] = [where(t) for t in answer.single if true(t, t)]
        if good:
            a, b = next((a, b) for a, b in spans if good[0].first <= b and good[0].last >= a)
            row["start_error_s"], row["end_error_s"] = round((good[0].first - a) / 1000, 1), round((good[0].last - b) / 1000, 1)
    return row


def ask(a):
    from vqengine.ask import Asker
    cuda = a.device.startswith("cuda")
    pictures, asker = 0, Asker(a.store, STREAM, a.models_dir, None if a.url or a.onejev else a.decision, a.device, torch.float16 if cuda else torch.bfloat16)
    if a.url:
        from vqengine.ask import served
        from vqengine.servers import Server
        asker.checker = served(asker, Server(a.url, a.kind, a.decision))
    second = None
    if a.second_url:
        from vqengine.ask import served
        from vqengine.servers import Server
        second = served(asker, Server(a.second_url, a.second_kind, a.second_model))
    elif a.onejev or a.second:
        from types import SimpleNamespace

        from evals.search.picture_models import OneJev, by_model
        checker = by_model(asker, OneJev(SimpleNamespace(model=a.second or a.models_dir / a.decision, device=a.device), torch.bfloat16))
        if a.second:
            second = checker
        else:
            asker.checker = checker
    starts, out, times = json.loads((a.store / "starts.json").read_text()), {"true": [], "controls": []}, []
    questions = importlib.import_module(a.questions)
    for name, group in (("true", questions.TRUE), ("controls", questions.FALSE)):
        for q in group[a.part_of::a.parts]:
            answer, candidates, ms = asker.ask(q[1], q[0] if a.text == "phrase" else None, second=second)
            row = grade(q, answer, candidates, starts, 40)
            out[name].append(row | {"ms": ms})
            times.append(sum(ms.values()))
            pictures = answer.pictures
            print(name, json.dumps(row), flush=True)
    long = [r for r in out["true"] if r["longest_s"] >= 4]
    result = {"decision": a.decision, "device": torch.cuda.get_device_name() if cuda else "CPU", "server": a.kind if a.url else None, "second": a.second.name if a.second else a.second_model if a.second_url else None, "questions": a.questions, "text": a.text, "pictures": pictures,
              "found": [sum(r["right"] for r in out["true"]), len(out["true"])], "found_4_s_or_longer": [sum(r["right"] for r in long), len(long)],
              "in_first_40": [sum(r["place"] is not None and r["place"] <= 40 for r in out["true"]), len(out["true"])],
              "false_yes_on_controls": [sum(not r["right"] for r in out["controls"]), len(out["controls"])],
              "ms_median": round(float(np.median(times)), 1), "ms_max": round(max(times), 1), "finished": time.strftime("%Y-%m-%dT%H:%M:%S%z"), **out}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps({k: v for k, v in result.items() if k not in out}))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["build", "ask"], required=True)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=Path("out/search.json"))
    ap.add_argument("--clips", type=Path, default=Path("data/demo"))
    ap.add_argument("--long", type=Path, default=Path("data/test_video.mp4"))
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--decision", default="Qwen3-VL-4B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--url", help="ask a ready-made server in place of our pass; `--decision` is then the name of its model")
    ap.add_argument("--kind", choices=["chat", "openai", "images", "media"], default="images", help="the kind of the server, see `vqengine.servers`")
    ap.add_argument("--onejev", action="store_true", help="`--decision` is a OneJev model, and it is the only model")
    ap.add_argument("--second", type=Path, help="the folder of a OneJev model that must confirm each event")
    ap.add_argument("--second-url", help="the same with a ready-made server")
    ap.add_argument("--second-kind", choices=["chat", "openai", "images", "media"], default="media")
    ap.add_argument("--second-model", default="onejev-4b")
    ap.add_argument("--questions", default="evals.search.questions", help="the module with the questions: `evals.search.questions` or `evals.search.questions_new`")
    ap.add_argument("--text", choices=["phrase", "question"], default="phrase", help="the text for the index")
    ap.add_argument("--parts", type=int, default=1, help="split the questions, so more than one process can work")
    ap.add_argument("--part-of", type=int, default=0)
    a = ap.parse_args(argv)
    build(a) if a.part == "build" else ask(a)


if __name__ == "__main__":
    main()
