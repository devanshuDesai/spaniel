"""Plays the clips of the trial through the real engine, in real time, and writes each answer.

The parts are the parts of the product: the compiled frame pass (all questions, heatmaps, and tracks on each frame), the
scheduler with its gap jobs (window questions, detector, phrase check, and the start of a track), the answer state, and the
interval store. A new clip changes the questions, the classes, and the phrases with no new compile.

The object path has three steps. One more row on each frame says if the object of the phrase `find` is in the picture. The detector finds
its boxes each second, with the phrase as one of its classes (see `vqcore.objects`). The tracker then follows them on each frame, and
its boxes give the direction of motion. With `--find check`, the decision model says for each box of the other classes if it is the
object. The first trial had this rule.

A frame arrives each 200 ms, or at the `frame_rate` of the settings. Its latency is the time from its arrival to its answers. The decoder is not in this time.

Usage: python -m evals.trial.run --out out/4b
On a CPU, use --device cpu --mode none --no-pace: the clip then runs as fast as the CPU permits.
"""
import argparse
import collections
import gc
import itertools
import json
import os
import queue
import subprocess
import threading
import time
from pathlib import Path

os.environ.setdefault("HF_HUB_OFFLINE", "1")                  # all models are local. Without this, a library asks the hub at the start

import numpy as np
import torch
from transformers import AutoTokenizer

from benchmarks.live_load import FILL
from evals.trial.ideas import IDEAS
from vqcore.answer_state import Debounce
from vqcore.intervals import IntervalRevision, IntervalStore
from vqcore.journal import Journal
from vqcore.objects import COVER, Tracks, accept, iou, motion
from vqcore.recorder import QuestionSpec, StreamRecorder
from vqcore.scheduler import Lost, Overload, Scheduler
from vqcore.settings import Settings
from vqengine.engine import Engine, Setup
from vqengine.images import GRID, SIZE
from vqengine.models import DECISION
from vqengine.questions import label, options, presence, raw_value, readout, tokens
from vqengine.runtime import device_used_mib, graph_counters, new_compiles, now_ms, stats

PERIOD = 200.0                                                # ms, at 5 frames per second
STREAM = "demo"
PRESENT = "present"                                           # the name of the question on the presence of the object
MOTION = 9                                                    # frames at 5 frames per second, 1.8 seconds: the time over which a direction is measured


class Clip(threading.Thread):
    """Reads a clip into a few buffers that the GPU can read directly."""

    def __init__(self, path, pin, buffers=6):
        super().__init__(daemon=True)
        self.memory = [torch.empty(*SIZE, 3, dtype=torch.uint8, pin_memory=pin) for _ in range(buffers)]
        self.free, self.ready = queue.SimpleQueue(), queue.SimpleQueue()
        for i in range(buffers):
            self.free.put(i)
        self.proc = subprocess.Popen(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"], stdout=subprocess.PIPE, bufsize=0)

    def run(self):
        while True:
            i = self.free.get()
            view, n = memoryview(self.memory[i].numpy()).cast("B"), 0
            while n < len(view) and (got := self.proc.stdout.readinto(view[n:])):
                n += got
            if n < len(view):
                break
            self.ready.put(i)
        self.ready.put(None)
        self.proc.wait()


class Kept(Journal):
    """A journal that also keeps the interval records for the interval store."""

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.intervals = []

    def append(self, record, mono_ms):
        if record["type"] == "interval":
            self.intervals.append(record)
        return super().append(record, mono_ms)


def remember(store, idea, now):
    """The answers of the stored intervals to the memory questions."""
    out = []
    rows = {q: v[0] for part in ("rows", "window", "motion") for q, v in idea.get(part, {}).items()}
    value = lambda q, v: raw_value(rows[q], v)
    for text, op, a, b, good in idea.get("memory", ()):
        if op == "order":
            first = [store.first(STREAM, q, 0, now, value(q, v)).value for q, v in (a, b)]
            got = None not in first and first[0] < first[1]
        elif op == "during":
            got = store.during(STREAM, a, b, 0, now).value
        else:
            got = getattr(store, op)(STREAM, a, 0, now, value(a, b)).value
            if op in ("first", "total_time") and got is not None:
                got = got / 1000
        out.append({"question": text, "answer": got, "expected": good, "right": got is not None and good[0] <= got <= good[1]})
    return out


def recorder(rows, windows, motions=(), fps=5):
    """The recorder of a clip, with its journal. `rows`, `windows`, and `motions` map the name of a question to its row."""
    votes = Debounce.for_inference_period(1000 / fps)
    spec = [QuestionSpec(q, r["type"], seed=i, debounce=votes) for i, (q, r) in enumerate(rows.items())]
    spec += [QuestionSpec(q, r["type"], value_source="readout_window", source_period_ms=1000, debounce=Debounce.for_inference_period(1000, votes=2)) for q, r in windows.items()]
    spec += [QuestionSpec(q, "choice", value_source="tracker", debounce=votes) for q in motions]
    ids = itertools.count(1)
    journal = Kept(STREAM, lambda: f"{next(ids):032x}")
    return StreamRecorder(STREAM, "demo", journal, {"demo": 1, "frame_rate": fps}, spec, inference_period_ms=1000 / fps), journal


def stored(journal):
    """The interval store with the intervals of a journal."""
    store = IntervalStore()
    for r in journal.intervals:
        b = r["body"]
        store.write(STREAM, IntervalRevision(b["id"], b["rev"], b["status"], r["question"], b["value"], b["t_on"], b["t_onset"], b["t_off"], b["end_cause"]), 0)
    return store


class Player:
    def __init__(self, engine, idea, clip, pace, find="detector"):
        self.e, self.idea, self.clip, self.pace = engine, idea, clip, pace
        self.by_detector, self.fps, self.period, self.motion = find == "detector", engine.fps, 1000 / engine.fps, round(MOTION * engine.fps / 5)
        self.rows, self.windows = [r for r, _ in idea["rows"].values()], [r for r, _ in idea.get("window", {}).values()]
        self.qids, self.wids = list(idea["rows"]), list(idea.get("window", {}))
        self.motions = {q: r for q, (r, _) in idea.get("motion", {}).items()}
        self.texts = {**dict(zip(self.qids, self.rows)), **dict(zip(self.wids, self.windows)), **self.motions}
        if self.by_detector:
            self.rows, self.qids = [*self.rows, presence(idea["find"])], [*self.qids, PRESENT]
        self.rec, self.journal = recorder(dict(zip(self.qids, self.rows)), dict(zip(self.wids, self.windows)), self.motions, self.fps)
        self.s = Scheduler(now_ms, overload=Overload(reduce=False))
        self.pending, self.window_answers, self.found, self.names = {}, [], [], itertools.count(1)
        self.boxes, self.starts, self.away, self.votes, self.empty, self.life = {}, {}, collections.Counter(), {}, {}, Tracks()
        with torch.no_grad():
            engine.reset()
            engine.register(self.rows)
            engine.detector.load([idea["find"], *(c for c in idea["detect"] if c != idea["find"])] if self.by_detector else idea["detect"])
            engine.phrases(idea["heat"])

    # ---- gap jobs ----

    def do(self, job):
        """In real time, the scheduler runs the job. Without it, the job runs now."""
        if self.pace:
            self.s.release(job)
        else:
            try:
                self.e._finish(job)
            except Lost:
                self.s.miss(job.name)

    def window_done(self, k):
        def done(job):
            for q, row, (p, _) in zip(self.wids, self.windows, job.data):
                self.pending[q] = readout(row, p, self.empty.get(k, False))
                self.window_answers.append({"q": q, "frame": k, "ms": round(now_ms() - job.base, 1), "p": [round(float(x), 6) for x in p]})
        return done

    def detected(self, job):
        k, r = job.data
        best = sorted(range(len(r["scores"])), key=lambda i: (self.by_detector and r["text_labels"][i] != self.idea["find"], -float(r["scores"][i])))[:8]
        boxes = [[round(v, 1) for v in r["boxes"][i].tolist()] for i in best]
        labels, scores = [r["text_labels"][i] for i in best], [round(float(r["scores"][i]), 3) for i in best]
        f = {"frame": k, "boxes": boxes, "labels": labels, "scores": scores, "yes": None, "take": [False] * len(boxes)}
        self.found.append(f)
        if self.by_detector:
            mine = [i for i, name in enumerate(labels) if name == self.idea["find"]]
            for i, take in zip(mine, accept([scores[i] for i in mine], self.votes.get(k))):
                f["take"][i] = take
            f["present"] = self.votes.get(k)
            start, end = self.life.see([boxes[i] for i in mine], [scores[i] for i in mine], [f["take"][i] for i in mine], f["present"], {**self.boxes.get(k, {}), **self.starts})
            f["start"], f["end"] = [mine[i] for i in start], [n for n in end if n in self.e.tracks.ids]
            for name in f["end"]:
                self.e.tracks.remove(name)
            self.follow(job, f, scores, f["start"])
        elif boxes:
            self.do(self.e.phrase_job(k, job.base, [tuple(b) for b in boxes], self.idea["find"], done=lambda j: self.checked(j, f)))

    def checked(self, job, found):
        found["yes"] = [[round(float(x), 3) for x in p] for p, _ in job.data[2]]
        good = [float(p[0]) for p, _ in job.data[2]]
        found["take"] = [x >= 0.6 for x in good]
        self.follow(job, found, good, [i for i, x in enumerate(good) if x >= 0.6])

    def follow(self, job, found, value, start):
        """Start a track for each box of `start` that no track covers, the best one first."""
        k, boxes = found["frame"], found["boxes"]
        old = [*self.boxes.get(k, {}).values(), *self.starts.values()]
        for i in sorted(range(len(boxes)), key=lambda i: -value[i]):
            if i not in start or len(self.e.tracks.ids) + len(self.starts) >= self.e.tracks.shapes[-1] or any(iou(boxes[i], b) > COVER for b in old):
                continue
            name = next(self.names)
            self.starts[name] = boxes[i]
            old.append(boxes[i])
            clear = lambda j, n=name: self.starts.pop(n, None)
            self.do(self.e.catch_up_job(k, job.base, boxes[i], name, done=clear, missed=clear))

    def release(self, k, base):
        if self.windows and self.e.window_frames(k, "recent")[0] >= 0 and k % self.fps == 0:
            self.do(self.e.window_job(k, base, rows=self.windows, done=self.window_done(k)))
        if k % self.fps == 1:
            self.do(self.e.detector_job(k, base, done=self.detected))

    # ---- frames ----

    def tracks(self, k, out):
        """The tracks of a frame. An object with no mask for one second leaves, and also a second track of one object."""
        now = {}
        for name, v in zip(out["track_ids"], out["tracks"].tolist()):
            x1, y1, x2, y2, share, score = v[:6]
            if share > 0 and score > 0 and x2 > x1:
                now[name] = [round(x1 * SIZE[1]), round(y1 * SIZE[0]), round(x2 * SIZE[1]), round(y2 * SIZE[0])]
                self.away[name] = 0
            else:
                self.away[name] += 1
        self.boxes[k] = now
        for old in (self.boxes, self.votes, self.empty):
            old.pop(k - self.e.ring, None)
        for name in out["track_ids"]:
            twin = any(o < name and name in now and iou(b, now[name]) > 0.7 for o, b in now.items())
            if self.away[name] >= self.fps or twin:           # no mask for one second
                self.e.tracks.remove(name)
        return now

    def play(self):
        e, frames, maps, ms, late = self.e, [], [], [], []
        self.clip.start()
        before, start = graph_counters(e.device), now_ms() + 100
        self.rec.start_run(0, 0, 0)
        for k in itertools.count():
            i = self.clip.ready.get()
            if i is None:
                break
            due = start + k * self.period if self.pace else now_ms()
            while (left := due - now_ms()) > 0:
                time.sleep(max(0.0, left - 0.5) / 1000)
            t = now_ms()
            out = e.frame(k, self.clip.memory[i])
            self.empty[k] = out["empty"]
            answers = {q: readout(row, p, out["empty"]) for q, row, p in zip(self.qids, self.rows, out["p"])}
            self.votes[k] = answers.get(PRESENT, (None,))[0]
            now = self.tracks(k, out)
            way = motion(self.boxes.get(k - self.motion, {}), now)
            for q, row in self.motions.items():
                v = None if way is None else raw_value(row, way)
                answers[q] = (v, v, None)
            answers.update(self.pending)
            self.pending = {}
            at = round(k * self.period)
            self.rec.frame(at, at, answers)
            end = now_ms()
            ms.append(end - t), late.append(end - due)
            self.clip.free.put(i)
            state = {q: label(r, self.rec.q[q].state.stable) for q, r in self.texts.items()}
            frames.append({"p": {q: [round(float(x), 6) for x in p] for q, p in zip(self.qids, out["p"])}, "empty": out["empty"], "motion": way, "stable": state, "tracks": now})
            maps.append(out["maps"][0].view(*GRID).numpy().astype(np.uint8))
            self.release(k, due)
            if self.pace:
                self.s.gap(due + self.period)
        last = round(len(frames) * self.period)
        self.rec.end_run(last, last)
        text = {q: options(r) for q, r in self.texts.items()}
        return {"title": self.idea["title"], "find": self.idea["find"], "heat": self.idea["heat"], "options": text,
                "questions": {q: r["suffix"].split("Question: ")[1].split(" Options:")[0].split(" Reply with")[0].split(" Answer:")[0] for q, r in self.texts.items()},
                "frames": frames, "window": self.window_answers, "found": self.found, "memory": remember(stored(self.journal), self.idea, last + 1),
                "frame_job_ms": stats(ms), "latency_ms": stats(late), "frames_above_150_ms": sum(x > 150 for x in late),
                "stages_ms": {n: stats(v) for n, v in e.ms.items()}, "jobs": {n: {"done": c.done, "missed": c.missed} for n, c in self.s.counts.items()},
                "new_compiles": new_compiles(before, graph_counters(e.device))}, np.stack(maps)


def declare(e, held, times=6):
    """The declared time of each stage: the largest of a few runs plus 10%. The scheduler needs it."""
    e.reset()
    for i in range(e.ring):
        e.frame(i, held[i % len(held)])
    e.ms.clear()
    for i in range(times):
        for job in (e.window_job(e.newest, 0), e.detector_job(e.newest, 0), *([e.phrase_job(e.newest, 0, FILL, "person")] if e.phrase else [])):
            while job.next < len(job.stages):
                e.frame(e.newest + 1, held[e.newest % len(held)])
                job.stages[job.next].run()
                job.next += 1
        e._finish(e.catch_up_job(e.newest - 3, 0, FILL[i % 8], i + 1, place=lambda: e.tracks.free or e.tracks.remove(min(e.tracks.ids))))
    for name, v in e.ms.items():
        e.declared[name] = max(v) * 1.1
    e.reset()


def check(tok, names, ideas=IDEAS):
    """Each question set must fit into the compiled shapes. This stops before the compile, and not in the middle of the trial."""
    for name in names:
        for part, budget in (("rows", 512), ("window", 256)):
            more = [presence(ideas[name]["find"])] if part == "rows" else []
            ids = tokens(tok, [*(r for r, _ in ideas[name].get(part, {}).values()), *more])[0]
            if any(len(i) > 64 for i in ids) or sum(map(len, ids)) > budget:
                raise ValueError(f"{name}, {part}: the questions have {[len(i) for i in ids]} tokens. The limit is 64 for each and {budget} together")


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--clips", default="data/demo", type=Path)
    ap.add_argument("--models-dir", default="models", type=Path)
    ap.add_argument("--decision", default=DECISION, help="the folder of the decision model in the models directory")
    ap.add_argument("--ideas", default=",".join(IDEAS))
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--mode", default="reduce-overhead", help="the mode of torch.compile, or none for the eager mode")
    ap.add_argument("--dtype", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--settings", type=Path, help="a file with the settings of the user, see `settings.example.toml`. `frame_rate` applies here. "
                    "The clips must have the same rate: evals.trial.make_clips --fps")
    ap.add_argument("--find", default="detector", choices=["detector", "check"])
    ap.add_argument("--no-pace", action="store_true", help="no real time: each frame waits for the frame before it")
    a = ap.parse_args(argv)
    a.dtype = getattr(torch, a.dtype) if a.dtype else None
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    fps = (Settings.load(a.settings) if a.settings else Settings()).frame_rate
    a.out.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    check(AutoTokenizer.from_pretrained(a.models_dir / a.decision), a.ideas.split(","))
    e = Engine(Setup(a.models_dir, device, a.decision, mode=a.mode, dtype=a.dtype), "L4", parts=("frame", "window", "localization") + (("phrase",) if a.find == "check" else ()), fps=fps)
    held = [torch.randint(0, 255, (*SIZE, 3), dtype=torch.uint8) for _ in range(2)]
    held = [h.pin_memory() if cuda else h for h in held]
    loaded = time.perf_counter() - t
    print("LOADED", round(loaded, 1), flush=True)
    if a.mode != "none":
        e.warm(held)
    if not a.no_pace:
        declare(e, held)
    about = {"decision": a.decision, "device": torch.cuda.get_device_name(device) if cuda else "cpu", "dtype": str(e.dtype), "real_time": not a.no_pace, "find": a.find, "frame_rate": fps,
             "load_s": round(loaded, 1), "compile_s": round(time.perf_counter() - t - loaded, 1), "declared_ms": {k: round(v, 1) for k, v in e.declared.items()}}
    print("WARM", json.dumps(about), flush=True)
    for name in a.ideas.split(","):
        player = Player(e, IDEAS[name], Clip(a.clips / f"{name}.mp4", cuda), not a.no_pace, a.find)
        gc.collect()
        result, maps = player.play()
        result["about"] = {**about, "used_mib": device_used_mib(device) if cuda else None, "torch_peak_mib": round(torch.cuda.max_memory_allocated(device) / 2**20) if cuda else None}
        (a.out / f"{name}.json").write_text(json.dumps(result))
        np.savez_compressed(a.out / f"{name}_maps.npz", maps=maps)
        print("IDEA", name, len(result["frames"]), json.dumps({k: result[k] for k in ("frame_job_ms", "latency_ms", "frames_above_150_ms", "jobs", "memory", "new_compiles")}), flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
