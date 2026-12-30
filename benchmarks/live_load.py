"""The engine in real time with all of its functions. The result says if a GPU is fast enough.

The result has three checks:
  - T0, real time: 99% of the frame jobs take 150 ms or less, 99% of the gap jobs are in time, and the worker is busy for 70% of the time or less.
  - T3, fixed programs: no program is compiled during the run.
  - T6, even times: the 99th percentile of the frame job is close to the median, also during an upload.

A video arrives at `frame_rate` (5 frames each second by default) from the decoder of the GPU. The worker runs the frame job and then the gap jobs. A
second process gets each frame result and writes it to 3 clients with inline heatmaps, and it gets a calibration upload.

The load is fixed, so the result does not depend on what the video shows:
  - Load L4: 4 rows and 4 objects on each frame, 1 window pass and 1 detector run each second. Each 10 seconds, one more detector
    run and one new object, which replaces the oldest one.
  - Load L8: 8 rows, 8 objects, 2 window passes each second, and 2 new objects each 10 seconds.
  - With `--find detector` (the default), the phrase of the objects is a class of the detector, and one more row on each frame says
    if the object is in the picture. A program can hold 8 rows, so at load L8 this row takes the place of the last question.
  - With `--find check`, the decision model checks 8 boxes after each detector run. The measurements up to 2026-12-24 have this load.
  - Each 5 minutes, a new question set. Two sets take turns. The second set is longer and needs the next token budget.
  - With `--open-phrase QUESTION`, the decision model answers this question with a text of 8 tokens or less, one time each second. All tokens
    of a text come from one frame. The option can occur more than one time. "Is there a person? What is the person doing?" gives a text only
    after a "yes" to the first question. Without it, the model also describes a person in an empty picture.

The first 25 frames of the source are not in the measurement, and not in the counts of the clients. They fill the ring of frames, and
the objects start on them. Nothing of the calibration stays in the engine except the compiled programs and the declared times.

The source can lose a frame when the worker is late. A lost frame counts as a late frame job. A gap job that needs a lost frame
counts as a miss, and no other frame takes its place. A missed detector run also counts as a missed phrase check. At the end, the
counts must agree with the number of cycles that the periods give.

`worker_busy` is the share of time in which the worker runs a frame job, a stage, or its own work. The worker waits for the GPU at
the end of each of them, so each GPU operation of the engine is inside this time. The GPU use of the engine is this share or less.

`--slow F` waits after each GPU step until the step has taken F times its real time. This is not a measurement of a slower GPU:
the CPU part and its variation also get F times longer.

T0 and T3: python -m benchmarks.live_load --out out/live_L4.json --video data/test_video.mp4 --cores 4,5
A higher rate, with pictures on disk: the same with --settings my_settings.toml --pictures data/pictures
T6, with uploads all the time: the same with --frames 3000 --upload-s 0.5
Without compiled programs: the same with --mode none --objects 2 --frames 3000
"""
import argparse
import collections
import functools
import gc
import itertools
import json
import math
import os
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch

from benchmarks.clients import Clients
from vqcore.answer_state import Debounce, StableText
from vqcore.journal import Journal
from vqcore.recorder import QuestionSpec, StreamRecorder
from vqcore.scheduler import Count, Job, Overload, Period, Scheduler
from vqcore.settings import FRAME_SHARE, Settings
from vqengine.engine import DETECT, LATE_BUDGET, Engine, Setup
from vqengine.images import SIZE
from vqengine.low_bit import PLANS
from vqengine.models import DECISION
from vqengine.questions import LOADS, choice, count_digits, presence, readout, yes_no
from vqengine.runtime import device_used_mib, graph_counters, new_compiles, now_ms, stats
from vqengine.short_text import LIMIT, ShortText, parts
from vqengine.source import LiveSource

START_S = 5                                                   # seconds before the measurement: 25 frames at 5 frames per second
GAP_MS = 2000                                                 # no frame for this time: a stream gap, and each answer becomes unknown
PHRASE = "person that carries a bag"
CLIENTS = 3                                                   # T6 needs this number of clients or more
LONG_ROWS = [
    yes_no("Is a person on the ground near the vehicle for more than a few seconds, and does no other person help this person?"),
    choice("What does the person nearest to the camera do now?", ["walks across the road", "stands and waits", "carries a large object", "talks to another person"]),
    count_digits("How many persons stand or walk in the part of the image that is nearest to the camera?"),
    yes_no("Does a vehicle stop on the road, so that the persons in the image must walk around it to get to the other side?")]
FILL = [(200 + 200 * i, 300, 330 + 200 * i, 700) for i in range(8)]          # boxes in place of detections that are missing


class Sender(threading.Thread):
    """Packs the frame results and sends them. The worker thread only puts them into a queue."""

    def __init__(self, clients, core=None, size=50):
        super().__init__(daemon=True)
        self.clients, self.core, self.size, self.queue = clients, core, size, queue.SimpleQueue()
        self.error, self.dropped = None, 0

    def put(self, item):
        """The worker does not wait here. With a full queue, the item is lost and counted."""
        if self.error is not None:
            raise RuntimeError("the sender stopped") from self.error
        if self.queue.qsize() >= self.size:
            self.dropped += 1
        else:
            self.queue.put(item)

    def close(self):
        """Send the rest of the queue. Returns the error if a result did not go out, or None."""
        self.queue.put(None)
        if self.is_alive():
            self.join(10)
        if self.is_alive() and self.error is None:
            self.error = RuntimeError("the sender did not finish in 10 seconds")
        return self.error

    def run(self):
        try:
            self.work()
        except Exception as e:
            self.error = e

    def work(self):
        import msgpack
        if self.core is not None:
            os.sched_setaffinity(0, {self.core})
        while (item := self.queue.get()) is not None:
            if isinstance(item, dict):
                self.clients.send(msgpack.packb(item))
                continue
            seq, t0, out, rows, answers = item
            to8 = lambda x: x.round().to(torch.uint8).numpy().tobytes()
            self.clients.send(msgpack.packb({
                "seq": seq, "t0": t0, "maps": [to8(m) for m in out["maps"]],
                "answers": [{"type": r["type"], "value": v, "stable": s, "abstain": v is None or int(p.argmax()) == r["abstain"], "p": [round(x, 4) for x in p.tolist()]} for r, (v, s), p in zip(rows, answers, out["p"])],
                "tracks": [{"id": i, "box": [round(x, 4) for x in t[:4].tolist()] if t[4] > 0 else None, "score": round(float(t[5]), 3), "map": to8(t[6:] * 255)}
                           for i, t in zip(out["track_ids"], out["tracks"])]}))


def compile_result(mode, cuda, programs, before, after):
    """T3. The counters must first show that each program was compiled, and recorded as a CUDA graph."""
    if mode == "none":
        return "not applicable: the eager mode has no compiled code"
    if "error" in before or "error" in after:
        return "no result: PyTorch gave no compile counters"
    recorded = before.get("programs_recorded", 0) if cuda and mode == "reduce-overhead" else programs
    if not programs or before["graphs"] < programs or recorded < programs:
        return f"no result: before the measurement, {before['graphs']} graphs exist, and {recorded} programs have a recording, for {programs} programs"
    return {"no_new_compile": all(v == 0 for v in new_compiles(before, after).values())}


class Live:
    def __init__(self, a, engine, held):
        self.a, self.e, self.held = a, engine, held
        self.t0, self.t = None, 0                             # ms: the arrival of the first frame, and the capture time of the newest frame after it
        self.messages = []
        self.s = Scheduler(now_ms, overload=Overload(reduce=a.reduce), on_message=self.message)
        self.sender = None
        heavy = a.load == "L8"
        self.objects = LOADS[a.load]["objects"] if a.objects is None else a.objects
        fps = engine.fps
        self.period, self.limit, self.first = 1000 / fps, FRAME_SHARE * 1000 / fps, START_S * fps
        self.windows = [Period(fps, 0)] + ([Period(fps, 2)] if heavy else [])
        self.detect, self.trigger, self.new = Period(fps, 1), Period(10 * fps, 3), 2 if heavy else 1
        self.open_phrases = [{"question": q, "stable": StableText(), "answers": []} for q in getattr(a, "open_phrase", None) or ()]
        self.speak, self.writer, self.empty = Period(fps, 4), ShortText(engine.fp.tok) if self.open_phrases else None, False
        for p in self.open_phrases:
            when, what = parts(p["question"])
            if max(len(self.writer.start(what)[0][0]) + LIMIT - 1, len(self.writer.start_if(when)[0][0]) if when else 0) > LATE_BUDGET:
                raise ValueError(f"the question is too long for an open phrase: {p['question']}")
        self.late = None                                      # a `LateWork`: late questions in the gaps
        self.pictures, self.stable = None, None               # a `Pictures` writer, and the stable answers of the last frame
        self.names, self.wanted, self.found = itertools.count(1), 0, collections.Counter()
        self.by_detector = getattr(a, "find", "detector") == "detector"
        rows = LOADS[a.load]["rows"]
        sets = [rows, LONG_ROWS * (len(rows) // len(LONG_ROWS))]
        if self.by_detector:
            sets = [[*r[:7], presence(PHRASE)] for r in sets]
            engine.detector.load([PHRASE, *DETECT])
        self.sets = itertools.cycle(sets)
        self.set_rows(next(self.sets))

    def message(self, m):
        self.messages.append(m)
        if self.sender:
            self.sender.put(m)

    def set_rows(self, rows):
        self.e.register(rows)
        self.rows = rows
        self.kinds = [QuestionSpec(f"q{i}", q["type"], seed=i, debounce=Debounce.for_inference_period(self.period)) for i, q in enumerate(rows)]
        ids = itertools.count(1)
        self.rec = StreamRecorder("bench", "bench", Journal("bench", lambda: f"{next(ids):032x}"), {"bench": 1, "frame_rate": self.e.fps}, self.kinds, inference_period_ms=self.period)
        self.rec.start_run(self.t, 0, self.t)

    # ---- gap jobs ----

    def detected(self, job):
        k, r = job.data
        boxes = [tuple(b) for b in r["boxes"][:8].tolist()]
        self.found["detector_runs"] += 1
        self.found["boxes"] += len(boxes)
        boxes = (boxes + FILL)[:8]
        if not self.by_detector:
            self.s.release(self.e.phrase_job(k, job.base, boxes, PHRASE, done=self.checked))
        if self.wanted > 0 and not any(j.name == "tracker_catch_up" for j in self.s.waiting):
            self.wanted -= 1
            box = boxes[self.found["detector_runs"] % len(boxes)]
            self.s.release(self.e.catch_up_job(k, job.base, box, next(self.names), place=self.make_place))

    def no_boxes(self, job=None):
        """A missed detector run. It gives no boxes, so the phrase check of this cycle is also a miss."""
        if not self.by_detector:
            self.s.miss("phrase_check")

    def checked(self, job):
        self.found["yes"] += sum(int(p.argmax()) == 0 for p, _ in job.data[2])

    def said(self, p, at, empty, job):
        """The answer to the open phrase `p`, for the frame with the capture time `at`. An empty picture has no answer, as for the other questions."""
        k, r = job.data
        r = r | {"text": None} if empty else r
        p["answers"].append({"frame": k, "t": at, "ms": round(now_ms() - job.base, 1)} | r | {"stable": p["stable"].update(r["text"])})

    def make_place(self):
        while len(self.e.tracks.ids) >= self.objects:
            self.e.tracks.remove(min(self.e.tracks.ids))

    def start(self, period, last, k, label, job, factor=1, lost=None):
        """The cycles after the frame `last` and up to the frame k. A cycle that starts on a lost frame is a miss."""
        for r in range(last + 1, k + 1):
            if period.due(r, factor):
                if r == k:
                    self.s.release(job())
                else:
                    self.s.miss(label)
                    if lost is not None:
                        lost()

    def release(self, last, k, base):
        """The jobs that start on the frame k, and the misses of the frames that the source lost before it."""
        e, step = self.e, self.s.overload.active
        for i, p in enumerate(self.windows):
            name = f"window_{i + 1}"
            self.start(p, last, k, name, lambda: e.window_job(k, base, self.a.window, label=name), 2 if step("window_questions_each_2_s") else 1)
        self.start(self.detect, last, k, "detector", lambda: e.detector_job(k, base, done=self.detected, missed=self.no_boxes),
                   2 if step("detector_each_2_s") else 1, lost=self.no_boxes)
        self.wanted += self.trigger.times(last, k) * self.new
        if not step("triggered_detection_off"):
            self.start(self.trigger, last, k, "detector_triggered",
                       lambda: e.detector_job(k, base, label="detector_triggered", done=self.detected, missed=self.no_boxes), lost=self.no_boxes)
        if not step("open_phrases_off"):
            for i, p in enumerate(self.open_phrases):
                name, done = f"open_phrase_{i + 1}", functools.partial(self.said, p, self.t, self.empty)
                self.start(self.speak, last, k, name, lambda: e.open_phrase_job(k, base, self.writer.steps(p["question"]), label=name, done=done))

    def expected(self, first, last, frames):
        """The number of cycles of each job from the frame `first` to the frame `last`, from the periods only."""
        out = {f"window_{i + 1}": p.times(first - 1, last) for i, p in enumerate(self.windows)}
        out["detector"], out["detector_triggered"] = self.detect.times(first - 1, last), self.trigger.times(first - 1, last)
        if not self.by_detector:
            out["phrase_check"] = out["detector"] + out["detector_triggered"]
        out["tracker_catch_up"] = out["detector_triggered"] * self.new
        out |= {f"open_phrase_{i + 1}": self.speak.times(first - 1, last) for i in range(len(self.open_phrases))}
        if self.a.new_questions:
            out["registration"] = frames // self.a.new_questions
        return out

    def open(self, name):
        """The cycles that are due and have no result at the end of the run."""
        n = sum(j.name == name for j in self.s.waiting)
        if name == "phrase_check":                            # an open detector run also has an open phrase check
            n += sum(j.name in ("detector", "detector_triggered") for j in self.s.waiting)
        return n + (self.wanted if name == "tracker_catch_up" else 0)

    # ---- the frame job ----

    def frame(self, k, first, held):
        """Frame number k, with the arrival time `first` of its first byte. This time is the capture time for the answer state."""
        t = time.perf_counter()
        out = self.e.frame(k, held)
        self.t0 = first if self.t0 is None else self.t0
        at = max(self.t, round(first - self.t0))
        if at - self.t > GAP_MS:
            self.rec.gap(self.t, at, at, "no_frame")
            for p in self.open_phrases:
                p["stable"] = StableText()
        self.empty = out.get("empty", False)
        answers = {q.qid: readout(row, p, self.empty) for q, row, p in zip(self.kinds, self.rows, out["p"])}
        self.rec.frame(at, at, answers)
        self.t = at
        self.e.wait(t)
        stable = [self.rec.q[q.qid].state.stable for q in self.kinds]            # None: the state is not known
        if self.pictures is not None:
            self.pictures.take(at, held, event=self.stable is not None and stable != self.stable, vector=out.get("vector"))
        self.stable = stable
        if self.sender:
            self.sender.put((k, first, out, self.rows, [(a[1], s) for a, s in zip(answers.values(), stable)]))
        return (time.perf_counter() - t) * 1000

    # ---- declared times ----

    def calibrate(self, runs):
        """Run each stage `runs` times, with a frame job before each one, as in the schedule.

        The declared time of a stage is its 95th percentile plus 10%. The largest time is not a good value: one slow run of 200 made it
        44 ms for a stage of 3 ms. At 15 frames per second such a stage fits in no gap, so the detector would never run. The guard time
        of the scheduler covers small differences, and a rare slow run only makes the start of one frame job later.
        """
        e = self.e
        for i in range(e.ring):
            self.frame(i, now_ms(), self.held[i % len(self.held)])
        while len(e.tracks.ids) < self.objects:
            e._finish(e.catch_up_job(e.newest - 2, 0, FILL[len(e.tracks.ids)], next(self.names), place=self.make_place))
        e.ms.clear()
        frame_ms = []

        def step(job):
            while job.next < len(job.stages):
                frame_ms.append(self.frame(e.newest + 1, now_ms(), self.held[e.newest % len(self.held)]))
                job.stages[job.next].run()
                job.next += 1
        for i in range(runs):
            step(e.window_job(e.newest, 0, self.a.window))
            step(e.detector_job(e.newest, 0))
            if not self.by_detector:
                step(e.phrase_job(e.newest, 0, FILL, PHRASE))
            for look in self.late.samples if self.late else ():
                step(self.late.job(look))
            for p in self.open_phrases[:1]:                   # a token takes the same time for each question
                step(e.open_phrase_job(e.newest, 0, self.writer.steps(p["question"])))
            if i % 4 == 0:
                e._finish(e.catch_up_job(e.newest - 3, 0, FILL[i % 8], next(self.names), place=self.make_place))
        for name, ms in e.ms.items():
            e.declared[name] = stats(ms)["p95"] * 1.1
        out = {"frame_job": stats(frame_ms), "stages": {k: {**stats(v), "declared": round(e.declared[k], 2)} for k, v in e.ms.items()}}
        e.ms.clear()
        return out

    # ---- the run ----

    def begin(self, source):
        """The first frames of the stream. Returns the number of the last one, and the number of lost frames before it."""
        e = self.e
        e.reset()
        self.t0, self.t = None, 0
        self.set_rows(self.rows)
        for n in range(self.first):
            k, first, i, _ = source.next()
            self.frame(k, first, source.memory[i])
            source.free.put(i)
            if n >= self.first // 2 and len(e.tracks.ids) < self.objects:
                e._finish(e.catch_up_job(k, 0, FILL[len(e.tracks.ids)], next(self.names)))
        e.ms.clear()
        return k, k + 1 - self.first

    def run(self, source, sender, frames):
        a, e, s = self.a, self.e, self.s
        self.sender = sender
        busy, frame_ms, waits, starts, house, missing, lost_at = 0.0, [], [], [], [], 0, []
        e.declared["registration"] = 12.0 * e.slow
        gc.collect(), gc.freeze(), gc.disable()
        above = collections.Counter()
        s.on_stage = lambda name, declared, real: above.update({name: int(real > declared)})
        memory, done = [], threading.Event()

        def watch():
            while not done.wait(1.0):
                memory.append(device_used_mib(e.device))
        if e.device.type == "cuda":
            threading.Thread(target=watch, daemon=True).start()
        try:
            last, lost_before = self.begin(source)
            before, start, first_frame = graph_counters(e.device), now_ms(), last + 1
            for n in range(frames):
                k, first, i, complete = source.next()
                if k - last > 1:
                    missing += k - last - 1
                    lost_at.append([n, k - last - 1])        # before the frame job n, and the number of frames
                    for _ in range(k - last - 1):
                        s.frame_job(math.inf, self.limit)   # a lost frame never has a result
                ms = self.frame(k, first, source.memory[i])
                source.free.put(i)
                end = now_ms()
                frame_ms.append(ms), waits.append(end - first), starts.append(end - ms)
                busy += ms
                s.frame_job(ms, self.limit)
                self.release(last, k, first)
                last = k
                if self.late:
                    if n % a.late_every == a.late_every - 1:
                        self.late.next_question()
                    self.late.gap(first + self.period)
                else:
                    s.gap(first + self.period)
                left = first + self.period - now_ms()
                if n % 50 == 40 and left > 0.2 * self.period:                   # work of the engine in a free part of a gap
                    t = time.perf_counter()
                    gc.collect()
                    house.append((time.perf_counter() - t) * 1000)
                if a.new_questions and n % a.new_questions == a.new_questions - 1:
                    s.release(Job("registration", [e._stage("registration", lambda: self.set_rows(next(self.sets)))], end + 20_000, base=end))
            total, after = now_ms() - start, graph_counters(e.device)
        finally:
            done.set()
            gc.enable()
        busy += sum(sum(v) for v in e.ms.values()) + sum(house)
        jobs = {}
        for name, due in self.expected(first_frame, last, frames).items():
            c = s.counts.get(name) or Count()
            n = c.done + c.missed
            jobs[name] = {"due": due, "cycles": n, "missed": c.missed, "open_at_the_end": self.open(name), "in_time": round(c.done / n, 5) if n else None,
                          "ms_from_the_frame": stats(c.late_ms)}
        self.starts, self.frame_ms = starts, frame_ms
        tenth = max(1, len(waits) // 6)
        worst = min((j["in_time"] for k, j in jobs.items() if j["in_time"] is not None and k != "registration"), default=1.0)
        counted = all(j["cycles"] + j["open_at_the_end"] == j["due"] for j in jobs.values())
        f = stats(frame_ms)
        late = sum(m > self.limit for m in frame_ms) + missing          # a lost frame has no result in time
        out = {"frames": frames, "first_frame": first_frame, "last_frame": last, "seconds": round(total / 1000, 1), "missing_frames": missing, "missing_before": lost_at[:50],
               "before_the_measurement": {"frames": self.first, "missing_frames": lost_before}, "frame_job_ms": f, "latency_ms": stats(waits),
               "latency_p95_first_and_last_sixth": [stats(waits[:tenth])["p95"], stats(waits[-tenth:])["p95"]],
               "worker_busy": round(busy / total, 4), "jobs": jobs, "stages_ms": {k: {**stats(v), "declared": round(e.declared[k], 2), "above_declared": above[k]} for k, v in e.ms.items()},
               "housekeeping_ms": stats(house), "compiled_programs": e.programs, "compile_counters_at_start": before, "new_compiles": new_compiles(before, after),
               "messages": self.messages[:50], "message_count": len(self.messages), "messages_not_sent": sender.dropped if sender else 0,
               "overload_step_at_end": s.overload.step, "overload_steps_taken": s.overload.steps_taken, "late_or_lost_frames": late, "found": dict(self.found), "live_objects": len(e.tracks.ids),
               "open_phrases": [{k: p[k] for k in ("question", "answers")} for p in self.open_phrases],
               "device_used_mib": {"first": memory[0], "last": memory[-1], "max": max(memory)} if memory else None}
        out["thresholds"] = {
            "T0": {f"frame_jobs_in_{self.limit:.0f}_ms_99": late <= 0.01 * (frames + missing), "gap_jobs_in_time_99": worst >= 0.99, "each_cycle_is_counted": counted,
                   "worker_busy_at_most_0.70": out["worker_busy"] <= 0.70} if s.overload.steps_taken == 0 else "no result: the overload rule reduced the load",
            "T3": compile_result(e.setup.mode, e.device.type == "cuda", e.programs, before, after)}
        return out


def received(clients, first, last):
    """What each client got of the frames from `first` to `last`. An item of a client is (frame number, ms from its first byte)."""
    return [[x for x in c if first <= x[0] <= last] for c in clients]


def variation(starts, frame_ms, uploads, clients):
    """T6: the 99th percentile minus the median, both of the frame jobs during an upload or a fit. `clients`: the number of
    clients that got at least 90% of the results."""
    during = [ms for t, ms in zip(starts, frame_ms) if any(u["start"] < t + ms and t < u["end"] for u in uploads)]
    if len(during) < 500 or clients < CLIENTS:
        return {"frames_during_uploads": len(during), "clients": clients, "result": f"no result: T6 needs 500 frames during uploads and {CLIENTS} clients"}
    s = stats(during)
    d = round(s["p99"] - s["p50"], 2)
    return {"frames_during_uploads": len(during), "clients": clients, "during_ms": s, "all_frames_median_ms": stats(frame_ms)["p50"], "p99_minus_median": d, "at_most_30": d <= 30}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--video", required=True)
    ap.add_argument("--models-dir", default="models", type=Path)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--load", default="L4", choices=["L4", "L8"])
    ap.add_argument("--window", default="recent", choices=["recent", "multiscale"])
    ap.add_argument("--decision", default=DECISION, help="the folder of the decision model in the models directory")
    ap.add_argument("--low-bit", default="16", choices=list(PLANS), help="the number format of the decision model, see `vqengine.low_bit`. It needs an RTX 50 GPU and PyTorch 2.11 to 2.13")
    ap.add_argument("--find", default="detector", choices=["detector", "check"])
    ap.add_argument("--objects", type=int, help="live objects. The default is the number of the load")
    ap.add_argument("--frames", type=int, default=18_000)
    ap.add_argument("--calibrate", type=int, default=200)
    ap.add_argument("--slow", type=float, default=1.0)
    ap.add_argument("--settings", type=Path, help="a file with the settings of the user, see `settings.example.toml`. `frame_rate` applies here")
    ap.add_argument("--pictures", type=Path, help="a folder for the picture memory. Without it, no picture goes to disk")
    ap.add_argument("--late-store", type=Path, help="the picture memory of `evals.search.check_search --part build`. The run then answers late questions on it in the gaps")
    ap.add_argument("--late-questions", default="evals.search.questions_new", help="the module with the late questions")
    ap.add_argument("--late-every", type=int, default=50, help="a late question after this number of frames")
    ap.add_argument("--backfill", help="a question for each picture of the memory, for a count and a duration. It uses the rest of the gaps")
    ap.add_argument("--open-phrase", action="append", metavar="QUESTION", help='a question about the live video with a short text as the answer, for example "Is there a person? What is the person holding?"')
    ap.add_argument("--second-url", help="a ready-made server that must confirm each event of a late question, see `vqengine.servers`")
    ap.add_argument("--second-kind", default="media")
    ap.add_argument("--second-model", default="onejev-4b")
    ap.add_argument("--reduce", action="store_true", help="the overload rule reduces the load")
    ap.add_argument("--clients", type=int, default=3)
    ap.add_argument("--upload-s", type=float, default=300, help="the pause before each calibration upload, or 0 for no upload")
    ap.add_argument("--stored", type=Path, help="the stored frames of `vqengine.startup`. The engine then does its startup checks first")
    ap.add_argument("--new-questions", type=int, default=1500, help="a new question set after this number of frames, or 0")
    ap.add_argument("--cores", default="", help="the two cores of the engine, for example 10,11")
    ap.add_argument("--mode", default="reduce-overhead", help="the mode of torch.compile, or none for the eager mode")
    a = ap.parse_args(argv)
    if a.stored and a.low_bit != "16":
        ap.error("the startup checks compare with the 16-bit weights, and the low-bit engine does not keep them")
    user = Settings.load(a.settings) if a.settings else Settings()
    from benchmarks.check_tracker import scene
    from vqengine.images import FrameCopy
    device = torch.device(a.device)
    cuda = device.type == "cuda"
    cores = [int(c) for c in a.cores.split(",")] if a.cores else None
    others = os.sched_getaffinity(0) - set(cores) if cores else None         # read this before the pin: a new process gets the cores of its parent
    a.out.parent.mkdir(parents=True, exist_ok=True)
    result = {"device": torch.cuda.get_device_name(device) if cuda else "cpu", "torch": torch.__version__, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
              "settings": {k: str(v) for k, v in vars(a).items() if k in ("load", "window", "frames", "slow", "mode", "clients", "upload_s", "cores", "reduce", "objects", "find", "decision", "low_bit", "late_questions", "second_model", "second_url", "open_phrase")},
              "user_settings": vars(user)}
    if cuda:
        result["gpu_memory_used_at_start_mib"] = device_used_mib(device)
    t = time.perf_counter()
    heavy = a.load == "L8"
    shapes = (1, 2, 4, 8) if heavy else (1, 2) if a.objects and a.objects <= 2 else (1, 2, 4)
    parts = ("frame", "window", "localization") + (("phrase",) if a.find == "check" else ()) + (("late",) if a.late_store or a.open_phrase else ())
    e = Engine(Setup(a.models_dir, device, a.decision, a.low_bit, a.mode), a.load, shapes=shapes, windows=("recent", "multiscale") if a.window == "multiscale" else ("recent",), parts=parts, fps=user.frame_rate, slow=a.slow)
    e.phrases(DETECT[:2])
    hold = FrameCopy(device)
    held = [hold.hold(f) for f in scene(a.video, 920, 16)]
    result["load_s"] = round(time.perf_counter() - t, 1)
    t = time.perf_counter()
    e.warm(held)
    result["compile_and_warm_s"] = round(time.perf_counter() - t, 1)
    print("WARM", result["load_s"], result["compile_and_warm_s"], flush=True)
    if a.stored:
        from vqengine import startup
        rows = e.rows
        result["startup_checks"] = startup.run(a.decision, a.mode, e.fp, {b: (e.passes[b], e.ask[b]) for b in e.passes}, np.load(a.stored))     # an error stops the engine here
        e.register(rows)
        print("STARTUP", json.dumps(result["startup_checks"]), flush=True)
    live = Live(a, e, held)
    if a.late_store:
        from benchmarks.late_list import LateList
        live.late = LateList(a, e, live.s, others)
    if cores:
        os.sched_setaffinity(0, {cores[0]})
    result["calibration"] = live.calibrate(a.calibrate)
    print("CALIBRATION", json.dumps(result["calibration"]), flush=True)
    result["highest_frame_rate"] = e.highest_rate(result["calibration"]["frame_job"]["p99"], looks=(LIMIT + 1) * len(live.open_phrases))
    print("FRAME RATE", user.frame_rate, "and the highest rate for this GPU by calculation:", result["highest_frame_rate"], flush=True)
    clients = sender = source = None
    got = {}
    try:
        clients = Clients(str(a.out.parent), a.clients, a.upload_s, cpus=others)
        sender = Sender(clients, cores[-1] if cores else None)
        sender.start()
        source = LiveSource(a.video, (device.index or 0) if cuda else None, cores, others, fps=user.frame_rate)
        if a.pictures and user.picture_memory:
            from vqengine.picture_writer import Pictures
            live.pictures = Pictures(a.pictures, user, "bench", SIZE, round(time.time() * 1000), others)
            live.pictures.start()
        if live.late:
            live.late.start()
        source.start()
        result["run"] = live.run(source, sender, a.frames)
    except Exception as x:
        result["error"] = f"{type(x).__name__}: {x}"
        raise
    finally:
        if source is not None:
            source.close()
        if live.late and live.late.desk.ident:
            live.late.close()
            result["late_questions"] = live.late.result()
        lost = sender.close() if sender is not None else None
        if live.pictures is not None:
            w = live.pictures
            failed = w.close()
            result["pictures"] = {"written": w.written, "lost": w.lost, "ms": stats(w.ms), "bytes": stats(w.bytes), "error": failed}
        if clients is not None:
            got = clients.close()
        if lost is not None and "error" not in result:
            result["error"] = f"the sender: {type(lost).__name__}: {lost}"
        if "error" not in result and set(got) != {"uploads", "clients"}:
            result["error"] = "a client process gave no result"
        if "error" in result:
            a.out.write_text(json.dumps(result, indent=1))
    if "error" in result:
        raise RuntimeError(result["error"])
    seen = received(got["clients"], result["run"]["first_frame"], result["run"]["last_frame"])
    result["uploads"] = [{k: v for k, v in u.items() if k not in ("start", "end")} for u in got["uploads"]]
    result["run"]["thresholds"]["T6"] = variation(live.starts, live.frame_ms, got["uploads"], sum(len(c) >= 0.9 * a.frames for c in seen))
    result["clients"] = [{"messages": len(c), "missing": a.frames - len(c), "first_byte_to_client_ms": stats([x for _, x in c])} for c in seen]
    if cuda:
        result["torch_peak_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
        result["torch_reserved_mib"] = round(torch.cuda.memory_reserved(device) / 2**20)
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    a.out.write_text(json.dumps(result, indent=1))
    print("RUN", json.dumps({k: v for k, v in result["run"].items() if k not in ("stages_ms", "open_phrases")}), flush=True)
    if live.late:
        print("LATE", json.dumps({k: v for k, v in result["late_questions"].items() if k != "questions"}), flush=True)
    print("CLIENTS", json.dumps(result["clients"]), json.dumps(result["uploads"][:3]), flush=True)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
