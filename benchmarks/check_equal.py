"""The equality test: the programs of the engine against the library, with the same images on both sides.

The compiled side uses the programs and the shapes of `vqengine.engine`. The reference is the library in 32-bit.

  - `frame`: the frame pass with 8 rows on each of 5,000 frames.
  - `gap`: one time each second (1,000 runs), the window pass on 4 frames, the detector, and the phrase check on the boxes of
    the detector. The phrase check reads the features that the frame pass stored.
  - `tracker`: 50 scenes of 100 frames with 4 objects at most, because the detector can find fewer. The last object starts 12 frames
    later than the others and joins after a catch-up. The first object leaves after 60 frames.

`--bits 32` compares the compiled side in 32-bit: no answer changes, 99% of the probability differences are 0.001 or less, and the
largest is 0.01 or less.
The section `frame` then also has the library against itself, with each input value moved to the next 32-bit number above or below
it, at random (`library_one_step`). This shows how much of a difference comes from rounding alone.
`--bits 16` compares two 16-bit sides, the library and the compiled side, each with the reference: the share of changed answers
of the compiled side is at most 0.5 percentage points above the share of the library.
  - An answer is changed if another option has the highest probability.
  - A detector box is changed if the other side has no box with the same label and an overlap of 0.5 or more.
  - A mask is changed if its overlap with the mask of the reference is below 0.95.

The sections `frame` and `gap` run the reference first, keep its answers, and remove it from the memory. So the test of the 4B model fits on
a GPU with 32 GB: the reference in 32-bit alone needs about 17 GiB, and the two 16-bit sides together need about the same.

A section gives a decision only when it is complete and the programs are compiled. Each output file holds the results of one
configuration and one video.

Usage: python -m benchmarks.check_equal --bits 16 --out out/equal_16.json --video data/test_video.mp4
"""
import argparse
import collections
import gc
import json
import time
from pathlib import Path

import numpy as np
import torch

from benchmarks.bench_gap_jobs import boxes_against
from benchmarks.check_tracker import boxes, scene, start
from benchmarks.eager import EagerModels
from benchmarks.live_load import FILL
from vqengine.engine import DETECT, RING, WINDOWS, Engine, Setup
from vqengine.images import SIZE
from vqengine.models import DECISION
from vqengine.questions import L4_ROWS, L8_ROWS, box_row, tokens
from vqengine.runtime import step_begin
from vqengine.servers import small
from vqengine.source import FrameSource

PHRASE = "person that carries a bag"
NOT_COMPLETE = "no decision: the section is not complete"


class Difference:
    """Counts for one side against the reference. An answer is a list of (probabilities, share)."""

    def __init__(self):
        self.rows, self.changed, self.d, self.clear_changed = 0, 0, [], 0

    def add(self, ref, got):
        assert len(ref) == len(got)
        for (p, _), (q, _) in zip(ref, got):
            p, q = p.float().cpu(), q.float().cpu()
            if not (torch.isfinite(p).all() and torch.isfinite(q).all()):
                raise RuntimeError("a probability is not a finite number")
            self.rows += 1
            self.d.append(float((p - q).abs().max()))
            if int(p.argmax()) != int(q.argmax()):
                self.changed += 1
                top = p.topk(2).values
                self.clear_changed += int(float(top[0] - top[1]) > 0.10)

    def result(self):
        d = sorted(self.d)
        return {"rows": self.rows, "changed": self.changed, "changed_percent": round(100 * self.changed / self.rows, 4),
                "changed_with_a_lead_above_0_10": self.clear_changed, "largest_difference": round(d[-1], 6),
                "p99_difference": round(d[int(0.99 * (len(d) - 1))], 6), "above_0_02": sum(x > 0.02 for x in d)}


class Overlap:
    """The masks of one side against the reference."""

    def __init__(self):
        self.n = self.changed = self.empty = 0
        self.sum, self.lowest = 0.0, 1.0

    def add(self, ref, got):
        a, b = ref.flatten() > 0, got.flatten() > 0
        union = int((a | b).sum())
        if union == 0:
            self.empty += 1                                   # both sides say that the object is not there
            return
        v = int((a & b).sum()) / union
        self.n, self.changed, self.sum, self.lowest = self.n + 1, self.changed + int(v < 0.95), self.sum + v, min(self.lowest, v)

    def result(self):
        n = max(1, self.n)
        return {"masks": self.n, "both_empty": self.empty, "changed": self.changed, "changed_percent": round(100 * self.changed / n, 4),
                "mean_overlap": round(self.sum / n, 5), "lowest_overlap": round(self.lowest, 4)}


def rule(sides, bits, get):
    """The decision for one kind of answer. `get` reads the result of one side."""
    if bits == 32:
        x = get(sides["compiled"])
        values = {k: x[k] for k in ("changed", "p99_difference", "largest_difference")}
        return {**values, "limits": [0, 0.001, 0.01], "pass": x["changed"] == 0 and x["p99_difference"] <= 0.001 and x["largest_difference"] <= 0.01}
    more = round(get(sides["compiled"])["changed_percent"] - get(sides["library"])["changed_percent"], 4)
    return {"points_above_the_library": more, "limit": 0.5, "pass": more <= 0.5}


def one_step(x, noise):
    """Each value moves to the next number of its type above or below it, at random."""
    up = torch.randint(0, 2, x.shape, generator=noise, device=x.device, dtype=torch.bool)
    return torch.where(up, torch.nextafter(x, torch.full_like(x, torch.inf)), torch.nextafter(x, torch.full_like(x, -torch.inf)))


def planes(image):
    return torch.from_numpy(np.asarray(image).copy()).permute(2, 0, 1)


class LibrarySide:
    def __init__(self, a, device, dtype, detector=False):
        self.r = EagerModels(a.models_dir, a.decision, device, dtype)
        self.device, self.dtype, self.fp = device, dtype, self.r.framepass()
        self.eight = self.fp.prepare(L8_ROWS, visual_tokens=144, row_len=64)
        n, gap, _, _ = WINDOWS["recent"]
        self.window = self.fp.prepare(L4_ROWS, visual_tokens=144, row_len=64, n_images=n, video_gap_s=gap * 0.2)
        if detector:
            self.proc, self.detector = self.r.detector_model()
        self.noise = torch.Generator(device).manual_seed(0)

    def ask(self, plan, images):
        self.fp.plan = plan
        return self.fp.run(images)

    def ask_one_step(self, plan, images):
        """The same pass, with each input value moved by one 32-bit rounding step."""
        pixels = self.fp.pixels
        self.fp.pixels = lambda x: one_step(pixels(x), self.noise)
        try:
            return self.ask(plan, images)
        finally:
            del self.fp.pixels

    def boxes(self, frame):
        x = self.proc(frame, text=DETECT, task="Detect {}.".format(", ".join(DETECT)), return_tensors="pt")
        x = {k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device)) for k, v in x.items()}
        return self.proc.post_process_grounded_object_detection(self.detector(**x), text_labels=[DETECT], threshold=0.3, target_sizes=[SIZE])[0]

    def phrase(self, frame, rows):
        return self.ask(self.fp.prepare(rows, visual_tokens=144, row_len=64), [small(frame)])


class EngineSide:
    """The programs of the engine with images from the CPU, so the image step has no effect on the result."""

    def __init__(self, a, device, dtype, parts):
        self.mode, self.device = a.mode, device
        self.e = Engine(Setup(a.models_dir, device, a.decision, mode=a.mode, dtype=dtype), "L8", parts=parts, frame_budgets=(256,), window_budgets=(128,))
        self.e.fp.prepare(L8_ROWS, visual_tokens=144, row_len=64)

    def run(self, programs):
        for f in programs.values():
            step_begin(self.mode, self.device)
            f()

    def frame(self, k, image):
        e = self.e
        step_begin(self.mode, self.device)
        e.slot.fill_(k % RING)
        return e.passes[256].answers(e.ask[256](e.fp.pixels([image])))

    def window(self, images):
        p = self.e.windows["recent", 128]
        for i, x in enumerate(images):
            p.images[i].copy_(planes(x))
        self.run(self.e.window_run["recent", 128])
        return p.result()

    def boxes(self, frame):
        d = self.e.detector
        d.image.pixels.copy_(d.proc(frame, text=DETECT, task="Detect", return_tensors="pt")["pixel_values"])
        self.run(self.e.detector_run)
        return d.select(SIZE)

    def phrase(self, k, rows):
        p = self.e.phrase
        p.fixed.load_rows(*tokens(self.e.fp.tok, rows))
        p.at.fill_(k % RING)
        self.run(self.e.phrase_run)
        return p.result()


def names(a):
    return ("compiled",) if a.bits == 32 else ("library", "compiled")


def frames(a):
    """The frames of the sections `frame` and `gap`. Each call reads the video from the start of the section."""
    source = FrameSource(a.video, fps="5")
    try:
        for _ in range(a.first):
            source.next()
        for i in range(a.frames):
            yield i, source.next()
    finally:
        source.close()


def films(a):
    """One time each second: the frame number, the frame, and the images of the window pass."""
    n, gap, _, _ = WINDOWS["recent"]
    film = collections.deque(maxlen=gap * (n - 1) + 1)
    for i, frame in frames(a):
        film.append(frame)
        if len(film) == film.maxlen and i % 5 == 4:
            yield i, frame, [small(f) for f in list(film)[::gap]]


def kept(answers):
    """The answers in the memory of the CPU."""
    return [(p.float().cpu(), share) for p, share in answers]


def free(device):
    """Give the memory of the removed models back to the GPU."""
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


def frame_section(a, device, dtype, save):
    exact = LibrarySide(a, device, torch.float32)
    t, refs, steps = time.perf_counter(), [], []
    for _, frame in frames(a):
        refs.append(kept(exact.ask(exact.eight, [small(frame)])))
        if a.bits == 32:
            steps.append(kept(exact.ask_one_step(exact.eight, [small(frame)])))
    del exact
    free(device)
    lib = LibrarySide(a, device, dtype) if a.bits == 16 else None
    mine = EngineSide(a, device, dtype, ("frame",))
    sides = {k: Difference() for k in names(a) + (("library_one_step",) if a.bits == 32 else ())}
    for i, frame in frames(a):
        image, ref = small(frame), refs[i]
        sides["compiled"].add(ref, mine.frame(i, image))
        if lib:
            sides["library"].add(ref, lib.ask(lib.eight, [image]))
        else:
            sides["library_one_step"].add(ref, steps[i])
        if i % 500 == 499 or i == a.frames - 1:
            out = {"frames": i + 1, "seconds": round(time.perf_counter() - t), **{k: v.result() for k, v in sides.items()}}
            out["rule"] = {"frame_pass": rule(out, a.bits, lambda x: x)}
            save("frame", out, i == a.frames - 1)


def gap_section(a, device, dtype, save):
    exact = LibrarySide(a, device, torch.float32, detector=True)
    t, refs, runs = time.perf_counter(), {}, 0
    for i, frame, images in films(a):
        found = {k: v.cpu() if torch.is_tensor(v) else v for k, v in exact.boxes(frame).items()}
        rows = [box_row(PHRASE, b) for b in ([tuple(b) for b in found["boxes"][:8].tolist()] + FILL)[:8]]       # the same rows on each side
        refs[i] = kept(exact.ask(exact.window, images)), found, rows, kept(exact.phrase(frame, rows))
    del exact
    free(device)
    lib = LibrarySide(a, device, dtype, detector=True) if a.bits == 16 else None
    mine = EngineSide(a, device, dtype, ("frame", "window", "phrase", "localization"))
    jobs = ("window_recent", "phrase_check")
    answers = {k: {j: Difference() for j in jobs} for k in names(a)}
    found = {k: collections.Counter() for k in names(a)}
    for i, frame, images in films(a):
        ref_window, ref_boxes, rows, ref_phrase = refs[i]
        mine.frame(i, small(frame))
        got = {"compiled": (mine.window(images), mine.boxes(frame), mine.phrase(i, rows))}
        if lib:
            got["library"] = (lib.ask(lib.window, images), lib.boxes(frame), lib.phrase(frame, rows))
        for k, (w, b, p) in got.items():
            answers[k]["window_recent"].add(ref_window, w), answers[k]["phrase_check"].add(ref_phrase, p)
            x = boxes_against([ref_boxes], [b])
            found[k].update({j: x[j] for j in ("boxes", "missing", "new", "frames_with_the_same_boxes")})
        runs += 1
        if runs % 200 == 0 or i >= a.frames - 5:
            out = {"runs": runs, "seconds": round(time.perf_counter() - t)}
            for k in names(a):
                b = dict(found[k])
                b["changed_percent"] = round(100 * (b["missing"] + b["new"]) / max(1, b["boxes"]), 4)
                out[k] = {"detector": b, **{j: v.result() for j, v in answers[k].items()}}
            out["rule"] = {j: rule(out, a.bits, lambda x: x[j]) for j in jobs}
            if a.bits == 16:
                out["rule"]["detector"] = rule(out, 16, lambda x: x["detector"])
            else:
                same = found["compiled"]["missing"] + found["compiled"]["new"] == 0
                out["rule"]["detector"] = {"missing_and_new_boxes": found["compiled"]["missing"] + found["compiled"]["new"], "limit": 0, "pass": same}
            save("gap", out, i >= a.frames - 5)


def tracker_section(a, device, dtype, save):
    from vqengine.live_tracks import LiveTracks
    from vqengine.runtime import compiled
    exact, half = EagerModels(a.models_dir, a.decision, device, torch.float32), EagerModels(a.models_dir, a.decision, device, dtype)
    proc, model = half.tracker_model()
    live = LiveTracks(model, dtype, (1, 2, 4), lambda m: compiled(a.mode, m))
    sides, t, due, count = {k: Overlap() for k in names(a)}, time.perf_counter(), 0, collections.Counter()
    refs = {"exact": exact, **({"library": half} if a.bits == 16 else {})}
    scenes, frames_each, late, leave = a.scenes, 100, 12, 60

    def masks(r, frames, box, first):
        """The masks of the library for one object in a session of its own."""
        s = start(r, frames[first], [box])
        return {first + 1 + i: r.tracker_step(s, f).pred_masks.reshape(-1).cpu() for i, f in enumerate(frames[first + 1:])}

    for n in range(scenes):
        frames = scene(a.video, 5 + n * a.scene_step, frames_each + 1)
        if len(frames) != frames_each + 1:
            raise RuntimeError(f"scene {n} has {len(frames)} frames, and it needs {frames_each + 1}")
        marks = {i: (b, 0) for i, b in enumerate(boxes(exact, frames[0], 3))}
        marks.update({9: (b, late) for b in boxes(exact, frames[late], 1)})
        want = {k: {i: masks(r, frames, b, first) for i, (b, first) in marks.items()} for k, r in refs.items()}
        x = [proc(images=f, return_tensors="pt").pixel_values.to(device, dtype) for f in frames]
        live.ids.clear()

        def step(f, *args):
            step_begin(a.mode, device)
            return f(*args)
        for i, (b, first) in marks.items():
            if first == 0:
                step(live.start, x[0], b), live.join(i)
        there = lambda i, k: k > late + 3 if i == 9 else i != 0 or k <= leave              # the frames on which the compiled side has object i
        for k in range(1, len(x)):
            tracked = step(live.frame, x[k])
            ids = {i for i in marks if there(i, k)}
            if set(live.ids) != ids or len(live.ids) != len(ids) or (tracked is None) != (not ids) or (ids and len(tracked[0]) < len(ids)):
                raise RuntimeError(f"scene {n}, frame {k}: the tracker has the objects {live.ids} and not {sorted(ids)}")
            low = tracked[0].cpu() if ids else None
            for at, i in enumerate(live.ids):
                sides["compiled"].add(want["exact"][i][k], low[at])
            due += len(ids)
            if k == late + 3 and 9 in marks:                  # the detector takes some time, so the start is 3 frames late
                step(live.start, x[late], marks[9][0])
                for j in range(late + 1, k + 1):
                    step(live.follow, x[j])
                live.join(9)
                count["late_joins"] += 1
            if k == leave and 0 in live.ids:
                live.remove(0)
                count["objects_that_left"] += 1
            count["frames"] += 1
        if a.bits == 16:
            for i, (b, first) in marks.items():               # the frames on which the compiled side also has this object
                for k, m in want["library"][i].items():
                    if there(i, k):
                        sides["library"].add(want["exact"][i][k], m)
        count["objects"] += len(marks)
        count[f"scenes_with_{len(marks)}_objects"] += 1
        if n % 10 == 9 or n == scenes - 1:
            out = {"scenes": n + 1, **dict(sorted(count.items())), "seconds": round(time.perf_counter() - t), **{k: v.result() for k, v in sides.items()}}
            if any(v.n + v.empty != due for v in sides.values()) or not min(v.n for v in sides.values()):
                raise RuntimeError(f"{due} masks are due, and the sides have {[(v.n, v.empty) for v in sides.values()]}")
            out["rule"] = {"masks": rule(out, 16, lambda v: v) if a.bits == 16 else
                           {"changed": out["compiled"]["changed"], "limit": 0, "pass": out["compiled"]["changed"] == 0}}
            save("tracker", out, n == scenes - 1)
        del x, want, frames
        gc.collect()


def write(path, result):
    """Replace the file in one step, so a reader never sees a part of it."""
    part = path.with_name(path.name + ".part")
    part.write_text(json.dumps(result, indent=1))
    part.replace(path)


def older(path, here, sections):
    """The content of the output file for a new run: the other sections of the same configuration, and none of the sections that run now."""
    old = json.loads(path.read_text()) if path.exists() else {}
    if old and any(old.get(k) != v for k, v in here.items()):
        raise SystemExit(f"{path} has the results of another configuration. Use another file.")
    return {**here, **{k: v for k, v in old.items() if k not in here and k not in sections}}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--video", required=True)
    ap.add_argument("--models-dir", default="models", type=Path)
    ap.add_argument("--decision", default=DECISION, help="the folder of the decision model in the models directory")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--bits", type=int, default=16, choices=[16, 32])
    ap.add_argument("--sections", default="frame,gap,tracker")
    ap.add_argument("--frames", type=int, default=5000)
    ap.add_argument("--first", type=int, default=0, help="the first frame of the sections `frame` and `gap`")
    ap.add_argument("--scenes", type=int, default=50)
    ap.add_argument("--scene-step", type=int, default=29, help="seconds from the start of one scene to the start of the next one")
    ap.add_argument("--mode", default="reduce-overhead")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    dtype = torch.float32 if a.bits == 32 else torch.float16
    a.out.parent.mkdir(parents=True, exist_ok=True)
    if torch.backends.cuda.matmul.allow_tf32 or torch.backends.cudnn.allow_tf32:
        raise SystemExit("TF32 is on, so the reference has no 32-bit precision")
    here = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "torch": torch.__version__, "bits": a.bits, "mode": a.mode,
            "reference_uses_tf32": False, "video": [Path(a.video).name, Path(a.video).stat().st_size], "models": str(a.models_dir)}
    result = older(a.out, here, a.sections.split(","))
    for s in a.sections.split(","):                           # an older result of these sections is gone now, also if this run stops early
        result[s] = {"complete": False, "rule": NOT_COMPLETE}
    write(a.out, result)

    def save(name, out, complete):
        if not complete:
            out = {**out, "rule": NOT_COMPLETE}
        elif a.mode == "none":
            out = {**out, "rule": "no decision: the programs are not compiled"}
        result[name] = {"written": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "complete": complete, "first_frame": a.first, **out}
        write(a.out, result)
        print(name.upper(), json.dumps(out), flush=True)
    with torch.no_grad():
        for s in a.sections.split(","):
            {"frame": frame_section, "gap": gap_section, "tracker": tracker_section}[s](a, device, dtype, save)
            free(device)
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
