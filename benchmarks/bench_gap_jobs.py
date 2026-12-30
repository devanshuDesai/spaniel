"""The compiled stages of the gap jobs: detector, window pass, and phrase check.

Three sections:
  - `times`: the time of each stage alone, with the video decoder in use.
  - `equal`: the results against the library in 32-bit, for the library in 16-bit and for the stages in 16-bit. The stages
    run with the images of the GPU, and also with the images of the library. The second result shows the stages alone.
  - `mixed`: a frame job of load L4 runs before each stage. The results must be the same as with no frame job between the
    stages, and the results of the frame jobs must be the same as with no stages. This shows that no pass changes the
    memory of another one.

Usage: python -m benchmarks.bench_gap_jobs --out out/gap_jobs.json --video data/test_video.mp4
"""
import argparse
import gc
import json
import time
from pathlib import Path

import torch
from PIL import Image

from benchmarks.bench_frame_job import compare, new_tracker
from benchmarks.check_tracker import scene
from benchmarks.eager import EagerModels, start_decode_load
from vqengine.detector import FixedDetector
from vqengine.fixed_pass import FixedFramePass
from vqengine.images import FrameCopy, FrameImages, Resize
from vqengine.library import sync
from vqengine.models import DECISION
from vqengine.questions import L4_ROWS, L8_ROWS, LOADS, TOKEN_SIZES
from vqengine.runtime import compile_counters, compiled, device_used_mib, new_compiles, stats, step_begin
from vqengine.staged_pass import StagedPass

CLASSES = ["person", "vehicle", "animal"]
# name: rows, frames of the pass, seconds between two frames, parts of the vision model, parts of the language model
PASSES = {"window_recent": (L4_ROWS, 4, 0.6, 1, 2), "window_multiscale": (L4_ROWS, 8, 0.6, 2, 3), "phrase_check": (L8_ROWS, 1, None, 1, 2)}


class Jobs:
    """The gap jobs of one model set, compiled. Each job has an input step and a list of stages."""

    def __init__(self, a, r):
        self.a, self.device = a, r.device
        proc, model = r.detector_model()
        self.detector = FixedDetector(model, proc, r.dtype)
        self.detector.load(CLASSES)
        self.image = compiled(a.mode, self.detector.image)
        self.passes = {}
        fp = r.framepass()
        for name, (rows, n, gap, vision, text) in PASSES.items():
            fp.prepare(rows, visual_tokens=144, row_len=64, n_images=n, video_gap_s=gap)
            self.passes[name] = StagedPass(FixedFramePass(fp).eval(), fp, vision, text)
        w, h = TOKEN_SIZES[144]
        self.small = Resize((1080, 1920), (h, w), r.device)
        self.stages = {"detector": {k: compiled(a.mode, s) for k, s in self.detector.stages.items()}}
        self.stages.update({n: {k: compiled(a.mode, s) for k, s in p.stages.items()} for n, p in self.passes.items()})

    def input(self, job, frames):
        """`frames`: 8-bit frames on the GPU. The detector and the phrase check read the last one."""
        if job == "detector":
            step_begin(self.a.mode, self.device)
            self.image(frames[-1])
        else:
            images = self.passes[job].images
            for i, f in enumerate(frames[-images.shape[0]:]):
                images[i].copy_(self.small(f.permute(2, 0, 1).float()))

    def library_input(self, job, film):
        """The same step with the images of the library, made on the CPU from the Pillow frames."""
        if job == "detector":
            x = self.detector.proc(film[-1], text=CLASSES, task="Detect", return_tensors="pt")["pixel_values"]
            self.detector.image.pixels.copy_(x)
        else:
            images = self.passes[job].images
            for i, f in enumerate(film[-images.shape[0]:]):
                x = f.resize(TOKEN_SIZES[144], Image.BILINEAR)
                images[i].copy_(torch.frombuffer(bytearray(x.tobytes()), dtype=torch.uint8).view(x.height, x.width, 3).permute(2, 0, 1))

    def stage(self, job, name):
        step_begin(self.a.mode, self.device)
        self.stages[job][name]()

    def result(self, job):
        return self.detector.select((1080, 1920)) if job == "detector" else self.passes[job].result()


class FrameJob:
    """The model part of the frame job at load L4, as in `bench_frame_job`."""

    def __init__(self, a, r, first):
        self.a, self.device = a, r.device
        fp = r.framepass()
        fp.prepare(LOADS["L4"]["rows"], visual_tokens=144, row_len=64)
        self.questions = FixedFramePass(fp).eval()
        _, self.tracker = new_tracker(r, first, 4)
        self.start = {k: v.clone() for k, v in self.tracker.named_buffers()}
        self.images = compiled(a.mode, FrameImages(fp, r.tracker_model()[0], r.device, r.dtype).eval())
        self.ask, self.track, self.see = compiled(a.mode, self.questions), compiled(a.mode, self.tracker), compiled(a.mode, r.heatmap_model())

    def reset(self):
        for k, v in self.tracker.named_buffers():
            v.copy_(self.start[k])

    def __call__(self, frame):
        step_begin(self.a.mode, self.device)
        patches, small, large = self.images(frame)
        got = self.questions.answers(self.ask(patches))
        self.see(pixel_values=small)
        return got, self.track(large)[0].cpu()


def timed(device, f):
    sync(device)
    t0 = time.perf_counter()
    f()
    sync(device)
    return (time.perf_counter() - t0) * 1000


def iou(a, b):
    x = (torch.minimum(a[:, None, 2:], b[None, :, 2:]) - torch.maximum(a[:, None, :2], b[None, :, :2])).clamp(min=0).prod(-1)
    area = lambda v: (v[:, 2:] - v[:, :2]).prod(-1)
    return x / (area(a)[:, None] + area(b)[None] - x)


def boxes_against(ref, got):
    """Boxes of one label with an overlap of 0.5 or more are a pair. The other boxes are missing or new."""
    n = pairs = new = same = 0
    overlaps, scores = [], []
    for A, B in zip(ref, got):
        found = 0
        a, b = A["boxes"].float().cpu(), B["boxes"].float().cpu()
        free = set(range(len(b)))
        o = iou(a, b) if len(a) and len(b) else None
        for i in range(len(a)):
            best = max((j for j in free if A["text_labels"][i] == B["text_labels"][j]), key=lambda j: float(o[i, j]), default=None)
            if best is not None and float(o[i, best]) >= 0.5:
                free.discard(best)
                found += 1
                overlaps.append(float(o[i, best])), scores.append(abs(float(A["scores"][i]) - float(B["scores"][best])))
        n, pairs, new, same = n + len(a), pairs + found, new + len(free), same + int(found == len(a) and not free)
    return {"frames": len(ref), "frames_with_the_same_boxes": same, "boxes": n, "missing": n - pairs, "new": new,
            "mean_overlap": round(sum(overlaps) / max(1, len(overlaps)), 5), "lowest_overlap": round(min(overlaps, default=1.0), 4),
            "largest_score_difference": round(max(scores, default=0.0), 4)}


def times(a, jobs, held, copy):
    decode = start_decode_load(a.video, jobs.device.index or 0) if jobs.device.type == "cuda" else None
    out = {}
    try:
        for job, stages in jobs.stages.items():
            frames = [copy(h).clone() for h in held[:8]]
            ms = {k: [] for k in ("input", *stages)}
            first, before = time.perf_counter(), None
            for i in range(a.warmup + a.runs):
                if i == a.warmup:
                    before = compile_counters()
                t = {"input": timed(jobs.device, lambda: jobs.input(job, frames))}
                for k in stages:
                    t[k] = timed(jobs.device, lambda: jobs.stage(job, k))
                if i == 0:
                    first = time.perf_counter() - first
                if i >= a.warmup:
                    for k, v in t.items():
                        ms[k].append(v)
            out[job] = {"first_call_s": round(first, 1), "ms": {k: stats(v) for k, v in ms.items()}, "stages_total_p50": round(sum(stats(ms[k])["p50"] for k in stages), 2),
                        "new_compiles_after_warmup": new_compiles(before, compile_counters())}
            print("TIMES", job, json.dumps(out[job]), flush=True)
        if decode is not None and decode.poll() is not None:
            raise RuntimeError("the decoder load stopped")
    finally:
        if decode is not None:
            decode.kill()
    return out


def library_results(a, dtype, device, films):
    """The answers and the boxes of the library for each film. A film is a list of 8 frames."""
    r = EagerModels(a.models_dir, a.decision, device, dtype)
    proc, m = r.detector_model()
    out = {"detector": []}
    for film in films:
        x = proc(film[-1], text=CLASSES, task="Detect {}.".format(", ".join(CLASSES)), return_tensors="pt")
        x = {k: (v.to(device, dtype) if v.is_floating_point() else v.to(device)) for k, v in x.items()}
        out["detector"].append(proc.post_process_grounded_object_detection(m(**x), text_labels=[CLASSES], threshold=0.3, target_sizes=[(1080, 1920)])[0])
    fp = r.framepass()
    for name, (rows, n, gap, _, _) in PASSES.items():
        fp.prepare(rows, visual_tokens=144, row_len=64, n_images=n, video_gap_s=gap)
        out[name] = [fp.run([f.resize(TOKEN_SIZES[144], Image.BILINEAR) for f in film[-n:]]) for film in films]
    del r, fp, m
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return out


def against(ref, got):
    return {k: (boxes_against if k == "detector" else compare)(ref[k], got[k]) for k in ref}


def equal(a, jobs, films, copy, exact, half):
    got, same_images = {k: [] for k in jobs.stages}, {k: [] for k in jobs.stages}
    for film in films:
        frames = [copy(copy.hold(f)).clone() for f in film]
        for job, stages in jobs.stages.items():
            for results, load in ((got, lambda: jobs.input(job, frames)), (same_images, lambda: jobs.library_input(job, film))):
                load()
                for k in stages:
                    jobs.stage(job, k)
                results[job].append(jobs.result(job))
    out = {"library_16_bit": against(exact, half), "stages_16_bit": against(exact, got), "stages_16_bit_library_images": against(exact, same_images)}
    for k, v in out.items():
        print("EQUAL", k, json.dumps(v), flush=True)
    return out


def mixed(a, jobs, job, held, copy):
    """`rounds` times all gap jobs, first with no frame job between the stages, and then with one before each stage."""
    order = [(j, s) for j, stages in jobs.stages.items() for s in stages]
    frames = [copy(h).clone() for h in held]
    n, total = len(frames), a.rounds * len(order)

    def flat(j):
        return torch.cat([jobs.detector.decoder.boxes, jobs.detector.decoder.logits], 1).cpu() if j == "detector" else torch.cat(
            [jobs.passes[j].probabilities, jobs.passes[j].share[:, None]], 1).cpu()

    def run(with_frame_job, with_stages):
        job.reset()
        found, answers, ms_frame, ms_stage, i = {}, [], [], {}, 0
        for k in range(a.rounds):
            if with_stages:
                for j in jobs.stages:
                    jobs.input(j, [frames[(k * 8 + x) % n] for x in range(8)])
            for j, s in order:
                if with_frame_job:
                    ms_frame.append(timed(jobs.device, lambda: answers.append(job(frames[i % n]))))
                    i += 1
                if with_stages:
                    ms_stage.setdefault(f"{j}/{s}", []).append(timed(jobs.device, lambda: jobs.stage(j, s)))
                    if s == list(jobs.stages[j])[-1]:
                        found[k, j] = flat(j)
        return found, answers, ms_frame, ms_stage

    run(True, True)                                          # record each graph
    before = compile_counters()
    alone, _, _, ms_alone = run(False, True)
    _, plain, ms_plain, _ = run(True, False)
    found, answers, ms_frame, ms_stage = run(True, True)
    biggest = lambda x, y: float((x.nan_to_num(neginf=-1e4) - y.nan_to_num(neginf=-1e4)).abs().max())
    out = {"rounds": a.rounds, "frame_jobs": total,
           "largest_difference_of_a_gap_job": max(biggest(alone[k], found[k]) for k in alone),
           "largest_difference_of_an_answer": max(float((x[0] - y[0]).abs().max()) for (A, _), (B, _) in zip(plain, answers) for x, y in zip(A, B)),
           "largest_difference_of_a_mask": max(float((A - B).abs().max()) for (_, A), (_, B) in zip(plain, answers)),
           "frame_job_ms_with_no_stages": stats(ms_plain), "frame_job_ms_with_stages": stats(ms_frame),
           "stage_ms_with_no_frame_jobs": {k: stats(v) for k, v in ms_alone.items()}, "stage_ms_with_frame_jobs": {k: stats(v) for k, v in ms_stage.items()},
           "new_compiles_after_warmup": new_compiles(before, compile_counters())}
    print("MIXED", json.dumps(out), flush=True)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--video", required=True)
    ap.add_argument("--models-dir", default="models", type=Path)
    ap.add_argument("--decision", default=DECISION, help="the folder of the decision model in the models directory")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sections", default="times,equal,mixed")
    ap.add_argument("--runs", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--rounds", type=int, default=30, help="section mixed: runs of all gap jobs")
    ap.add_argument("--films", type=int, default=100, help="section equal: groups of 8 frames, from 4 scenes")
    ap.add_argument("--mode", default="reduce-overhead", help="the mode of torch.compile, or none")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    sections = a.sections.split(",")
    result = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "torch": torch.__version__, "dtype": str(dtype), "mode": a.mode,
              "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "passes": {k: {"rows": len(v[0]), "frames": v[1], "vision_stages": v[3], "text_stages": v[4]} for k, v in PASSES.items()}}
    if device.type == "cuda":
        result["gpu_memory_used_at_start_mib"] = device_used_mib(device)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    save = lambda: a.out.write_text(json.dumps(result, indent=1))
    copy = FrameCopy(device)
    with torch.no_grad():
        each = max(1, a.films // 4)
        films = []
        if "equal" in sections:
            for second in (10, 620, 920, 1220):              # 5 frames each second, and a new film starts after 8 frames
                f = scene(a.video, second, each * 8)
                films += [f[i * 8:(i + 1) * 8] for i in range(len(f) // 8)]
            films = films[:a.films]
            exact = library_results(a, torch.float32, device, films)
            half = library_results(a, dtype, device, films)
        r = EagerModels(a.models_dir, a.decision, device, dtype)
        jobs = Jobs(a, r)
        result["prefix_tokens"] = {k: p.fixed.cut for k, p in jobs.passes.items()}
        result["row_budget"] = {k: p.fixed.budget for k, p in jobs.passes.items()}
        first = scene(a.video, 10, 40)
        held = [copy.hold(f) for f in first]
        if "times" in sections:
            result["times"] = times(a, jobs, held, copy)
            save()
        if "equal" in sections:
            result["equal"] = equal(a, jobs, films, copy, exact, half)
            save()
        if "mixed" in sections:
            result["mixed"] = mixed(a, jobs, FrameJob(a, r, first[0]), held, copy)
        if device.type == "cuda":
            result["torch_peak_mib"], result["device_used_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20), device_used_mib(device)
        save()
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
