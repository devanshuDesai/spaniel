"""The frame job with compiled parts: question path, heatmap encoder, and tracker. And: the masks of the tracker.

Two sections:
  - `tracker`: the time of the tracker for each number of objects, and its masks against the library, in 16-bit and in 32-bit.
  - `frame_job`: loads L4 and L8, composed as in `benchmarks.eager`, with the answer state and the video decoder in use.
    With `--images gpu`, the frame goes to the GPU one time, and the GPU makes the three model images.

Usage: python -m benchmarks.bench_frame_job --out out/run1.json --video data/test_video.mp4
"""
import argparse
import gc
import itertools
import json
import time
from pathlib import Path

import torch
from PIL import Image

from benchmarks.eager import EagerModels, start_decode_load, step_stats
from vqengine.fixed_pass import FixedFramePass
from vqengine.images import FrameCopy, FrameImages
from vqengine.library import Clock, sync
from vqengine.models import DECISION
from vqengine.questions import LOADS, TOKEN_SIZES
from vqengine.runtime import compile_counters, compiled, device_used_mib, new_compiles, stats, step_begin
from vqengine.source import FrameSource
from vqengine.tracker import FixedTracker


def new_tracker(r, frame, objects):
    """The library runs the first frame, on which the objects are marked. The fixed tracker takes its memory."""
    session = r.tracker_start(frame, objects)
    r.tracker_step(session, frame)
    fixed = FixedTracker(r.tracker_model()[1], objects, r.dtype).eval()
    fixed.start(session)
    return session, fixed


def overlap(A, B):
    """Two lists of masks, one entry for each frame: intersection over union of each object in each frame."""
    out = []
    for x, y in zip(A, B):
        x, y = x.flatten(1) > 0, y.flatten(1) > 0
        both, any_ = (x & y).sum(1), (x | y).sum(1)
        out += [float(b) / float(u) for b, u in zip(both, any_) if u > 0]
    return {"object_frames": len(out), "mean_iou": round(sum(out) / len(out), 5), "lowest_iou": round(min(out), 4),
            "below_0_95": sum(v < 0.95 for v in out)} if out else {"object_frames": 0}


def compare(ref, got):
    pairs = [(x, y) for A, B in zip(ref, got) for x, y in zip(A, B)]
    d = [float((x[0] - y[0]).abs().max()) for x, y in pairs]
    return {"rows": len(pairs), "largest_difference": round(max(d), 5), "above_0_02": sum(v > 0.02 for v in d),
            "answers_changed": sum(int(x[0].argmax() != y[0].argmax()) for x, y in pairs)}


def tracker_section(a, device, dtype, frames):
    result = []
    for objects in a.objects:
        r = EagerModels(a.models_dir, a.decision, device, torch.float32)
        s, exact = r.tracker_start(frames[0], objects), []
        r.tracker_step(s, frames[0])
        for f in frames[1:]:
            exact.append(r.tracker_step(s, f).pred_masks.reshape(objects, -1).cpu())
        del r, s
        gc.collect()
        r = EagerModels(a.models_dir, a.decision, device, dtype)
        s, fixed = new_tracker(r, frames[0], objects)
        proc = r.tracker_model()[0]
        ref, lib_ms, ms, prep, got = [], [], [], [], []
        for f in frames[1:]:
            sync(device)
            t0 = time.perf_counter()
            o = r.tracker_step(s, f)
            sync(device)
            lib_ms.append((time.perf_counter() - t0) * 1000)
            ref.append(o.pred_masks.reshape(objects, -1).cpu())
        call = compiled(a.mode, fixed)
        saved = {k: v.clone() for k, v in fixed.named_buffers()}
        first = time.perf_counter()
        for f in frames[1:5]:                                           # record the graph, and then restore the memory
            step_begin(a.mode, device)
            call(proc(images=f, return_tensors="pt").pixel_values.to(device, dtype))
        sync(device)
        first = time.perf_counter() - first
        for k, v in fixed.named_buffers():
            v.copy_(saved[k])
        before = compile_counters()
        for f in frames[1:]:
            sync(device)
            t0 = time.perf_counter()
            x = proc(images=f, return_tensors="pt").pixel_values.to(device, dtype)
            sync(device)
            t1 = time.perf_counter()
            step_begin(a.mode, device)
            low, _ = call(x)
            sync(device)
            prep.append((t1 - t0) * 1000), ms.append((time.perf_counter() - t1) * 1000)
            got.append(low.reshape(objects, -1).cpu())
        entry = {"objects": objects, "library_ms": stats(lib_ms), "fixed_ms": stats(ms), "image_processor_on_the_cpu_ms": stats(prep),
                 "first_4_calls_s": round(first, 1), "new_compiles_after_warmup": new_compiles(before, compile_counters()),
                 "fixed_against_library_16_bit": overlap(ref, got), "library_16_bit_against_32_bit": overlap(exact, ref),
                 "fixed_16_bit_against_32_bit": overlap(exact, got)}
        result.append(entry)
        print("TRACKER", json.dumps(entry), flush=True)
        del r, s, fixed, call
        gc.collect()
    return result


def frame_job(a, load, device, dtype, frames):
    """One load. The models leave the memory with the end of the function."""
    from vqcore.journal import Journal
    from vqcore.recorder import QuestionSpec, StreamRecorder
    rows, objects = LOADS[load]["rows"], LOADS[load]["objects"]
    r = EagerModels(a.models_dir, a.decision, device, dtype)
    fp = r.framepass()
    fp.prepare(rows, visual_tokens=144, row_len=64)
    questions = FixedFramePass(fp).eval()
    _, tracker = new_tracker(r, frames[0], objects)
    proc = r.tracker_model()[0]
    heat = r.heatmap_model()
    ask, track, see = compiled(a.mode, questions), compiled(a.mode, tracker), compiled(a.mode, heat)
    images = FrameImages(fp, proc, device, dtype).eval()
    copy, make = FrameCopy(device), compiled(a.mode, images)
    held = [copy.hold(f) for f in frames] if a.images == "gpu" else None
    start = {k: v.clone() for k, v in tracker.named_buffers()}
    kinds = [QuestionSpec(f"q{i}", q["type"], seed=i) for i, q in enumerate(rows)]
    ids = itertools.count(1)
    rec = StreamRecorder("bench", "bench", Journal("bench", lambda: f"{next(ids):032x}"), {"bench": 1}, kinds)
    rec.start_run(0, 0, 0)
    per_frame, totals, before = [], [], None

    def job(i, frame):
        clock = Clock(device)
        sync(device)
        t0 = time.perf_counter()
        step_begin(a.mode, device)
        if held is not None:
            with clock("copy_to_the_gpu"):
                there = copy(held[i % len(held)])
            with clock("images_on_the_gpu"):
                patches, small, large = make(there)
            with clock("question_path"):
                got = questions.answers(ask(patches))
            with clock("heatmap"):
                see(pixel_values=small)
        else:
            with clock("question_path"):
                got = questions.answers(ask(fp.pixels([frame.resize(TOKEN_SIZES[144], Image.BILINEAR)])))
            with clock("heatmap"):
                x = torch.frombuffer(bytearray(frame.resize((448, 252), Image.BILINEAR).tobytes()), dtype=torch.uint8)
                see(pixel_values=x.view(252, 448, 3).permute(2, 0, 1).unsqueeze(0).to(device, dtype) / 255.0)
            with clock("tracker_image_on_the_cpu"):
                large = proc(images=frame, return_tensors="pt").pixel_values.to(device, dtype)
        with clock("tracker"):
            track(large)
        with clock("answer_state"):
            answers = {}
            for q, row, (p, _) in zip(kinds, rows, got):
                k = int(p.argmax())
                v = bool(p[0] >= p[1]) if row["type"] == "yes_no" else k if row["type"] == "count" else f"o{k}"
                answers[q.qid] = (v, v, round(float(p[k]), 4))
            rec.frame(i * 200, i * 200, answers)
        sync(device)
        return clock.t, (time.perf_counter() - t0) * 1000

    first = time.perf_counter()
    job(0, frames[0])
    first = time.perf_counter() - first
    decode = start_decode_load(a.video, device.index or 0) if device.type == "cuda" else None
    try:
        for i in range(1, a.warmup + a.frames):
            if i == a.warmup:
                before = compile_counters()
            steps, total = job(i, frames[i % len(frames)])
            if i >= a.warmup:
                per_frame.append(steps), totals.append(total)
        if decode is not None and decode.poll() is not None:
            raise RuntimeError("the decoder load stopped")
    finally:
        if decode is not None:
            decode.kill()
    entry = {"load": load, "rows": len(rows), "objects": objects, "frames": len(totals), "frame_job_ms": stats(totals), "steps_ms": step_stats(per_frame),
             "first_call_s": round(first, 1), "new_compiles_after_warmup": new_compiles(before, compile_counters())}
    if device.type == "cuda":
        entry["torch_peak_mib"] = round(torch.cuda.max_memory_allocated(device) / 2**20)
        entry["device_used_mib"] = device_used_mib(device)
    entry["images"] = a.images
    if held is not None:                                 # the same frames with the images of the CPU and of the GPU
        answers, masks = {}, {}
        for way in ("cpu", "gpu"):
            for k, v in tracker.named_buffers():
                v.copy_(start[k])
            answers[way], masks[way] = [], []
            for f, h in list(zip(frames, held))[1:101]:
                step_begin(a.mode, device)
                if way == "cpu":
                    patches, large = fp.pixels([f.resize(TOKEN_SIZES[144], Image.BILINEAR)]), proc(images=f, return_tensors="pt").pixel_values.to(device, dtype)
                else:
                    patches, _, large = make(copy(h))
                answers[way].append(questions.answers(ask(patches)))
                masks[way].append(track(large)[0].reshape(objects, -1).cpu())
        entry["gpu_images_against_cpu_images"] = {"answers": compare(answers["cpu"], answers["gpu"]), "masks": overlap(masks["cpu"], masks["gpu"])}
    return entry


def frame_job_section(a, device, dtype, frames):
    result = []
    for load in a.loads:
        result.append(frame_job(a, load, device, dtype, frames))
        print("FRAME_JOB", json.dumps(result[-1]), flush=True)
        gc.collect()
    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--video", required=True)
    ap.add_argument("--models-dir", default="models", type=Path)
    ap.add_argument("--decision", default=DECISION, help="the folder of the decision model in the models directory")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--sections", default="tracker,frame_job")
    ap.add_argument("--objects", default="1,2,4,8")
    ap.add_argument("--loads", default="L4,L8")
    ap.add_argument("--images", default="cpu", choices=["cpu", "gpu"], help="where the three model images are made")
    ap.add_argument("--tracker-frames", type=int, default=120)
    ap.add_argument("--frames", type=int, default=500)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--mode", default="reduce-overhead", help="the mode of torch.compile, or none")
    a = ap.parse_args(argv)
    a.objects, a.loads = [int(x) for x in a.objects.split(",")], a.loads.split(",")
    device = torch.device(a.device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    src = FrameSource(a.video, fps="5")
    frames = [src.next() for _ in range(min(a.tracker_frames, 150) + 1)]
    src.close()
    result = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "torch": torch.__version__, "dtype": str(dtype), "mode": a.mode,
              "gpu_memory_used_at_start_mib": device_used_mib(device) if device.type == "cuda" else None, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        for name, run in (("tracker", tracker_section), ("frame_job", frame_job_section)):
            if name in a.sections.split(","):
                result[name] = run(a, device, dtype, frames)
                a.out.write_text(json.dumps(result, indent=1))
    result["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    a.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
