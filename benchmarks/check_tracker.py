"""16-bit and 32-bit weights of the tracker on real objects.

The detector finds persons and vehicles in the first frame of a scene. The tracker follows the 4 best boxes for 100 frames
(20 seconds). The script compares the masks of three ways with the library in 32-bit: the library in 16-bit, the compiled
tracker in 16-bit, and the compiled tracker in 32-bit. It also gives the time of the two compiled ways.

Usage: python -m benchmarks.check_tracker --out out/tracker_objects.json --video data/test_video.mp4
"""
import argparse
import gc
import json
import subprocess
import time
from pathlib import Path

import torch
from PIL import Image

from benchmarks.bench_frame_job import overlap
from benchmarks.eager import EagerModels
from vqengine.library import sync
from vqengine.models import DECISION
from vqengine.runtime import compiled, stats, step_begin
from vqengine.tracker import FixedTracker


def scene(video, second, n):
    cmd = ["ffmpeg", "-v", "error", "-ss", str(second), "-i", video, "-vf", "fps=5,scale=1920:1080", "-frames:v", str(n), "-f", "rawvideo", "-pix_fmt", "rgb24", "-"]
    raw = subprocess.run(cmd, capture_output=True, check=True).stdout
    size = 1920 * 1080 * 3
    return [Image.frombytes("RGB", (1920, 1080), raw[i * size:(i + 1) * size]) for i in range(len(raw) // size)]


def boxes(r, frame, n):
    proc, m = r.detector_model()
    x = proc(frame, text=["person", "vehicle"], task="Detect person, vehicle.", return_tensors="pt").to(r.device)
    x["pixel_values"] = x["pixel_values"].to(r.dtype)
    got = proc.post_process_grounded_object_detection(m(**x), text_labels=[["person", "vehicle"]], threshold=0.3, target_sizes=[(1080, 1920)])[0]
    found = sorted(zip(got["scores"].tolist(), got["boxes"].tolist()), reverse=True)[:n]
    return [b for _, b in found]


def start(r, frame, box):
    proc, _ = r.tracker_model()
    s = proc.init_video_session(inference_device=r.device, dtype=r.dtype)
    size = proc(images=frame, return_tensors="pt").original_sizes[0]
    proc.add_inputs_to_inference_session(s, frame_idx=0, obj_ids=list(range(1, len(box) + 1)), input_boxes=[box], original_size=size)
    r.tracker_step(s, frame)
    return s


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--video", required=True)
    ap.add_argument("--models-dir", default="models", type=Path)
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seconds", default="10,620,920,1220", help="the start of each scene in the video")
    ap.add_argument("--frames", type=int, default=100)
    ap.add_argument("--mode", default="reduce-overhead")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    half = torch.float16 if device.type == "cuda" else torch.float32
    result = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "torch": torch.__version__, "frames": a.frames, "scenes": []}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    with torch.no_grad():
        full, small = EagerModels(a.models_dir, DECISION, device, torch.float32), EagerModels(a.models_dir, DECISION, device, half)
        ways, call = {}, {}
        for name, r in (("compiled_16_bit", small), ("compiled_32_bit", full)):
            ways[name] = r
        for second in (int(x) for x in a.seconds.split(",")):
            frames = scene(a.video, second, a.frames + 1)
            box = boxes(full, frames[0], 4)
            entry = {"second": second, "objects": len(box), "boxes": [[round(v) for v in b] for b in box]}
            n = len(box)
            if n:
                masks = {}
                for name, r in (("library_32_bit", full), ("library_16_bit", small)):
                    s = start(r, frames[0], box)
                    masks[name] = [r.tracker_step(s, f).pred_masks.reshape(n, -1).cpu() for f in frames[1:]]
                for name, r in ways.items():
                    proc, m = r.tracker_model()
                    s = start(r, frames[0], box)
                    if (name, n) not in call:                # the compiled tracker has a fixed number of objects
                        fixed = FixedTracker(m, n, r.dtype).eval()
                        call[name, n] = (fixed, compiled(a.mode, fixed))
                    fixed, run = call[name, n]
                    x = [proc(images=f, return_tensors="pt").pixel_values.to(device, r.dtype) for f in frames[1:]]
                    fixed.start(s)
                    for i in range(3):                       # record the graph, and then set the memory again
                        step_begin(a.mode, device)
                        run(x[i])
                    fixed.start(s)
                    masks[name], ms = [], []
                    for v in x:
                        sync(device)
                        t0 = time.perf_counter()
                        step_begin(a.mode, device)
                        low, _ = run(v)
                        sync(device)
                        ms.append((time.perf_counter() - t0) * 1000)
                        masks[name].append(low.reshape(n, -1).cpu())
                    entry[name + "_ms"] = stats(ms)
                    del x, s
                ref = masks.pop("library_32_bit")
                entry["against_library_32_bit"] = {k: overlap(ref, v) for k, v in masks.items()}
                entry["mean_mask_pixels"] = round(sum(float((v > 0).sum()) for v in ref) / len(ref) / n)
            result["scenes"].append(entry)
            print("SCENE", json.dumps(entry), flush=True)
            a.out.write_text(json.dumps(result, indent=1))
            del frames
            gc.collect()
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
