"""The parts of the engine without compiled programs, as the library `transformers` runs them.

Usage on the reference machine:
  python -m vqengine.lock verify
  python -m benchmarks.eager --out out/run1 --video data/test_video.mp4 --decode-load data/test_video.mp4

Usage for a dry run on a machine with no GPU (a few frames, to test the script):
  python -m benchmarks.eager --out out/dry --dry-run

Each section writes its result into <out>/measure.json at once, so a stop of the
script loses one section at most. A section that fails records its error, and the
script continues with the next section. No value is estimated or filled in.
"""
import argparse
import gc
import itertools
import json
import subprocess
import tempfile
import time
import traceback
from pathlib import Path

import torch
from PIL import Image

from vqengine.library import Clock, FramePass, Models, sync
from vqengine.models import DECISION
from vqengine.questions import L4_ROWS, L8_ROWS, LOADS, TOKEN_SIZES
from vqengine.runtime import compile_counters, device_used_mib, new_compiles, stats
from vqengine.source import FrameSource, gpu_decoder

SECTIONS = ["precision", "question_path", "heatmap", "detector", "tracker", "window_pass", "frame_job"]


# ---- helpers ----


def step_stats(per_frame: list) -> dict:
    """per_frame: a list of {step: ms}. Returns the statistics of each step and of the total."""
    keys = sorted({k for f in per_frame for k in f})
    out = {k: stats([f.get(k, 0.0) for f in per_frame]) for k in keys}
    out["total"] = stats([sum(v for k, v in f.items() if k != "vision") for f in per_frame])   # vision is inside prefix_pass
    return out


def start_decode_load(path, gpu: int = 0) -> subprocess.Popen:
    """Decode a video on the video decoder of the GPU, at the frame rate of the video, until the caller stops it."""
    log = tempfile.TemporaryFile("w+")
    p = subprocess.Popen(["ffmpeg", "-v", "error", *gpu_decoder(gpu), "-stream_loop", "-1", "-re", "-i", str(path),
                          "-f", "null", "-"], stdin=subprocess.DEVNULL, stderr=log)
    time.sleep(3)
    if p.poll() is not None:
        log.seek(0)
        raise RuntimeError(f"ffmpeg cannot decode on the GPU, so there is no decoder load: {log.read()[-300:].strip()}")
    return p


def vram(device) -> dict | None:
    if device.type != "cuda":
        return None
    out = {"torch_peak_mib": round(torch.cuda.max_memory_allocated(device) / 2**20),
           "torch_reserved_mib": round(torch.cuda.memory_reserved(device) / 2**20),
           "device_used_mib": device_used_mib(device)}
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                           capture_output=True, text=True, timeout=10)
        out["nvidia_smi_used_mib"] = int(q.stdout.split()[0]) if q.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        out["nvidia_smi_used_mib"] = None
    return out


class EagerModels(Models):
    """The models with their single steps, as the library runs them. The compiled parts are compared with these steps."""

    @torch.no_grad()
    def heatmap_step(self, frame):
        m = self.heatmap_model()
        x = torch.frombuffer(bytearray(frame.resize((448, 252), Image.BILINEAR).tobytes()), dtype=torch.uint8)
        x = x.view(252, 448, 3).permute(2, 0, 1).unsqueeze(0).to(self.device, self.dtype) / 255.0
        return m(pixel_values=x).last_hidden_state            # 18 by 32 patches, and the class tokens

    def tracker_start(self, frame, objects):
        proc, m = self.tracker_model()
        session = proc.init_video_session(inference_device=self.device, dtype=self.dtype)
        inputs = proc(images=frame, return_tensors="pt")
        w, h = frame.size
        boxes = [[w * (0.05 + 0.11 * k), h * 0.2, w * (0.05 + 0.11 * k) + w * 0.09, h * 0.6] for k in range(objects)]
        proc.add_inputs_to_inference_session(session, frame_idx=0, obj_ids=list(range(1, objects + 1)),
                                             input_boxes=[boxes], original_size=inputs.original_sizes[0])
        return session

    @torch.no_grad()
    def tracker_step(self, session, frame):
        proc, m = self.tracker_model()
        inputs = proc(images=frame, return_tensors="pt")
        out = m(inference_session=session, frame=inputs.pixel_values[0].to(self.device, self.dtype))
        self.tracker_forget(session, out.frame_idx, max(m.config.num_maskmem, m.config.max_object_pointers_in_encoder))
        return out

    @staticmethod
    def tracker_forget(session, frame_idx, keep):
        """Remove the frames that the tracker does not read again. The library keeps each frame, 6 to 8 MiB at 16-bit.

        The number of entries in `processed_frames` gives the number of the next frame, so the entries stay, with no
        content. The model reads the outputs of the last `keep` frames. The masks do not change.
        """
        for k, v in session.processed_frames.items():
            if v is not None and k <= frame_idx:
                session.processed_frames[k] = None
        for outputs in session.output_dict_per_obj.values():
            old = outputs["non_cond_frame_outputs"]
            for k in [k for k in old if k <= frame_idx - keep]:
                del old[k]


class Run(EagerModels):
    def __init__(self, args):
        self.a = args
        device = torch.device(args.device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", 0)               # some calls of torch.cuda need the number of the GPU
        super().__init__(args.models_dir, getattr(args, "decision", None) or DECISION, device, {"float16": torch.float16, "float32": torch.float32}[args.dtype])
        self.out_dir = Path(args.out)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.n = args.frames
        self.warm = args.warmup
        self.source = FrameSource(args.video, args.frames_dir)
        self.result = {
            "meta": {"dry_run": args.dry_run, "device": str(self.device), "dtype": args.dtype, "frames": self.n,
                     "warmup_frames": self.warm, "source": {"kind": self.source.kind, "path": self.source.path},
                     "torch": torch.__version__, "threads": torch.get_num_threads(), "compile": args.compile,
                     "gpu": torch.cuda.get_device_name(self.device) if self.device.type == "cuda" else None,
                     "gpu_memory_mib": (round(torch.cuda.get_device_properties(self.device).total_memory / 2**20)
                                        if self.device.type == "cuda" else None),
                     "vram_limit_gib": args.vram_limit_gib,
                     # before the first model: the memory of other programs, for example a desktop
                     "gpu_memory_used_at_start_mib": device_used_mib(self.device) if self.device.type == "cuda" else None,
                     "started": time.strftime("%Y-%m-%dT%H:%M:%S%z")},
            "sections": {},
        }
        if args.vram_limit_gib and self.device.type == "cuda":
            # PyTorch raises an out-of-memory error above this limit, as it does on a smaller GPU.
            total = torch.cuda.get_device_properties(self.device).total_memory
            torch.cuda.set_per_process_memory_fraction(min(1.0, args.vram_limit_gib * 2**30 / total), self.device)
        if args.decode_load and self.device.type == "cuda":
            start_decode_load(args.decode_load, self.device.index).kill()     # fail now, and not after hours of other sections

    def save(self):
        (self.out_dir / "measure.json").write_text(json.dumps(self.result, indent=1))

    # ---- sections ----

    def question_path(self):
        """The frame pass alone: the prefix pass and the row batch apart, for each token budget and row shape."""
        fp = self.framepass()
        configs = []
        grid = itertools.product(self.a.tokens, (4, 8), (32, 64))
        for tokens, n_rows, row_len in grid:
            rows = (L8_ROWS if n_rows == 8 else L4_ROWS)
            if row_len == 32:
                rows = [r for r in L8_ROWS if r["type"] != "choice"][:n_rows] * (2 if n_rows == 8 else 1)
                rows = rows[:n_rows]
            entry = {"visual_tokens": tokens, "rows": n_rows, "row_len": row_len, "mode": "eager"}
            try:
                plan = fp.prepare(rows, visual_tokens=tokens, row_len=row_len)
                entry["row_tokens"] = plan["lengths"]
                entry["prefix_tokens"] = plan["cut"]
                per_frame = []
                for i in range(self.warm + self.n):
                    clock = Clock(self.device)
                    fp.run(self.source.next().resize(TOKEN_SIZES[tokens], Image.BILINEAR), clock)
                    if i >= self.warm:
                        per_frame.append(clock.t)
                entry["ms"] = step_stats(per_frame)
            except Exception as e:
                entry["error"] = f"{type(e).__name__}: {e}"
            configs.append(entry)
            self.result["sections"]["question_path"] = {"status": "measured", "configs": configs, "vram": vram(self.device)}
            self.save()
        if self.a.compile != "none":
            entry = {"visual_tokens": self.a.tokens[0], "rows": 8, "row_len": 64, "mode": f"compiled:{self.a.compile}"}
            try:
                t0 = time.perf_counter()
                fp.compile(self.a.compile)
                fp.prepare(L8_ROWS, visual_tokens=self.a.tokens[0], row_len=64)
                per_frame = []
                warm = max(self.warm, 3)
                for i in range(warm + self.n):
                    if i == warm:
                        counters = compile_counters()
                    clock = Clock(self.device)
                    fp.run(self.source.next(), clock)
                    if i == 0:
                        entry["first_call_s"] = round(time.perf_counter() - t0, 1)
                    if i >= warm:
                        per_frame.append(clock.t)
                entry["ms"] = step_stats(per_frame)
                entry["compile_counters"] = compile_counters()
                entry["new_compiles_after_warmup"] = new_compiles(counters, entry["compile_counters"])
            except Exception as e:
                entry["error"] = f"{type(e).__name__}: {str(e)[:500]}"
            configs.append(entry)
        return {"status": "measured", "configs": configs, "vram": vram(self.device)}

    def precision(self):
        """16-bit against 32-bit on the same frames: the largest probability difference and the changed answers."""
        frames = [self.source.next() for _ in range(min(self.n, self.a.precision_frames))]
        out = {}
        self._fp.clear()                      # two copies of the decision model do not fit in memory
        gc.collect()
        for name, dtype in (("float32", torch.float32), ("float16", torch.float16)):
            if self.device.type == "cpu" and name == "float16" and not self.a.dry_run:
                return {"status": "skipped", "reason": "16-bit on the CPU is slow; run this section on the GPU"}
            fp = FramePass(self.models_dir / self.decision, self.device, dtype)
            fp.prepare(L8_ROWS, visual_tokens=self.a.tokens[0], row_len=64)
            out[name] = [fp.run(f) for f in frames]
            del fp
            gc.collect()
            if self.device.type == "cuda":
                torch.cuda.empty_cache()
        diffs = [float((a[0] - b[0]).abs().max()) for fa, fb in zip(out["float32"], out["float16"]) for a, b in zip(fa, fb)]
        changed = sum(int(a[0].argmax() != b[0].argmax()) for fa, fb in zip(out["float32"], out["float16"]) for a, b in zip(fa, fb))
        return {"status": "measured", "rows_compared": len(diffs), "max_probability_difference": round(max(diffs), 4),
                "rows_above_0_02": sum(d > 0.02 for d in diffs), "answers_changed": changed, "limit": 0.02}

    def heatmap(self):
        times = []
        for i in range(self.warm + self.n):
            frame = self.source.next()
            sync(self.device)
            t0 = time.perf_counter()
            out = self.heatmap_step(frame)
            sync(self.device)
            if i >= self.warm:
                times.append((time.perf_counter() - t0) * 1000)
        return {"status": "measured", "input": "448x252", "output_shape": list(out.shape), "ms": stats(times),
                "note": "the time includes the resize on the CPU", "vram": vram(self.device)}

    def detector(self):
        proc, m = self.detector_model()
        classes = ["person", "vehicle", "animal"]
        stage = {}

        def hooks(name):
            def pre(mod, a, kw=None):
                sync(self.device)
                stage[name] = stage.get(name, 0.0) - time.perf_counter() * 1000

            def post(mod, a, o):
                sync(self.device)
                stage[name] += time.perf_counter() * 1000
            return pre, post
        handles = []
        for name in ("vision_backbone", "encoder", "decoder", "language_backbone"):
            pre, post = hooks(name)
            handles += [getattr(m, name).register_forward_pre_hook(pre), getattr(m, name).register_forward_hook(post)]
        per_frame, n_boxes = [], []
        try:
            for i in range(self.warm + self.n):
                frame = self.source.next()
                stage.clear()
                sync(self.device)
                t0 = time.perf_counter()
                inputs = proc(frame, text=classes, task="Detect {}.".format(", ".join(classes)), return_tensors="pt")
                inputs = {k: (v.to(self.device, self.dtype) if v.is_floating_point() else v.to(self.device))
                          for k, v in inputs.items()}
                t1 = time.perf_counter()
                with torch.no_grad():
                    out = m(**inputs)
                sync(self.device)
                t2 = time.perf_counter()
                res = proc.post_process_grounded_object_detection(out, text_labels=classes, threshold=0.3,
                                                                  target_sizes=[frame.size[::-1]])[0]
                t3 = time.perf_counter()
                if i >= self.warm:
                    per_frame.append({"preprocess": (t1 - t0) * 1000, "model": (t2 - t1) * 1000,
                                      "postprocess": (t3 - t2) * 1000, **{f"stage_{k}": v for k, v in stage.items()}})
                    n_boxes.append(len(res["boxes"]))
        finally:
            for h in handles:
                h.remove()
        ms = {k: stats([f[k] for f in per_frame if k in f]) for k in sorted({k for f in per_frame for k in f})}
        return {"status": "measured", "input": "640x640", "classes": classes, "ms": ms, "stage_limit_ms": 40,
                "boxes_mean": round(sum(n_boxes) / len(n_boxes), 2), "vram": vram(self.device),
                "note": "the language stage runs one time for a set of classes; the model caches its result"}

    def tracker(self):
        configs = []
        n = min(self.n, self.a.tracker_frames)
        for objects in self.a.objects:
            entry = {"objects": objects}
            try:
                session = self.tracker_start(self.source.next(), objects)
                times, mem = [], []
                for i in range(self.warm + n):
                    frame = self.source.next()
                    sync(self.device)
                    t0 = time.perf_counter()
                    self.tracker_step(session, frame)
                    sync(self.device)
                    if i >= self.warm:
                        times.append((time.perf_counter() - t0) * 1000)
                    if self.device.type == "cuda" and i % 100 == 0:
                        mem.append([i, round(torch.cuda.memory_allocated(self.device) / 2**20)])
                entry["ms"] = stats(times)
                entry["first_half_p50"] = stats(times[:len(times) // 2]).get("p50")
                entry["second_half_p50"] = stats(times[len(times) // 2:]).get("p50")
                entry["allocated_mib_by_frame"] = mem
                del session
            except Exception as e:
                entry["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            configs.append(entry)
        return {"status": "measured", "configs": configs, "frames_each": n, "vram": vram(self.device),
                "note": "the time includes the image processor on the CPU. The script removes the old frames from the session; "
                        "the serving layer with fixed memory is work of M3"}

    def window_pass(self):
        """The window pass with 4 rows and the `recent` frame policy: 4 frames, 0.6 seconds apart.

        Mode `video` is the default: the video mode of the model, which merges frame pairs and
        puts the time of each pair in the prompt. Mode `images` gives each frame as its own image, with two times
        the visual tokens.
        """
        fp = self.framepass()
        configs = []
        n = self.a.window_images
        for tokens, mode in itertools.product(self.a.tokens, ("video", "images")):
            entry = {"mode": mode, "frames": n, "visual_tokens_each": tokens, "rows": 4, "row_len": 64}
            try:
                plan = fp.prepare(L4_ROWS, visual_tokens=tokens, row_len=64, n_images=n,
                                  video_gap_s=0.6 if mode == "video" else None)
                entry["visual_tokens"] = plan["n_visual"]
                entry["prefix_tokens"] = plan["cut"]
                per_frame = []
                for i in range(self.warm + max(1, self.n // 5)):
                    clock = Clock(self.device)
                    frames = [self.source.next().resize(TOKEN_SIZES[tokens], Image.BILINEAR) for _ in range(n)]
                    fp.run(frames, clock)
                    if i >= self.warm:
                        per_frame.append(clock.t)
                entry["ms"] = step_stats(per_frame)
                entry["stages"] = {"vision_pass": entry["ms"]["vision"]["p50"],
                                   "prefix_pass_without_vision": round(entry["ms"]["prefix_pass"]["p50"] - entry["ms"]["vision"]["p50"], 2),
                                   "suffix_batch": round(entry["ms"]["row_batch"]["p50"] + entry["ms"]["cache_copy"]["p50"], 2)}
            except Exception as e:
                entry["error"] = f"{type(e).__name__}: {str(e)[:300]}"
            configs.append(entry)
        return {"status": "measured", "configs": configs, "stage_limit_ms": 40, "vram": vram(self.device)}

    def frame_job(self):
        """The composed frame job, for each load and for each correction."""
        from vqcore.journal import Journal
        from vqcore.recorder import QuestionSpec, StreamRecorder
        fp = self.framepass()
        if self.a.compile != "none" and fp.compiled is None:           # the section `question_path` did not run before this one
            fp.compile(self.a.compile)
        mode = f"compiled:{fp.compiled}" if fp.compiled else "eager"
        self.heatmap_model(), self.detector_model(), self.tracker_model()       # each model is in memory, also with another order of the sections
        base = {"tokens": self.a.tokens[0], "row_len": 64, "heatmap": True, "alternate": False}
        variants = [("L4", "full", {}), ("L8", "full", {})]
        if not self.a.no_corrections:
            variants += [("L4", "track limit 2", {"objects": 2}), ("L4", "track limit 1", {"objects": 1}),
                         ("L4", "no heatmap", {"heatmap": False}), ("L4", "112 visual tokens", {"tokens": 112}),
                         ("L4", "questions on alternate frames", {"alternate": True}),
                         ("L4", "all corrections", {"objects": 1, "heatmap": False, "tokens": 112}),
                         ("L8", "rows from 8 to 4", {"rows": L4_ROWS})]
        decode = None
        if self.a.decode_load and self.device.type == "cuda":
            decode = start_decode_load(self.a.decode_load, self.device.index)
        configs = []
        try:
            for load, name, change in variants:
                cfg = {**base, "rows": LOADS[load]["rows"], "objects": LOADS[load]["objects"], **change}
                entry = {"load": load, "variant": name, "mode": mode, "visual_tokens": cfg["tokens"], "rows": len(cfg["rows"]),
                         "objects": cfg["objects"], "heatmap": cfg["heatmap"], "alternate_frames": cfg["alternate"],
                         "decoder_load": decode is not None, "other_models_in_memory": sorted(self._small)}
                try:
                    fp.prepare(cfg["rows"], visual_tokens=cfg["tokens"], row_len=cfg["row_len"])
                    qs = [QuestionSpec(f"q{i}", {"yes_no": "yes_no", "count": "count", "choice": "choice"}[r["type"]], seed=i)
                          for i, r in enumerate(cfg["rows"])]
                    ids = itertools.count(1)
                    journal = Journal("bench", lambda: f"{next(ids):032x}")
                    rec = StreamRecorder("bench", "bench", journal, {"bench": 1}, qs)
                    rec.start_run(0, 0, 0)
                    session = self.tracker_start(self.source.next(), cfg["objects"]) if cfg["objects"] else None
                    per_frame, totals = [], []
                    for i in range(self.warm + self.n):
                        if i == self.warm:
                            counters = compile_counters()
                        frame = self.source.next()
                        clock = Clock(self.device)
                        sync(self.device)
                        t0 = time.perf_counter()
                        answers = {}
                        if not cfg["alternate"] or i % 2 == 0:
                            small = frame.resize(TOKEN_SIZES[cfg["tokens"]], Image.BILINEAR)
                            for q, r, (p, mass) in zip(qs, cfg["rows"], fp.run(small, clock)):
                                k = int(p.argmax())
                                vote = bool(p[0] >= p[1]) if r["type"] == "yes_no" else k if r["type"] == "count" else f"o{k}"
                                if k == r["abstain"]:
                                    vote = None
                                answers[q.qid] = (vote, vote, round(float(p[k]), 4))
                        if cfg["heatmap"]:
                            with clock("heatmap"):
                                self.heatmap_step(frame)
                        if session is not None:
                            with clock("tracker"):
                                self.tracker_step(session, frame)
                        with clock("answer_state"):
                            rec.frame(i * 200, i * 200, answers)
                            if len(journal) > 5000:
                                b = journal.batch(None, max_records=10**6)
                                journal.confirm(b["start_id"], b["records"][-1][0])
                        sync(self.device)
                        if i >= self.warm:
                            per_frame.append(clock.t)
                            totals.append((time.perf_counter() - t0) * 1000)
                    if decode is not None and decode.poll() is not None:
                        raise RuntimeError("the decoder load stopped during this configuration")
                    entry["ms"] = step_stats(per_frame)
                    entry["ms"]["frame_job"] = stats(totals)
                    entry["compile_counters"] = compile_counters()
                    entry["new_compiles_after_warmup"] = new_compiles(counters, entry["compile_counters"])
                    del session
                except Exception as e:
                    entry["error"] = f"{type(e).__name__}: {str(e)[:300]}"
                    traceback.print_exc()
                configs.append(entry)
                self.result["sections"]["frame_job"] = {"status": "measured", "configs": configs, "vram": vram(self.device)}
                self.save()
        finally:
            if decode is not None:
                decode.kill()
        return {"status": "measured", "configs": configs, "vram": vram(self.device), "frame_slot_ms": 200, "limit_p99_ms": 150}

    def run(self):
        for name in self.a.sections:
            print(f"== {name}", flush=True)
            t0 = time.perf_counter()
            try:
                if self.device.type == "cuda":
                    torch.cuda.reset_peak_memory_stats(self.device)
                section = getattr(self, name)()
            except Exception as e:
                section = {"status": "error", "error": f"{type(e).__name__}: {str(e)[:500]}", "trace": traceback.format_exc()[-1500:]}
            section["seconds"] = round(time.perf_counter() - t0, 1)
            self.result["sections"][name] = section
            self.save()
            print(f"   {section['status']} in {section['seconds']} s", flush=True)
        self.result["meta"]["finished"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
        self.save()
        self.source.close()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--models-dir", default="models", type=Path)
    ap.add_argument("--decision", default=DECISION, help="the folder of the decision model in the models directory")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--dtype", default=None, choices=["float16", "float32"])
    ap.add_argument("--frames", type=int, default=5000)
    ap.add_argument("--warmup", type=int, default=20)
    ap.add_argument("--video", default=None, help="a 1080p H.264 file, read at 5 frames per second")
    ap.add_argument("--frames-dir", default=None)
    ap.add_argument("--decode-load", default=None, help="a video that the GPU decodes at its frame rate during the frame job")
    ap.add_argument("--sections", default=",".join(SECTIONS))
    ap.add_argument("--tokens", default="144,252")
    ap.add_argument("--objects", default="1,2,4,8")
    ap.add_argument("--window-images", type=int, default=4)
    ap.add_argument("--tracker-frames", type=int, default=1000)
    ap.add_argument("--precision-frames", type=int, default=50)
    ap.add_argument("--compile", default="none", choices=["none", "vision", "all"])
    ap.add_argument("--no-corrections", action="store_true")
    ap.add_argument("--vram-limit-gib", type=float, default=None,
                    help="the most memory that PyTorch can use, to test on a larger GPU if the models fit in a smaller one")
    ap.add_argument("--dry-run", action="store_true", help="2 frames for each section, to test the script")
    a = ap.parse_args(argv)
    a.sections = [s for s in a.sections.split(",") if s]
    unknown = [s for s in a.sections if s not in SECTIONS]
    if unknown:
        ap.error(f"unknown sections: {unknown}")
    a.tokens = [int(t) for t in a.tokens.split(",")]
    a.objects = [int(t) for t in a.objects.split(",")]
    if a.dry_run:
        a.frames, a.warmup, a.tracker_frames, a.precision_frames = 2, 0, 2, 1
    if a.dtype is None:
        a.dtype = "float16" if a.device.startswith("cuda") else "float32"
    Run(a).run()


if __name__ == "__main__":
    main()
