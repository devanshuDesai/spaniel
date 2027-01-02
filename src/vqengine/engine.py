"""The model side of the engine: all compiled programs, the ring of frames, the frame job, and the gap jobs.

`Engine` holds one set of models. The frame job is
one call. Each gap job is a `Job` for the scheduler, with the stages of the compiled programs.

The ring holds the last 3.2 seconds in full size on the GPU and their visual features: 16 frames at 5 frames per second (95 MiB and
38 MiB), and more at a higher `frame_rate`. All periods and all windows are times, so they stay equal at each rate. Each gap job makes its
own images from the ring: the window pass, the detector, and the start of a track on an older frame. The source can lose a
frame. Its place in the ring then holds an older frame, so the ring has the frame number of each place. A job never reads
another frame in place of a lost one: it raises `Lost`, and the scheduler counts a miss.
"""
import math
import time
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path

import torch
from torch import nn

from vqcore.scheduler import Job, Lost, Stage
from vqcore.settings import highest_rate
from vqengine import low_bit
from vqengine.detector import FixedDetector, unit
from vqengine.encoder import picture_vector
from vqengine.fixed_pass import FixedFramePass
from vqengine.images import GRID, SIZE, FrameImages, Resize, empty_picture
from vqengine.library import Models
from vqengine.live_tracks import LiveTracks
from vqengine.lock import require_weights
from vqengine.models import DECISION
from vqengine.questions import L4_ROWS, LOADS, TOKEN_SIZES, box_row, tokens, yes_no
from vqengine.runtime import compiled, step_begin
from vqengine.staged_pass import StagedPass, StoredPass

RING_S = 3.2                                                  # seconds
RING = 16                                                     # frames in the ring at 5 frames per second
OPTIONS = 16
DETECT = ["person", "vehicle", "animal"]
BACKGROUND = ["a wall", "the ground", "the sky", "a building", "a tree", "a road", "a room", "an object"]
# On the RTX 5090, a sequence above 640 tokens takes 5 ms more. The prefix has 183 tokens, so 448 tokens is the largest budget
# (a multiple of 64) below this step: 8 rows of 56 tokens.
PHRASE_BUDGET = 448
LATE_BUDGET = 64                                              # the tokens of one late question, with the rest of the prompt after the picture
# name: frames, gap in frames at 5 frames per second, parts of the vision model, parts of the language model. `multiscale` is for
# measurements of time only: its shape is right, but it does not take its older frames from the picture memory.
WINDOWS = {"recent": (4, 3, 1, 2), "multiscale": (8, 2, 2, 3)}


class Heatmap(nn.Module):
    """The picture encoder. It gives one 8-bit map for each phrase, and the vector of the picture for the search in the picture memory
    (`vqcore.search`). The scale of the maps is not final."""

    def __init__(self, vision, phrases=4, width=768):
        super().__init__()
        self.vision = vision
        d = next(vision.parameters()).device
        self.register_buffer("bank", torch.zeros(phrases, width, device=d), persistent=False)
        self.register_buffer("back", torch.zeros(len(BACKGROUND), width, device=d), persistent=False)

    def forward(self, small):
        out = self.vision(pixel_values=small).last_hidden_state[0].float()
        x = unit(out[-GRID[0] * GRID[1]:], -1)
        above = x @ self.bank.T - (x @ self.back.T).max(-1, keepdim=True).values
        return torch.round(255 * torch.sigmoid(above / 0.01)).T, picture_vector(out)


class TrackerImage(nn.Module):
    def __init__(self, images):
        super().__init__()
        self.images = images

    def forward(self, frame):
        i = self.images
        return ((i.tracker(frame.permute(2, 0, 1).float()) - i.t_mean) / i.t_std)[None].to(i.dtype)


class SmallImage(nn.Module):
    def __init__(self, resize):
        super().__init__()
        self.resize = resize

    def forward(self, frame):
        return self.resize(frame.permute(2, 0, 1).float())


@dataclass(frozen=True)
class Setup:
    """How to load and compile the models. `dtype`: None selects 16-bit on a GPU and 32-bit on a CPU."""
    models_dir: Path
    device: torch.device
    decision: str = DECISION                                  # the folder of the decision model in `models_dir`
    low_bit: str = "16"                                       # the number format of the decision model, see `low_bit.PLANS`
    mode: str = "reduce-overhead"                             # the mode of `torch.compile`, or "none" for the eager mode
    dtype: torch.dtype | None = None

    def __post_init__(self):
        object.__setattr__(self, "dtype", self.dtype or (torch.float16 if self.device.type == "cuda" else torch.float32))


class Engine:
    fps, ring = 5, RING

    def __init__(self, setup: Setup, load="L4", shapes=(1, 2, 4), windows=("recent",), frame_budgets=(128, 256, 512), window_budgets=(128, 256),
                 parts=("frame", "window", "phrase", "localization"), fps=5, slow=1.0):
        """`slow`: emulates a slower GPU by waiting. Each GPU step takes this many times longer."""
        self.fps, self.ring = fps, math.ceil(RING_S * fps)
        self.setup, self.device, self.dtype = setup, setup.device, setup.dtype
        device = setup.device
        self.parts, self.load = parts, load
        if "localization" in parts:
            require_weights(setup.models_dir, setup.decision, ("heatmap", "detector", "tracker"))
        r = self.models = Models(setup.models_dir, setup.decision, device, self.dtype)
        self.declared, self.ms = defaultdict(lambda: 40.0), defaultdict(list)
        self.newest = -1
        self.slow = slow
        self.programs = 0                                     # the number of compiled programs. The eager mode has none

        def c(m):
            self.programs += int(setup.mode != "none")
            return compiled(setup.mode, m)
        fp = self.fp = r.framepass()
        self.full = [torch.zeros(*SIZE, 3, dtype=torch.uint8, device=device) for _ in range(self.ring)]
        self.held = [-1] * self.ring                          # the frame number of each place in the ring
        rows = LOADS[load]["rows"]
        fp.prepare(rows, visual_tokens=144, row_len=64)
        self.taps = len(fp.model.config.vision_config.deepstack_visual_indexes)
        self.store = torch.zeros(self.ring, 1 + self.taps, 144, fp.model.config.text_config.hidden_size, dtype=self.dtype, device=device)
        self.slot = torch.zeros(1, dtype=torch.long, device=device)
        self.passes, self.ask = {}, {}
        # Low-bit products (`vqengine.low_bit`): all passes share one set of them, and the 16-bit weights leave the GPU at the end of this function.
        self.low, plan = None, setup.low_bit
        if plan != "16":
            top, how = low_bit.read_ranges(setup.decision), low_bit.Hub() if device.type == "cuda" else low_bit.Simulated()

        def fixed(**form):
            if plan == "16":
                return FixedFramePass(fp, **form).eval()
            f = low_bit.LowBitPass(fp, low_bit.PLANS[plan], top, how, like=self.low, **form).eval()
            self.low = self.low or f
            return f
        for b in frame_budgets:
            if b < sum(fp.plan["lengths"]):
                # The rows of the load do not fit. One row builds the program, and `load_rows` can put any rows into the same shape later.
                fp.prepare(L4_ROWS[:1], visual_tokens=144, row_len=64)
            f = fixed(budget=b, max_rows=8, max_options=OPTIONS, store=self.store)
            f.slot = self.slot
            self.passes[b], self.ask[b] = f, c(f)
            fp.prepare(rows, visual_tokens=144, row_len=64)
        self.register(rows)
        if "order" in parts:
            # Two distinct image prefixes keep the earlier and later samples separate.
            # The regular frame pass already computed both sets of visual features.
            fp.prepare([yes_no("Did anything change?")], visual_tokens=144, row_len=64, n_images=2)
            f = fixed(budget=128, max_rows=2, max_options=3)
            self.pair_store = self.store.new_empty((1, 1 + self.taps, 288, self.store.shape[-1]))
            self.pair = StoredPass(f, self.pair_store, text_parts=1)
            self.pair_run = c(self.pair.stages["text_1"])
            fp.prepare(rows, visual_tokens=144, row_len=64)
        self.phrase = self.windows = None
        if "phrase" in parts:
            f = fixed(budget=PHRASE_BUDGET, max_rows=8, max_options=OPTIONS)
            self.phrase = StoredPass(f, self.store, text_parts=3)
            self.phrase_run = {k: c(s) for k, s in self.phrase.stages.items()}
        self.late = None
        if "late" in parts:
            fp.prepare([yes_no("Is it day?")], visual_tokens=144, row_len=64)
            self.late = fixed(budget=LATE_BUDGET, max_rows=1, max_options=3, words=True)
            self.late_run, self.late_in = c(self.late), torch.zeros_like(self.late_pixels(torch.zeros(*SIZE, 3, dtype=torch.uint8)), device=device, dtype=self.dtype)
            fp.prepare(rows, visual_tokens=144, row_len=64)
        w, h = TOKEN_SIZES[144]
        self.small = c(SmallImage(Resize(SIZE, (h, w), device)).eval())
        if "window" in parts:
            self.windows, self.window_run = {}, {}
            for name in windows:
                n, _, vision, text = WINDOWS[name]
                fp.prepare(L4_ROWS, visual_tokens=144, row_len=64, n_images=n, video_gap_s=self.gap(name) / fps)
                for b in window_budgets:
                    s = StagedPass(fixed(budget=b, max_rows=4, max_options=OPTIONS), fp, vision, text)
                    self.windows[name, b], self.window_run[name, b] = s, {k: c(x) for k, x in s.stages.items()}
            fp.prepare(rows, visual_tokens=144, row_len=64)
        if self.low:
            for kind, i, layers in low_bit.sites(self.low):
                if f"{kind}_{i}" in self.low.low:
                    low_bit.drop(layers)
            if device.type == "cuda":
                torch.cuda.empty_cache()
        if "localization" in parts:
            proc, tracker = r.tracker_model()
            images = FrameImages(fp, proc, device, self.dtype).eval()
            self.images, self.tracker_image = c(images), c(TrackerImage(images).eval())
            self.heat = Heatmap(r.heatmap_model()).eval()
            self.see = c(self.heat)
            self.tracks = LiveTracks(tracker, self.dtype, shapes, c)
            dproc, detector = r.detector_model()
            self.detector = FixedDetector(detector, dproc, self.dtype)
            self.detector.load(DETECT)
            self.detector_image = c(self.detector.image)
            self.detector_run = {k: c(s) for k, s in self.detector.stages.items()}

    # ---- registrations ----

    @torch.no_grad()
    def register(self, rows):
        """A question set for the frame pass. The smallest budget that holds the rows runs from now on."""
        ids, options = tokens(self.fp.tok, rows)
        budget = next(b for b in sorted(self.passes) if b >= sum(len(i) for i in ids))
        self.passes[budget].load_rows(ids, options)
        self.rows, self.budget = rows, budget

    @torch.no_grad()
    def phrase_features(self, names):
        """Build small reusable text features once per question set, outside the frame loop."""
        from transformers import AutoProcessor, Tipsv2Model
        d = self.setup.models_dir / "tipsv2-b14"
        if not hasattr(self, "_text_model"):
            self._text_processor = AutoProcessor.from_pretrained(d)
            # Keep only the text tower. A separate copy of the full image encoder is
            # already resident on the inference device.
            self._text_model = Tipsv2Model.from_pretrained(d, dtype=torch.float32).text_model.eval()
        x = self._text_processor(text=[*names, *BACKGROUND], return_tensors="pt", padding=True)
        if x["input_ids"].shape[1] > self._text_model.config.max_position_embeddings:
            raise ValueError("use shorter heatmap phrases")
        return unit(self._text_model(**x).pooler_output.float(), -1).to(self.device)

    @torch.no_grad()
    def phrases(self, names, features=None):
        v = self.phrase_features(names) if features is None else features
        self.heat.bank.zero_()
        self.heat.bank[:len(names)] = v[:len(names)]
        self.heat.back.copy_(v[len(names):])

    @torch.no_grad()
    def detect(self, threshold):
        """Synchronous detection of this frame for clients requesting per-frame coordinates."""
        step_begin(self.setup.mode, self.device)
        self.detector_image(self.full[self._in_ring(self.newest)])
        for stage in self.detector_run.values():
            stage()
        return self.detector.select(SIZE, threshold=threshold)

    def reset(self):
        """A new stream: an empty ring, no live object, and frame numbers from 0. The compiled programs and the declared times stay."""
        for name in list(self.tracks.ids) if "localization" in self.parts else ():
            self.tracks.remove(name)
        self.held, self.newest = [-1] * self.ring, -1
        self.ms.clear()

    # ---- late questions ----

    def late_pixels(self, picture):
        """The input of `late_look` from a stored picture: a PIL image, or a tensor (height, width, 3). It uses the CPU only, so another
        thread can call it."""
        from PIL import Image
        if torch.is_tensor(picture):
            picture = Image.fromarray(picture.numpy())
        size = TOKEN_SIZES[144]
        return self.fp.proc.image_processor(images=[picture if picture.size == size else picture.resize(size, Image.BILINEAR)], return_tensors="pt")["pixel_values"]

    def late_look(self, pixels, tokens_):
        """One stored picture and one question. `tokens_`: the result of `tokens` for one row. Returns the option probabilities on the CPU."""
        return self.late.answers(self._late(pixels, tokens_))[0][0]

    def late_word(self, pixels, tokens_):
        """The same look, for a short text: the best next token and its probability."""
        out = torch.stack([x[0].double() for x in self._late(pixels, tokens_)[2:]]).cpu()
        return int(out[0]), float(out[1])

    def _late(self, pixels, tokens_):
        if self.late.loaded != tokens_:
            self.late.load_rows(*tokens_)
        self.late_in.copy_(pixels)
        step_begin(self.setup.mode, self.device)
        return self.late_run(self.late_in)

    # ---- the frame job ----

    @torch.no_grad()
    def frame(self, k, held, *, shape=SIZE):
        """Frame number k. `held` is the frame in memory that the GPU can read. Returns a dictionary of CPU tensors."""
        there = self.full[k % self.ring]
        there.copy_(held, non_blocking=True)
        self.held[k % self.ring] = k
        step_begin(self.setup.mode, self.device)
        patches, small, large = self.images(there)
        self.slot.fill_(k % self.ring)
        p, share = self.ask[self.budget](patches)
        heat, vector = self.see(small)
        tracked = self.tracks.frame(large)
        parts = [p.flatten(), share, heat.flatten(), vector] + ([tracked[1].flatten()] if tracked else [])
        out = torch.cat(parts).cpu()                          # one copy, and the CPU waits for the GPU here
        self.newest = k
        n, R = p.numel(), share.numel()
        p, share, rest = out[:n].view(p.shape), out[n:n + R], out[n + R:]
        cells = GRID[0] * GRID[1]
        maps, rest = rest[:4 * cells].view(4, cells), rest[4 * cells:]
        vector, rest = rest[:vector.numel()], rest[vector.numel():]
        values = rest.view(-1, 6 + cells)[:len(self.tracks.ids)] if tracked else rest.view(0, 6 + cells)
        # The black bars around a flat feed can look like image detail.
        h, w = shape
        y, x = (SIZE[0] - h) // 2, (SIZE[1] - w) // 2
        return {"p": [p[i, :m] for i, m in enumerate(self.passes[self.budget].n_options)], "share": share, "maps": maps, "vector": vector, "tracks": values,
                "track_ids": list(self.tracks.ids), "empty": empty_picture(held[y:y + h, x:x + w] if shape != SIZE else held)}

    @torch.no_grad()
    def feature(self):
        """A private sample for a stream sharing the engine with other streams."""
        return self.store[self._in_ring(self.newest)].clone()

    @torch.no_grad()
    def compare(self, gap, rows, *, earlier=None):
        """Compare two stored frames in chronological order without another vision pass."""
        ids = tokens(self.fp.tok, rows)
        if self.pair.fixed.loaded != ids:
            self.pair.fixed.load_rows(*ids)
        first, last = self.pair_store[0].chunk(2, dim=1)
        first.copy_(self.store[self._in_ring(self.newest - gap)] if earlier is None else earlier)
        last.copy_(self.store[self._in_ring(self.newest)])
        step_begin(self.setup.mode, self.device)
        self.pair_run()
        return [p for p, _ in self.pair.result()]

    # ---- gap jobs ----

    def _stage(self, name, f):
        def run():
            t = time.perf_counter()
            with torch.no_grad():
                step_begin(self.setup.mode, self.device)
                f()
                if self.device.type == "cuda":
                    torch.cuda.synchronize(self.device)
            self.wait(t)
            self.ms[name].append((time.perf_counter() - t) * 1000)
        return Stage(name, self.declared[name], run)

    def wait(self, start):
        """Emulate a slower GPU: wait until the step that began at `start` has taken `slow` times its real time."""
        if self.slow > 1.0:
            end = start + (time.perf_counter() - start) * self.slow
            while (left := end - time.perf_counter()) > 0:
                if left > 0.001:
                    time.sleep(left - 0.0005)

    def _in_ring(self, k):
        """The place of frame k in the ring. A frame before the start of the stream has a negative number."""
        if k < 0 or self.held[k % self.ring] != k:
            raise Lost(f"frame {k} is not in the ring")
        return k % self.ring

    def gap(self, name):
        """The distance between two frames of a window, in frames at the present rate: 0.6 seconds for the window `recent`."""
        return max(1, round(WINDOWS[name][1] * self.fps / 5))

    def window_frames(self, k, name):
        """The frames of a window that ends on frame k, the oldest one first. The times in the prompt are the times of these frames."""
        n, gap = WINDOWS[name][0], self.gap(name)
        return [k - gap * (n - 1 - i) for i in range(n)]

    def window_job(self, k, base, name="recent", label="window", rows=None, done=None, missed=None, deadline_ms=1000):
        """`rows`: the questions. The default is the question set of load L4."""
        ids, options = tokens(self.fp.tok, rows or L4_ROWS)
        b = next(b for (w, b) in sorted(self.windows) if w == name and b >= sum(len(i) for i in ids))
        p, run = self.windows[name, b], self.window_run[name, b]

        def first():
            places = [self._in_ring(f) for f in self.window_frames(k, name)]
            if p.fixed.loaded != (ids, options):              # the program can hold the questions of another job
                p.fixed.load_rows(ids, options)
            for i, at in enumerate(places):
                p.images[i].copy_(self.small(self.full[at]))
            step_begin(self.setup.mode, self.device)
            run["vision_1"]()

        job = Job(label, [], base + deadline_ms, program=f"window/{name}/{b}", done=done, missed=missed, base=base)
        names = list(run)
        for s in names:
            f = first if s == "vision_1" else run[s]
            if s == names[-1]:
                f = (lambda g=f: (g(), setattr(job, "data", p.result())))
            job.stages.append(self._stage(f"window_{name}/{s}", f))
        return job

    def detector_job(self, k, base, label="detector", done=None, missed=None):
        job = Job(label, [], base + 800, program="detector", done=done, missed=missed, base=base)

        def first():
            self.detector_image(self.full[self._in_ring(k)])
            step_begin(self.setup.mode, self.device)
            self.detector_run["backbone"]()

        def last():
            self.detector_run["decoder"]()
            job.data = (k, self.detector.select(SIZE))
        job.stages = [self._stage("detector/backbone", first), self._stage("detector/encoder", self.detector_run["encoder"]), self._stage("detector/decoder", last)]
        return job

    def phrase_job(self, k, base, boxes, phrase, label="phrase_check", done=None, missed=None):
        """`boxes`: 8 at most. The result is one (probabilities, share) for each box."""
        job = Job(label, [], base + 1200, program="phrase", done=done, missed=missed, base=base)

        def first():
            self.phrase.at.fill_(self._in_ring(k))
            self.phrase.fixed.load_rows(*tokens(self.fp.tok, [box_row(phrase, b) for b in boxes]))
            step_begin(self.setup.mode, self.device)
            self.phrase_run["text_1"]()

        names = list(self.phrase_run)
        for s in names:
            f = first if s == "text_1" else self.phrase_run[s]
            if s == names[-1]:
                f = (lambda g=f: (g(), setattr(job, "data", (k, boxes, self.phrase.result()))))
            job.stages.append(self._stage(f"phrase_check/{s}", f))
        return job

    def open_phrase_job(self, k, base, text, label="open_phrase", done=None, missed=None):
        """A short text about frame k. `text`: the steps of `vqengine.short_text` for one question. The result is (k, text).

        Each stage makes one token and adds the next stage. The first stage keeps the picture of the frame for all tokens, so the frame can
        leave the ring after it. Each stage loads its row and its picture into the program of the late looks, so other looks can run between two tokens.
        """
        job = Job(label, [], base + 1000, done=done, missed=missed, base=base, stages_per_gap=2, rank=1)

        def token(picture, row):
            try:
                row = text.send(self.late_word(picture, row))
            except StopIteration as end:
                job.data = (k, end.value)
            else:
                job.stages.append(self._stage("open_phrase/token", lambda: token(picture, row)))

        def first():
            picture = self.images(self.full[self._in_ring(k)])[0].clone()        # the next graph step can overwrite the output of a program
            token(picture, next(text))
        job.stages = [self._stage("open_phrase/token", first)]
        return job

    def catch_up_job(self, k, base, box, name, place=None, label="tracker_catch_up", done=None, missed=None):
        """Start the object `name` on frame k, and follow it on each stored frame in a memory of its own.

        The object goes into the batch only after the scheduler accepted the job (`done`), so a late job changes nothing.
        `place()` runs before that and can make a free place. The live objects have no result on a frame that the source lost,
        so the new object goes over such a frame also.
        """
        def step(n, f):
            f(self.tracker_image(self.full[self._in_ring(n)]))        # both in one graph step, so the image stays valid
            if n < self.newest:                               # a frame can arrive between two stages, so the end is not known before
                job.stages.append(self._stage("tracker_catch_up/follow", lambda: follow(n + 1)))

        def follow(n):
            if n <= self.newest - self.ring:
                raise Lost(f"frame {n} is not in the ring any more")
            while self.held[n % self.ring] != n:                   # the source lost this frame
                n += 1
            step(n, self.tracks.follow)

        def put():
            if place is not None:
                place()
            self.tracks.join(name)

        def join(job):
            self._stage("tracker_catch_up/join", put).run()
            if done is not None:
                done(job)
        job = Job(label, [], base + 3200, program="catch_up", done=join, missed=missed, base=base, data=name)
        job.stages = [self._stage("tracker_catch_up/start", lambda: step(k, lambda x: self.tracks.start(x, box)))]
        return job

    # ---- warm-up and declared times ----

    def warm(self, held, times=4):
        """Run each program some times, so that no compile and no recording comes later.

        The programs of the frame job run in one chain, and PyTorch records each program for each chain before it. So each token
        budget runs with each shape of the tracker.
        """
        for i in range(self.ring):
            self.frame(i, held[i % len(held)])
        box = lambda i: (300 + 150 * i, 300, 420 + 150 * i, 640)
        keep = self.budget

        def each_budget():
            for self.budget in sorted(self.passes):
                for _ in range(times):
                    self.frame(self.newest + 1, held[self.newest % len(held)])
            self.budget = keep
        each_budget()
        while self.tracks.free:
            self._finish(self.catch_up_job(self.newest - 2, 0, box(len(self.tracks.ids)), f"warm{len(self.tracks.ids)}"))
            each_budget()
        for _ in range(times):
            self._finish(self.detector_job(self.newest, 0))
            if self.phrase:
                self._finish(self.phrase_job(self.newest, 0, [box(i) for i in range(8)], "person"))
            for name, b in self.windows or {}:
                rows = L4_ROWS if b == 128 else L4_ROWS[3:] * 4
                self._finish(self.window_job(self.newest, 0, name, rows=rows))
            if self.late:
                with torch.no_grad():
                    self.late_look(self.late_in.cpu(), tokens(self.fp.tok, [yes_no("Is it day?")]))
        self.reset()

    def highest_rate(self, frame_ms, looks=0):
        """The highest frame rate that this GPU can hold, from the measured time of a frame job and the declared times of the stages.
        The window pass, the detector, and the phrase check run one time each second. `looks`: the most tokens of all open phrases in one second.
        0: not even 5 frames per second."""
        stages = [v for name, v in self.declared.items() if name.startswith(("window_", "detector/", "phrase_check/"))] + [self.declared["open_phrase/token"]] * looks
        return highest_rate(frame_ms, sum(stages), max(stages, default=0.0))

    @staticmethod
    def _finish(job):
        """Run a complete job now, with no scheduler and no deadline."""
        while job.next < len(job.stages):
            job.stages[job.next].run()
            job.next += 1
        if job.done is not None:
            job.done(job)
        return job
