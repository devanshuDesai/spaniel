"""A pass of the decision model in stages, for the gaps between two frame jobs.

The window pass and the phrase check are gap jobs.
The engine starts a stage only if the stage can end before the next frame arrives, so a stage must be short. This module
cuts the packed form of `FixedFramePass` at layer limits:

  - `vision_1 ... vision_n`: a part of the blocks of the vision model. The first one also normalizes the images.
  - `text_1 ... text_n`: a part of the layers of the language model. The last one also reads the answers.

A frame job can run between two stages. Each stage therefore writes its result into memory of its own, and the next stage
reads it. The calculation is the same as with one stage.

The images are 8-bit values (frames, 3, height, width) in the size of the pass, on the GPU. The frame memory of the engine
holds them in this form: 0.4 MB for each frame at 144 visual tokens.
"""
import torch
from torch import nn


def limits(n, parts):
    """`n` layers in `parts` parts of about equal size: the limits of the parts."""
    return [round(i * n / parts) for i in range(parts + 1)]


class Images(nn.Module):
    """The patches of the vision model from 8-bit images. A video merges each pair of frames, and an image is its own pair."""

    def __init__(self, frame_pass):
        super().__init__()
        ip = frame_pass.proc.image_processor
        self.video = frame_pass.plan["video_gap_s"] is not None
        self.patch, self.merge, self.pair, self.dtype = ip.patch_size, ip.merge_size, ip.temporal_patch_size, frame_pass.dtype
        value = lambda v: torch.tensor(v, dtype=torch.float32, device=frame_pass.device).view(3, 1, 1) * 255.0
        self.register_buffer("mean", value(ip.image_mean), persistent=False)
        self.register_buffer("std", value(ip.image_std), persistent=False)

    def forward(self, images):
        n, c, h, w = images.shape
        x = ((images.float() - self.mean) / self.std).to(self.dtype)
        x = x.view(n // self.pair, self.pair, c, h, w) if self.video else x[:, None].expand(-1, self.pair, -1, -1, -1)
        t, p, m = x.shape[0], self.patch, self.merge
        x = x.reshape(t, self.pair, c, h // p // m, m, p, w // p // m, m, p).permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
        return x.reshape(t * (h // p) * (w // p), -1)


class VisionStage(nn.Module):
    def __init__(self, fixed, images, state, first, last):
        super().__init__()
        self.fixed, self.first, self.last = fixed, first, last
        self.start = images if first == 0 else None
        self.end = last == len(fixed.visual.blocks)
        for k, v in state.items():
            self.register_buffer(k, v, persistent=False)

    def forward(self):
        f = self.fixed
        x = f.vision_start(self.start(self.images)) if self.start is not None else self.vision
        x, taps = f.vision_blocks(x, self.first, self.last)
        for i, tap in zip([i for i in f.taps if self.first <= i < self.last], taps):
            self.taps[f.taps.index(i)].copy_(tap)
        if self.end:
            self.text.copy_(f.x.index_copy(1, f.visual_at, f.merged(x)[None].to(f.dtype)))
        else:
            self.vision.copy_(x)


class TextStage(nn.Module):
    def __init__(self, fixed, state, first, last):
        super().__init__()
        self.fixed, self.first, self.last = fixed, first, last
        self.end = last == len(fixed.lm.layers)
        for k, v in state.items():
            self.register_buffer(k, v, persistent=False)

    def forward(self):
        f, x = self.fixed, self.text
        for i in range(self.first, self.last):
            x, _ = f.layer(f.lm.layers[i], x, f.cos, f.sin, f.mask)
            if i < len(f.taps):
                x = x.index_add(1, f.visual_at, self.taps[i][None])
        if self.end:
            p, share = f.read(x)
            self.probabilities.copy_(p), self.share.copy_(share)
        else:
            self.text.copy_(x)


class StoredTextStage(TextStage):
    """The first text stage of a pass on a stored frame. It reads the visual features from the ring, and not from a vision stage."""

    def __init__(self, fixed, state, store, at, first, last):
        super().__init__(fixed, state, first, last)
        self.register_buffer("store", store, persistent=False)
        self.register_buffer("at", at, persistent=False)

    def forward(self):
        f = self.fixed
        kept = self.store.index_select(0, self.at)[0]
        self.text.copy_(f.x.index_copy(1, f.visual_at, kept[:1]))
        self.taps.copy_(kept[1:])
        super().forward()


class StoredPass:
    """The phrase check: rows on a frame whose visual features are in the ring of the frame pass (`FixedFramePass(store=...)`).

    `at` is the place of the frame in the ring. The first stage reads the ring, so later frames can write into it after that.
    """

    def __init__(self, fixed, store, text_parts=2):
        d, t = fixed.x.device, fixed.dtype
        self.fixed, self.at = fixed, torch.zeros(1, dtype=torch.long, device=d)
        self.probabilities = torch.zeros(fixed.max_rows, fixed.max_options, device=d)
        self.share = torch.zeros(fixed.max_rows, device=d)
        state = {"taps": torch.zeros(store.shape[1] - 1, *store.shape[2:], dtype=t, device=d), "text": torch.zeros_like(fixed.x),
                 "probabilities": self.probabilities, "share": self.share}
        b = limits(len(fixed.lm.layers), text_parts)
        self.stages = {"text_1": StoredTextStage(fixed, state, store, self.at, b[0], b[1]).eval()}
        self.stages.update({f"text_{i + 1}": TextStage(fixed, state, b[i], b[i + 1]).eval() for i in range(1, text_parts)})

    def result(self):
        return self.fixed.answers((self.probabilities, self.share))


class StagedPass:
    """Build it from a packed `FixedFramePass` and the `FramePass` that made it. `stages` maps a name to a function."""

    def __init__(self, fixed, frame_pass, vision_parts=1, text_parts=2):
        if not fixed.packed:
            raise ValueError("the stages need the packed form")
        w, h = frame_pass.plan["size"]
        d, t = frame_pass.device, fixed.dtype
        zeros = lambda *shape, dtype=t: torch.zeros(*shape, dtype=dtype, device=d)
        n = frame_pass.plan["n_images"]
        self.fixed = fixed
        self.images = zeros(n, 3, h, w, dtype=torch.uint8)
        state = {"vision": zeros(*fixed.v_pos.shape), "taps": zeros(len(fixed.taps), len(fixed.visual_at), fixed.x.shape[-1]),
                 "text": zeros(*fixed.x.shape)}
        self.probabilities, self.share = zeros(fixed.max_rows, fixed.max_options, dtype=torch.float32), zeros(fixed.max_rows, dtype=torch.float32)
        a, b = limits(len(fixed.visual.blocks), vision_parts), limits(len(fixed.lm.layers), text_parts)
        images = Images(frame_pass)
        self.stages = {f"vision_{i + 1}": VisionStage(fixed, images, {**state, "images": self.images}, a[i], a[i + 1]).eval() for i in range(vision_parts)}
        self.stages.update({f"text_{i + 1}": TextStage(fixed, {**state, "probabilities": self.probabilities, "share": self.share}, b[i], b[i + 1]).eval()
                            for i in range(text_parts)})

    def result(self):
        return self.fixed.answers((self.probabilities, self.share))
