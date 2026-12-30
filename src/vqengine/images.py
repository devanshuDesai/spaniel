"""The three model images of a frame, made on the GPU from one copy of the frame.

The question path, the heatmap, and the tracker need three different sizes. This module gets the frame one time, as 8-bit values on the
GPU, and makes the three images there. The models of the library resize each frame three times on the CPU.

A resize with an antialias filter is two matrix products: one for the columns, and one for the rows. The matrices have the
filter weights of the Pillow library (triangle filter, wider when the image gets smaller). Pillow rounds to 8 bits after
each of the two steps, and this module does the same, so the images are the same as those of the library.
"""
import io

import numpy as np
import torch
from PIL import Image
from torch import nn

from vqcore.pictures import picture_path

SIZE = (1080, 1920)
GRID = (18, 32)
EMPTY = 3.0                            # the standard deviation of the brightness of a flat picture, in 8-bit steps


def triangle_weights(size_in, size_out):
    """The weights of the Pillow filter BILINEAR: a matrix (size_out, size_in)."""
    scale = size_in / size_out
    reach = max(scale, 1.0)
    w = torch.zeros(size_out, size_in, dtype=torch.float64)
    for i in range(size_out):
        middle = (i + 0.5) * scale
        a, b = max(int(middle - reach + 0.5), 0), min(int(middle + reach + 0.5), size_in)
        row = torch.tensor([max(0.0, 1.0 - abs((x + 0.5 - middle) / reach)) for x in range(a, b)], dtype=torch.float64)
        w[i, a:b] = row / row.sum()
    return w.float()


class Resize(nn.Module):
    def __init__(self, size_in, size_out, device):
        super().__init__()
        (h, w), (H, W) = size_in, size_out
        self.register_buffer("columns", triangle_weights(w, W).T.contiguous().to(device), persistent=False)
        self.register_buffer("rows", triangle_weights(h, H).to(device), persistent=False)

    def forward(self, x):
        """x: (3, h, w) with values 0 to 255. The result has whole values from 0 to 255 also."""
        x = torch.floor(x @ self.columns + 0.5).clamp(0, 255)
        return torch.floor(self.rows @ x + 0.5).clamp(0, 255)


class FrameImages(nn.Module):
    def __init__(self, frame_pass, tracker_processor, device, dtype, source=(1080, 1920), heatmap=(252, 448)):
        super().__init__()
        self.dtype = dtype
        w, h = frame_pass.plan["size"]
        ip = frame_pass.proc.image_processor
        self.patchify, self.patch = ip.patchify, dict(patch_size=ip.patch_size, merge_size=ip.merge_size, temporal_patch_size=ip.temporal_patch_size)
        self.question = Resize(source, (h, w), device)
        self.heatmap = Resize(source, heatmap, device)
        tp = tracker_processor.image_processor
        self.tracker = Resize(source, (tp.size["height"], tp.size["width"]), device)
        value = lambda v: torch.tensor(v, dtype=torch.float32, device=device).view(3, 1, 1) * 255.0
        for name, v in (("q_mean", ip.image_mean), ("q_std", ip.image_std), ("t_mean", tp.image_mean), ("t_std", tp.image_std)):
            self.register_buffer(name, value(v), persistent=False)

    def forward(self, frame):
        """frame: (height, width, 3), 8-bit. Returns the patches of the question path, the heatmap image, and the tracker image."""
        x = frame.permute(2, 0, 1).float()
        q = (self.question(x) - self.q_mean) / self.q_std
        patches, _, _ = self.patchify(q[None], **self.patch)
        t = (self.tracker(x) - self.t_mean) / self.t_std
        return patches[0].to(self.dtype), (self.heatmap(x)[None] / 255.0).to(self.dtype), t[None].to(self.dtype)


class FrameCopy:
    """Copies a frame to a fixed place on the GPU. `hold` puts a frame in memory that the GPU can read directly."""

    def __init__(self, device, source=(1080, 1920)):
        self.device = torch.device(device)
        self.there = torch.empty(*source, 3, dtype=torch.uint8, device=self.device)

    def hold(self, image):
        t = torch.frombuffer(bytearray(image.tobytes()), dtype=torch.uint8).view(self.there.shape)
        return t.pin_memory() if self.device.type == "cuda" else t

    def __call__(self, held):
        return self.there.copy_(held, non_blocking=True)


def empty_picture(frame, step=24):
    """True for a picture with no content: a dead or covered camera gives one flat color. `frame`: (height, width, 3), 8-bit, on the CPU.

    The decision model answers "no" on such a picture ("Is there a car?") or "yes" ("Is it night?"), and this answer has no value."""
    return float(frame[::step, ::step].float().mean(-1).std()) < EMPTY


def stored_picture(folder, stream, t):
    """A picture of the picture memory, or None if a model must not answer a question about it: it is gone, its file is damaged, or it is empty."""
    try:
        picture = Image.open(io.BytesIO(picture_path(folder, stream, t).read_bytes())).convert("RGB")
    except OSError:
        return None
    return None if empty_picture(torch.from_numpy(np.array(picture)), 12) else picture
