"""A tracker batch that takes a new object while it runs, and gives up an object that left.

  - The memory has a fixed number of places. The live objects are always in the first places, with no hole between them.
  - One compiled program exists for each shape (1, 2, 4, and at load L8 also 8 objects). A frame uses the smallest shape that
    holds all live objects. A place with no object costs time and gives no result.
  - A new object starts in a memory of its own, on a stored frame: the frame on which the detector found it. The catch-up then
    runs the tracker with one object on each stored frame after it. When the object is at the newest frame, its memory goes
    into the first free place, and the next frame job tracks it with the others.
"""
import torch
import torch.nn.functional as F
from torch import nn

from vqengine.tracker import FixedTracker, TrackMemory


class TrackStart(FixedTracker):
    """The first frame of one object: the image and a box in, and the first memory of the object out."""

    def __init__(self, model, dtype, memory):
        super().__init__(model, 1, dtype, memory)
        self._buffer("box", torch.zeros(1, 1, 2, 2, device=model.device))             # two corners, in the pixels of the tracker image
        self._buffer("corners", torch.tensor([[[2, 3]]], dtype=torch.int32, device=model.device))      # the labels of the two corners

    def forward(self, pixels):
        m = self.model
        image = m.get_image_features(pixels, return_dict=True)
        feats = image.fpn_hidden_states
        sharp = [f.permute(1, 2, 0).reshape(1, -1, *s) for f, s in zip(feats[:-1], m.backbone_feature_sizes[:-1])]
        x = (feats[-1] + m.no_memory_embedding).permute(1, 2, 0).reshape(1, m.hidden_dim, *m.backbone_feature_sizes[-1])
        sparse, dense = m.prompt_encoder(input_points=self.box, input_labels=self.corners, input_boxes=None, input_masks=None)
        many = m._use_multimask(True, {"point_labels": self.corners})
        low, high, pointer, score = self.masks(x, sharp, many, sparse, dense)
        new = self.remember(feats[-1], (high > 0).to(high.dtype))
        for name, value in (("mem", new.to(self.dtype)), ("ptr", pointer.reshape(1, -1).to(self.dtype))):
            old = getattr(self, name)
            old.copy_(torch.cat([value[:, None], torch.zeros_like(old[:, 1:])], dim=1))
        for name in ("mem_valid", "ptr_valid"):
            old = getattr(self, name)
            old.copy_((torch.arange(old.shape[1], device=old.device) == 0)[None])
        return low, score.reshape(1, 1)


class TrackResult(nn.Module):
    """The tracker with the values that a frame message needs, for each object: box, share of the image, score, and small map."""

    def __init__(self, tracker, grid=(18, 32)):
        super().__init__()
        self.tracker, self.grid = tracker, grid

    def forward(self, pixels):
        low, score = self.tracker(pixels)
        on = low[:, 0] > 0
        side = on.shape[-1]
        at = torch.arange(side, device=on.device)
        ends = []
        for line in (on.any(1), on.any(2)):                  # columns with a mask pixel, and then rows
            ends.append(torch.where(line, at, side).min(-1).values)
            ends.append(torch.where(line, at + 1, 0).max(-1).values)
        x1, x2, y1, y2 = ends
        box = torch.stack([x1, y1, x2, y2], dim=-1).float() / side
        # the tracker image has the shape of a square, and the map has the shape of the frame, so both axes scale apart
        small = F.adaptive_avg_pool2d(on[:, None].float(), self.grid).flatten(1)
        return low, torch.cat([box, on.float().mean((1, 2))[:, None], score.float(), small], dim=1)


class LiveTracks:
    def __init__(self, model, dtype, shapes=(1, 2, 4), compiled=lambda m: m):
        self.shapes, self.dtype = tuple(sorted(shapes)), dtype
        self.memory, self.joining = TrackMemory(model, self.shapes[-1], dtype), TrackMemory(model, 1, dtype)
        self.modules = {n: TrackResult(FixedTracker(model, n, dtype, self.memory)).eval() for n in self.shapes}
        self.starter, self.follower = TrackStart(model, dtype, self.joining).eval(), FixedTracker(model, 1, dtype, self.joining).eval()
        self.run = {n: compiled(m) for n, m in self.modules.items()}
        self.start_run, self.follow_run = compiled(self.starter), compiled(self.follower)
        self.size = model.image_size
        self.ids = []

    @property
    def free(self):
        return self.shapes[-1] - len(self.ids)

    def shape(self):
        return next(n for n in self.shapes if n >= len(self.ids))

    @torch.no_grad()
    def frame(self, pixels):
        """All live objects on one frame. Returns the masks and the values of each place, or None with no live object."""
        return self.run[self.shape()](pixels) if self.ids else None

    @torch.no_grad()
    def start(self, pixels, box, frame_size=(1080, 1920)):
        """`box` is (x1, y1, x2, y2) in the pixels of the frame."""
        h, w = frame_size
        scale = torch.tensor([self.size / w, self.size / h, self.size / w, self.size / h])
        self.starter.box.copy_((torch.as_tensor(box, dtype=torch.float32) * scale).view(1, 1, 2, 2))
        return self.start_run(pixels)

    @torch.no_grad()
    def follow(self, pixels):
        return self.follow_run(pixels)

    @torch.no_grad()
    def join(self, name):
        if not self.free:
            raise ValueError("each place has an object")
        self.memory.copy(len(self.ids), self.joining, 0)
        self.ids.append(name)

    @torch.no_grad()
    def remove(self, name):
        i, last = self.ids.index(name), len(self.ids) - 1
        if i != last:
            self.memory.copy(i, self.memory, last)
        self.memory.clear(last)
        self.ids[i] = self.ids[last]
        self.ids.pop()
