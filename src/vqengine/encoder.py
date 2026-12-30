"""The vectors of the picture memory: one for a picture, and one for the text of a late question.

The model is the heatmap encoder of the engine (TIPSv2 B/14). The engine runs it on each frame, so in the live system the vector of a
picture has no cost (`vqengine.engine.picture_vector`). This module gives the same vector without the engine, and it gives the vector of a text.
"""
from pathlib import Path

import torch

from vqengine.detector import unit
from vqengine.images import GRID, Resize

SMALL = (252, 448)                     # the picture size of the encoder in the engine


class Encoder:
    def __init__(self, folder, device="cpu", dtype=torch.float32, source=(1080, 1920)):
        from transformers import AutoTokenizer, Tipsv2Model
        self.model = Tipsv2Model.from_pretrained(Path(folder), dtype=torch.float32).eval()
        self.vision = self.model.vision_model.to(device, dtype)
        self.tok = AutoTokenizer.from_pretrained(Path(folder))
        self.device, self.dtype, self.resize, self.source = device, dtype, {}, source

    @torch.no_grad()
    def picture(self, frame):
        """`frame`: a tensor (height, width, 3), 8-bit."""
        size = tuple(frame.shape[:2])
        if size not in self.resize:
            self.resize[size] = Resize(size, SMALL, self.device)
        x = self.resize[size](frame.to(self.device).permute(2, 0, 1).float())[None] / 255
        return picture_vector(self.vision(pixel_values=x.to(self.dtype)).last_hidden_state[0].float()).cpu()

    @torch.no_grad()
    def text(self, text: str):
        """The text model runs on the CPU, one time for each question."""
        return unit(self.model.get_text_features(**self.tok(text, return_tensors="pt")).pooler_output[0].float(), -1).cpu()


def picture_vector(out):
    """The vector of a picture for the search. `out` has the outputs of the encoder for one picture: two for the full picture, and one for
    each of its parts. The second output and the mean of the parts together find more than each one alone."""
    return unit(unit(out[1], -1) + 1.5 * unit(unit(out[-GRID[0] * GRID[1]:], -1).mean(0), -1), -1)
