"""Decode a caller's frame locally, preserving source aspect ratio and the model's fixed canvas."""
from __future__ import annotations

from io import BytesIO

import numpy as np
import torch
from PIL import Image, ImageOps

from vqcore.api import MAX_BYTES
from vqengine.images import SIZE

MAX_PIXELS = 16_777_216


def _check(width, height):
    if width <= 0 or height <= 0 or width * height > MAX_PIXELS or max(width, height) > 16_384:
        raise ValueError("images must have 1–16,777,216 pixels and at most 16,384 per side")


def _image(frame):
    if isinstance(frame, (bytes, bytearray, memoryview)):
        if memoryview(frame).nbytes > MAX_BYTES:
            raise ValueError("encoded frame exceeds 4 MiB")
        try:
            with Image.open(BytesIO(frame), formats=("JPEG", "PNG")) as image:
                _check(*image.size)
                # Some cameras store depth or a second view alongside a primary JPEG.
                # Pillow exposes those pictures as an MPO sequence, initially at frame 0.
                if image.format != "MPO" and getattr(image, "is_animated", False):
                    raise ValueError("send one still frame per call")
                return ImageOps.exif_transpose(image).convert("RGB")
        except (OSError, SyntaxError, Image.DecompressionBombError, OverflowError) as exc:
            raise ValueError("expected a valid JPEG or PNG frame") from exc
    if isinstance(frame, Image.Image):
        _check(*frame.size)
        return ImageOps.exif_transpose(frame).convert("RGB")
    if isinstance(frame, torch.Tensor) and frame.device.type == "cpu":
        frame = frame.detach().numpy()
    if isinstance(frame, np.ndarray) and frame.dtype == np.uint8 and frame.ndim == 3 and frame.shape[2] == 3:
        _check(frame.shape[1], frame.shape[0])
        return Image.fromarray(frame)
    raise ValueError("send JPEG/PNG bytes, a PIL image, or a CPU uint8 array with shape (height, width, 3) in RGB order")


def prepare_frame(frame):
    image = _image(frame)
    height, width = SIZE
    factor = min(width / image.width, height / image.height)
    w, h = max(1, round(image.width * factor)), max(1, round(image.height * factor))
    if (w, h) != image.size:
        image = image.resize((w, h), Image.Resampling.BILINEAR)
    x, y = (width - w) // 2, (height - h) // 2
    canvas = np.zeros((*SIZE, 3), dtype=np.uint8)
    canvas[y:y + h, x:x + w] = np.asarray(image)
    return torch.from_numpy(canvas), (h, w)
