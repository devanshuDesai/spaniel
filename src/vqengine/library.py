"""Frame pass and window pass of the decision model, with fixed shapes.

The method: one pass on the shared prefix (system text and visual tokens), then all question rows as one batch
on the cached prefix, then the logits of the option tokens in 32-bit.

  - The token IDs, the positions, and the masks are built one time for a question
    set. A frame changes the pixel values only.
  - Each row is padded to a fixed length (32 or 64 tokens), so each pass has one shape.
  - Each step has its own clock, and the code runs on a CUDA device or on the CPU.
"""
import copy
import json
import time
from pathlib import Path

import torch
from PIL import Image
from transformers import AutoProcessor, Qwen3VLForConditionalGeneration

from vqengine.questions import LETTERS, SYSTEM, TOKEN_SIZES

# By default, PyTorch permits TF32 (10 bits of precision) for 32-bit convolutions on a GPU. The image patches of the library are
# a convolution, so its answers in 32-bit then have errors as large as in 16-bit. A 32-bit reference needs the full precision.
torch.backends.cudnn.allow_tf32 = False


# `abstain` is the number of the option that means "cannot tell", or None. An answer with this option gives no vote.


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class Clock:
    """Wall time of steps on a device, in ms."""

    def __init__(self, device):
        self.device, self.t = device, {}

    def __call__(self, name):
        return _Step(self, name)


class _Step:
    def __init__(self, clock, name):
        self.clock, self.name = clock, name

    def __enter__(self):
        sync(self.clock.device)
        self.t0 = time.perf_counter()

    def __exit__(self, *exc):
        sync(self.clock.device)
        self.clock.t[self.name] = self.clock.t.get(self.name, 0.0) + (time.perf_counter() - self.t0) * 1000


class FramePass:
    def __init__(self, model_dir, device="cpu", dtype=torch.float32, model=None, processor=None):
        self.device = torch.device(device)
        self.proc = processor or AutoProcessor.from_pretrained(model_dir)
        self.tok = self.proc.tokenizer
        self.model = model or Qwen3VLForConditionalGeneration.from_pretrained(model_dir, dtype=dtype)
        self.model.to(self.device).eval()
        self.dtype = next(self.model.parameters()).dtype
        self.vision_end = self.tok.convert_tokens_to_ids("<|vision_end|>")
        self.image_pad = self.tok.convert_tokens_to_ids("<|image_pad|>")
        self.video_pad = self.tok.convert_tokens_to_ids("<|video_pad|>")
        self.pad_id = self.tok.pad_token_id if self.tok.pad_token_id is not None else self.tok.eos_token_id
        self.plan = None
        self.compiled = None                               # the parts that `compile` compiled in this copy of the model
        self._vision_ms = 0.0
        self.model.model.visual.register_forward_pre_hook(self._vision_start)
        self.model.model.visual.register_forward_hook(self._vision_end)

    # the vision tower has its own clock, inside the prefix pass
    def _vision_start(self, *a):
        sync(self.device)
        self._v0 = time.perf_counter()

    def _vision_end(self, *a):
        sync(self.device)
        self._vision_ms += (time.perf_counter() - self._v0) * 1000

    def _video_kwargs(self, n_frames, frame_gap_s):
        """The frames are selected already, so the processor must not sample. The frame rate gives the times in the prompt."""
        meta = {"fps": 1.0 / frame_gap_s, "total_num_frames": n_frames, "frames_indices": list(range(n_frames))}
        return {"do_sample_frames": False, "video_metadata": meta, "cap_pixels_per_frame": False}

    def _encode(self, images, suffix, video_gap_s=None):
        if video_gap_s is None:
            content = [{"type": "image", "image": im} for im in images]
            kwargs = {}
        else:
            content = [{"type": "video", "video": list(images)}]
            kwargs = {"processor_kwargs": self._video_kwargs(len(images), video_gap_s)}
        content.append({"type": "text", "text": suffix})
        messages = [{"role": "system", "content": [{"type": "text", "text": SYSTEM}]},
                    {"role": "user", "content": content}]
        return self.proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=True,
                                             return_tensors="pt", **kwargs)

    def prepare(self, rows, visual_tokens=144, row_len=64, n_images=1, video_gap_s=None):
        """Build the fixed tensors of a question set. Returns the plan, which `run` uses.

        With `video_gap_s`, the frames go to the model as one video: this is the default mode of the window pass.
        The model merges each pair of frames, so n_images frames give n_images / 2 groups of visual tokens,
        and the prompt holds the time of each group.
        """
        size = TOKEN_SIZES[visual_tokens]
        dummy = [Image.new("RGB", size)] * n_images
        if video_gap_s is not None and n_images % 2:
            raise ValueError("the video mode needs an even number of frames")
        encs = [self._encode(dummy, r["suffix"], video_gap_s) for r in rows]
        ids0 = encs[0]["input_ids"][0]
        cut = int((ids0 == self.vision_end).nonzero()[-1]) + 1         # the prefix ends after the last image
        for e in encs:
            assert torch.equal(e["input_ids"][0, :cut], ids0[:cut]), "the prefix differs between rows"
        n_visual = int(((ids0[:cut] == self.image_pad) | (ids0[:cut] == self.video_pad)).sum())
        want = visual_tokens * (n_images if video_gap_s is None else n_images // 2)
        if n_visual != want:
            raise RuntimeError(f"the input gives {n_visual} visual tokens, and the setting is {want}")
        grid_key = "image_grid_thw" if video_gap_s is None else "video_grid_thw"
        batch = len(rows)
        ids = torch.full((batch, row_len), self.pad_id, dtype=torch.long)
        pos = torch.zeros((3, batch, row_len), dtype=torch.long)
        mask = torch.zeros((batch, cut + row_len), dtype=torch.long)
        mask[:, :cut] = 1
        lengths, option_ids = [], []
        for i, (e, r) in enumerate(zip(encs, rows)):
            n = e["input_ids"].shape[1] - cut
            if n > row_len:
                raise ValueError(f"row {i} has {n} tokens, and the row length is {row_len}")
            p, _ = self.model.model.get_rope_index(
                e["input_ids"], image_grid_thw=e.get("image_grid_thw"), video_grid_thw=e.get("video_grid_thw"),
                attention_mask=e["attention_mask"], mm_token_type_ids=e["mm_token_type_ids"])
            ids[i, :n] = e["input_ids"][0, cut:]
            pos[:, i, :n] = p[:, 0, cut:]
            pos[:, i, n:] = p[:, 0, -1:]
            mask[i, cut:cut + n] = 1
            lengths.append(n)
            tokens = r.get("tokens") or list(LETTERS[:r["n"]])
            enc = [self.tok.encode(t, add_special_tokens=False) for t in tokens]
            assert all(len(x) == 1 for x in enc), "an option is not one token"
            option_ids.append(torch.tensor([x[0] for x in enc], device=self.device))
        d = self.device
        self.plan = {
            "rows": rows, "size": size, "n_images": n_images, "cut": cut, "n_visual": n_visual, "row_len": row_len,
            "video_gap_s": video_gap_s,
            "prefix_ids": encs[0]["input_ids"][:, :cut].to(d), "prefix_mask": encs[0]["attention_mask"][:, :cut].to(d),
            "prefix_types": encs[0]["mm_token_type_ids"][:, :cut].to(d), "grid": encs[0][grid_key].to(d),
            "ids": ids.to(d), "pos": pos.to(d), "mask": mask.to(d), "lengths": lengths, "option_ids": option_ids,
            "row_index": torch.arange(batch, device=d), "last": torch.tensor([n - 1 for n in lengths], device=d),
        }
        return self.plan

    def pixels(self, images):
        """Resize and normalize the frames on the CPU. M1 replaces this with a GPU path."""
        p = self.plan
        images = [im if im.size == p["size"] else im.resize(p["size"], Image.BILINEAR) for im in images]
        if p["video_gap_s"] is None:
            out = self.proc.image_processor(images=images, return_tensors="pt")["pixel_values"]
        else:
            kw = self._video_kwargs(len(images), p["video_gap_s"])
            out = self.proc.video_processor(videos=[images], return_tensors="pt", **kw)["pixel_values_videos"]
        return out.to(self.device, self.dtype)

    @torch.no_grad()
    def run(self, images, clock=None):
        """One pass for one frame (or one window). Returns a list of (probabilities, option mass) for the rows."""
        p = self.plan
        clock = clock or Clock(self.device)
        if isinstance(images, Image.Image):
            images = [images]
        with clock("preprocess"):
            pixel_values = self.pixels(images)
        self._vision_ms = 0.0
        with clock("prefix_pass"):
            vision = ({"pixel_values": pixel_values, "image_grid_thw": p["grid"]} if p["video_gap_s"] is None else
                      {"pixel_values_videos": pixel_values, "video_grid_thw": p["grid"]})
            pre = self.model(input_ids=p["prefix_ids"], attention_mask=p["prefix_mask"], mm_token_type_ids=p["prefix_types"],
                             use_cache=True, **vision)
        clock.t["vision"] = clock.t.get("vision", 0.0) + self._vision_ms
        with clock("cache_copy"):
            cache = copy.deepcopy(getattr(pre, "cache", None) or pre.past_key_values)
            cache.batch_repeat_interleave(len(p["rows"]))
        with clock("row_batch"):
            out = self.model(input_ids=p["ids"], attention_mask=p["mask"], position_ids=p["pos"], cache=cache, use_cache=True)
        with clock("readout"):
            logits = out.logits[p["row_index"], p["last"]].float()         # the option logits are read in 32-bit
            full = torch.softmax(logits, dim=-1)
            result = []
            for i, ids in enumerate(p["option_ids"]):
                result.append((torch.softmax(logits[i, ids], dim=-1).cpu(), float(full[i, ids].sum())))
        return result

    def compile(self, what="vision", mode="reduce-overhead"):
        """A first compiled frame pass: `torch.compile` on the vision tower, or on the vision tower and the language model.

        Only `benchmarks.eager` uses it. The engine has its own compiled programs with fixed shapes (`vqengine.fixed_pass`).
        """
        self.model.model.visual.forward = torch.compile(self.model.model.visual.forward, mode=mode)
        if what == "all":
            lm = self.model.model.language_model
            lm.forward = torch.compile(lm.forward, mode=mode)
        self.compiled = what


def detector_config(folder):
    """The configuration of the detector from its local file only. The file names the backbone in an old form. For this form, the
    library asks the Hugging Face hub for a repository with that name at each start, and a start with no internet then fails."""
    from transformers import OmDetTurboConfig
    c = json.loads((Path(folder) / "config.json").read_text())
    if c.get("backbone_config") is None:
        c["backbone_config"] = {"model_type": "timm_backbone", "backbone": c.pop("backbone"), **(c.pop("backbone_kwargs", None) or {})}
        c.pop("use_timm_backbone", None), c.pop("use_pretrained_backbone", None)
    return OmDetTurboConfig.from_dict(c)


class Models:
    """The models in a folder, from the library, without compile. A model loads at its first use."""

    def __init__(self, models_dir, decision, device, dtype):
        self.models_dir, self.decision, self.device, self.dtype = Path(models_dir), decision, device, dtype
        self._fp, self._small = {}, {}

    def framepass(self, dtype=None) -> FramePass:
        dtype = dtype or self.dtype
        if dtype not in self._fp:
            self._fp[dtype] = FramePass(self.models_dir / self.decision, self.device, dtype)
        return self._fp[dtype]

    def heatmap_model(self):
        if "heatmap" not in self._small:
            from transformers import Tipsv2Model
            m = Tipsv2Model.from_pretrained(self.models_dir / "tipsv2-b14", dtype=self.dtype).vision_model
            self._small["heatmap"] = m.to(self.device).eval()
        return self._small["heatmap"]

    def detector_model(self):
        if "detector" not in self._small:
            from transformers import AutoProcessor, OmDetTurboForObjectDetection
            d = self.models_dir / "omdet-turbo-swin-tiny-hf"
            m = OmDetTurboForObjectDetection.from_pretrained(d, config=detector_config(d), dtype=self.dtype).to(self.device).eval()
            self._small["detector"] = (AutoProcessor.from_pretrained(d), m)
        return self._small["detector"]

    def tracker_model(self):
        if "tracker" not in self._small:
            from transformers import AutoProcessor, EdgeTamVideoModel
            d = self.models_dir / "EdgeTAM-hf"
            m = EdgeTamVideoModel.from_pretrained(d, dtype=self.dtype).to(self.device).eval()
            self._small["tracker"] = (AutoProcessor.from_pretrained(d), m)
        return self._small["tracker"]
