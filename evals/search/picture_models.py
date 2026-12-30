"""The second models for the search tests. Each one gives the probability of "yes" for a list of pictures.

  Ours      the frame pass of the engine, with a model of the Qwen3-VL family
  OneJev    OneJev, with the prompt of Flide's format `onejev-slot-v2` (the answer is a letter, as in our pass)
  Served    a ready-made server, see `vqengine.servers`

All models get the same picture: a width of 512 gives 144 visual tokens, and 896 gives 448.
"""
from pathlib import Path

import torch
from PIL import Image

from vqengine.questions import yes_no
from vqengine.servers import STATE, Server

SIZES = {512: (512, 288, 144), 896: (896, 512, 448)}


class Ours:
    def __init__(self, a, dtype):
        from vqengine.ask import TOKENS
        from vqengine.fixed_pass import FixedFramePass
        from vqengine.library import FramePass
        self.fp = FramePass(a.model, a.device, dtype)
        self.fp.prepare([yes_no("Is it day?")], visual_tokens=SIZES[a.width][2], row_len=64)
        form = dict(budget=TOKENS, max_rows=1, max_options=3)
        if a.low_bit == "16":
            self.one = FixedFramePass(self.fp, **form).eval()
        else:
            from vqengine import low_bit
            how = low_bit.Hub() if str(a.device).startswith("cuda") else low_bit.Simulated()
            self.one = low_bit.LowBitPass(self.fp, low_bit.PLANS[a.low_bit], low_bit.read_ranges(Path(a.model).name), how, free=True, **form).eval()

    def __call__(self, question, pictures):
        from vqengine.questions import readout, tokens
        row = yes_no(question)
        self.one.load_rows(*tokens(self.fp.tok, [row]))
        for picture in pictures:
            _, yes, p = readout(row, self.one.answers(self.one(self.fp.pixels([picture])))[0][0])
            yield p if yes else 1 - p


class OneJev:
    SYSTEM = "Apply the question to the state. Choose exactly one of the listed options. Respond with only its uppercase letter, with no explanation or reasoning."

    def __init__(self, a, dtype):
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.processor = AutoProcessor.from_pretrained(a.model)
        self.model = AutoModelForImageTextToText.from_pretrained(a.model, dtype=dtype).to(a.device).eval()
        self.letters = [self.processor.tokenizer.encode(x, add_special_tokens=False)[0] for x in "AB"]

    def __call__(self, question, pictures):
        text = (f"\n{STATE}\n</state>\n\nQuestion: {question}\n\nOptions:\nA. yes: the statement is true / the answer is yes\n"
                "B. no: the statement is false / the answer is no\n\nAnswer with one letter: A, B.")
        messages = [{"role": "system", "content": self.SYSTEM},
                    {"role": "user", "content": [{"type": "text", "text": "<state>\n"}, {"type": "image"}, {"type": "text", "text": text}]}]
        prompt = self.processor.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        for picture in pictures:
            x = self.processor(text=[prompt], images=[picture], return_tensors="pt").to(self.model.device)
            logits = self.model(**x, use_cache=False, logits_to_keep=1).logits[0, -1, self.letters].float()
            yield logits.softmax(0)[0].item()


class Served:
    def __init__(self, a, _):
        self.server = Server(a.url, a.kind, str(a.model))

    def __call__(self, question, pictures):
        for picture in pictures:
            yes, no = self.server.ask(picture, [yes_no(question)])[0][:2]
            yield yes / (yes + no) if yes + no else 0.5


def by_model(asker, model):
    """The check with a model of this file, for example OneJev. It gets the same small picture as our pass."""
    def checker(question):
        @torch.no_grad()
        def check(times):
            pictures = [asker.read(t) for t in times]
            p = iter(model(question, [x.resize(SIZES[512][:2], Image.Resampling.BICUBIC) for x in pictures if x is not None]))
            return [None if x is None else next(p) for x in pictures]
        return check
    return checker
