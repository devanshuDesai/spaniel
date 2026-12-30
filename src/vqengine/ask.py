"""Late questions about a picture memory on disk (the command `vq ask`).

The process reads the store and changes nothing in it, so `vq watch` can write at the same time. It loads its own copy of the two models.
`vqengine.late_questions` answers the same questions in the gaps of a live run.
"""
import time
from pathlib import Path

import torch

from vqcore.search import Index, confirmed, late_question
from vqengine.encoder import Encoder
from vqengine.fixed_pass import FixedFramePass
from vqengine.images import stored_picture
from vqengine.library import FramePass
from vqengine.questions import readout, tokens, yes_no
from vqengine.servers import small

TOKENS = 64                            # the longest question, with the rest of the prompt after the picture


def fit_on(device):
    """The product of a block of vectors and the vector of a text, for `Index`."""
    def fit(vectors, text):
        return (torch.from_numpy(vectors).to(device).float() @ torch.from_numpy(text).to(device)).cpu().numpy()
    return fit


class Asker:
    """The two models, and the store of one stream."""

    def __init__(self, folder, stream, models_dir, decision, device="cpu", dtype=torch.bfloat16):
        self.folder, self.stream = Path(folder), stream
        self.index = Index(folder, stream, fit_on(device))
        self.encoder = Encoder(Path(models_dir) / "tipsv2-b14", "cpu")
        if decision is None:             # the caller gives a function for the check, for example from `served`
            return
        self.fp = FramePass(Path(models_dir) / decision, device, dtype)
        self.fp.prepare([yes_no("Is it day?")], visual_tokens=144, row_len=64)
        self.one = FixedFramePass(self.fp, budget=TOKENS, max_rows=1, max_options=3).eval()

    def read(self, t):
        return stored_picture(self.folder, self.stream, t)

    def checker(self, question):
        """The function that `late_question` needs: the probability of "yes" against "no" for stored pictures."""
        row = yes_no(question)
        self.one.load_rows(*tokens(self.fp.tok, [row]))

        @torch.no_grad()
        def check(times):
            out = []
            for t in times:
                picture = self.read(t)
                if picture is None:
                    out.append(None)
                    continue
                _, yes, p = readout(row, self.one.answers(self.one(self.fp.pixels([picture])))[0][0])
                out.append(None if yes is None else p if yes else 1 - p)
            return out
        return check

    def ask(self, question, phrase=None, t0=0, t1=10**15, check=None, second=None, **rules):
        """`second`: a function as `checker`, for a second model that must confirm each event. Returns the answer, the candidates of the index, and the times of the steps in ms."""
        a = time.perf_counter()
        text = self.encoder.text(phrase or question).numpy()
        b = time.perf_counter()
        candidates, times = self.index.best(text, t0, t1, rules.get("budget", 64))
        c = time.perf_counter()
        answer = late_question(times, candidates, check or self.checker(question), **rules)
        ms = {"text": b - a, "index": c - b, "model": time.perf_counter() - c}
        if second:
            d = time.perf_counter()
            answer = confirmed(answer, second(question))
            ms["second"] = time.perf_counter() - d
        return answer, candidates, {k: round(1000 * v, 1) for k, v in ms.items()}


def served(asker, server):
    """The check with a ready-made server (`vqengine.servers`) in place of our pass. The server gets the same small picture."""

    def checker(question):
        row = yes_no(question)

        def check(times):
            out = []
            for t in times:
                picture = asker.read(t)
                yes, no = (0, 0) if picture is None else server.ask(small(picture), [row])[0][:2]
                out.append(yes / (yes + no) if yes + no else None)
            return out
        return check
    return checker
