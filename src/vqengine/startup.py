"""The checks of the decision model at startup: the prompt, the shapes, and equal answers for stored frames.

  1. The visual tokens of a test frame have the configured count.
  2. Each option label is one token at the answer position.
  3. The prefix is the same for each row, and `vqengine.questions` gives the same tokens as the chat template of the model.
  4. Padding: empty places in the token budget do not move an answer (limit 0.02).
  5. Batch invariance: the other rows do not move a probability by more than 0.02. When two options are almost equal, a much
     smaller difference can change the answer. This is no error, because such an answer has no clear value, and the result has the
     number of changed answers.
  6. Image step: the GPU makes each stored image again, with a difference of one 8-bit step at most.
  7. Equivalence: 16 stored frames give the stored 32-bit answers. The largest difference is 0.10, and each answer is the same.

`--build` makes the file with the stored frames from a video. It selects frames on which the best option of each question
leads by more than 0.20 in 32-bit, so 16-bit rounding alone cannot change an answer. The file holds images of the video, so
it is not in the repository.

Usage: python -m vqengine.startup --build --video data/test_video.mp4 --stored data/startup_frames.npz
       python -m vqengine.startup --stored data/startup_frames.npz --out out/startup.json
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from vqengine.fixed_pass import FixedFramePass
from vqengine.images import Resize
from vqengine.library import FramePass
from vqengine.models import DECISION
from vqengine.questions import L4_ROWS, L8_ROWS, LETTERS, TAIL, TOKEN_SIZES, tokens
from vqengine.runtime import compiled, step_begin
from vqengine.source import FrameSource

TOKENS, STORED, LEAD = 144, 16, 0.20
LIMIT_ROWS, LIMIT_STORED = 0.02, 0.10


class StartupError(RuntimeError):
    pass


def check_tokens(fp, rows):
    """Checks 1 to 3. `prepare` counts the visual tokens and compares the prefix of the rows, and it raises an error."""
    try:
        plan = fp.prepare(rows, visual_tokens=TOKENS, row_len=64)
    except (AssertionError, RuntimeError) as e:
        raise StartupError(f"visual tokens or prefix: {e}") from e
    for label in LETTERS[:16]:
        text = "Answer:" + TAIL
        if fp.tok.encode(text + label, add_special_tokens=False) != fp.tok.encode(text, add_special_tokens=False) + fp.tok.encode(label, add_special_tokens=False) \
                or len(fp.tok.encode(label, add_special_tokens=False)) != 1:
            raise StartupError(f"the option label {label} is not one token at the answer position")
    ids, options = tokens(fp.tok, rows)
    for i, (mine, n) in enumerate(zip(ids, plan["lengths"])):
        if mine != plan["ids"][i, :n].tolist():
            raise StartupError(f"the tokens of row {i} are not the tokens of the chat template")
        if options[i] != plan["option_ids"][i].tolist():
            raise StartupError(f"the option tokens of row {i} differ")
    return {"visual_tokens": plan["n_visual"], "prefix_tokens": plan["cut"], "row_tokens": plan["lengths"]}


def furthest(A, B):
    """The largest probability difference, and the number of changed answers, for two lists of (probabilities, share)."""
    if not all(torch.isfinite(x[0]).all() for x in (*A, *B)):
        raise StartupError("a probability is not a finite number")            # a comparison with such a value is always false
    d = [float((a[0] - b[0]).abs().max()) for a, b in zip(A, B)]
    return max(d), sum(int(a[0].argmax() != b[0].argmax()) for a, b in zip(A, B))


class Checks:
    """`passes` maps a token budget to (fixed pass, compiled pass). The checks use the same compiled code as the engine."""

    def __init__(self, mode, fp, passes):
        self.mode, self.fp, self.passes = mode, fp, passes

    def ask(self, budget, rows, image):
        fixed, run = self.passes[budget]
        fixed.load_rows(*tokens(self.fp.tok, rows))
        step_begin(self.mode, self.fp.device)
        with torch.no_grad():
            p, share = run(self.fp.pixels([image]))
        return fixed.answers((p, share))

    def padding(self, image, rows=L4_ROWS):
        """The same rows in each budget. The smallest budget has the fewest empty places."""
        fit = [b for b in sorted(self.passes) if b >= sum(len(i) for i in tokens(self.fp.tok, rows)[0])]
        ref = self.ask(fit[0], rows, image)
        worst = max((furthest(ref, self.ask(b, rows, image))[0] for b in fit[1:]), default=0.0)
        if worst > LIMIT_ROWS:
            raise StartupError(f"empty places in the budget moved an answer by {worst:.4f}")
        return {"budgets": fit, "largest_difference": round(worst, 5)}

    def other_rows(self, images, rows=L8_ROWS):
        """Batch invariance: each row alone, and the rows in the opposite order, against all rows together."""
        budget = next(b for b in sorted(self.passes) if b >= sum(len(i) for i in tokens(self.fp.tok, rows)[0]))
        worst, changed = 0.0, 0
        for image in images:
            ref = self.ask(budget, rows, image)
            alone = [self.ask(budget, [r], image)[0] for r in rows]
            turned = self.ask(budget, rows[::-1], image)[::-1]
            for other in (alone, turned):
                d, c = furthest(ref, other)
                worst, changed = max(worst, d), changed + c
        if worst > LIMIT_ROWS:
            raise StartupError(f"the other rows moved an answer by {worst:.4f}")
        return {"frames": len(images), "rows": len(rows), "budget": budget, "answers": 2 * len(images) * len(rows), "largest_difference": round(worst, 5),
                "limit": LIMIT_ROWS, "changed": changed}

    def stored(self, small, p32, rows):
        budget = next(b for b in sorted(self.passes) if b >= sum(len(i) for i in tokens(self.fp.tok, rows)[0]))
        worst, changed = 0.0, 0
        for image, ref in zip(small, p32):
            got = self.ask(budget, rows, Image.fromarray(image))
            d, c = furthest([(torch.from_numpy(r[:len(g[0])]), None) for r, g in zip(ref, got)], [(g[0].float().cpu(), None) for g in got])
            worst, changed = max(worst, d), changed + c
        if worst > LIMIT_STORED or changed:
            raise StartupError(f"the stored frames: {changed} answers changed, and the largest difference is {worst:.4f}")
        return {"frames": len(small), "rows": len(rows), "largest_difference": round(worst, 5), "changed": changed}


def check_image_step(full, small, device):
    h, w = small.shape[1:3]
    resize, worst, share = Resize(full.shape[1:3], (h, w), device), 0, 0.0
    for f, s in zip(full, small):
        x = resize(torch.from_numpy(f).to(device).permute(2, 0, 1).float()).permute(1, 2, 0).to(torch.int16).cpu()
        d = (x - torch.from_numpy(s).to(torch.int16)).abs()
        worst, share = max(worst, int(d.max())), share + float((d > 0).float().mean()) / len(full)
    if worst > 1:
        raise StartupError(f"the image step differs by {worst} steps of 8 bits")
    return {"frames": len(full), "largest_difference_in_8_bit_steps": worst, "share_of_values_that_differ": round(share, 5)}


def build(a, device):
    """Look at one frame each 10 seconds, and keep the first 16 on which each question has a clear answer."""
    fp = FramePass(a.models_dir / a.decision, device, torch.float32)
    fp.prepare(L4_ROWS, visual_tokens=TOKENS, row_len=64)
    source = FrameSource(a.video, fps="1/10")
    full, small, answers, seen = [], [], [], 0
    while len(small) < STORED:
        frame = source.next()
        seen += 1
        if seen > 2000:
            raise RuntimeError(f"the video has {len(small)} clear frames only")
        image = frame.resize(TOKEN_SIZES[TOKENS], Image.BILINEAR)
        got = [p.float().cpu() for p, _ in fp.run([image])]
        top = [p.topk(2).values for p in got]
        if min(float(t[0] - t[1]) for t in top) > LEAD:
            small.append(np.asarray(image))
            answers.append(np.stack([np.pad(p.numpy(), (0, 16 - len(p))) for p in got]))
            if len(full) < 2:
                full.append(np.asarray(frame))
    source.close()
    a.stored.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(a.stored, small=np.stack(small), full=np.stack(full), p32=np.stack(answers), model=a.decision)
    print(f"BUILT {a.stored}: {len(small)} of {seen} frames, {a.stored.stat().st_size / 2**20:.1f} MiB", flush=True)


def run(decision, mode, fp, passes, stored):
    """All checks. Raises StartupError at the first one that fails."""
    t = time.perf_counter()
    model = str(stored["model"]) if "model" in stored else "Qwen3-VL-2B-Instruct"          # the first files have no name
    if model != decision:
        raise StartupError(f"the stored answers are from {model}. Make them again with --build")
    c = Checks(mode, fp, passes)
    out = {"tokens": check_tokens(fp, L8_ROWS)}
    images = [Image.fromarray(x) for x in stored["small"]]
    out["padding"] = c.padding(images[0])
    out["other_rows"] = c.other_rows(images[:4])
    out["image_step"] = check_image_step(stored["full"], stored["small"][:len(stored["full"])], fp.device)
    out["stored_frames"] = c.stored(stored["small"], stored["p32"], L4_ROWS)
    out["seconds"] = round(time.perf_counter() - t, 2)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--stored", default="data/startup_frames.npz", type=Path)
    ap.add_argument("--build", action="store_true")
    ap.add_argument("--video")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--models-dir", default="models", type=Path)
    ap.add_argument("--decision", default=DECISION, help="the folder of the decision model in the models directory")
    ap.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--budgets", default="128,256,512")
    ap.add_argument("--mode", default="reduce-overhead")
    a = ap.parse_args(argv)
    device = torch.device(a.device)
    if a.build:
        return build(a, device)
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    stored = np.load(a.stored)
    fp = FramePass(a.models_dir / a.decision, device, dtype)
    passes = {}
    for b in (int(x) for x in a.budgets.split(",")):
        fp.prepare(L4_ROWS[:1], visual_tokens=TOKENS, row_len=64)
        f = FixedFramePass(fp, budget=b, max_rows=8, max_options=16).eval()
        passes[b] = (f, compiled(a.mode, f))
    t = time.perf_counter()
    for _ in range(4):                                        # compile and record before the clock starts
        for b in passes:
            Checks(a.mode, fp, passes).ask(b, L4_ROWS[:1], Image.fromarray(stored["small"][0]))
    out = {"device": str(device), "dtype": str(dtype), "mode": a.mode, "warm_s": round(time.perf_counter() - t, 1), **run(a.decision, a.mode, fp, passes, stored)}
    print("STARTUP", json.dumps(out), flush=True)
    if a.out:
        a.out.parent.mkdir(parents=True, exist_ok=True)
        a.out.write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
