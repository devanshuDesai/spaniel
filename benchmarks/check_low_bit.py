"""The question pass in 8-bit and 4-bit: do the answers stay the same, and how much time does it save?

Part `answers`: frames of the clips of the hands-on trial, with the questions of each clip. The reference is the library in 32-bit.
Each other side is the packed pass, in 16-bit and with each plan of `vqengine.low_bit`. Two numbers count for a plan:

  - the share of changed answers. The rule is the 16-bit rule of `benchmarks.check_equal`: at most 0.5 percentage points above the 16-bit pass.
  - the share of right answers, for the times with a known answer.

The calibration for 4-bit uses one frame each minute of the test video. Eight of the 20 clips are cuts of the same video, so the test is not fully
independent of the calibration. A test with other video does not exist yet.

Part `time`: the compiled pass with the questions of load L4, from the pixels on the GPU to the probabilities on the CPU. The sides take
turns, so a slower moment of the GPU does not hit one side only.

Usage: python -m benchmarks.check_low_bit --out out.json --clips data/demo --calibration data/test_video.mp4 --part answers
"""
import argparse
import collections
import gc
import json
import time
from pathlib import Path

import torch

from benchmarks.check_equal import Difference
from benchmarks.eager import EagerModels
from evals.trial.ideas import IDEAS
from evals.trial.score import known, said
from vqengine.fixed_pass import FixedFramePass
from vqengine.low_bit import PLANS, Calibration, Hub, LowBitPass, Simulated, sites
from vqengine.questions import L4_ROWS, L8_ROWS, tokens
from vqengine.runtime import compiled, stats, step_begin
from vqengine.servers import small
from vqengine.source import FrameSource

OPTIONS = 10


def frames_of(video, every, count):
    """`count` small frames with their times, one each `every` seconds."""
    src = FrameSource(str(video), fps=f"1000/{round(1000 * every)}")
    try:
        return [(k * every, small(src.next())) for k in range(count)]
    finally:
        src.close()


def groups(rows, tok, budget):
    """The questions of a clip in parts that fit in one pass."""
    out, used = [[]], 0
    for name, row in rows:
        n = len(tokens(tok, [row])[0][0])
        if out[-1] and (len(out[-1]) == 8 or used + n > budget):
            out.append([])
            used = 0
        out[-1].append((name, row))
        used += n
    return out


def cases(a, tok):
    """The test: for each clip, the questions in parts, and the frames."""
    out = []
    for name, d in IDEAS.items():
        video = Path(a.clips) / f"{name}.mp4"
        if d["rows"] and video.exists():
            spans = {q: s for q, (_, s) in d["rows"].items()}
            frames = frames_of(video, a.every, max(1, int((d["seconds"] - 0.5) / a.every)))
            for part in groups([(q, r) for q, (r, _) in d["rows"].items()], tok, a.budget):
                out.append((name, part, spans, frames))
    return out


def reference(a, device, test):
    """The answers of the library in 32-bit. It leaves the memory afterwards, because the 4B model needs 17 GiB in 32-bit."""
    fp, out = EagerModels(a.models_dir, a.decision, device, torch.float32).framepass(), []
    for name, part, _, frames in test:
        fp.prepare([r for _, r in part], visual_tokens=144, row_len=64)
        out.append([fp.run(f) for _, f in frames])
        print("reference", name, len(frames), flush=True)
    return out


def side(a, fixed, fp, test):
    """The answers of one packed pass, without a compiler."""
    out = []
    for _, part, _, frames in test:
        fixed.load_rows(*tokens(fp.tok, [r for _, r in part]))
        out.append([fixed.answers(fixed(fp.pixels([f]))) for _, f in frames])
    return out


def judge(test, ref, got):
    """The difference to the reference, and the share of right answers. Each question counts the same, as in `evals.trial.score`.

    `changed` compares the best options, also "no" with "cannot tell". The engine compares "yes" with "no" only (`evals.trial.score.said`), so
    `engine_answers_changed` has the changes that a user sees. `right_to_wrong` and `wrong_to_right` count those with a known answer.
    """
    d, right, n = Difference(), collections.defaultdict(list), collections.Counter()
    for (name, part, spans, frames), A, B in zip(test, ref, got):
        for (t, _), x, y in zip(frames, A, B):
            d.add(x, y)
            for (q, row), (r, _), (p, _) in zip(part, x, y):
                good, old, new = known(row, spans[q], t), said(row, r.tolist()) or "cannot tell", said(row, p.tolist()) or "cannot tell"
                n["changed"] += old != new
                if good:
                    right[name, q].append(new in good[0])
                    n["known"] += 1
                    n["right_to_wrong"] += old in good[0] and new not in good[0]
                    n["wrong_to_right"] += old not in good[0] and new in good[0]
    share = [sum(v) / len(v) for v in right.values()]
    return {**d.result(), "engine_answers_changed": n["changed"], "answers_with_a_known_value": n["known"], "right_to_wrong": n["right_to_wrong"],
            "wrong_to_right": n["wrong_to_right"], "right_answers_percent": round(100 * sum(share) / len(share), 2) if share else None, "questions_with_known_answers": len(share)}


@torch.no_grad()
def worst_places(fixed, calibration, how, fp, top, kinds=("fp8", "fp4"), show=6):
    """For each format: the places with the largest error of one product alone, as a share of the size of its result."""
    from vqengine.low_bit import LowBitLinear
    seen, hooks = {}, []
    for kind, i, layers in sites(fixed):
        hooks.append(layers[0].register_forward_pre_hook(lambda m, x, key=(kind, i): seen.update({key: x[0].detach()})))
    fixed(fp.pixels([calibration[0]]))
    for h in hooks:
        h.remove()
    out = {}
    for form in kinds:
        e = {}
        for kind, i, layers in sites(fixed):
            x = seen[kind, i]
            want = torch.cat([m(x) for m in layers], dim=-1).float()
            e[f"{kind}_{i}"] = float((LowBitLinear(layers, form, top[kind, i], how)(x).float() - want).norm() / want.norm())
        by_kind = collections.defaultdict(list)
        for k, v in e.items():
            by_kind[k.rsplit("_", 1)[0]].append(v)
        out[form] = {"mean_by_kind": {k: round(sum(v) / len(v), 4) for k, v in by_kind.items()},
                     "largest": {k: round(v, 4) for k, v in sorted(e.items(), key=lambda kv: -kv[1])[:show]}}
    return out


def calibrate(fixed, fp, calibration):
    c = Calibration(fixed)
    for rows in (L4_ROWS, L8_ROWS):
        fixed.load_rows(*tokens(fp.tok, rows))
        for f in calibration:
            fixed(fp.pixels([f]))
    return c.close()


@torch.no_grad()
def answers(a, device, dtype, how, result, save):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(a.models_dir / a.decision)
    t = time.time()
    test, calibration = cases(a, tok), [f for _, f in frames_of(a.calibration, a.calibration_every, 24)]
    result["test"] = {"clips": len({c[0] for c in test}), "frames": sum(len(c[3]) for c in test), "read_s": round(time.time() - t, 1)}
    print(result["test"], flush=True)
    ref = reference(a, device, test)
    gc.collect()
    torch.cuda.empty_cache()
    fp = EagerModels(a.models_dir, a.decision, device, dtype).framepass()
    fp.prepare(L4_ROWS, visual_tokens=144, row_len=64)
    form = dict(budget=a.budget, max_rows=8, max_options=OPTIONS)
    fixed = FixedFramePass(fp, **form).eval()
    out = result["answers"] = {"16-bit": judge(test, ref, side(a, fixed, fp, test))}
    print("16-bit", out["16-bit"], flush=True)
    save()
    top = calibrate(fixed, fp, calibration)
    result["largest_inputs"] = {f"{k}_{i}": round(v, 2) for (k, i), v in sorted(top.items(), key=lambda kv: -kv[1])[:8]}
    result["error_of_one_product"] = worst_places(fixed, calibration, how, fp, top)
    save()
    for name in a.plans:
        low = LowBitPass(fp, PLANS[name], top, how, **form).eval()
        x = out[name] = judge(test, ref, side(a, low, fp, test))
        x["points_above_16_bit"] = round(x["changed_percent"] - out["16-bit"]["changed_percent"], 4)
        x["pass"] = x["points_above_16_bit"] <= 0.5
        print(name, x, flush=True)
        save()
        del low
        gc.collect()


@torch.no_grad()
def times(a, device, dtype, how, result, save):
    fp = EagerModels(a.models_dir, a.decision, device, dtype).framepass()
    fp.prepare(L4_ROWS, visual_tokens=144, row_len=64)
    calibration = [f for _, f in frames_of(a.calibration, a.calibration_every, 8)]
    form = dict(budget=a.time_budget, max_rows=8, max_options=OPTIONS)
    fixed = FixedFramePass(fp, **form).eval()
    top = calibrate(FixedFramePass(fp, budget=512, max_rows=8, max_options=OPTIONS).eval(), fp, calibration)
    passes = {"16-bit": fixed}
    for name in a.plans:
        passes[name] = LowBitPass(fp, PLANS[name], top, how, **form).eval()
    pixels = [fp.pixels([f]) for f in calibration]
    ms, first, ask = collections.defaultdict(list), {}, {}
    for name, f in passes.items():
        f.load_rows(*tokens(fp.tok, L4_ROWS))
        ask[name], t = compiled(a.mode, f), time.time()
        for k in range(8):
            step_begin(a.mode, device)
            f.answers(ask[name](pixels[k % len(pixels)]))
        first[name] = round(time.time() - t, 1)
        print(name, "compiled in", first[name], "s", flush=True)
    for k in range(a.runs):
        for name, f in passes.items():
            x = pixels[k % len(pixels)]
            if device.type == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            step_begin(a.mode, device)
            f.answers(ask[name](x))
            ms[name].append(1000 * (time.perf_counter() - t))
    result["time"] = {"budget": a.time_budget, "first_8_calls_s": first, "ms": {k: stats(v) for k, v in ms.items()}}
    print(json.dumps(result["time"], indent=1), flush=True)
    save()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--part", choices=["answers", "time"], required=True)
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--decision", default="Qwen3-VL-4B-Instruct")
    ap.add_argument("--clips", default="data/demo")
    ap.add_argument("--calibration", default="data/test_video.mp4")
    ap.add_argument("--calibration-every", type=float, default=60.0, help="seconds between two frames")
    ap.add_argument("--every", type=float, default=2.0, help="seconds between two frames of a clip")
    ap.add_argument("--budget", type=int, default=256)
    ap.add_argument("--time-budget", type=int, default=128)
    ap.add_argument("--plans", nargs="+", default=["fp8", "fp4", "fp4_text_fp8_vision", "fp4_mlp_fp8_rest"], choices=list(PLANS))
    ap.add_argument("--how", choices=["hub", "simulated"], default="hub")
    ap.add_argument("--variant", type=int, default=-1, help="the schedule of the 4-bit kernel")
    ap.add_argument("--runs", type=int, default=300)
    ap.add_argument("--mode", default="reduce-overhead")
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.float16 if device.type == "cuda" else torch.float32
    result = {"device": torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", "torch": torch.__version__, "decision": a.decision,
              "how": a.how, "part": a.part, "started": time.strftime("%Y-%m-%dT%H:%M:%S%z"), "complete": False}
    save = lambda: a.out.write_text(json.dumps(result, indent=1))
    how = Hub(a.variant) if a.how == "hub" else Simulated()
    (answers if a.part == "answers" else times)(a, device, dtype, how, result, save)
    result["complete"] = True
    save()
    print("COMPLETE", flush=True)


if __name__ == "__main__":
    main()
