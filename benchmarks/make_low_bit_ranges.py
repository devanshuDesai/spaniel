"""Write the largest input value of each linear layer, which the 4-bit pass needs (`vqengine.low_bit`).

The file `src/vqengine/low_bit_ranges/<model>.json` is a part of the engine, so each start uses the same numbers. The numbers come from the
test video. Eight of the 20 clips of `benchmarks.check_low_bit` are cuts of the same video. The passes are the frame pass with the questions of L4 and L8, one late question, and the window pass with 4 frames.

Usage: python -m benchmarks.make_low_bit_ranges --video data/test_video.mp4 --decision Qwen3-VL-4B-Instruct
"""
import argparse
import json
import time
from pathlib import Path

import torch

from vqengine.low_bit import RANGES


@torch.no_grad()
def main(argv=None):
    from benchmarks.check_low_bit import frames_of
    from benchmarks.eager import EagerModels
    from vqengine.fixed_pass import FixedFramePass
    from vqengine.low_bit import Calibration
    from vqengine.questions import L4_ROWS, L8_ROWS, tokens, yes_no
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", required=True)
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--decision", default="Qwen3-VL-4B-Instruct")
    ap.add_argument("--every", type=float, default=60.0, help="seconds between two frames")
    ap.add_argument("--frames", type=int, default=12)
    a = ap.parse_args(argv)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t, form = time.time(), dict(budget=512, max_rows=8, max_options=16)
    fp = EagerModels(a.models_dir, a.decision, device, torch.float16 if device.type == "cuda" else torch.bfloat16).framepass()
    frames = [f for _, f in frames_of(a.video, a.every, a.frames)]
    fp.prepare(L4_ROWS, visual_tokens=144, row_len=64)
    one = FixedFramePass(fp, **form).eval()
    see = Calibration(one)                                    # the layers belong to the model, so this also sees the other passes
    for rows in (L4_ROWS, L8_ROWS, [yes_no("Is there a red car on the road?")]):
        one.load_rows(*tokens(fp.tok, rows))
        for f in frames:
            one(fp.pixels([f]))
        print(len(rows), "rows,", round(time.time() - t), "s", flush=True)
    fp.prepare(L4_ROWS, visual_tokens=144, row_len=64, n_images=4, video_gap_s=0.6)
    window = FixedFramePass(fp, **form).eval()
    for i in range(0, len(frames) - 3, 4):
        window(fp.pixels(frames[i:i + 4]))
    top = see.close()
    RANGES.mkdir(exist_ok=True)
    out = {"model": a.decision, "video": Path(a.video).name, "frames": a.frames, "top": {f"{k}_{i}": round(v, 4) for (k, i), v in top.items()}}
    (RANGES / f"{a.decision}.json").write_text(json.dumps(out, indent=0))
    print("COMPLETE", round(time.time() - t), "s", flush=True)


if __name__ == "__main__":
    main()
