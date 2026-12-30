"""A long history of real camera video for the test of late questions: MEVA, public surveillance video (CC BY 4.0, https://mevadata.org).

It selects clips of 5 minutes at random from all color cameras, and it stores one picture each 2 seconds with its vector, as the live run does.
Each clip becomes one file, so a second start goes on where the first one stopped. The video itself does not stay on the disk.

Usage: python -m evals.search.get_history --models-dir models --out data/history --clips 288      (288 clips = 24 hours)
"""
import argparse
import json
import queue
import random
import re
import subprocess
import threading
import urllib.parse
from pathlib import Path

import numpy as np
import torch

URL = "https://mevadata-public-01.s3.amazonaws.com/"
SIZE, PICTURES = (1080, 1920), 150


def curl(*arguments):
    return ["curl", "-sSf", "--retry", "4", *arguments]


def clips(folder):
    """All clips: [name, bytes]. The list stays on the disk."""
    path = folder / "clips.json"
    if not path.exists():
        rows, token = [], None
        while True:
            url = URL + "?list-type=2&prefix=drops-123-r13/&max-keys=1000" + ("&continuation-token=" + urllib.parse.quote(token, safe="") if token else "")
            text = subprocess.run(curl("-m", "60", url), capture_output=True, text=True, check=True).stdout
            rows += [[k, int(s)] for k, s in re.findall(r"<Key>([^<]+\.avi)</Key>.*?<Size>(\d+)</Size>", text)]
            if not (more := re.search(r"<NextContinuationToken>([^<]+)<", text)):
                break
            token = more[1]
        path.write_text(json.dumps(rows))
    return json.loads(path.read_text())


def seconds(name):
    a, b = (x.split("-") for x in name.split("/")[-1].split(".")[1:3])
    return sum((int(y) - int(x)) * k for x, y, k in zip(a, b, (3600, 60, 1)))


def select(rows, n, seed=0):
    """Clips of the full 5 minutes. A color clip has far more than 20 MB, and a clip of an infrared camera 2 or 3 MB."""
    return random.Random(seed).sample(sorted(k for k, size in rows if seconds(k) == 300 and size > 20_000_000), n)


def frames(name):
    """One frame each 2 seconds. The decoder reads the key frames only, because all others cost much more time."""
    get = subprocess.Popen(curl("-m", "900", URL + name), stdout=subprocess.PIPE)
    cut = subprocess.Popen(["ffmpeg", "-v", "error", "-skip_frame", "nokey", "-i", "-", "-vf", f"fps=0.5:round=up,scale={SIZE[1]}:{SIZE[0]},format=rgb24", "-f", "rawvideo", "-"],
                           stdin=get.stdout, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    get.stdout.close()
    n, out = SIZE[0] * SIZE[1] * 3, []
    while len(b := cut.stdout.read(n)) == n and len(out) < PICTURES:
        out.append(np.frombuffer(b, np.uint8).reshape(*SIZE, 3))
    cut.stdout.close()
    cut.wait()
    if get.wait() not in (0, 23, 56) or len(out) < 100:
        raise RuntimeError(f"{len(out)} pictures from {name}")
    return out


def main():
    from vqengine.encoder import Encoder
    from vqengine.picture_writer import encode
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--models-dir", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--clips", type=int, default=288)
    ap.add_argument("--device", default="cpu")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    names = select(clips(a.out), a.clips)
    (a.out / "selected.json").write_text(json.dumps(names, indent=0))
    todo = [(i, k) for i, k in enumerate(names) if not (a.out / f"{i:04d}.npz").exists()]
    encoder, ready = Encoder(a.models_dir / "tipsv2-b14", a.device, torch.float16 if a.device.startswith("cuda") else torch.bfloat16), queue.Queue(1)

    def read():
        for i, k in todo:
            try:
                ready.put((i, k, frames(k)))
            except RuntimeError as e:
                print("NO", i, e, flush=True)
        ready.put(None)
    threading.Thread(target=read, daemon=True).start()
    while (item := ready.get()) is not None:
        i, k, pictures = item
        v = np.stack([encoder.picture(torch.from_numpy(p.copy())).numpy().astype(np.float16) for p in pictures])
        jpegs = [encode(p) for p in pictures]
        part = a.out / f"{i:04d}.part"
        with open(part, "wb") as f:
            np.savez(f, v=v, bytes=np.frombuffer(b"".join(jpegs), np.uint8), ends=np.cumsum([len(j) for j in jpegs]))
        part.rename(a.out / f"{i:04d}.npz")
        print(i, len(pictures), k.split("/")[-1], flush=True)


if __name__ == "__main__":
    main()
