"""Measure three fixed-camera clips and run Spaniel's real answer filter on CPU.

These deliberately narrow pixel tests only work for the supplied cameras.
For open-ended questions use spaniel watch. No model weights are used here.
"""
import argparse
import base64
import json
import subprocess
from pathlib import Path

import numpy as np

from vqcore.answer_state import AnswerState

MEDIA = Path(__file__).resolve().parents[1] / "docs" / "media"
QUESTIONS = {
    "warehouse": "How many workers are visible?",
    "parking": "Is a red car in view?",
    "conveyor": "Is there a pineapple on the belt?",
}


# Each entry has a question, its CLI flag and (for choices) the allowed answers.
PRESETS = {
    "warehouse": [
        (QUESTIONS["warehouse"], "--count", []),
        ("What color are their vests?", "--choice", ["orange", "yellow", "no vest", "cannot tell"]),
        ("Are both workers right of the tape?", "-q", []),
    ],
    "parking": [
        (QUESTIONS["parking"], "-q", []),
        ("Where is the red car in the frame?", "--choice", ["top", "middle", "bottom", "no car"]),
    ],
    "conveyor": [
        (QUESTIONS["conveyor"], "-q", []),
        ("Has the pineapple reached the left half?", "-q", []),
    ],
}


def measurements(scene, image, regions):
    """One set of raw votes. Calibration and spatial thresholds refer to this camera only."""
    if scene == "warehouse":
        red, green, blue = image.astype(np.int16).transpose(2, 0, 1)
        orange = (red > 170) & (red - green > 68) & (green - blue > 10)
        color = "orange" if orange.sum() > 140 else "no vest"
        # Estimate the shoe position from helmet height in this fixed perspective.
        # The diagonal tape runs roughly from (100,270) to (245,125).
        right = len(regions) == 2 and all((x + X) / 2 + 2.3 * y + 53 > 370 for x, y, X, _ in regions)
        return len(regions), color, right
    if scene == "parking":
        if not regions:
            return False, "no car"
        _, top, _, bottom = regions[0]
        return True, ("top", "middle", "bottom")[(top + bottom) // 180]
    return bool(regions), bool(regions and regions[0][0] < 240)


def boxes(scene, image):
    """Pixel bounds at 480 × 270. Ignore compression noise and isolated reflections."""
    red, green, blue = image.astype(np.int16).transpose(2, 0, 1)
    if scene == "warehouse":
        mask = (red > 170) & (green > 138) & (green - blue > 64) & (red - green < 62)
        # Separate the helmets by gaps between columns of yellow pixels.
        xs = np.flatnonzero(mask.sum(axis=0) >= 4)
        groups = np.split(xs, np.flatnonzero(np.diff(xs) > 5) + 1)
    elif scene == "parking":
        mask = (red - green > 53) & (red - blue > 35)
        groups = [np.flatnonzero(mask.sum(axis=0) > 3)]
    else:
        # Only the crown of the pineapple reaches the top portion of this camera view.
        mask = (blue[:106] < 105) & (green[:106] < 133)
        groups = [np.flatnonzero(mask.sum(axis=0) > 4)]
    bounds = []
    for group in groups:
        if not len(group):
            continue
        left, right = int(group[0]), int(group[-1])
        block = mask[:, left:right + 1]
        ys = np.where(block.sum(axis=1) >= 3)[0]
        if not len(ys):
            continue
        if block[ys].sum() >= (60 if scene == "warehouse" else 350):
            bounds.append([left, int(ys.min()), right, int(ys.max())])
    return bounds


def samples(scene):
    """Decode in the same five samples per second cadence as the default CLI."""
    args = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(MEDIA / f"{scene}.mp4"),
            "-vf", "fps=5,scale=480:270", "-pix_fmt", "rgb24", "-f", "rawvideo", "-"]
    with subprocess.Popen(args, stdout=subprocess.PIPE) as reader:
        while data := reader.stdout.read(480 * 270 * 3):
            if len(data) != 480 * 270 * 3:
                raise RuntimeError("Incomplete frame from ffmpeg")
            image = np.frombuffer(data, np.uint8).reshape(270, 480, 3)
            regions = boxes(scene, image)
            yield regions, measurements(scene, image, regions)
        if reader.wait():
            raise RuntimeError("ffmpeg could not decode the demo clip")


def replay(scene):
    types = {"--count": "count", "--choice": "choice", "-q": "yes_no"}
    states = [AnswerState(types[flag]) for _, flag, _ in PRESETS[scene]]
    for frame, (regions, votes) in enumerate(samples(scene)):
        answers = []
        for state, vote in zip(states, votes, strict=True):
            state.update(frame * 200, vote)
            value = state.stable
            if isinstance(value, bool):
                value = "yes" if value else "no"
            answers.append(None if value is None else str(value))
        yield {"ms": frame * 200, "answer": answers[0], "other": answers[1:], "regions": regions}


def export(folder):
    """Keep the checkout playable over file:// and optionally bundle a portable viewer."""
    data = {s: {"question": q, "presets": PRESETS[s], "frames": list(replay(s))} for s, q in QUESTIONS.items()}
    script = "const samples = " + json.dumps(data, indent=2) + ";\n"
    path = Path(__file__).parent
    (path / "samples.js").write_text(script)
    if folder is None:
        return
    html = (path / "replay.html").read_text().replace('<script src="samples.js"></script>', f"<script>{script}</script>")
    for file, mime in [("Inter.woff", "font/woff"), ("spaniel.png", "image/png"), *((name + ".mp4", "video/mp4") for name in QUESTIONS)]:
        encoded = base64.b64encode((MEDIA / file).read_bytes()).decode()
        html = html.replace("../docs/media/" + file, f"data:{mime};base64,{encoded}")
    # Keep the optional onboard review accessible from a single-file download.
    onboard = base64.b64encode((path / "start.html").read_bytes()).decode()
    html = html.replace('href="start.html"', 'id="onboard" href="start.html"')
    html = html.replace("</html>", f"""<script>
const page = Uint8Array.from(atob('{onboard}'), c => c.charCodeAt(0));
document.getElementById('onboard').href = URL.createObjectURL(new Blob([page], {{type:'text/html'}}));
</script></html>""")
    html = html.replace("</html>", "<!--\n" + (MEDIA / "OFL.txt").read_text() + "\n--></html>")
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "spaniel-replay.html").write_text(html)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("scene", choices=[*QUESTIONS, "all"])
    parser.add_argument("--output", choices=("json", "int", "binary"), default="json", help="replay the first question as JSON or one number per change")
    parser.add_argument("--samples", action="store_true", help="include every sample and pixel regions")
    parser.add_argument("--refresh", action="store_true", help="refresh samples.js for all three feeds")
    parser.add_argument("--bundle", type=Path, metavar="FOLDER", help="refresh and export a self-contained offline HTML file")
    args = parser.parse_args()
    if args.output != "json":
        expected = "int" if args.scene == "warehouse" else "binary"
        if args.scene == "all" or args.output != expected or args.samples or args.refresh or args.bundle:
            parser.error("use warehouse --output=int, or parking/conveyor --output=binary, without export options")
    if args.refresh or args.bundle:
        if args.scene != "all":
            parser.error("select all when rebuilding the viewer")
        return export(args.bundle)
    for scene in QUESTIONS if args.scene == "all" else [args.scene]:
        last = None
        for result in replay(scene):
            if args.samples or result["answer"] != last:
                if args.output == "json":
                    event = result if args.samples else {"ms": result["ms"], "answer": result["answer"]}
                    print(json.dumps({"scene": scene, "question": QUESTIONS[scene], **event}), flush=True)
                elif result["answer"] is not None:
                    print(int(result["answer"] == "yes") if args.output == "binary" else result["answer"], flush=True)
            last = result["answer"]


if __name__ == "__main__":
    main()
