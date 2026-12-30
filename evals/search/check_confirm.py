"""A second model checks the events of a late question: does it remove wrong events and keep true events?

This test takes each event of a result of `evals.search.check_search` and asks another decision model the same question, for the first and the last
picture of the event. An event stays if the mean of the two answers is at least 0.6 (`vqcore.search.stays`). The result files from before 2026-12-27 20:00 UTC
have the first rule: at least 0.6 on one of the two pictures.

Usage: python -m evals.search.check_confirm --result out/search_4b_gpu.json --kind onejev --model DIR --store DIR --out out/confirm_onejev.json
"""
import argparse
import json
import time
from pathlib import Path

import torch
from PIL import Image

from evals.search.check_search import STREAM
from evals.search.picture_models import SIZES, OneJev, Ours, Served
from vqcore.search import stays

LIMIT = 0.6


def summary(rows):
    controls = {r["question"] for r in rows if r["group"] == "controls"}
    left = {r["question"] for r in rows if r["group"] == "controls" and r["stays"]}
    count = lambda group: [sum(r["stays"] for r in rows if r["group"] == group), sum(r["group"] == group for r in rows)]
    true = {r["question"] for r in rows if r["group"] == "known"}
    return {"known_events_that_stay": count("known"), "other_events_that_stay": count("other"), "control_events_that_stay": count("controls"),
            "controls_with_an_event": {"before": len(controls), "after": len(left)},
            "questions_that_lost_all_known_events": sorted(true - {r["question"] for r in rows if r["group"] == "known" and r["stays"]})}


@torch.no_grad()
def main(argv=None):
    from vqcore.pictures import picture_path
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--result", type=Path, required=True)
    ap.add_argument("--kind", choices=["ours", "onejev", "chat", "openai", "images", "media"], default="onejev")
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--url")
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--width", type=int, choices=list(SIZES), default=512, help="the width of the picture for the second model. The engine uses 512")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--log", type=Path, help="the output of a run that stopped. The model does not see the pictures of its events again")
    ap.add_argument("--out", type=Path, required=True)
    ap.set_defaults(low_bit="16")                                               # `Ours` reads it
    a = ap.parse_args(argv)
    result, starts = json.loads(a.result.read_text()), json.loads((a.store / "starts.json").read_text())
    if "test_video" in starts:
        starts.setdefault("source_s", starts["test_video"])                      # the old name of this video in the result files of the wiki
    model = {"ours": Ours, "onejev": OneJev}.get(a.kind, Served)(a, torch.bfloat16)

    def picture(place):                # "highway 18" is second 18 of the clip `highway`
        clip, second = place.split()
        file = picture_path(a.store, STREAM, starts[clip] + 1000 * int(second))
        return Image.open(file).convert("RGB").resize(SIZES[a.width][:2], Image.Resampling.BICUBIC)

    old = [json.loads(x) for x in a.log.read_text().splitlines() if x.startswith("{") and x.endswith("}")] if a.log else []
    old = {(x["question"], *x["event"]): x["yes"] for x in old}
    rows, t = [], time.perf_counter()
    for group in ("controls", "true"):
        for r in result[group]:
            for first, last, p in r["events"]:
                yes = old.get((r["question"], first, last)) or [round(x, 3) for x in model(r["question"], [picture(x) for x in dict.fromkeys((first, last))])]
                kind = "controls" if group == "controls" else "other" if first in r["other"] else "known"
                rows.append({"question": r["question"], "group": kind, "event": [first, last], "first_model": p, "yes": yes, "stays": stays(yes, LIMIT)})
                print(json.dumps(rows[-1]), flush=True)
    found = {r["question"] for r in rows if r["group"] == "known" and r["stays"]}
    out = {"model": a.model.name, "found": [len(found), len(result["true"])], "of": a.result.name, "width": a.width, "limit": LIMIT, "seconds": round(time.perf_counter() - t, 1), **summary(rows), "events": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    print("RESULT", json.dumps({k: v for k, v in out.items() if k != "events"}))


if __name__ == "__main__":
    main()
