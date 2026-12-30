"""Backfill on the known events: the model answers a question on each stored picture of a video, and the count and the duration are compared with the known times.

One range is the full video of a known event. The known times are from `evals.search.questions` or `evals.search.questions_new`. An event of less than 4 seconds can be in one picture only, so
it has its own line in the result.

Usage: python -m evals.search.check_backfill --store DIR --questions evals.search.questions_new --out out/backfill_new.json
"""
import argparse
import importlib
import json
import time
from pathlib import Path

import numpy as np
import torch

from evals.search.check_search import STREAM
from vqcore.backfill import spans, total

SHORT_S = 4.0


def rows_of(questions, starts, times, skip=()):
    """(question, source, start, times of its pictures, known times in ms from the start)"""
    order = sorted(starts.values()) + [10**15]
    for _, question, known in questions.TRUE:
        for source in dict.fromkeys(s for s, _, _ in known):
            if source in skip:
                continue
            a = starts[source]
            b = order[order.index(a) + 1]
            yield question, source, a, times[(times >= a) & (times < b)], [(1000 * x, 1000 * y) for s, x, y in known if s == source]


def summary(rows):
    out = {}
    for name, part in (("4_s_or_longer", [r for r in rows if r["shortest_s"] >= SHORT_S]), ("shorter", [r for r in rows if r["shortest_s"] < SHORT_S])):
        off = [abs(r["total_s"] - r["true_total_s"]) for r in part]
        out[name] = {"ranges": len(part), "count_right": sum(r["count"] == r["true_count"] for r in part), "duration_error_s_median": round(float(np.median(off)), 1) if off else None,
                     "duration_error_more_than_1_s_above_the_stated_one": sum(x > r["error_s"] + 1 for x, r in zip(off, part)), "true_total_s": round(sum(r["true_total_s"] for r in part), 1), "total_s": round(sum(r["total_s"] for r in part), 1)}
    return out


def main(argv=None):
    from vqcore.vectors import VectorFiles
    from vqengine.ask import Asker
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--store", type=Path, required=True)
    ap.add_argument("--questions", default="evals.search.questions_new")
    ap.add_argument("--skip", nargs="*", default=[], help="videos that take too long on a CPU, for example test_video")
    ap.add_argument("--models-dir", type=Path, default=Path("models"))
    ap.add_argument("--decision", default="Qwen3-VL-4B-Instruct")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args(argv)
    cuda = a.device.startswith("cuda")
    asker = Asker(a.store, STREAM, a.models_dir, a.decision, a.device, torch.float16 if cuda else torch.bfloat16)
    times = np.sort(np.concatenate([x["t"] for x in VectorFiles(a.store / "vectors").read(STREAM, 0, 10**15)]))
    starts, rows, looks, t = json.loads((a.store / "starts.json").read_text()), [], 0, time.perf_counter()
    for question, source, start, at, known in rows_of(importlib.import_module(a.questions), starts, times, a.skip):
        p = asker.checker(question)(at.tolist())
        looks += len(at)
        found = spans(at, [None if x is None else x >= 0.5 for x in p])
        got = total(found)
        rows.append({"question": question, "source": source, "count": got["count"], "true_count": len(known), "total_s": got["total_ms"] / 1000, "error_s": got["error_ms"] / 1000,
                     "true_total_s": round(sum(y - x for x, y in known) / 1000, 1), "shortest_s": round(min(y - x for x, y in known) / 1000, 1),
                     "events": [[(s.t_on - start) / 1000, (s.t_off - start) / 1000] for s in found if s.value], "known": [[x / 1000, y / 1000] for x, y in known], "p": [None if x is None else round(x, 3) for x in p]})
        print(json.dumps({k: v for k, v in rows[-1].items() if k != "p"}), flush=True)
    result = {"decision": a.decision, "device": torch.cuda.get_device_name() if cuda else "CPU", "questions": a.questions, "skip": a.skip, "pictures": looks, "ms_each": round(1000 * (time.perf_counter() - t) / looks, 1), **summary(rows), "rows": rows}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(result, indent=1))
    print("RESULT", json.dumps({k: v for k, v in result.items() if k != "rows"}))


if __name__ == "__main__":
    main()
