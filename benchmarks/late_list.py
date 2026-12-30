"""A fixed list of late questions with known answers, for a live run (`benchmarks.live_load`), and their grades.

The questions come from `evals.search.questions` or `evals.search.questions_new`, on a picture memory that
`evals.search.check_search --part build` made. The live video and this memory are different streams, so the known answers stay correct.
"""
import importlib
import itertools
import json

import numpy as np

from evals.search.check_search import STREAM, grade
from evals.search.text_questions import THEN, accepted
from vqcore.backfill import total
from vqengine.late_jobs import FILL
from vqengine.late_questions import SECOND_TIMEOUT_S, LateQuestions
from vqengine.runtime import now_ms
from vqengine.servers import Server


class LateList(LateQuestions):
    def __init__(self, a, engine, scheduler, cores=None):
        server = Server(a.second_url, a.second_kind, a.second_model, timeout=SECOND_TIMEOUT_S) if a.second_url else None
        super().__init__(engine, scheduler, a.late_store, STREAM, server, bool(a.backfill), cores)
        self.starts, self.backfill, self.fill = json.loads((a.late_store / "starts.json").read_text()), a.backfill, None
        q = importlib.import_module(a.late_questions)
        self.list = [("true", x) for x in q.TRUE] + [("controls", x) for x in q.FALSE]
        self.cycle, self.asked = itertools.cycle(self.list), []

    def start(self):
        super().start()
        if self.filler:                                       # one backfill of the full memory. It lasts to the end of the run, or shorter
            self.fill = self.filler.ask(self.backfill, 0, 10**15)

    def next_question(self):
        group, q = next(self.cycle)
        self.asked.append((group, q, self.desk.ask(q[1], q[0], then=THEN.get(q[1], (None,))[0])))

    def place(self, t):
        """"busstop 20.0": the video of a stored picture, and the second in it."""
        name, start = max(((k, v) for k, v in self.starts.items() if v <= t), key=lambda x: x[1])
        return f"{name} {(t - start) / 1000:.1f}"

    def result(self):
        """The grade of each question, and the time from the question to the answer. Only the first turn of the list has a grade in the counts."""
        rows = []
        for group, q, t in self.asked:
            base = {"question": q[1], "group": group, "ms": None if t.ended is None else round(t.ended - t.asked, 1), "steps_ms": {k: round(v, 1) for k, v in t.ms.items()},
                    "looks": t.looks, "second_errors": t.second_errors, "error": t.error} | ({"then": t.then, "texts": [x | {"right": accepted(x["text"], THEN[q[1]][1])} for x in t.texts]} if t.then else {})
            rows.append(base | (grade(q, t.answer, t.candidates, self.starts, 40) if t.answer is not None else {"right": False}))
        turn = [r for r in rows[:len(self.list)] if r["error"] is None]
        of = lambda group: [r for r in turn if r["group"] == group]
        ms = [r["ms"] for r in rows if r["error"] is None]
        texts = [x for r in turn for x in r.get("texts", [])]
        fill = {}
        if f := self.fill:
            seconds = ((f.ended or now_ms()) - f.asked) / 1000
            fill = {"backfill": {"question": f.question, "pictures": len(f.times), "answered": len(f.values), "seconds": round(seconds, 1), "each_second": round(len(f.values) / seconds, 1), "error": f.error, "second_errors": f.second_errors,
                                 "result": None if f.found is None else total(f.found), "events": None if f.found is None else [[self.place(s.first), self.place(s.last)] for s in f.found if s.value],
                                 "second_model": [[self.place(t), p if p is None else round(p, 3)] for t, p in f.checked], "missed": self.s.counts[FILL].missed if FILL in self.s.counts else 0}}
        return fill | {"asked": len(rows), "texts_right": [sum(x["right"] for x in texts), len(texts)], "errors": [[r["question"], r["error"]] for r in rows if r["error"]], "second_errors": sum(r["second_errors"] for r in rows),
                "found": [sum(r["right"] for r in of("true")), len(of("true"))], "false_yes_on_controls": [sum(not r["right"] for r in of("controls")), len(of("controls"))],
                "other_events": sum(len(r.get("other", [])) for r in of("true")), "ms": {"n": len(ms), "p50": round(float(np.median(ms)), 1), "max": max(ms)} if ms else None, "questions": rows}
