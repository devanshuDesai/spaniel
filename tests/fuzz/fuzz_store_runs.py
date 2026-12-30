"""Random sequences for recorder -> interval store, with the sequences that
`tests/fuzz/fuzz_store_deletion.py` does not make. One line is added: api tells the store the start of each run.

Added:
  - two questions, and a burst of deletions with ranges that overlap;
  - a deletion range that ends in the future (option `future`);
  - a restart of `engine`: the revisions that api did not get are lost. api then closes the open rows
    (`interrupt_open`) and tells the store the end of the run (`run_ended`), with the time of the last record
    that it got from that run;
  - a change of run with no fault.

api gives the store each interval revision that it gets, in sequence. A deletion marks the store at once.

The model: an interval is removed when its run is covered (it started at or before the deletion) and its extent
overlaps the range. Its end is its closing revision if api got it, else the end of its run.

Usage: python tests/fuzz/fuzz_store_runs.py 0 300 [future]      (no output = no finding)
"""
import collections
import itertools
import random
import sys
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from vqcore.intervals import IntervalRevision, IntervalStore  # noqa: E402
from vqcore.journal import Journal  # noqa: E402
from vqcore.recorder import QuestionSpec, StreamRecorder  # noqa: E402

H = 3_600_000
QS = ("person", "door")


def ids(prefix="id"):
    c = itertools.count(1)
    return lambda: f"{prefix}{next(c)}"


class Sim:
    def __init__(self, seed, future=False, restarts=True, coverage=True):
        self.rng = random.Random(seed)
        self.future, self.restarts = future, restarts
        self.coverage = coverage              # False: the model ignores the rule "only a covered run", to find other causes
        self.T0 = 1_700_000_000_000 - 1_700_000_000_000 % H + 60_000
        self.store = IntervalStore()
        self.queue = collections.deque()      # records on the way to api: (execution, record)
        self.got = {}                         # interval id -> [question, value, t_on, t_off, execution], as api got it
        self.last_t = {}                      # execution -> the time of the last record that api got
        self.run_host = {}                    # execution -> host time of its start
        self.ended = {}                       # execution -> the end that api told the store
        self.deletions = []                   # (t_from, t_to, host)
        self.todo = []                        # deletions on the way to engine
        self.engine = 0
        self.t = self.T0
        self.val = {"person": True, "door": False}
        self.ops = []
        self.api_run = None
        self._new_engine()
        self._start()

    def _new_engine(self):
        self.engine += 1
        self.j = Journal("cam", ids(f"e{self.engine}-"))
        orig, orig_group = self.j.append, self.j.append_group

        def append(record, mono):
            self.queue.append((record["execution_id"], record))
            return orig(record, mono)

        def append_group(records, mono):
            for r in records:
                self.queue.append((r["execution_id"], r))
            return orig_group(records, mono)
        self.j.append, self.j.append_group = append, append_group
        self.rec = StreamRecorder("cam", "prod", self.j, {"m": 1}, [QuestionSpec(q, "yes_no", seed=i) for i, q in enumerate(QS)])

    def _start(self):
        ex = self.rec.start_run(self.t, self.t, self.t - self.T0)
        self.run_host[ex] = self.t

    def deliver(self, n=None):
        k = len(self.queue) if n is None else min(n, len(self.queue))
        for _ in range(k):
            ex, r = self.queue.popleft()
            if ex != self.api_run:            # api learns of a run with its first record, which holds the host time of its start
                self.store.run_started("cam", ex, self.run_host[ex])
            self.api_run = ex
            self.last_t[ex] = max(self.last_t.get(ex, r["t_event"]), r["t_event"])
            if r["type"] == "interval":
                b = r["body"]
                if r.get("checkpoint"):
                    continue                  # the store gets the changes of an interval, not the hourly copies
                self.store.write("cam", IntervalRevision(b["id"], b["rev"], b["status"], r["question"], b["value"], b["t_on"],
                                                         b["t_onset"], b["t_off"], b["end_cause"]), now_ms=self.t)
                e = self.got.setdefault(b["id"], [r["question"], b["value"], b["t_on"], None, ex])
                e[3] = b["t_off"]
            elif r["type"] == "run" and r["body"].get("event") == "end":
                self.store.run_ended("cam", ex, r["t_event"], now_ms=self.t)
                self.ended[ex] = r["t_event"]

    def frame(self):
        self.t += 200
        ans = {}
        for q in QS:
            if self.rng.random() < 0.03:
                self.val[q] = not self.val[q]
            if self.rng.random() < 0.97:
                ans[q] = (self.val[q], self.val[q], 0.9)
        self.rec.frame(self.t, self.t - self.T0, ans)
        for d in list(self.todo):
            d[0] -= 1
            if d[0] <= 0:
                self.todo.remove(d)
                self.rec.delete_range(d[1], d[2], self.t - self.T0)

    def delete(self):
        for _ in range(self.rng.choice([1, 1, 2, 3])):
            span = self.rng.choice([2000, 5000, 15_000, 60_000])
            if self.future and self.rng.random() < 0.4:
                t_to = self.rec._t + self.rng.choice([200, 3000, 20_000])
            else:
                t_to = self.rec._t - self.rng.choice([0, 1000, 4000, 10_000, 30_000])
            t_from = t_to - span
            self.store.mark_deleted("cam", t_from, t_to, now_ms=self.t)
            self.deletions.append((t_from, t_to, self.t))
            self.ops.append(("delete", t_from - self.T0, t_to - self.T0, self.t - self.T0))
            wait = self.rng.choice([0, 0, 1, 3, 10])
            if wait == 0:
                self.rec.delete_range(t_from, t_to, self.t - self.T0)
            else:
                self.todo.append([wait, t_from, t_to])

    def run_change(self):
        self.rec.end_run(self.t, self.t - self.T0)
        self.t += self.rng.choice([0, 3000])
        self._start()
        self.ops.append(("run_change", self.t - self.T0))

    def restart(self):
        """engine stops. The records that api did not get are lost. api learns the end of the run with the next run."""
        self.deliver(self.rng.choice([0, 1, 3, 100]))
        self.queue.clear()
        self.todo.clear()
        self.t += self.rng.choice([1000, 5000])
        old = self.api_run                    # the last run that api knows: a later run left no trace
        t_end = None if old is None or old in self.ended else self.last_t.get(old)
        if t_end is not None:
            self.store.interrupt_open("cam", t_end, now_ms=self.t)
            self.store.run_ended("cam", old, t_end, now_ms=self.t)
            self.ended[old] = t_end
        self._new_engine()
        self._start()
        self.ops.append(("restart", self.t - self.T0, None if t_end is None else t_end - self.T0))

    def step(self):
        r = self.rng.random()
        if r < 0.74:
            self.frame()
        elif r < 0.86:
            self.deliver(self.rng.choice([1, 2, 5, 100]))
        elif r < 0.955:
            self.delete()
        elif r < 0.975:
            self.run_change()
        elif r < 0.985 and self.restarts:
            self.restart()
        else:
            t_start = self.t + 200
            self.t += 3000
            self.rec.gap(t_start, self.t, self.t - self.T0, "no_frames")
            self.rec.frame(self.t, self.t - self.T0, {q: (self.val[q], self.val[q], 0.9) for q in QS})

    def run(self, n=400):
        for _ in range(n):
            self.step()
        horizon = max([d[1] for d in self.deletions] + [self.t]) + 20_000
        while self.t < horizon or self.todo:
            self.frame()
        self.deliver()
        return self.check()

    def check(self):
        T0, out, now = self.T0, [], self.rec._t
        cur = self.j.execution_id

        def end(e):
            if e[3] is not None:
                return e[3]
            if e[4] == cur:
                return now
            return max(e[2], self.ended.get(e[4], e[2]))

        def hit(e, d):
            if self.coverage and self.run_host[e[4]] > d[2]:
                return False                                   # the run started after the deletion: it is not covered
            lo, hi = e[2], end(e)
            return (lo < d[1] and hi > d[0]) if lo != hi else (d[0] <= lo < d[1])

        removed, kept = [], []
        for iid, e in self.got.items():
            (removed if any(hit(e, d) for d in self.deletions) else kept).append((iid, e))
        stored = {r[0]: r for r in self.store.db.execute("SELECT id, t_on, t_off, value FROM intervals")}
        for iid, e in kept:
            if iid not in stored:
                out.append(("kept_interval_not_in_store", iid, e[2] - T0, end(e) - T0, e[3] is None))
            elif e[3] is not None and stored[iid][2] != e[3]:
                out.append(("wrong_t_off", iid))
            elif e[3] is None and e[4] != cur and stored[iid][2] is None:
                out.append(("open_for_ever", iid))
        for iid, e in removed:
            if iid in stored:
                out.append(("removed_interval_in_store", iid, e[2] - T0, end(e) - T0))
        for q in QS:
            bad = [(d[0], d[1]) for d in self.deletions] + [(e[2], end(e)) for _, e in removed if e[0] == q]
            probes = [(now - 2000, now)] + [(T0 + k * 5000, T0 + k * 5000 + 5000) for k in range(0, (now - T0) // 5000)]
            for a, b in probes:
                touches = any(lo < b and hi > a for lo, hi in bad)
                r = self.store.total_time("cam", q, a, b)
                if touches and r.history_complete:
                    out.append(("complete_but_removed", q, a - T0, b - T0))
                if not touches and not r.history_complete:
                    out.append(("incomplete_but_nothing_removed", q, a - T0, b - T0))
                if not touches:
                    want = sum(min(end(e), b) - max(e[2], a) for _, e in kept if e[0] == q and e[1] is True and e[2] < b and end(e) > a)
                    if r.value != want:
                        out.append(("wrong_total", q, a - T0, b - T0, r.value, want))
            want_state = any(e[0] == q and e[1] is True and e[3] is None and e[4] == cur for _, e in kept)
            if self.store.state("cam", q, now) != want_state:
                out.append(("wrong_state", q, self.store.state("cam", q, now), want_state))
        return out


def main(argv):
    n0, n1 = int(argv[0]), int(argv[1])
    future = len(argv) > 2 and argv[2].startswith("future")
    coverage = not (len(argv) > 2 and argv[2] == "future_no_coverage")
    cats, first = collections.Counter(), {}
    for seed in range(n0, n1):
        s = Sim(seed, future=future, restarts=seed % 2 == 0, coverage=coverage)
        try:
            v = s.run(400)
        except Exception as e:
            v = [("exception", type(e).__name__, str(e)[:100], traceback.format_exc()[-900:])]
        for x in v:
            cats[(x[0],)] += 1
            first.setdefault((x[0],), (seed, x))
    for c, n in cats.most_common():
        print(n, c, first[c])
    return cats


if __name__ == "__main__":
    main(sys.argv[1:])
