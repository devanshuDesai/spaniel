"""Random sequences for recorder -> interval store with deletions. The store gets each interval revision of the engine,
in sequence, with a delay. A deletion marks the store at once; the engine handles it a little later."""
import collections
import itertools
import random
import sys
import traceback

from vqcore.intervals import IntervalRevision, IntervalStore
from vqcore.journal import Journal
from vqcore.recorder import QuestionSpec, StreamRecorder

H = 3_600_000
def ids(prefix="id"):
    c = itertools.count(1)
    return lambda: f"{prefix}{next(c)}"

class Sim2:
    def __init__(self, seed, run_changes=True, p_deliver=0.15):
        self.p_deliver = p_deliver
        self.rng = random.Random(seed)
        self.T0 = 1_700_000_000_000 - 1_700_000_000_000 % H + 60_000
        self.j = Journal("cam", ids())
        self.store = IntervalStore()
        self.queue = collections.deque()      # revisions on the way to the store
        self.all = {}                         # id -> [question, value, t_on, t_off]
        orig = self.j.append
        def append(record, mono):
            if record["type"] == "interval":
                b = record["body"]
                rev = IntervalRevision(b["id"], b["rev"], b["status"], record["question"], b["value"], b["t_on"], b["t_onset"], b["t_off"], b["end_cause"])
                self.queue.append(rev)
                e = self.all.setdefault(b["id"], [record["question"], b["value"], b["t_on"], None])
                e[3] = b["t_off"]
            return orig(record, mono)
        self.j.append = append
        self.rec = StreamRecorder("cam", "prod", self.j, {"m": 1}, [QuestionSpec("person", "yes_no")])
        self.t = self.T0
        self.val = True
        self.deletions = []
        self.pending_engine = []    # deletions that the engine did not handle yet: (after_frames, t_from, t_to)
        self.run_changes = run_changes
        self.ops = []
        self.rec.start_run(self.t, self.t, 0)

    def deliver(self, n=None):
        k = len(self.queue) if n is None else min(n, len(self.queue))
        for _ in range(k):
            self.store.write("cam", self.queue.popleft(), now_ms=self.t)

    def frame(self):
        self.t += 200
        if self.rng.random() < 0.04:
            self.val = not self.val
        ans = {"person": (self.val, self.val, 0.9)} if self.rng.random() < 0.97 else {}
        self.rec.frame(self.t, self.t - self.T0, ans)
        for d in list(self.pending_engine):
            d[0] -= 1
            if d[0] <= 0:
                self.pending_engine.remove(d)
                if self.rec.running:
                    self.rec.delete_range(d[1], d[2], self.t - self.T0)
                    self.ops.append(("engine_delete", d[1] - self.T0, d[2] - self.T0, self.t - self.T0))

    def step(self):
        r = self.rng.random()
        if r < 0.75:
            self.frame()
        elif r < 0.75 + self.p_deliver:
            self.deliver(self.rng.choice([1, 2, 5, 100]))
        elif r < 0.96:
            span = self.rng.choice([2000, 5000, 15_000])
            back = self.rng.choice([0, 1000, 4000, 10_000, 30_000])
            t_to = self.rec._t - back
            t_from = t_to - span
            self.store.mark_deleted("cam", t_from, t_to, now_ms=self.t)
            self.deletions.append((t_from, t_to))
            self.ops.append(("delete", t_from - self.T0, t_to - self.T0, self.t - self.T0))
            self.pending_engine.append([self.rng.choice([0, 0, 1, 3, 10]), t_from, t_to])
            if self.pending_engine[-1][0] == 0:
                d = self.pending_engine.pop()
                self.rec.delete_range(d[1], d[2], self.t - self.T0)
                self.ops.append(("engine_delete", d[1] - self.T0, d[2] - self.T0, self.t - self.T0))
        elif r < 0.98 and self.run_changes:
            self.rec.end_run(self.t, self.t - self.T0)
            self.t += self.rng.choice([0, 3000])
            self.rec.start_run(self.t, self.t, self.t - self.T0)
            self.ops.append(("run_change", self.t - self.T0))
        else:
            t_start = self.t + 200
            self.t += 3000
            self.rec.gap(t_start, self.t, self.t - self.T0, "no_frames")
            self.rec.frame(self.t, self.t - self.T0, {"person": (self.val, self.val, 0.9)})

    def run(self, n=400):
        for _ in range(n):
            self.step()
        # settle: the engine handles each deletion, 20 seconds more of frames, and each revision arrives
        for _ in range(100):
            self.frame()
        self.deliver()
        return self.check()

    def check(self):
        T0, out = self.T0, []
        now = self.rec._t
        # the model: an interval is removed when its extent overlaps a deleted range
        def end(e):
            return e[3] if e[3] is not None else now
        removed, kept = [], []
        for iid, e in self.all.items():
            lo, hi = e[2], end(e)
            hit = any((lo < d[1] and hi > d[0]) if lo != hi else (d[0] <= lo < d[1]) for d in self.deletions)
            (removed if hit else kept).append((iid, e))
        stored = {r[0]: r for r in self.store.db.execute("SELECT id, t_on, t_off, value FROM intervals")}
        for iid, e in kept:
            if iid not in stored:
                out.append(("kept_interval_not_in_store", iid, e[2] - T0, (e[3] or T0) - T0))
            elif stored[iid][2] != e[3]:
                out.append(("wrong_t_off", iid))
        for iid, e in removed:
            if iid in stored:
                out.append(("removed_interval_in_store", iid, e[2] - T0, (e[3] or T0) - T0))
        # the time with incomplete history: the deleted ranges and the extents of the removed intervals
        bad = [(d[0], d[1]) for d in self.deletions] + [(e[2], end(e)) for _, e in removed]
        probes = [(now - 2000, now)] + [(self.T0 + k * 5000, self.T0 + k * 5000 + 5000) for k in range(0, (now - self.T0) // 5000)]
        for a, b in probes:
            touches = any(lo < b and hi > a for lo, hi in bad)
            r = self.store.total_time("cam", "person", a, b)
            if touches and r.history_complete:
                out.append(("complete_but_removed", a - T0, b - T0))
            if not touches and not r.history_complete:
                out.append(("incomplete_but_nothing_removed", a - T0, b - T0))
            if not touches:
                want = sum(min(end(e), b) - max(e[2], a) for _, e in kept if e[1] is True and e[2] < b and end(e) > a)
                if r.value != want:
                    out.append(("wrong_total", a - T0, b - T0, r.value, want))
        return out

if __name__ == "__main__":
    n0, n1 = int(sys.argv[1]), int(sys.argv[2])
    cats = collections.Counter(); first = {}
    for seed in range(n0, n1):
        s = Sim2(seed, run_changes=(len(sys.argv) < 4))
        try:
            v = s.run(400)
        except Exception as e:
            v = [("exception", type(e).__name__, str(e)[:100])]
            first.setdefault(("exception",), (seed, traceback.format_exc()[-1200:]))
        for x in v:
            cats[(x[0],)] += 1
            first.setdefault((x[0],), (seed, x))
    for c, n in cats.most_common():
        print(n, c, first[c])
