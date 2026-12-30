"""Random sequences for recorder + journal + records log, with invariant checks."""
import collections
import itertools
import random
import sys
import traceback

from vqcore.journal import Journal
from vqcore.recorder import QuestionSpec, StreamRecorder
from vqcore.records import described_from
from vqcore.recordslog import DATA_TYPES, RecordsLog

H = 3_600_000

def ids(prefix="id"):
    c = itertools.count(1)
    return lambda: f"{prefix}{next(c)}"

class Sim:
    def __init__(self, seed, start_offset=60_000, verbose=False, p=None):
        self.rng = random.Random(seed)
        self.T0 = 1_700_000_000_000 - 1_700_000_000_000 % H + start_offset
        self.log = RecordsLog()
        self.j = Journal("cam", ids())
        self.produced = collections.defaultdict(list)   # execution -> list of (seq, record)
        self.low_sent = {}                               # execution -> highest low mark sent with a batch (and seq at that time)
        self.violations = []
        self._wrap()
        self.qs = [QuestionSpec("person", "yes_no"), QuestionSpec("cars", "count")]
        self.rec = StreamRecorder("cam", "prod", self.j, {"m": 1}, self.qs)
        self.t = self.T0
        self.run_start = {}          # execution -> (t, host)
        self.run_end_t = {}          # execution -> time when the run stopped producing (end_run or overflow)
        self.deletions = []          # (t_from, t_to, host)
        self.val = {"person": True, "cars": 2}
        self.api_up = True
        self.verbose = verbose
        self.ops = []
        self.p = p or {}
        self._start()

    def _wrap(self):
        orig_append, orig_group = self.j.append, self.j.append_group
        def append(record, mono):
            seq = orig_append(record, mono)
            self._on_record(record, seq)
            return seq
        def append_group(records, mono):
            base = self.j._cur.seq
            last = orig_group(records, mono)
            for i, r in enumerate(records):
                self._on_record(r, base + i + 1)
            return last
        self.j.append, self.j.append_group = append, append_group

    def _on_record(self, record, seq):
        ex = record["execution_id"]
        self.produced[ex].append((seq, record))
        lm = self.low_sent.get(ex)
        if lm is not None and described_from(record) < lm:
            self.violations.append(("low_mark", record["type"], described_from(record) - self.T0, lm - self.T0, record["t_event"] - self.T0))

    def _start(self):
        ex = self.rec.start_run(self.t, self.t, self.t - self.T0)
        self.run_start[ex] = (self.t, self.t)
        self.ops.append(("start", self.t - self.T0))

    def frame(self):
        self.t += 200
        ans = {}
        r = self.rng.random()
        if r < 0.03:
            self.val["person"] = not self.val["person"]
        if r > 0.97:
            self.val["cars"] = self.rng.choice([0, 1, 2, 3, 10])
        if self.rng.random() < 0.01:
            self.blind = not getattr(self, "blind", False)
        if getattr(self, "blind", False):
            ans = {"person": (None, None, 0.5), "cars": (None, None, 0.5)}
        else:
            if self.rng.random() < 0.95:
                ans["person"] = (self.val["person"], self.val["person"], 0.9)
            if self.rng.random() < 0.95:
                ans["cars"] = (self.val["cars"], self.val["cars"], 0.8)
        self.rec.frame(self.t, self.t - self.T0, ans)
        self.service()

    def service(self):
        old = self.j.execution_id
        if self.rec.running and self.rec.service(self.t, self.t, self.t - self.T0):
            self.run_end_t[old] = self.rec._t
            self.run_start[self.j.execution_id] = (self.rec._t, self.t)
            self.ops.append(("overflow", self.t - self.T0))

    def pump(self, confirm=True):
        if not self.api_up:
            return
        b = self.j.batch(self.rec.low_mark(), max_records=self.rng.choice([5, 50, 1000]))
        last = self.log.commit(b, self.t)
        ex = b["execution_id"]
        if b["low_mark"] is not None and ex == self.j.execution_id:
            # the low mark promise is about later records of this run: remember it together with the seq
            self.low_sent[ex] = max(self.low_sent.get(ex, b["low_mark"]), b["low_mark"]) if False else b["low_mark"]
        if confirm:
            self.j.confirm(b["start_id"], last)

    def drain(self):
        self.api_up = True
        for _ in range(10_000):
            if not len(self.j):
                break
            self.pump()
        self.pump()

    def gap(self, with_config=False):
        t_start = self.t + 200
        dur = self.rng.choice([2200, 3000, 5000])
        if with_config:
            self.rec.set_system(self.t + 1200, self.t + 1200 - self.T0, {"m": self.rng.randrange(10**6)})
            self.ops.append(("config", self.t + 1200 - self.T0))
            if self.rng.random() < 0.7:
                self.pump()
        self.t += dur
        self.rec.gap(t_start, self.t, self.t - self.T0, "no_frames")
        self.ops.append(("gap", t_start - self.T0, self.t - self.T0))
        self.frame_at()

    def gap_over_run_change(self):
        t_start = self.t + 200
        self.t += 1000
        self.change_run(pause=0)
        if self.rng.random() < 0.5:
            self.pump()
        self.t += 2000
        self.rec.gap(t_start, self.t, self.t - self.T0, "no_frames")
        self.ops.append(("gap_late", t_start - self.T0, self.t - self.T0))
        self.frame_at()

    def frame_at(self):
        self.rec.frame(self.t, self.t - self.T0, {"person": (self.val["person"], self.val["person"], 0.9)})

    def change_run(self, pause=0):
        old = self.j.execution_id
        self.rec.end_run(self.t, self.t - self.T0)
        self.run_end_t[old] = self.t
        self.ops.append(("end", self.t - self.T0))
        if pause and self.rng.random() < 0.5:
            self.pump(); self.pump(); self.pump()
        self.t += pause
        self._start()

    def delete(self, engine_delay_frames=0, pump_between=False):
        span = self.rng.choice([3000, 10_000, 30_000])
        back = self.rng.choice([0, 1000, 5000, 20_000, 60_000])
        t_to = self.rec._t - back
        t_from = t_to - span
        if not self.api_up:
            return
        host = self.t
        self.log.delete_range("cam", t_from, t_to, f"op{len(self.deletions)}", now_ms=host)
        self.deletions.append((t_from, t_to, host))
        self.ops.append(("delete", t_from - self.T0, t_to - self.T0, host - self.T0))
        for _ in range(engine_delay_frames):
            self.frame()
            if pump_between:
                self.pump()
        if self.rec.running:
            self.rec.delete_range(t_from, t_to, self.t - self.T0)

    def step(self):
        w = {"frame": 70, "pump": 10, "gap": 2, "run": 2, "delete": 3, "down": 1, "config": 2, "gaprun": 0, "restart": 0, "fail": 0}
        w.update(self.p)
        names = list(w)
        op = self.rng.choices(names, weights=[w[k] for k in names])[0]
        if op == "frame":
            self.frame()
        elif op == "pump":
            self.pump(confirm=self.rng.random() < 0.9)
        elif op == "gap":
            self.gap(with_config=self.rng.random() < 0.5)
        elif op == "run":
            self.change_run(pause=self.rng.choice([0, 0, 3000, 10_000]))
        elif op == "delete":
            self.delete(engine_delay_frames=self.rng.choice([0, 0, 1, 5, 30]), pump_between=self.rng.random() < 0.5)
        elif op == "down":
            self.api_up = False
            self.down_until = self.t + self.rng.choice([5000, 30_000, 70_000, 130_000])
        elif op == "config":
            self.rec.set_system(self.t, self.t - self.T0, {"m": self.rng.randrange(10**6)})
        elif op == "gaprun":
            self.gap_over_run_change()
        elif op == "restart":
            self.restart()
        elif op == "fail" and self.api_up:
            self.log.fail_commits = True
            try:
                self.pump()
            except OSError:
                pass
            self.log.fail_commits = False
        if not self.api_up and self.t >= self.down_until:
            self.api_up = True
        if self.api_up and self.rng.random() < 0.3:
            self.pump()

    def restart(self):
        """engine stops and starts again: its journal is gone, and the answer states are unknown."""
        old = self.j.execution_id
        self.run_end_t[old] = self.rec._t
        self.t += self.rng.choice([1000, 5000])
        self.engine = getattr(self, "engine", 0) + 1
        self.j = Journal("cam", ids(f"e{self.engine}-"))
        self._wrap()
        self.rec = StreamRecorder("cam", "prod", self.j, {"m": 1}, self.qs)
        self.ops.append(("restart", self.t - self.T0))
        self._start()

    def run(self, n=600):
        for _ in range(n):
            self.step()
        self.drain()
        return self.check()

    # ---- the model of the expected log ----
    def check(self):
        T0 = self.T0
        out = list(self.violations)
        got = self.log.read("cam", 0, now_ms=0, limit=10**7)["records"]
        in_log = collections.defaultdict(list)
        losses = {}
        for r in got:
            if r["type"] == "loss":
                losses[r["execution_id"]] = r
            elif r["type"] != "deletion":
                in_log[r["execution_id"]].append(r)
        # the extent of each interval, from the records that the engine produced
        extent = {}
        for ex, recs in self.produced.items():
            for seq, r in recs:
                if r["type"] == "interval":
                    b = r["body"]
                    e = extent.setdefault(b["id"], [b["t_on"], None, ex])
                    if b["t_off"] is not None:
                        e[1] = b["t_off"]
        for iid, e in extent.items():
            if e[1] is None:
                e[1] = self.run_end_t.get(e[2], self.rec._t)   # open at the end of its run, or still open now
        def covered(ex, d):
            return self.run_start[ex][1] <= d[2]
        def scope(lo, hi, d):
            if lo == hi:
                return d[0] <= hi < d[1]
            return lo < d[1] and hi > d[0]
        def expected_deleted(ex, r):
            if r["type"] not in DATA_TYPES:
                return False
            for d in self.deletions:
                if not covered(ex, d):
                    continue
                if r["type"] == "interval":
                    lo, hi, _ = extent[r["body"]["id"]]
                    if scope(lo, hi, d):
                        return True
                elif scope(described_from(r), r["t_event"], d):
                    return True
            return False
        key = lambda r: (r["type"], r["t_event"], r.get("question"), r.get("describes_from"), repr(sorted(r["body"].items())), bool(r.get("checkpoint")))
        for ex, recs in self.produced.items():
            logged = collections.Counter(key(r) for r in in_log.get(ex, []))
            # the last committed seq of the run: from the log state is not available per run; derive it from the loss record
            last_committed = None
            if ex in losses:
                last_committed = losses[ex]["body"]["first_missing_seq"] - 1
            for seq, r in recs:
                k = key(r)
                if last_committed is not None and seq > last_committed:
                    if logged[k]:
                        pass  # could be an equal record
                    low = losses[ex]["body"]["low_mark"]
                    if described_from(r) < low:
                        out.append(("loss_low_mark", r["type"], described_from(r) - T0, low - T0))
                    continue
                exp_del = expected_deleted(ex, r)
                if exp_del and logged[k]:
                    out.append(("kept_but_in_scope", ex, r["type"], described_from(r) - T0, r["t_event"] - T0, r["body"].get("id")))
                if not exp_del:
                    if not logged[k]:
                        if not in_log.get(ex) and ex not in losses and ex != self.j.execution_id:
                            continue    # a run with no committed record leaves no trace
                        why = ""
                        if r["type"] == "interval":
                            why = "run_has_loss" if ex in losses else "no_loss"
                        out.append(("missing", ex, r["type"] + ":" + why, described_from(r) - T0, r["t_event"] - T0, r["body"].get("id"), r["body"].get("status")))
                    else:
                        logged[k] -= 1
        # intervals in the log: the last revision of each
        last_rev = {}
        for ex, recs in in_log.items():
            for r in recs:
                if r["type"] == "interval":
                    last_rev[r["body"]["id"]] = (ex, r)
        cur_open = {q.tracker.open_interval.interval_id for q in self.rec.q.values() if q.tracker and q.tracker.open_interval} if self.rec.running else set()
        for iid, (ex, r) in last_rev.items():
            if r["body"]["status"] == "open" and iid not in cur_open and ex not in losses:
                out.append(("open_forever", ex, r["body"]["id"], r["body"]["t_on"] - T0))
            if r["body"]["status"] == "closed":
                revs = [x["body"]["rev"] for x in in_log[ex] if x["type"] == "interval" and x["body"]["id"] == iid and not x.get("checkpoint")]
                if 1 not in revs:
                    out.append(("closed_without_open", ex, iid))
        for iid in cur_open:
            if iid not in last_rev:
                out.append(("current_open_interval_not_in_log", iid))
        # no data record of a covered run in a deleted range
        for ex, recs in in_log.items():
            for r in recs:
                if r["type"] in DATA_TYPES:
                    for d in self.deletions:
                        if covered(ex, d) and scope(described_from(r), r["t_event"], d):
                            out.append(("describes_deleted_time", r["type"], described_from(r) - T0, r["t_event"] - T0))
        # records of a run describe no time before its start
        for ex, recs in in_log.items():
            s = self.run_start[ex][0]
            for r in recs:
                if described_from(r) < s:
                    out.append(("before_run_start", r["type"], described_from(r) - T0, s - T0))
        return out

if __name__ == "__main__":
    import sys
    n0, n1 = int(sys.argv[1]), int(sys.argv[2])
    cats = collections.Counter()
    first = {}
    for seed in range(n0, n1):
        s = Sim(seed)
        try:
            v = s.run(int(sys.argv[3]) if len(sys.argv) > 3 else 600)
        except Exception as e:
            v = [("exception", type(e).__name__, str(e)[:100])]
            first.setdefault(("exception", type(e).__name__, str(e)[:60]), (seed, traceback.format_exc()[-800:]))
        for x in v:
            c = (x[0],) + ((x[2],) if x[0] in ("missing", "kept_but_in_scope") else (x[1],) if x[0] in ("low_mark", "before_run_start", "loss_low_mark") else ())
            cats[c] += 1
            first.setdefault(c, (seed, x))
    for c, n in cats.most_common():
        print(n, c, first[c])
    for k, v in first.items():
        if k[0] == "exception":
            print(k, v[0]); print(v[1])
