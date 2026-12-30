"""Random sequences for recorder + journal + records log, with sequences that `fuzz_log_deletion.py` does not make.

Added:
  - a deletion range that ends in the future, or that lies in the future as a whole;
  - two or three deletions in a burst, with ranges that overlap;
  - a range that starts or ends at a full UTC hour (the time of a checkpoint);
  - a range that starts before the run;
  - a restart of `engine` (the journal is lost) and a commit that fails, together with deletions;
  - `engine` handles a deletion late, or never (it stopped before);
  - a restart of `api` between a deletion and the closing revision (a file database, opened again).

The model of the expected log follows these rules:
  - the range is half-open; a record of one moment is in the scope when its time is in the range; a record
    with a span when the span overlaps;
  - an interval is in the scope as a whole when its extent overlaps the range. Its end is its closing revision,
    if api got that revision. If not, it is the end of its run: for a run that ended with a loss, the time of
    the last committed record of that run;
  - only a run that started at or before the deletion is covered.

Usage: python tests/fuzz/fuzz_log_runs.py 0 300 [steps]      (no output = no finding)
"""
import collections
import os
import sys
import tempfile
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
from tests.fuzz import fuzz_log_deletion as base  # noqa: E402
from vqcore.records import described_from  # noqa: E402
from vqcore.recordslog import DATA_TYPES, RecordsLog  # noqa: E402

H = 3_600_000


class Sim3(base.Sim):
    def __init__(self, seed, start_offset=60_000, p=None, on_disk=False):
        self._dir = tempfile.mkdtemp(prefix="fuzz3_") if on_disk else None
        super().__init__(seed, start_offset=start_offset, p=p)
        if on_disk:
            self.log = RecordsLog(os.path.join(self._dir, "log.sqlite"))
        self.accepted = {}            # execution -> last sequence number that api accepted
        self.engine_todo = []         # deletions that engine did not get yet: [frames to wait, t_from, t_to]
        self.ended_normally = set()
        self._wrap_commit()

    def _wrap_commit(self):
        orig = self.log.commit

        def commit(batch, now_ms):
            last = orig(batch, now_ms)
            ex = batch["execution_id"]
            self.accepted[ex] = max(self.accepted.get(ex, 0), last)
            return last
        self.log.commit = commit

    # ---- operations ----

    def frame(self):
        super().frame()
        for d in list(self.engine_todo):
            d[0] -= 1
            if d[0] <= 0:
                self.engine_todo.remove(d)
                if self.rec.running:
                    self.rec.delete_range(d[1], d[2], self.t - self.T0)

    def change_run(self, pause=0):
        self.ended_normally.add(self.j.execution_id)
        super().change_run(pause)

    def restart(self):
        self.engine_todo.clear()      # the engine process is gone, and the new process does not know the deletion
        super().restart()

    def api_restart(self):
        if self._dir is None or not self.api_up:
            return
        self.log.db.close()
        self.log = RecordsLog(os.path.join(self._dir, "log.sqlite"))
        self._wrap_commit()
        self.ops.append(("api_restart", self.t - self.T0))

    def delete3(self):
        if not self.api_up:
            return
        now = self.rec._t
        for _ in range(self.rng.choice([1, 1, 1, 2, 3])):          # a burst of operations
            kind = self.rng.random()
            span = self.rng.choice([1000, 3000, 10_000, 30_000, 120_000])
            if kind < 0.45:                                           # in the past
                t_to = now - self.rng.choice([0, 200, 1000, 5000, 20_000, 60_000])
            elif kind < 0.75:                                         # it ends in the future
                t_to = now + self.rng.choice([1, 200, 1000, 5000, 30_000])
            elif kind < 0.85:                                         # in the future as a whole
                t_to = now + span + self.rng.choice([200, 2000, 10_000])
            else:                                                     # a border at a full hour
                hour = (now // H) * H + self.rng.choice([0, H])
                if self.rng.random() < 0.5:
                    t_to = hour
                else:
                    t_to = hour + span
            t_from = t_to - span
            host = self.t
            self.log.delete_range("cam", t_from, t_to, f"op{len(self.deletions)}", now_ms=host)
            self.deletions.append((t_from, t_to, host))
            self.ops.append(("delete", t_from - self.T0, t_to - self.T0, host - self.T0))
            wait = self.rng.choice([0, 0, 1, 5, 30])
            if wait == 0:
                if self.rec.running:
                    self.rec.delete_range(t_from, t_to, self.t - self.T0)
            else:
                self.engine_todo.append([wait, t_from, t_to])

    def step(self):
        r = self.rng.random()
        w = self.p
        if r < w.get("delete3", 0.03):
            self.delete3()
        elif r < w.get("delete3", 0.03) + w.get("api_restart", 0.0):
            self.api_restart()
        else:
            super().step()

    def run(self, n=600):
        for _ in range(n):
            self.step()
        self.api_up = True
        # settle: each deletion reaches engine, the time passes the end of each range, and api gets each record
        horizon = max([d[1] for d in self.deletions] + [self.t]) + 3000
        guard = 0
        while (self.t < horizon or self.engine_todo) and guard < 2000:
            self.frame()
            guard += 1
            if guard % 20 == 0:
                self.pump()
        self.drain()
        out = self.check3()
        if self._dir:
            self.log.db.close()
            for f in os.listdir(self._dir):
                os.remove(os.path.join(self._dir, f))
            os.rmdir(self._dir)
        return out

    # ---- the model ----

    def check3(self):
        T0, out = self.T0, list(self.violations)
        got = self.log.read("cam", 0, now_ms=0, limit=10**7)["records"]
        in_log, losses = collections.defaultdict(list), {}
        for r in got:
            if r["type"] == "loss":
                losses[r["execution_id"]] = r
            elif r["type"] != "deletion":
                in_log[r["execution_id"]].append(r)
        ended_t = dict(self.log.db.execute("SELECT execution_id, ended_t FROM runs"))
        # the extent of each interval, as api can know it
        extent = {}
        for ex, recs in self.produced.items():
            acc = self.accepted.get(ex, 0)
            for seq, r in recs:
                if r["type"] != "interval" or seq > acc:
                    continue
                b = r["body"]
                e = extent.setdefault(b["id"], [b["t_on"], None, ex])
                if b["t_off"] is not None:
                    e[1] = b["t_off"]
        # the time of the last record of each run that api accepted (with the records that a deletion dropped)
        last_accepted_t = {}
        for ex, recs in self.produced.items():
            ts = [r["t_event"] for seq, r in recs if seq <= self.accepted.get(ex, 0)]
            if ts:
                last_accepted_t[ex] = max(ts)
        cur = self.j.execution_id
        for iid, e in extent.items():
            if e[1] is None:
                if e[2] == cur:
                    e[1] = self.rec._t                       # still open
                elif ended_t.get(e[2]) is not None:
                    e[1] = max(e[0], ended_t[e[2]])          # the end of its run, as the log stored it
                else:
                    out.append(("run_never_ended", e[2], iid))
                    e[1] = e[0]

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

        key = lambda r: (r["type"], r["t_event"], r.get("question"), r.get("describes_from"),
                         repr(sorted(r["body"].items())), bool(r.get("checkpoint")))
        for ex, recs in self.produced.items():
            logged = collections.Counter(key(r) for r in in_log.get(ex, []))
            acc = self.accepted.get(ex, 0)
            for seq, r in recs:
                if seq > acc:
                    if ex not in losses and ex != cur and acc > 0:
                        out.append(("lost_without_loss_record", ex, r["type"]))
                    continue
                k = key(r)
                exp_del = expected_deleted(ex, r)
                if exp_del and logged[k]:
                    out.append(("kept_but_in_scope", ex, r["type"], described_from(r) - T0, r["t_event"] - T0,
                                r["body"].get("id"), r["body"].get("status"), bool(r.get("checkpoint"))))
                if not exp_del:
                    if not logged[k]:
                        out.append(("missing", ex, r["type"], described_from(r) - T0, r["t_event"] - T0,
                                    r["body"].get("id"), r["body"].get("status"), bool(r.get("checkpoint"))))
                    else:
                        logged[k] -= 1
        # the stored end of a run that ended with a loss, against the last record that api accepted
        for ex in losses:
            if ex in last_accepted_t and ended_t.get(ex) is not None and ended_t[ex] < last_accepted_t[ex]:
                # does it change a decision?
                for iid, e in extent.items():
                    if e[2] != ex:
                        continue
                    closed = any(r["body"]["id"] == iid and r["body"]["t_off"] is not None
                                 for seq, r in self.produced[ex] if r["type"] == "interval" and seq <= self.accepted.get(ex, 0))
                    if closed:
                        continue
                    for d in self.deletions:
                        if covered(ex, d) and not scope(e[0], e[1], d) and scope(e[0], max(e[0], last_accepted_t[ex]), d):
                            if any(r["type"] == "interval" and r["body"]["id"] == iid for r in in_log.get(ex, [])):
                                out.append(("kept_but_run_went_on_into_range", ex, iid, ended_t[ex] - T0, last_accepted_t[ex] - T0,
                                            d[0] - T0, d[1] - T0))
        # intervals in the log: the last revision of each
        last_rev = {}
        for ex, recs in in_log.items():
            for r in recs:
                if r["type"] == "interval":
                    last_rev[r["body"]["id"]] = (ex, r)
        cur_open = {q.tracker.open_interval.interval_id for q in self.rec.q.values()
                    if q.tracker and q.tracker.open_interval} if self.rec.running else set()
        for iid, (ex, r) in last_rev.items():
            if r["body"]["status"] == "open" and iid not in cur_open and ex not in losses:
                out.append(("open_forever", ex, iid, r["body"]["t_on"] - T0))
            if r["body"]["status"] == "closed":
                revs = [x["body"]["rev"] for x in in_log[ex] if x["type"] == "interval" and x["body"]["id"] == iid
                        and not x.get("checkpoint")]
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
        for ex, recs in in_log.items():
            s = self.run_start[ex][0]
            for r in recs:
                if described_from(r) < s:
                    out.append(("before_run_start", r["type"], described_from(r) - T0, s - T0))
        # after engine handled each deletion: no open interval and no open fragment of the engine starts before the
        # end of a range that the time of the engine has passed
        if self.rec.running:
            for q in self.rec.q.values():
                o = q.tracker.open_interval
                for d in self.deletions:
                    if covered(cur, d) and d[1] <= self.rec._t:
                        if o is not None and o.t_on < d[1] and self.rec._t > d[0]:
                            out.append(("engine_interval_starts_before_the_end_of_a_range", o.interval_id, o.t_on - T0, d[1] - T0))
        # no interval waits for a decision when its run ended
        for item, ex in self.log.db.execute("SELECT item, execution_id FROM pending_items"):
            if ex != cur:
                out.append(("waits_after_run_end", ex, item))
        return out


def main(argv):
    n0, n1 = int(argv[0]), int(argv[1])
    steps = int(argv[2]) if len(argv) > 2 else 500
    cats, first = collections.Counter(), {}
    for seed in range(n0, n1):
        p = [{"delete": 0, "restart": 0, "fail": 0, "gaprun": 0},
             {"delete": 0, "restart": 2, "fail": 2, "gaprun": 2, "down": 2},
             {"delete": 0, "restart": 1, "fail": 1, "gaprun": 1, "down": 1, "delete3": 0.06, "api_restart": 0.01}][seed % 3]
        s = Sim3(seed, start_offset=[60_000, 3_590_000, 3_540_000, 3_480_000][seed % 4], p=p, on_disk=(seed % 3 == 2))
        try:
            v = s.run(steps)
        except Exception as e:
            v = [("exception", type(e).__name__, str(e)[:100], traceback.format_exc()[-900:])]
        for x in v:
            c = (x[0],) + ((x[2],) if x[0] in ("missing", "kept_but_in_scope", "lost_without_loss_record") else
                           (x[1],) if x[0] in ("low_mark", "before_run_start", "loss_low_mark", "exception", "describes_deleted_time") else ())
            cats[c] += 1
            first.setdefault(c, (seed, x))
    for c, n in cats.most_common():
        print(n, c, first[c])
    return cats


if __name__ == "__main__":
    main(sys.argv[1:])
