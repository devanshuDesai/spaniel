"""The scheduler of the GPU worker: the frame job first, and gap jobs in stages.

This module holds the rules and no model. A stage is a function with a declared
worst-case time. The clock comes from outside, so a test can run hours of schedule in one second.

The rules:
  - One worker runs one stage at a time, and it does not stop a stage that runs.
  - The frame job starts when a frame arrives. `Scheduler.gap` runs stages after it, until the next frame.
  - A stage starts only if its declared time ends 10 ms before the next frame arrives.
  - The stage with the earliest deadline goes first. If it does not fit, the next one that fits goes.
  - A job that is not complete at its deadline stops and counts as a miss.
  - A generation job runs 2 stages at most in each gap, and each stage makes one token (`stages_per_gap`).
  - More than 1% of misses of a job in 60 seconds gives `system.degraded` with the job name, and the load goes down
    by one step: triggered detection off, open phrases off, detector each 2 seconds, window questions each 2 seconds.

More rules:
  - A job with a higher `rank` runs only if no job with a lower rank fits: first the live jobs, then the open phrases, then the late questions. The
    deadline gives the order inside a rank. An open phrase has a short deadline, and without the rank it made window passes late on a slow GPU.
  - One program, one job. The stages of a compiled program share memory, so a second job of the same program waits until
    the first one is complete or missed.
  - The load goes down by one step at most in 60 seconds, so one short stop gives one step and not four. For the same
    reason, one job gives one message at most in 60 seconds.
  - After 300 seconds with no miss, the load goes up by one step (provisional).
  - A stage whose input is gone raises `Lost`. The job then counts as a miss.
  - `miss` counts a cycle that was due and has no job, for example because the frame of its start was lost.
"""
from collections import deque
from dataclasses import dataclass, field
from typing import Callable

GUARD_MS = 10.0
STEPS = ("triggered_detection_off", "open_phrases_off", "detector_each_2_s", "window_questions_each_2_s")


class Lost(Exception):
    """The input of a stage is not in memory any more."""


@dataclass(frozen=True)
class Stage:
    name: str
    declared_ms: float                       # the declared worst-case time
    run: Callable[[], None]


@dataclass(eq=False)
class Job:
    name: str                                # the name in the counts and in the messages
    stages: list
    deadline: float                          # ms on the clock of the scheduler
    program: str | None = None               # the compiled program that the stages belong to
    done: Callable[["Job"], None] | None = None
    missed: Callable[["Job"], None] | None = None
    stages_per_gap: int | None = None        # the most stages in one gap, for a generation job
    rank: int = 0                            # 0: a live job. 1: an open phrase. 2: a late question or a backfill
    base: float = 0.0                        # the time that the deadline counts from
    data: object = None
    next: int = 0
    last_gap: int = -1
    in_gap: int = 0                          # the stages that ran in the gap `last_gap`


@dataclass
class Count:
    done: int = 0
    missed: int = 0
    late_ms: list = field(default_factory=list)       # the time from `base` to the end, for each complete job


class Overload:
    """The share of misses of each job in the last 60 seconds, and the steps of load reduction."""

    def __init__(self, limit=0.01, window_ms=60_000, recover_ms=300_000, reduce=True):
        """With `reduce=False`, the messages come and the load stays: for a measurement at a fixed load."""
        self.limit, self.window_ms, self.recover_ms, self.reduce = limit, window_ms, recover_ms, reduce
        self.step, self.quiet_since, self.recent = 0, None, {}
        self.stepped, self.said, self.steps_taken = None, {}, 0

    def outcome(self, now, name, missed, reduce=True) -> dict | None:
        """Count one cycle. Returns the content of a `system.degraded` message, or None."""
        q = self.recent.setdefault(name, deque())
        q.append((now, missed))
        while q[0][0] <= now - self.window_ms:
            q.popleft()
        if self.quiet_since is None or missed:
            self.quiet_since = now
        bad = sum(m for _, m in q)
        if not missed or bad <= self.limit * len(q) or (name in self.said and now < self.said[name] + self.window_ms):
            return None
        self.said[name] = now
        message = {"type": "system.degraded", "job": name, "missed": bad, "cycles": len(q), "t": now}
        if reduce and self.reduce and self.step < len(STEPS) and (self.stepped is None or now >= self.stepped + self.window_ms):
            message["step"] = STEPS[self.step]
            self.step, self.stepped, self.steps_taken = self.step + 1, now, self.steps_taken + 1
        return message

    def recover(self, now) -> dict | None:
        if self.step == 0 or self.quiet_since is None or now - self.quiet_since < self.recover_ms:
            return None
        self.step -= 1
        self.quiet_since = now
        return {"type": "system.recovered", "step": STEPS[self.step], "t": now}

    def active(self, step: str) -> bool:
        return STEPS.index(step) < self.step


class Scheduler:
    def __init__(self, clock: Callable[[], float], guard_ms=GUARD_MS, overload: Overload | None = None,
                 on_message: Callable[[dict], None] | None = None, on_stage: Callable[[str, float, float], None] | None = None):
        self.clock, self.guard_ms = clock, guard_ms
        self.overload = overload or Overload()
        self.on_message = on_message or (lambda m: None)
        self.on_stage = on_stage                      # (name of the stage, declared time, real time)
        self.waiting, self.owner, self.counts, self.gaps, self.until = [], {}, {}, 0, None
        self.keep_load = set()                        # jobs whose misses give a message and no load reduction, for example late questions

    def release(self, job: Job):
        if not job.stages:
            raise ValueError("a job needs one stage or more")
        self.waiting.append(job)
        self.counts.setdefault(job.name, Count())

    # ---- the end of a job ----

    def _close(self, job, now, missed):
        self.waiting.remove(job)
        if job.program is not None and self.owner.get(job.program) is job:
            del self.owner[job.program]
        self._count(job.name, now, missed)
        after = job.missed if missed else job.done
        if after is not None:
            after(job)

    def _count(self, name, now, missed):
        c = self.counts.setdefault(name, Count())
        if missed:
            c.missed += 1
        else:
            c.done += 1
        message = self.overload.outcome(now, name, missed, reduce=name not in self.keep_load)
        if message:
            self.on_message(message)

    def miss(self, name: str):
        self._count(name, self.clock(), missed=True)

    def expire(self):
        now = self.clock()
        for job in [j for j in self.waiting if j.deadline <= now]:
            self._close(job, now, missed=True)

    # ---- the gap ----

    def _choose(self, now, until):
        for job in sorted(self.waiting, key=lambda j: (j.rank, j.deadline)):
            if job.stages_per_gap and job.last_gap == self.gaps and job.in_gap >= job.stages_per_gap:
                continue
            if job.program is not None and self.owner.get(job.program, job) is not job:
                continue
            if now + job.stages[job.next].declared_ms <= until - self.guard_ms:
                return job
        return None

    def gap(self, until: float):
        """Run stages until no stage fits before the next frame, which arrives at `until`. A second call with the same `until` is the same gap."""
        self.gaps, self.until = self.gaps + (until != self.until), until
        while True:
            self.expire()
            now = self.clock()
            job = self._choose(now, until)
            if job is None:
                break
            if job.program is not None:
                self.owner[job.program] = job
            stage = job.stages[job.next]
            try:
                stage.run()
            except Lost:
                self._close(job, self.clock(), missed=True)
                continue
            end = self.clock()
            if self.on_stage is not None:
                self.on_stage(stage.name, stage.declared_ms, end - now)
            job.in_gap = job.in_gap + 1 if job.last_gap == self.gaps else 1
            job.next, job.last_gap = job.next + 1, self.gaps
            if job.next == len(job.stages):
                self.counts[job.name].late_ms.append(end - job.base)
                self._close(job, end, missed=end > job.deadline)
        message = self.overload.recover(self.clock())
        if message:
            self.on_message(message)

    def frame_job(self, ms: float, limit_ms: float):
        """Count one frame job. Too many frame jobs above the limit give a message, and no load reduction."""
        message = self.overload.outcome(self.clock(), "frame_job", ms > limit_ms, reduce=False)
        if message:
            self.on_message(message)


class Period:
    """The release times of a periodic job. `every` is in frames, so a job starts with a frame."""

    def __init__(self, every: int, offset: int = 0):
        self.every, self.offset = every, offset

    def due(self, frame: int, factor: int = 1) -> bool:
        """`factor` 2 gives half of the rate: a step of load reduction."""
        return frame >= self.offset and (frame - self.offset) % (self.every * factor) == 0

    def times(self, last: int, frame: int, factor: int = 1) -> int:
        """The number of releases after the frame `last` and up to `frame`. The source can lose the frames between them."""
        return sum(self.due(k, factor) for k in range(last + 1, frame + 1))
