"""A second, independent program for the schedule of the GPU worker. `test_scheduler.py` compares `vqcore.scheduler` with it.

The simulation has no model. Each stage time is an input.

The rules of the schedule:
  - One worker runs one stage at a time, and it does not stop a stage that runs.
  - A frame arrives each 200 ms. The frame job has the highest priority.
  - A gap job runs in stages. The worker starts a stage only if the declared
    worst-case time of the stage ends 10 ms before the next frame arrives.
  - The worker selects the waiting stage with the earliest deadline.

Choices of this simulation:
  - If the stage with the earliest deadline does not fit, the worker starts the
    next stage in deadline order that fits (`strict=False`). With `strict=True`,
    the worker waits.
  - A job instance that is not complete at its deadline is stopped and counted as
    a miss. Its remaining stages do not run.
  - A frame whose frame job cannot start before the next frame arrives is dropped.
"""
import math
import random
from dataclasses import dataclass, field

FRAME_MS = 200.0
GUARD_MS = 10.0


@dataclass
class JobType:
    name: str
    stages_ms: list              # the median time of each stage
    deadline_ms: float
    period_ms: float | None = None        # None: the job starts after another job, or at random
    after: str | None = None              # the job starts when an instance of this job is complete
    rate_per_s: float = 0.0               # random starts, at frame times
    offset_ms: float = 0.0
    one_stage_per_gap: bool = False       # a generation job: one stage in each gap


@dataclass
class Config:
    frame_job_ms: float                   # the median of the frame job
    frame_tail_ms: float = 20.0           # the 99th percentile minus the median
    stage_tail: float = 1.15              # the 99.9th percentile of a stage, as a factor of its median
    declared_factor: float = 1.15         # the declared worst-case time, as a factor of the median
    jobs: list = field(default_factory=list)
    frames: int = 18_000
    seed: int = 1
    strict: bool = False


def _lognormal(rng, median, p_hi_minus_median, z):
    """A sample with the given median, and the given distance from the median at the quantile with the z value."""
    if p_hi_minus_median <= 0:
        return median
    sigma = math.log(1 + p_hi_minus_median / median) / z
    return median * math.exp(rng.gauss(0, sigma))


def simulate(cfg: Config) -> dict:
    rng = random.Random(cfg.seed)
    types = {j.name: j for j in cfg.jobs}
    waiting = []            # instances: dict(type, deadline, next, release, last_gap)
    stats = {j.name: {"released": 0, "done": 0, "missed": 0, "late_ms": []} for j in cfg.jobs}
    frame_times, latencies, dropped = [], [], 0
    busy = 0.0
    stage_count = 0
    now = 0.0
    end_time = cfg.frames * FRAME_MS

    def release(name, t, base_t=None):
        j = types[name]
        base = t if base_t is None else base_t
        waiting.append({"type": j, "deadline": base + j.deadline_ms, "next": 0, "release": t, "base": base, "last_gap": -1})
        stats[name]["released"] += 1

    def expire(t):
        for inst in [i for i in waiting if i["deadline"] <= t]:
            waiting.remove(inst)
            stats[inst["type"].name]["missed"] += 1

    def run_gap(until, gap_index):
        """Run gap stages from `now` until no stage fits before `until` minus the guard."""
        nonlocal now, busy, stage_count
        while True:
            expire(now)
            ready = sorted((i for i in waiting if i["release"] <= now
                            and not (i["type"].one_stage_per_gap and i["last_gap"] == gap_index)),
                           key=lambda i: i["deadline"])
            chosen = None
            for inst in ready:
                declared = inst["type"].stages_ms[inst["next"]] * cfg.declared_factor
                if now + declared <= until - GUARD_MS:
                    chosen = inst
                    break
                if cfg.strict:
                    break
            if chosen is None:
                # a job can become ready later in this gap, when its release time comes
                later = [i["release"] for i in waiting if now < i["release"] < until - GUARD_MS]
                if later:
                    now = min(later)
                    continue
                return
            j = chosen["type"]
            d = _lognormal(rng, j.stages_ms[chosen["next"]], j.stages_ms[chosen["next"]] * (cfg.stage_tail - 1), 3.09)
            now += d
            busy += d
            stage_count += 1
            chosen["next"] += 1
            chosen["last_gap"] = gap_index
            if chosen["next"] == len(j.stages_ms):
                waiting.remove(chosen)
                s = stats[j.name]
                if now <= chosen["deadline"]:
                    s["done"] += 1
                else:
                    s["missed"] += 1
                s["late_ms"].append(now - chosen["base"])
                for other in cfg.jobs:
                    if other.after == j.name:
                        release(other.name, now, base_t=chosen["base"])

    for k in range(cfg.frames):
        arrival = k * FRAME_MS
        next_arrival = arrival + FRAME_MS
        # releases at this frame time
        for j in cfg.jobs:
            if j.period_ms and (arrival - j.offset_ms) % j.period_ms == 0 and arrival >= j.offset_ms:
                release(j.name, arrival)
            elif j.rate_per_s and rng.random() < j.rate_per_s * FRAME_MS / 1000:
                release(j.name, arrival)
        if now < arrival:
            now = arrival
        if now >= next_arrival:               # the worker is still busy when the next frame arrives
            dropped += 1
            continue
        d = _lognormal(rng, cfg.frame_job_ms, cfg.frame_tail_ms, 2.326)
        now += d
        busy += d
        frame_times.append(d)
        latencies.append(now - arrival)
        if now < next_arrival:
            run_gap(next_arrival, k)
    expire(end_time)        # a job with a deadline after the end of the simulated time is not counted

    def pct(xs, q):
        if not xs:
            return None
        xs = sorted(xs)
        return xs[min(len(xs) - 1, int(q * len(xs)))]

    jobs = {}
    for name, s in stats.items():
        n = s["done"] + s["missed"]
        jobs[name] = {"released": s["released"], "in_time": round(s["done"] / n, 4) if n else None,
                      "p99_ms": round(pct(s["late_ms"], 0.99), 1) if s["late_ms"] else None}
    in_time = [v["in_time"] for v in jobs.values() if v["in_time"] is not None]
    return {
        "frame_job_p50": round(pct(frame_times, 0.5), 1), "frame_job_p99": round(pct(frame_times, 0.99), 1),
        "latency_p95": round(pct(latencies, 0.95), 1), "latency_p99": round(pct(latencies, 0.99), 1),
        "frames_dropped": dropped, "frames_done": round(1 - dropped / cfg.frames, 4),
        "gpu_busy": round(busy / end_time, 3), "stages_per_second": round(stage_count / (end_time / 1000), 2),
        "jobs": jobs, "worst_in_time": min(in_time) if in_time else 1.0,
    }
