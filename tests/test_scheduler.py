"""The scheduler with a virtual clock: a stage moves the clock and does nothing else."""

import pytest

from tests.schedule_simulation import Config, JobType, simulate  # noqa: E402
from vqcore.scheduler import STEPS, Count, Job, Lost, Overload, Period, Scheduler, Stage


class Clock:
    def __init__(self):
        self.t = 0.0

    def __call__(self):
        return self.t


def make(clock, log=None, **kw):
    s = Scheduler(clock, **kw)

    def job(name, ms, deadline, declared=None, **k):
        def run(i, m):
            clock.t += m
            if log is not None:
                log.append((name, i))
        stages = [Stage(f"{name}/{i}", declared or m, lambda i=i, m=m: run(i, m)) for i, m in enumerate(ms)]
        return Job(name, stages, deadline, base=clock.t, **k)
    return s, job


def test_the_earliest_deadline_goes_first():
    clock, log = Clock(), []
    s, job = make(clock, log)
    s.release(job("late", [10, 10], 900)), s.release(job("soon", [10], 300))
    s.gap(200)
    assert log == [("soon", 0), ("late", 0), ("late", 1)] and s.counts["late"].done == 1


def test_a_stage_must_end_10_ms_before_the_next_frame():
    clock, log = Clock(), []
    s, job = make(clock, log)
    s.release(job("a", [30], 1000))
    clock.t = 161
    s.gap(200)
    assert log == []
    clock.t = 160
    s.gap(200)
    assert log == [("a", 0)]


def test_a_shorter_stage_goes_when_the_first_one_does_not_fit():
    clock, log = Clock(), []
    s, job = make(clock, log)
    s.release(job("long", [100], 500)), s.release(job("short", [20], 900))
    clock.t = 150
    s.gap(200)
    assert log == [("short", 0)]


def test_the_declared_time_decides_and_not_the_real_time():
    clock, log = Clock(), []
    s, job = make(clock, log)
    s.release(job("a", [5], 1000, declared=50))
    clock.t = 145
    s.gap(200)
    assert log == []


def test_a_job_stops_at_its_deadline_and_counts_as_a_miss():
    clock, log, lost = Clock(), [], []
    s, job = make(clock, log)
    s.release(job("a", [10, 10], 100, missed=lost.append))
    clock.t = 185                                        # the first gap has no place
    s.gap(200)
    clock.t = 210
    s.gap(400)
    assert log == [] and s.counts["a"].missed == 1 and len(lost) == 1 and s.waiting == []


def test_a_job_that_ends_after_its_deadline_is_a_miss_and_gives_no_result():
    clock, good, lost = Clock(), [], []
    s, job = make(clock)
    s.release(job("a", [40, 40], 70, done=good.append, missed=lost.append))
    s.gap(200)
    assert good == [] and len(lost) == 1 and s.counts["a"].late_ms == [80]


def test_two_jobs_of_one_program_do_not_mix_their_stages():
    clock, log = Clock(), []
    s, job = make(clock, log)
    s.release(job("detector", [20, 20, 20], 800, program="d"))
    s.gap(60)                                            # two stages fit: 20 + 20 + 10
    s.release(job("triggered", [20, 20, 20], 700, program="d"))      # an earlier deadline
    s.gap(400)
    assert [n for n, _ in log] == ["detector"] * 3 + ["triggered"] * 3


def test_a_missed_job_gives_its_program_back():
    clock, log = Clock(), []
    s, job = make(clock, log)
    s.release(job("a", [20, 20], 45, program="p"))
    s.gap(35)                                            # the first stage only
    s.release(job("b", [20, 20], 900, program="p"))
    clock.t = 200
    s.gap(400)
    assert log == [("a", 0), ("b", 0), ("b", 1)] and s.owner == {}


@pytest.mark.parametrize("limit", [1, 2])
def test_a_generation_job_runs_a_fixed_number_of_stages_in_each_gap(limit):
    clock, log = Clock(), []
    s, job = make(clock, log)
    s.release(job("phrase", [10] * 6, 2000, stages_per_gap=limit))
    for k in range(6 // limit):
        clock.t = k * 200
        for _ in range(3):                               # the late questions call `gap` more than one time for one gap
            s.gap((k + 1) * 200)
        assert len(log) == limit * (k + 1)
    assert s.counts["phrase"].done == 1


def test_a_job_with_a_lower_rank_goes_first_and_a_higher_rank_uses_the_rest():
    clock, log = Clock(), []
    s, job = make(clock, log)
    s.release(job("late", [10], 300, rank=2)), s.release(job("phrase", [10], 400, rank=1)), s.release(job("window", [100, 100], 1000))
    s.gap(200)
    assert log == [("window", 0), ("phrase", 0), ("late", 0)]        # the second stage of the window does not fit


def test_a_complete_job_can_release_the_next_one_in_the_same_gap():
    clock, log = Clock(), []
    s, job = make(clock, log)
    s.release(job("detector", [10], 800, done=lambda j: s.release(job("check", [10], 1200))))
    s.gap(200)
    assert log == [("detector", 0), ("check", 0)]


def test_the_load_goes_down_by_one_step_for_each_bad_minute():
    o = Overload()
    out = [o.outcome(t * 1000, "window", missed=t >= 50) for t in range(180)]
    assert [t for t, m in enumerate(out) if m] == [50, 110, 170]
    assert [m["step"] for m in out if m] == list(STEPS[:3])
    assert o.active("detector_each_2_s") and not o.active("window_questions_each_2_s")


def test_one_short_stop_with_four_waiting_jobs_gives_one_step():
    clock, said = Clock(), []
    s, job = make(clock, on_message=said.append)
    for t in range(600):
        clock.t = t * 1000
        for name in ("a", "b", "c", "d"):
            s.release(job(name, [1], clock.t + 500))
        s.gap(clock.t + 200)
    clock.t = 600_000
    for name in ("a", "b", "c", "d"):
        s.release(job(name, [1], clock.t + 500))
    clock.t += 1300
    s.gap(clock.t + 200)
    assert [m["job"] for m in said] == ["a", "b", "c", "d"]
    assert [m.get("step") for m in said] == [STEPS[0], None, None, None] and s.overload.step == 1


def test_a_stage_with_no_input_is_a_miss_and_the_other_jobs_go_on():
    clock, log = Clock(), []
    s, job = make(clock, log)

    def gone():
        raise Lost
    s.release(Job("window", [Stage("one", 5, gone), Stage("two", 5, gone)], 1000, program="w"))
    s.release(job("detector", [10], 1100, program="w"))
    s.gap(200)
    assert s.counts["window"].missed == 1 and s.counts["detector"].done == 1 and not s.owner


def test_a_cycle_with_no_job_counts_as_a_miss():
    clock = Clock()
    s, _ = make(clock)
    s.miss("window")
    assert s.counts["window"].missed == 1 and s.counts["window"].done == 0


def test_releases_of_lost_frames_are_counted():
    p = Period(5, 1)
    assert [p.times(k - 1, k) for k in range(8)] == [0, 1, 0, 0, 0, 0, 1, 0]
    assert p.times(4, 7) == 1 and p.times(0, 12) == 3 and p.times(5, 5) == 0


def test_one_miss_in_more_than_100_cycles_is_accepted():
    o = Overload()
    assert all(o.outcome(t * 200, "x", missed=t == 150) is None for t in range(200))


def test_old_misses_leave_the_count():
    o = Overload(limit=0.02)
    for t in range(60):
        o.outcome(t * 1000, "x", missed=False)
    assert o.outcome(60_000, "x", missed=True) is None      # 1 of 60 is below 2%
    assert o.outcome(121_000, "x", missed=True) is not None  # 60 seconds later, it is 1 of 1


def test_the_load_goes_up_after_300_quiet_seconds():
    o = Overload()
    o.outcome(0, "x", missed=True)
    assert o.recover(299_000) is None and o.recover(300_000)["step"] == STEPS[0] and o.step == 0
    assert o.recover(900_000) is None


def test_slow_frame_jobs_give_a_message_and_no_load_reduction():
    clock, said = Clock(), []
    s, _ = make(clock, on_message=said.append)
    for k in range(300):
        clock.t = k * 200
        s.frame_job(160 if k in (200, 201, 202) else 90, 150)
    assert [m["job"] for m in said] == ["frame_job"] and "step" not in said[0] and s.overload.step == 0


def test_periods_and_half_rate():
    p = Period(5, offset=1)
    assert [k for k in range(20) if p.due(k)] == [1, 6, 11, 16] and [k for k in range(20) if p.due(k, 2)] == [1, 11]


def test_the_scheduler_and_the_simulation_give_the_same_result():
    """Fixed times and no random part, so the two programs must agree exactly."""
    for frame_ms, window, detector, phrase in ((94, [30, 24, 25], [8, 4, 7], [20, 22]), (110, [23] * 3, [30] * 3, [25] * 2),
                                               (150, [23] * 3, [30] * 3, [25] * 2), (122, [30, 24, 25], [8, 4, 7], [20, 22])):
        types = [JobType("window", window, 1000, period_ms=1000), JobType("detector", detector, 800, period_ms=1000, offset_ms=200),
                 JobType("phrase", phrase, 1200, after="detector")]
        frames = 2000
        sim = simulate(Config(frame_job_ms=frame_ms, frame_tail_ms=0, stage_tail=1.0, declared_factor=1.15, jobs=types, frames=frames))
        clock, busy = Clock(), [0.0]
        s, _ = make(clock, on_stage=lambda n, d, real: busy.__setitem__(0, busy[0] + real))

        def job(name, ms, deadline, base, **k):
            return Job(name, [Stage(name, m * 1.15, lambda m=m: setattr(clock, "t", clock.t + m)) for m in ms], base + deadline, base=base, **k)
        for k in range(frames):
            t = k * 200.0
            clock.t = max(clock.t, t)
            if k % 5 == 0:
                s.release(job("window", window, 1000, t))
            if k >= 1 and (k - 1) % 5 == 0:
                s.release(job("detector", detector, 800, t, done=lambda j: s.release(job("phrase", phrase, 1200, j.base))))
            clock.t += frame_ms
            busy[0] += frame_ms
            s.gap(t + 200)
        clock.t = frames * 200.0
        s.expire()
        for name in ("window", "detector", "phrase"):
            c = s.counts.get(name, Count())                     # a phrase check needs a complete detector run
            mine = round(c.done / (c.done + c.missed), 4) if c.done + c.missed else None
            assert mine == sim["jobs"][name]["in_time"], (frame_ms, name)
        assert abs(busy[0] / (frames * 200.0) - sim["gpu_busy"]) < 0.001


def test_the_simulation_itself():
    fixed = dict(frame_tail_ms=0, stage_tail=1.0, declared_factor=1.0)
    alone = simulate(Config(frame_job_ms=100, frames=2000))
    assert abs(alone["gpu_busy"] - 0.5) < 0.01 and alone["stages_per_second"] == 0 and alone["frames_dropped"] == 0
    assert 99 <= alone["frame_job_p50"] <= 101 and 115 <= alone["frame_job_p99"] <= 125                                # the tail is 20 ms
    job = [JobType("one", [60], 1000, period_ms=1000)]
    assert simulate(Config(frame_job_ms=100, jobs=job, frames=500, seed=7)) == simulate(Config(frame_job_ms=100, jobs=job, frames=500, seed=7))
    assert simulate(Config(frame_job_ms=100, jobs=job, frames=500, **fixed))["jobs"]["one"]["in_time"] == 1.0          # 100 + 60 is at or below 190
    late = simulate(Config(frame_job_ms=131, jobs=job, frames=500, **fixed))                                            # 131 + 60 is above 190
    assert late["jobs"]["one"]["in_time"] == 0.0 and late["stages_per_second"] == 0
    text = simulate(Config(frame_job_ms=60, frame_tail_ms=0, jobs=[JobType("text", [10] * 4, 2000, period_ms=1000, one_stage_per_gap=True)], frames=1000))
    assert text["jobs"]["text"]["in_time"] == 1.0 and 660 <= text["jobs"]["text"]["p99_ms"] <= 685                     # the fourth stage is in the fourth gap
    slow = [JobType("slow", [60, 60, 60], 3000, period_ms=1000)]                                                        # its deadline is after the end of the time
    assert simulate(Config(frame_job_ms=100, jobs=slow, frames=6, **fixed))["jobs"]["slow"]["in_time"] == 1.0
