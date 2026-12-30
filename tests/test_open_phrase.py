"""Open phrases on the live video, with the virtual clock and the programs of `test_live_load`. No model and no GPU."""
import collections
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from test_live_load import FIRST, build  # noqa: E402, F401

from benchmarks import live_load as run_live
from vqcore.answer_state import StableText, same_text  # noqa: E402
from vqengine.short_text import ShortText, parts

LIVE = ("window_1", "detector", "detector_triggered", "tracker_catch_up")
HELD, WHERE = "What is the person holding?", "Where is the dog?"


class Letters(ShortText):
    """Each token is one letter, and 0 is the end. The question itself is the only token of its row."""

    def __init__(self, tok):
        self.tok, self.limit, self.end = types.SimpleNamespace(decode=lambda ids, **_: "".join(map(chr, ids))), 8, {0}

    def start(self, question):
        return [[question]], [[7]]

    def start_if(self, question):
        return [[question]], [[65, 66, 67]]


@pytest.fixture
def ask(build, monkeypatch):  # noqa: F811
    """As `build`. `say(question, frame)` is the text that the model reads from the picture of this frame."""
    monkeypatch.setattr(run_live, "ShortText", Letters)

    def make(factor, say, questions=(HELD,), **more):
        live, e, source, calibration = build(factor, find="detector", open_phrase=questions, say=lambda q, frame: [*map(ord, say(q, frame)), 0], **more)
        return live, e, source, calibration
    return make


# ---- the stable text ----

def test_a_stable_text_needs_two_answers_that_agree():
    s = StableText()
    said = ["a bag", "phone", "The Bag", "bag", "a bag", "cup", "bag", "a cup", "cup"]
    assert [s.update(x) for x in said] == [None, None, None, "bag", "bag", "bag", "bag", "bag", "cup"]


def test_no_text_is_an_answer_also():
    s = StableText()
    assert [s.update(x) for x in ["dog", "dog", None, "dog", None, None, "dog"]] == [None, "dog", "dog", "dog", "dog", None, None]
    assert same_text("The red  bag", "a RED bag") and not same_text("red bag", "bag") and not same_text(None, "") and same_text(None, None)


# ---- the live run ----

def test_two_open_phrases_have_an_answer_each_second_and_no_job_is_late(ask):
    text = {HELD: lambda frame: "a bag" if frame < 100 else "cup", WHERE: lambda frame: "on a red sofa"}
    live, e, source, calibration = ask(1.0, lambda q, frame: text[q](frame), (HELD, WHERE))
    out = live.run(source, None, 300)                          # 1 minute
    jobs = out["jobs"]
    assert all((jobs[n]["due"], jobs[n]["cycles"], jobs[n]["open_at_the_end"], jobs[n]["missed"]) == (60, 59, 1, 0) for n in ("open_phrase_1", "open_phrase_2"))
    assert all(jobs[n]["missed"] == 0 for n in LIVE) and all(out["thresholds"]["T0"].values())
    held, where = out["open_phrases"]
    assert [p["question"] for p in (held, where)] == [HELD, WHERE] and len(held["answers"]) == len(where["answers"]) == 59
    assert [x["frame"] for x in held["answers"][:3]] == [29, 34, 39] and held["answers"][0]["t"] == 29 * 200
    assert all(x["text"] == text[HELD](x["frame"]) and x["whole"] and 0 < x["ms"] < 1000 for x in held["answers"])
    assert all((x["text"], x["whole"]) == ("on a red", False) for x in where["answers"])              # 8 tokens at most
    stable = {x["frame"]: x["stable"] for x in held["answers"]}
    assert [stable[k] for k in (29, 34, 99, 104, 109)] == [None, "a bag", "a bag", "a bag", "cup"]    # frame 99 is the last one with the bag
    assert calibration["stages"]["open_phrase/token"]["declared"] == pytest.approx(12 * 1.1, abs=0.01)


def test_all_tokens_of_a_text_come_from_one_frame_and_a_gap_has_two_at_most(ask):
    live, e, source, _ = ask(1.0, lambda q, frame: "long text")
    out = live.run(source, None, 300)
    texts = collections.defaultdict(list)
    for picture, _, at in e.looks:
        texts[picture].append(int((at - 100_000) // 200) - picture)                                   # the gaps after the frame of the picture
    assert len(texts) == 60 and all(k % 5 == 4 for k in texts)
    assert all(gaps == [0, 0, 1, 1, 2, 2, 3, 3] for k, gaps in texts.items() if k < 324)              # 4 gaps for 8 tokens
    assert all(x["ms"] < 800 for x in out["open_phrases"][0]["answers"])


def job(live, e, k, base=None):
    done = []
    j = e.open_phrase_job(k, e.clock.ms if base is None else base, live.writer.steps(HELD), done=done.append)
    live.s.release(j)
    return j, done


def test_the_picture_stays_when_its_place_in_the_ring_has_a_new_frame(ask):
    live, e, _, _ = ask(1.0, lambda q, frame: f"at {frame}")
    k = e.newest
    j, done = job(live, e, k)
    live.s.gap(e.clock.ms + 50)                                # two tokens
    assert j.next == 2
    for n in range(k + 1, k + e.ring + 1):                     # each place of the ring has a new frame
        e.full[n % e.ring] = e.held[n % e.ring] = n
    e.images(k + e.ring)                                       # the program of the images writes over its last output
    for i in range(4):
        live.s.gap(e.clock.ms + 150)
    assert done == [j] and j.data == (k, {"text": f"at {k}", "p": 0.9, "whole": True})


def test_a_frame_that_left_the_ring_before_the_first_token_is_a_miss(ask):
    live, e, _, _ = ask(1.0, lambda q, frame: "bag")
    j, done = job(live, e, e.newest - e.ring)
    live.s.gap(e.clock.ms + 150)
    assert done == [] and live.s.counts["open_phrase"].missed == 1 and j not in live.s.waiting


def test_a_lost_frame_is_a_miss_and_each_cycle_is_counted(ask):
    live, e, source, _ = ask(1.0, lambda q, frame: "bag", lose={34, 104, 150})
    out = live.run(source, None, 300)
    c = out["jobs"]["open_phrase_1"]
    assert c["missed"] == 2 and c["cycles"] + c["open_at_the_end"] == c["due"] and out["thresholds"]["T0"]["each_cycle_is_counted"]
    assert not {34, 104} & {x["frame"] for x in out["open_phrases"][0]["answers"]}


@pytest.mark.parametrize("factor", [4.4, 5.0])
def test_on_a_slow_gpu_the_open_phrases_miss_and_the_live_jobs_do_not(ask, factor):
    live, e, source, _ = ask(factor, lambda q, frame: "long text")
    out = live.run(source, None, 600)
    jobs = out["jobs"]
    assert jobs["open_phrase_1"]["missed"] > 100 and all(jobs[n]["missed"] == 0 for n in LIVE)
    assert out["thresholds"]["T0"]["each_cycle_is_counted"] and not out["thresholds"]["T0"]["gap_jobs_in_time_99"]
    assert any(m["type"] == "system.degraded" and m["job"] == "open_phrase_1" for m in live.messages)


def test_the_second_step_of_the_overload_rule_stops_the_open_phrases(ask):
    live, e, source, _ = ask(5.0, lambda q, frame: "long text", reduce=True)
    out = live.run(source, None, 900)                          # 3 minutes
    steps = [m["step"] for m in live.messages if "step" in m]
    assert steps == ["triggered_detection_off", "open_phrases_off"]
    off = next(m["t"] for m in live.messages if m.get("step") == "open_phrases_off")
    assert e.looks and max(at for _, _, at in e.looks) <= off + 1000                                  # the job that waits can end, and no new one starts
    assert out["jobs"]["open_phrase_1"]["cycles"] < out["jobs"]["open_phrase_1"]["due"] == 180
    assert all(out["jobs"][n]["missed"] == 0 for n in LIVE)


def test_an_empty_picture_gives_no_text_and_a_stream_gap_clears_the_stable_text(ask):
    live, e, source, _ = ask(1.0, lambda q, frame: "bag")
    frame = e.frame
    e.frame = lambda k, held: frame(k, held) | {"empty": 100 <= k < 130}
    answers = live.run(source, None, 300)["open_phrases"][0]["answers"]
    assert {x["frame"] for x in answers if x["text"] is None} == {104, 109, 114, 119, 124, 129}
    assert live.open_phrases[0]["stable"].text == "bag"
    live.frame(400, live.t0 + live.t + 2500, None)
    assert live.open_phrases[0]["stable"].text is None


def test_a_text_comes_only_after_a_yes_to_the_question_that_goes_first(ask):
    there = "Is there a person?"
    say = lambda q, frame: ("A" if frame < 100 else "B") if q == there else "long text"
    live, e, source, _ = ask(1.0, say, (f"{there} {HELD}",))
    out = live.run(source, None, 300)
    answers = out["open_phrases"][0]["answers"]
    assert out["jobs"]["open_phrase_1"]["missed"] == 0                  # 9 looks at most, and 2 in each of the 5 gaps
    assert {x["text"] for x in answers if x["frame"] < 100} == {"long tex"} and {x["text"] for x in answers if x["frame"] >= 100} == {None}
    assert parts(HELD) == (None, HELD) and parts(f"{there} {HELD}") == (there, HELD)


def test_a_question_that_does_not_fit_stops_the_start(ask, monkeypatch):
    monkeypatch.setattr(Letters, "start", lambda self, question: ([[1] * 58], [[7]]))
    with pytest.raises(ValueError, match="too long for an open phrase"):
        ask(1.0, lambda q, frame: "bag")


def test_a_run_with_no_open_phrase_stays_as_it_was(ask):
    live, e, source, calibration = ask(1.0, None, questions=())
    out = live.run(source, None, 100)
    assert out["open_phrases"] == [] and not e.looks and live.writer is None
    assert not any(n.startswith("open_phrase") for n in [*out["jobs"], *calibration["stages"]])


def test_the_highest_rate_counts_the_tokens(ask):
    live, e, _, calibration = ask(2.0, lambda q, frame: "bag")
    frame_ms = calibration["frame_job"]["p99"]
    assert e.highest_rate(frame_ms) > e.highest_rate(frame_ms, looks=8) > 0
