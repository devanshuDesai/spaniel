"""Public question contracts, typed values and persistent identities. No weights or GPU."""
import json
import sqlite3

import numpy as np
import pytest

from vqcore.api import Event, Filter, Question, Result
from vqcore.intervals import IntervalStore
from vqengine.answers import Answers
from vqengine.cli import QuestionFile, file_rows, main, output_line, parse_args, rows
from vqengine.registry import compile_questions

YES = np.array([.94, .05, .01])
NO = np.array([.04, .92, .04])
ABSTAIN = np.array([.04, .04, .92])


@pytest.mark.parametrize("bad", [
    {}, {"id": "bad id"}, {"text": " "}, {"id": "a" * 65}, {"type": "spot"}, {"options": ["unexpected"]},
    {"filter": {"votes": True}}, {"filter": {"window_ms": 0}}, {"filter": {"unknown": 1}}, {"filter": True},
    {"threshold": .5}, {"threshold": float("nan")}, {"threshold": True}, {"type": "choice", "options": "ab"},
    {"type": "choice", "options": ["a", "a"]}, {"type": "choice", "options": ["yes; no", "no"]},
    {"type": "choice", "options": [1, 2]}, {"type": "count", "cooldown_ms": 0}, {"heatmap": True},
    {"type": "points", "heatmap": "yes"}, {"type": "moment", "filter": {}}, {"type": "moment", "cooldown_ms": -1},
    {"type": "boxes", "threshold": -.1}, {"text": "Did red turn on before blue turned off?", "filter": {}},
    {"text": "\ud800"}, {"extra": 123},
])
def test_invalid_questions(bad):
    with pytest.raises(ValueError):
        Question.from_dict({"id": "gate", "text": "Is it open?", **bad} if bad else bad)


def test_flag_and_file_forms_agree():
    argv = ["watch", "-", "-q", "[open] Is the gate open?", "--count", "[workers] How many people?",
            "--choice", "[light] Signal? red, green", "--moment", "[close] Gate closed", "--cooldown-ms", "700",
            "--boxes", "[box] gate", "--points", "[pin] gate", "--heatmap", "--votes", "1", "--hold-ms", "0", "--threshold", ".75"]
    questions = [
        Question("open", "Is the gate open?", filter=Filter(1, hold_ms=0), threshold=.75),
        Question("workers", "How many people?", "count", filter=Filter(1, hold_ms=0), threshold=.75),
        Question("light", "Signal?", "choice", ["red", "green"], filter=Filter(1, hold_ms=0), threshold=.75),
        Question("close", "Gate closed", "moment", threshold=.75, cooldown_ms=700),
        Question("box", "gate", "boxes", threshold=.75, heatmap=True),
        Question("pin", "gate", "points", threshold=.75, heatmap=True)]
    a = parse_args(argv)
    text = """yes [open] Is the gate open?
count [workers] How many people?
choice [light] Signal? red, green
moment [close] Gate closed
boxes [box] gate
points [pin] gate"""
    assert rows(a) == file_rows(text, a) == file_rows(json.dumps([q.to_dict() for q in questions])) == compile_questions(questions)


@pytest.mark.parametrize("tokens", [
    ["-q", "[id] A?", "--count", "[id] C?"], ["-q", "[missing"], ["-q", "[] empty"],
    ["-q", "q", "--heatmap"], ["--moment", "q", "--votes", "1"], ["--moment", "q", "--output", "int"],
    ["--count", "q", "--cooldown-ms", "1"], ["-q", "A?", "--output", "binary", "--raw"], ["-q", "A?", "--reconnect", "1"],
    ["--points", "car", "--output", "binary"], ["-q", "Did it rain before it snowed?", "--threshold", ".75"],
])
def test_incompatible_flags(tokens):
    with pytest.raises(ValueError):
        rows(parse_args(["watch", "-", *tokens]))


def test_atomic_named_edits_preserve_old_text_and_history(tmp_path, capsys):
    db = tmp_path / "answers.sqlite"
    # Simulate a pre-API memory. Check read-only access before a writer migrates it.
    with sqlite3.connect(db) as old:
        old.execute("CREATE TABLE intervals(id TEXT PRIMARY KEY, stream TEXT, question TEXT, question_version INTEGER, value TEXT,"
                    " t_on INTEGER, t_off INTEGER, t_onset INTEGER, end_cause TEXT, source TEXT DEFAULT 'live', written_ms INTEGER)")
        old.execute("INSERT INTO intervals VALUES ('old', 'camera','Legacy?', 1,'False',1,2,1,'value_changed','live',2)")
    old.close()
    assert IntervalStore.read(db, "camera")[0].question_id is None
    file = tmp_path / "questions.json"
    file.write_text('[{"id":"gate","text":"Open?"},{"id":"held","text":"Visible?"}]')
    edits = QuestionFile(file)
    store = IntervalStore(str(db))
    a = Answers(edits.initial, 200, store)
    for k in range(3):
        changes = a.frame(k * 200 + 100, [YES, YES], raw=True)
    assert a.raw["gate"].value is True
    assert json.loads(output_line(changes[0], "json"))["id"] == "gate"
    file.write_text('[{"id":"gate","text":"Shut?"},{"id":"gate","text":"Duplicate?"}]')
    assert edits.poll(a.questions, lambda _: pytest.fail("invalid edit registered")) is None
    assert "keeping previous" in capsys.readouterr().err
    file.write_text('[{"id":"gate","text":"Shut?"},{"id":"held","text":"Visible?"}]')
    updated = edits.poll(a.questions, lambda _: None)
    a, cleared = a.revise(updated, 600, 200)
    assert [(e.id, e.question, e.answer, e.reason) for e in cleared] == [("gate", "Open?", None, "config_changed")]
    for k in range(3):
        changes = a.frame(700 + 200 * k, [NO, YES])
    assert [(e.id, e.answer) for e in changes] == [("gate", "no")]
    a.end(1300)
    store.db.close()
    main(["history", str(tmp_path)])
    recorded = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["question"] for e in recorded if e.get("id") == "gate"] == ["Open?", "Shut?"]
    assert len([e for e in recorded if e.get("id") == "held"]) == 1
    assert "id" not in recorded[0] and recorded[0]["value"] is False


def test_raw_types_thresholds_and_expiry():
    f = Filter(1, hold_ms=0, ttl_ms=250)
    a = Answers(compile_questions([Question("a", "Open?", threshold=.8, filter=f), Question("b", "Count?", "count", filter=f),
                                  Question("c", "Color?", "choice", ("red", "blue", "cannot tell"), threshold=.8, filter=f)]), 200)
    changes = a.frame(0, [np.array([.7, .3, 0]), np.eye(10)[0], ABSTAIN], raw=True)
    assert [e.value for e in a.raw.values()] == [True, 0, "cannot tell"]
    assert [c.id for c in changes] == ["b"]  # threshold and cannot tell suppress votes only
    result = Result(0, 0, a.raw, tuple(c.event() for c in changes))
    assert Result.from_dict(json.loads(json.dumps(result.to_dict()))) == result
    assert type(result.changes[0].value) is int
    assert a.frame(200, [NO, np.eye(10)[1], YES], raw=True)[0].event().value is False
    assert all(isinstance(v, Event) for v in a.raw.values())
    assert not a.tick(449)
    assert all(c.answer is None and c.reason == "ttl" and c.t == 450 for c in a.tick(450))
    a.frame(500, [NO, NO, YES], True, raw=True)
    assert all(v.value is None for v in a.raw.values())


@pytest.mark.parametrize("kind,winner,expected", [
    ("yes_no", 0, True), ("yes_no", 1, False), ("count", 1, 1), ("choice", 0, "red")
])
@pytest.mark.parametrize("threshold,score,accepted", [
    (.6, .59997, False), (.6, .6, True), (.60003, .60004, True), (1., .99999, False)
])
def test_compare_full_precision_before_rounding_confidence(kind, winner, expected, threshold, score, accepted):
    options = ("red", "green") if kind == "choice" else ()
    q = Question("signal", "Signal?", kind, options, threshold=threshold, filter=Filter(votes=1))
    a = Answers(compile_questions([q]), 200)
    p = np.zeros({"yes_no": 3, "choice": 2, "count": 10}[kind])
    p[winner], p[1 - winner] = score, 1 - score
    changes = a.frame(0, [p], raw=True)
    assert a.raw["signal"].value == expected
    assert a.raw["signal"].confidence == round(score, 4)
    assert bool(changes) is accepted


@pytest.mark.parametrize("score,expected", [(.59997, None), (.6, True), (.60004, True)])
def test_moment_vote_uses_unrounded_confidence(score, expected):
    a = Answers(compile_questions([Question("bell", "A bell moved", "moment", threshold=.6)]), 200)
    for t in (0, 200, 400, 600):
        changes = a.frame(t, [None], compare=lambda *_: [np.array([score, 1 - score, 0.])], raw=True)
    assert a.raw["bell"].confidence == .6
    assert a.raw["bell"].value is expected
    assert bool(changes) is (expected is True)


def test_moment_is_a_pulse_with_a_local_evidence_window(tmp_path):
    store = IntervalStore(str(tmp_path / "events"))
    a = Answers(rows(parse_args(["watch", "-", "--moment", "[drop] Box landed", "--output=binary", "--cooldown-ms", "1000"])), 200, store)
    seen = []
    votes = iter([YES, YES, NO, ABSTAIN, NO, YES, NO, NO, YES])
    for k in range(12):
        changes = a.frame(k * 200, [NO], compare=lambda *_: [next(votes)], raw=True)
        if k < 3:
            assert a.raw["drop"].value is None
        if k == 4:
            assert a.raw["drop"].value is True and not changes
        seen.extend(changes)
    assert [e.t for e in seen] == [600, 2200]
    assert [e.evidence["window_ms"] for e in seen] == [(0, 600), (1600, 2200)]
    assert all(output_line(e, "binary") == "1" for e in seen)
    assert all(e.event().value is True for e in seen)
    assert [(r.t_on, r.t_off, r.end_cause) for r in IntervalStore.read(tmp_path / "events", "camera", 600)] == [(600, 600, "moment"), (2200, 2200, "moment")]
    assert store.mark_deleted("camera", 600, 2200, 2500) == 1
    assert [r.t_on for r in IntervalStore.read(tmp_path / "events", "camera", 600)] == [2200]
    for k in range(12, 15):
        assert not a.frame(k * 200, [YES], gap=k == 12, raw=True)
    assert not a.unresolved(3000)
    store.db.close()


@pytest.mark.parametrize("break_kind", ["gap", "blank", "disconnect"])
@pytest.mark.parametrize("cooldown_ms", [0, 3000])
def test_moment_requires_rearming_even_after_discontinuities(break_kind, cooldown_ms):
    rows = compile_questions([Question("bell", "A bell moved", "moment", cooldown_ms=cooldown_ms)])
    a = Answers(rows, 200)

    def sample(t, vote=YES, **kwargs):
        return a.frame(t, [None], compare=lambda *_: [vote], **kwargs)

    for t in range(0, 600, 200):
        assert not sample(t)
    assert sample(600)[0].answer == "yes"
    if break_kind == "disconnect":
        a, _ = a.revise(rows, 800, 200, disconnect=True)
    elif break_kind == "blank":
        assert not sample(800, empty=True)
    assert not sample(1000, gap=break_kind == "gap")
    for t in range(1200, 1800, 200):
        assert not sample(t)                  # no negatives since the first pulse
    assert not sample(1800, NO) and not sample(2000, NO)
    assert bool(sample(2200)) is (cooldown_ms == 0)
    for t in range(2400, 3600, 200):
        assert not sample(t, NO)
    assert sample(3600)[0].answer == "yes"


@pytest.mark.parametrize("break_kind", ["gap", "blank", "disconnect", "abstain"])
@pytest.mark.parametrize("completed", [False, True])
def test_moment_remembers_only_completed_rearm(break_kind, completed):
    rows = compile_questions([Question("bell", "A bell moved", "moment", cooldown_ms=0)])
    a = Answers(rows, 200)

    def sample(t, vote, **kwargs):
        return a.frame(t, [None], compare=lambda *_: [vote], **kwargs)

    for t in (0, 200, 400):
        assert not sample(t, NO)
    assert sample(600, YES)
    assert not sample(800, NO if completed else YES)
    assert not sample(1000, NO)
    if break_kind == "disconnect":
        a, _ = a.revise(rows, 1200, 200, disconnect=True)
    elif break_kind == "blank":
        assert not sample(1200, YES, empty=True)
    elif break_kind == "abstain":
        assert not sample(1200, ABSTAIN)
    if break_kind != "abstain":
        for t in (1400, 1600, 1800):
            assert not sample(t, YES, gap=t == 1400 and break_kind == "gap")
    # One negative on each side of a break is insufficient. A pair before
    # the break leaves the detector ready even for the first positive after it.
    t = 2000 if break_kind != "abstain" else 1400
    if not completed:
        assert not sample(t, NO)
        t += 200
    assert bool(sample(t, YES)) is completed


def test_expired_votes_during_a_stall_never_emit_or_write_an_interval(tmp_path):
    store = IntervalStore(str(tmp_path / "events"))
    f = Filter(votes=2, window_ms=5000, ttl_ms=300, hold_ms=1000)
    a = Answers(compile_questions([Question("gate", "Open?", filter=f)]), 200, store)
    for t in (0, 200, 400, 600, 800):
        a.frame(t, [YES], empty=t == 400)
    assert not a.tick(1800)
    a.end(1800)
    intervals = IntervalStore.read(tmp_path / "events", "camera")
    assert [(r.t_on, r.t_off) for r in intervals] == [(200, 500)]
    store.db.close()


def test_filter_capacity_and_prompt_limits():
    with pytest.raises(ValueError, match="short"):
        Filter(votes=3, window_ms=400).debounce(200)
    assert Filter(votes=7).debounce(200).window_ms == 1400
    with pytest.raises(ValueError, match="4 distinct"):
        compile_questions(Question(str(i), str(i), "points") for i in range(5))
    with pytest.raises(ValueError, match="limit of 8"):
        compile_questions(Question(str(i), "q") for i in range(9))
    with pytest.raises(ValueError, match="duplicate"):
        compile_questions([Question("gate", "Is it open?")] * 2)


def test_votes_do_not_survive_expiry_inside_a_long_window():
    f = Filter(votes=2, ttl_ms=300, window_ms=5000, hold_ms=200)
    a = Answers(compile_questions([Question("door", "Open?", filter=f)]), 200)
    assert not a.frame(0, [YES])
    assert a.frame(200, [YES])[0].answer == "yes"
    assert a.tick(500)[0].reason == "ttl"
    assert not a.tick(800)
    assert not a.frame(1000, [YES])
    assert a.frame(1200, [YES])[0].answer == "yes"
    with pytest.raises(ValueError, match="ttl_ms"):
        Filter(votes=2, ttl_ms=200).debounce(200)
