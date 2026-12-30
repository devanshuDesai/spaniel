"""The ideas of the hands-on trial: the known answers fit the questions, and the score is correct."""
import copy
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from evals.trial.ideas import IDEAS
from evals.trial.replay import follow, replay
from evals.trial.run import check, remember
from evals.trial.score import known, question, tracks
from vqcore.intervals import IntervalRevision, IntervalStore
from vqengine.models import DECISION
from vqengine.questions import choice, count_digits, label, options, raw_value, yes_no

ALL = [(n, q, row, spans, d["seconds"]) for n, d in IDEAS.items() for part in ("rows", "window", "motion") for q, (row, spans) in d.get(part, {}).items()]


@pytest.mark.parametrize("name,q,row,spans,seconds", ALL, ids=[f"{a[0]}.{a[1]}" for a in ALL])
def test_known_answers_fit_the_question(name, q, row, spans, seconds):
    end = 0
    for a, b, v in spans:
        assert end <= a < b <= seconds + 1e-6
        end = b
        for x in known(row, spans, a)[0]:
            assert x in options(row)
    assert len(options(row)) == row["n"]


@pytest.mark.parametrize("name", IDEAS)
def test_an_idea_fits_the_engine(name):
    d = IDEAS[name]
    assert len(d["rows"]) <= 7 and len(d.get("window", {})) <= 4 and len(d["heat"]) <= 4
    rows = {q: v[0] for part in ("rows", "window", "motion") for q, v in d.get(part, {}).items()}
    assert len(rows) == sum(len(d.get(part, {})) for part in ("rows", "window", "motion"))
    for _, op, a, b, good in d.get("memory", ()):
        pairs = (a, b) if op == "order" else () if op == "during" else ((a, b),)
        for q, v in pairs:
            assert label(rows[q], raw_value(rows[q], v)) in options(rows[q])
        assert good[0] <= good[1]


def test_values_go_to_the_recorder_and_back():
    assert raw_value(choice("x", ["a", "b"]), "b") == "o1" and label(choice("x", ["a", "b"]), "o1") == "b"
    assert label(yes_no("x"), raw_value(yes_no("x"), False)) == "no" and label(count_digits("x"), 7) == "7" and label(yes_no("x"), None) is None


def test_score_waits_for_the_stable_answer_and_uses_the_rules_of_the_engine():
    row, frame = yes_no("x"), lambda p, stable, **k: {"p": {"q": p}, "stable": {"q": stable}, **k}
    frames = [frame([0.9, 0.1, 0.0], "yes")] * 10 + [frame([0.1, 0.2, 0.7], None)] * 10
    s = question(row, [(0, 2, True), (2, 4, (False, None))], frames, "q")
    assert (s["raw"], s["n"], s["stable"], s["n_stable"]) == (1.0, 20, 1.0, 8)
    s = question(row, [(0, 4, True)], frames, "q")
    assert (s["raw"], s["stable"]) == (0.5, round(4 / 14, 3))
    s = question(row, [(0, 2, True), (2, 4, False)], frames, "q")
    assert (s["raw"], s["stable"]) == (1.0, 0.5)              # "cannot tell" is the best option, and "no" comes before "yes"
    s = question(yes_no("x", abstain=True), [(0, 2, True), (2, 4, None)], frames, "q")
    assert (s["raw"], s["stable"]) == (1.0, 1.0)
    s = question(row, [(0, 4, None)], [frame([0.0, 1.0, 0.0], None, empty=True)] * 20, "q")
    assert (s["raw"], s["stable"]) == (1.0, 1.0)              # a dead camera


def test_score_of_a_question_on_motion():
    row, spans = IDEAS["ball"]["motion"]["path"]
    frames = [{"p": {}, "motion": "to the right" if k < 20 else None, "stable": {"path": "to the right"}} for k in range(30)]
    s = question(row, spans, frames, "path", moves=True)
    assert (s["n"], s["raw"], s["stable"]) == (20, 0.5, 1.0)


def test_memory_questions():
    store = IntervalStore()
    put = lambda i, q, v, a, b: store.write("demo", IntervalRevision(i, 1, "closed", q, v, a, None, b, "value_changed"), 0)
    put("1", "light", "o0", 0, 10_000), put("2", "light", "o2", 10_400, 20_000), put("3", "light", "o0", 24_000, 36_000), put("4", "light", "o2", 36_400, 48_000)
    put("5", "closed", True, 14_400, 30_400), put("6", "night", True, 26_400, 40_400)
    assert [m["right"] for m in remember(store, IDEAS["street"], 48_001)] == [True] * 4
    assert [m["answer"] for m in remember(store, IDEAS["street"], 48_001)] == [2, 16.0, True, 26.4]
    assert not any(m["right"] for m in remember(IntervalStore(), IDEAS["street"], 48_001))


def test_a_replay_gives_the_same_result_again():
    frames = [{"p": {"count": [0.0] * n + [1.0] + [0.0] * (9 - n), "more": [0.1, 0.2, 0.7]}} for n in [3] * 20 + [0] * 20]
    one = replay("dots", {"window": [], "frames": copy.deepcopy(frames)})
    again = replay("dots", copy.deepcopy(one))
    assert one == again and one["frames"][10]["stable"] == {"count": "3", "more": "no"} and one["frames"][-1]["stable"]["count"] == "0"
    dead = replay("dots", {"window": [], "frames": [{**f, "empty": k >= 20} for k, f in enumerate(copy.deepcopy(frames))]})
    assert dead["frames"][15]["stable"]["more"] == "no" and dead["frames"][-1]["stable"]["more"] is None


def test_a_replay_removes_a_track_that_the_present_rules_do_not_start():
    car, van = [800, 150, 1100, 280], [900, 700, 1900, 1080]
    seen = lambda k, score, take, present, box: {"frame": k, "labels": ["van"], "boxes": [box], "scores": [score], "take": [take], "present": present}
    frames = [{"tracks": {**({"1": car} if k >= 2 else {}), **({"2": [x - 10 * (k - 12) for x in van[:1]] + van[1:]} if k >= 12 else {})}, "motion": None} for k in range(30)]
    result = {"frames": frames, "found": [seen(1, 0.505, True, None, car), seen(6, 0.5, False, False, car), seen(11, 0.8, True, True, van), seen(16, 0.8, True, True, van)]}
    follow("van", result)
    assert [list(f["tracks"]) for f in result["frames"]] == [[]] * 12 + [["2"]] * 18
    assert result["frames"][20]["motion"] is None and result["frames"][25]["motion"] == "to the left"
    before = copy.deepcopy(result)
    follow("van", result)
    assert result == before


def test_score_of_the_tracks():
    frames = lambda n: [{"tracks": dict.fromkeys(range(n)) if 90 <= k <= 176 else {}} for k in range(225)]      # "stairs": two persons from second 21.3 to 28
    assert [tracks("stairs", frames(n)) for n in (0, 1, 2)] == [0.5, 0.5, 1.0] and tracks("arrival", frames(1)) is None


def test_each_question_fits_the_compiled_shapes():
    folder = Path(__file__).parents[1] / "models" / DECISION
    if not folder.exists():
        pytest.skip("the tokenizer is not here")
    from transformers import AutoTokenizer
    check(AutoTokenizer.from_pretrained(folder), IDEAS)


def test_the_short_events_and_their_score():
    from evals.trial.short_events import LENGTHS, POSITIONS, SPACE, events, judge
    planted, end = events()
    assert len(planted) == len(LENGTHS) * len(POSITIONS) and all(b[0] - a[0] > 2000 + a[1] for a, b in zip(planted, planted[1:])) and end >= planted[-1][0] + SPACE - 200
    assert judge([3000, 5900], [(3000, 100), (6000, 200), (9000, 300)], 100) == ([True, True, False], 0)
    assert judge([4000], [(3000, 100)], 100) == ([False], 1)


def test_the_score_uses_the_rate_of_the_run():
    from evals.trial.score import idea, rate
    row = yes_no("Is there a dog?")
    ideas = {"x": {"rows": {"dog": (row, [(0, 5, False), (5, 10, True)])}}}
    frame = lambda yes: {"p": {"dog": [0.9, 0.05, 0.05] if yes else [0.05, 0.9, 0.05]}, "stable": {"dog": "yes" if yes else "no"}}
    result = {"frames": [frame(k >= 50) for k in range(100)], "window": [], "about": {"frame_rate": 10}}
    assert rate(result) == 10 and rate({}) == 5
    assert idea("x", result, ideas)["dog"]["raw"] == 1.0 and idea("x", {**result, "about": {}}, ideas)["dog"]["raw"] == 0.5


def test_no_question_has_an_answer_on_an_empty_picture():
    from vqengine.questions import choice, count_digits, readout
    for row in (yes_no("x"), count_digits("x"), choice("x", ["red", "blue"])):
        assert readout(row, torch.eye(row["n"])[0], empty=True) == (None, None, None) != readout(row, torch.eye(row["n"])[0])


def test_the_check_with_another_model_keeps_no_gradients():
    import types

    from PIL import Image

    from evals.search.picture_models import by_model
    seen = []
    asker = types.SimpleNamespace(read=lambda t: Image.new("RGB", (8, 8)))
    check = by_model(asker, lambda question, pictures: (seen.append(torch.is_grad_enabled()) or 0.5 for _ in pictures))("x")
    assert check([0, 1]) == [0.5, 0.5] and seen == [False, False]
