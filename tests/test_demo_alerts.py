import json
import shutil
from pathlib import Path

import pytest

from examples.alerts import CAT, LINE, RED, alerts


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="camera clips require ffmpeg")
@pytest.mark.parametrize(("scene", "expected"), [
    ("warehouse", ["0", "1", "2", "1", "0"]),
    ("parking", ["no", "yes", "no"]),
    ("conveyor", ["no", "yes", "no", "yes", "no"]),
])
def test_viewer_matches_camera_clips(scene, expected):
    from examples.replay import QUESTIONS, replay

    saved = Path(__file__).parents[1] / "examples" / "samples.js"
    data = json.loads(saved.read_text().removeprefix("const samples = ").strip().removesuffix(";"))[scene]
    assert data["question"] == QUESTIONS[scene]
    actual = list(replay(scene))

    # ffmpeg versions can disagree on the exact edges of a color region.
    def changes(frames):
        return [(p["ms"], p["answer"]) for i, p in enumerate(frames) if p["answer"] != (frames[i-1]["answer"] if i else None)]

    assert [a for _, a in changes(actual)] == expected
    assert len(actual) == len(data["frames"])
    for j in range(len(data["presets"]) - 1):
        def series(records):
            return changes([{"ms": f["ms"], "answer": f["other"][j]} for f in records])
        assert len(series(actual)) > 1
        for (t, a), (u, b) in zip(series(actual), series(data["frames"]), strict=True):
            assert a == b and abs(t - u) <= 200
    if scene == "warehouse":
        assert actual[28]["other"] == ["orange", "no"]
        assert actual[44]["other"] == ["orange", "yes"]
    for (t, a), (u, b) in zip(changes(actual), changes(data["frames"]), strict=True):
        assert a == b and abs(t - u) <= 200


def row(second, question, answer):
    return {"time": f"2026-12-29T12:00:{second:02d}+00:00", "question": question, "answer": answer}


def test_grid_requires_fresh_red_and_a_crossing():
    before, red, after = row(0, LINE, "no"), row(1, RED, "yes"), row(3, LINE, "yes")
    for rows in ([red, after], [before, after], [before, red, row(9, LINE, "yes")],
                 [before, red, row(2, RED, None), after], [before, red, row(2, RED, "no"), after],
                 [before, red, row(2, LINE, None), after]):
        assert not list(alerts(rows, "grid"))
    assert len(list(alerts([before, red, after, row(4, LINE, "no"), row(5, LINE, "yes")], "grid"))) == 1


def test_kitchen_ignores_other_questions_and_waits_for_clear_counter():
    rows = [row(i, CAT, value) for i, value in enumerate(["yes", "yes", None, "yes", "no", "yes"])]
    assert [a["time"] for a in alerts([row(0, RED, "yes"), *rows], "kitchen")] == [rows[0]["time"], rows[-1]["time"]]


def test_notification_is_opt_in_and_text_only(monkeypatch):
    import io
    import sys
    from unittest.mock import MagicMock

    from examples import alerts as listener

    topic = "https://notify.example/test"
    post = MagicMock()
    monkeypatch.setattr(listener, "urlopen", post)
    for extra in ([], ["--ntfy", topic]):
        monkeypatch.setattr(sys, "argv", ["alerts.py", "kitchen", *extra])
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(row(1, CAT, "yes"))))
        listener.main()
        if not extra:
            post.assert_not_called()
    post.assert_called_once()
    request = post.call_args.args[0]
    assert request.full_url == topic
    assert request.data == b"Cat on the counter."


def test_onboard_prompt_file_matches_review_listener():
    from examples.alerts import ONBOARD
    from vqengine.cli import file_rows
    prompts = Path(__file__).parents[1] / "examples" / "onboard.txt"
    assert list(file_rows(prompts.read_text())) == [RED, ONBOARD]
    events = [row(0, ONBOARD, "no"), row(1, RED, "yes"), row(2, ONBOARD, "yes")]
    assert not list(alerts(events, "grid"))
    assert [e["action"] for e in alerts(events, "onboard")] == ["review"]
    events.insert(2, row(2, RED, "no"))
    assert not list(alerts(events, "onboard"))
