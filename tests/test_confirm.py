"""The summary of the test in which a second model confirms events."""
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")

from evals.search.check_confirm import summary


def test_the_summary_counts_events_and_questions():
    row = lambda q, group, stays: {"question": q, "group": group, "stays": stays}
    s = summary([row("a", "known", False), row("b", "known", True), row("b", "known", False), row("b", "other", True), row("c", "controls", False), row("d", "controls", True)])
    assert s["known_events_that_stay"] == [1, 3] and s["other_events_that_stay"] == [1, 1] and s["control_events_that_stay"] == [1, 2]
    assert s["controls_with_an_event"] == {"before": 2, "after": 1}
    assert s["questions_that_lost_all_known_events"] == ["a"]


def test_our_own_model_can_confirm_events(tmp_path, monkeypatch):
    """The model of the engine and an old result file, in which the test video has the name `source_s`."""
    import json

    from PIL import Image

    from evals.search import check_confirm
    from vqcore.pictures import picture_path
    file = picture_path(tmp_path, check_confirm.STREAM, 5000)
    file.parent.mkdir(parents=True)
    Image.new("RGB", (64, 36)).save(file, "JPEG")
    (tmp_path / "starts.json").write_text('{"test_video": 1000}')
    (tmp_path / "r.json").write_text(json.dumps({"controls": [], "true": [{"question": "Is it?", "other": [], "events": [["source_s 4", "source_s 4", 0.9]]}]}))
    seen = []
    monkeypatch.setattr(check_confirm, "Ours", lambda a, dtype: seen.append(a.low_bit) or (lambda question, pictures: [0.8]))
    out = tmp_path / "new" / "out.json"
    check_confirm.main(["--kind", "ours", "--model", "m", "--store", str(tmp_path), "--result", str(tmp_path / "r.json"), "--out", str(out)])
    assert seen == ["16"] and json.loads(out.read_text())["known_events_that_stay"] == [1, 1]
