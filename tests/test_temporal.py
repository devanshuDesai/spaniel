"""Order decisions, independent of how accurately a particular model detects each change."""
import json
import sqlite3

import pytest

from vqcore.temporal import EventOrder, Order, parse_order

RACE = "Did the car move before the lights went out?"


def test_parse_order():
    assert parse_order(RACE) == Order("Did the car move", "before", "the lights went out")
    assert parse_order("  did she leave,  AFTER   I arrived ") == Order("did she leave", "after", "I arrived")
    assert parse_order("Before the lights went out, Did the car move?") == parse_order(RACE)
    assert parse_order("Did the car stop before the line?") is None
    assert parse_order("Is the truck before the bend?") is None
    assert parse_order("Did it arrive after noon?") is None
    assert parse_order("How many cars are visible?") is None
    with pytest.raises(ValueError, match="two events"):
        parse_order("Did Alice leave after Bob came but before Carol left?")


def comparisons(k, first, second):
    return first <= k < first + 3, second <= k < second + 3


@pytest.mark.parametrize("first,second,relation,expected", [
    (5, 9, "before", True), (9, 5, "before", False), (9, 5, "after", True), (5, 9, "after", False),
    (5, 8, "before", True), (5, 7, "before", None), (5, 5, "after", None),
])
def test_order_latches_once(first, second, relation, expected):
    state = EventOrder(parse_order(RACE.replace("before", relation)))
    changes = [k for k in range(20) if state.sample(k, lambda: comparisons(k, first, second))]
    assert changes == [max(first, second) + 2]
    assert state.stable is expected
    state.reset()
    assert state.done and state.evidence() == {
        "relation": relation, "left_ms": (first - 3, first), "right_ms": (second - 3, second),
        "reason": "overlap" if expected is None else "ordered",
    }


def test_preroll_abstentions_and_gaps():
    state = EventOrder(parse_order(RACE))
    for k in range(13):
        assert not state.sample(k, lambda: comparisons(k, 3, 9))  # no pre-roll
    assert state.hits == [None, (6, 9)]
    state.reset()
    for k in range(13):
        assert not state.sample(k, lambda: (None, False) if k == 6 else comparisons(k, 5, 9))
    assert not state.done and state.evidence()["reason"] == "insufficient_evidence"


def test_watch_mixed_rows_reload_and_output(tmp_path):
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from vqcore.intervals import IntervalStore
    from vqengine.cli import output_line
    from vqengine.memory import STREAM
    from vqengine.questions import count_digits, order_votes, yes_no
    from vqengine.watch import Answers

    assert order_votes([[.34, .35, .31], [.01, .01, .98]]) == (None, None)
    store = IntervalStore(str(tmp_path / "answers.sqlite"))
    rows = {RACE: yes_no(RACE), "Count?": count_digits("Count?")}
    a = Answers(rows, 200, store)
    seen = []

    def compare(gap, probes):
        assert gap == 3
        assert "car move" in probes[0]["suffix"] and "lights went out" in probes[1]["suffix"]
        return [torch.eye(3)[int(not value)] for value in comparisons(k, 5, 9)]

    for k in range(16):
        if k == 8:
            rows["Count?"] = count_digits("How many?")
            a, _ = a.revise(rows, 200 * k, 200)
        changes = a.frame(200 * k, [torch.tensor([0., 1., 0.]), torch.eye(10)[2]], compare=compare)
        seen.extend(changes)
    event, = [c for c in seen if c.question == RACE]
    assert any(c.answer == "2" for c in seen)
    assert output_line(event, "binary") == "1"
    data = json.loads(output_line(event, "json"))
    assert data["answer"] == "yes" and data["p"] is None
    assert data["evidence"]["left_ms"] == [400, 1000] and data["evidence"]["right_ms"] == [1200, 1800]
    assert not a.unresolved(3300)
    revised = RACE.replace("before", "after")
    b, retired = a.revise({revised: yes_no(revised)}, 3400, 200)
    assert any(c.question == RACE and c.answer is None for c in retired)
    assert b.unresolved(3500)[0].evidence["reason"] == "insufficient_evidence"
    entry, = [r for r in IntervalStore.read(tmp_path / "answers.sqlite", STREAM) if r.question == RACE]
    assert (entry.value, entry.t_on, entry.t_off) == (True, 2200, 3400)
    store.db.close()


@pytest.mark.parametrize("break_at,second,reason", [("empty", 14, "insufficient_evidence"), ("gap", 14, "insufficient_evidence"),
                                                    (None, 7, "overlap"), (None, 40, "insufficient_evidence")])
def test_watch_unknown(break_at, second, reason):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from vqengine.cli import output_line, parse_args, rows
    from vqengine.watch import Answers
    a = Answers(rows(parse_args(["--output=binary", RACE])), 200)
    events = []
    for k in range(18):
        def compare(gap, probes):
            return [[1, 0, 0] if v else [0, 1, 0] for v in comparisons(k, 5, second)]
        events += a.frame(200 * k, [None], k == 8 and break_at == "empty", compare, k == 8 and break_at == "gap")
    event, = events + a.unresolved(3600)
    assert output_line(event, "binary") is None
    assert json.loads(output_line(event, "json"))["answer"] is None
    assert event.evidence["reason"] == reason


def test_ask_reads_recent_pairs_in_order(tmp_path, monkeypatch, capsys):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from vqengine import ask, cli
    from vqengine.memory import PICTURES, STREAM
    from vqengine.models import DECISION
    (tmp_path / DECISION).mkdir()
    db = sqlite3.connect(tmp_path / PICTURES)
    db.execute("CREATE TABLE pictures(stream, t)")
    db.executemany("INSERT INTO pictures VALUES(?,?)", [(STREAM, t * 200) for t in reversed(range(66))])
    db.commit()
    db.close()

    class Model:
        def __init__(self, *args, **kwargs):
            pass

        def prepare(self, rows, **kwargs):
            assert kwargs["n_images"] == len(rows) == 2

        def eval(self):
            return self

        def pixels(self, images):
            return images

        def __call__(self, images):
            first, last = images
            assert last - first == 600 and first >= 400
            return [([1, 0, 0] if first < change <= last else [0, 1, 0], 1.) for change in (2400, 1400)]

        def answers(self, result):
            return result

    monkeypatch.setattr(ask, "FramePass", Model)
    monkeypatch.setattr(ask, "FixedFramePass", Model)
    monkeypatch.setattr(ask, "stored_picture", lambda folder, stream, t: t)
    args = ["ask", str(tmp_path), RACE, "--models-dir", str(tmp_path)]
    cli.main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["answer"] == "no" and result["range_truncated"] and result["pictures_in_range"] == 66
    assert result["evidence"]["right_ms"] == [800, 1400]
    monkeypatch.setattr(ask, "stored_picture", lambda folder, stream, t: None if t == 2000 else t)
    cli.main(args)
    assert json.loads(capsys.readouterr().out)["answer"] == "unknown"
    with pytest.raises(SystemExit, match="cannot use"):
        cli.main([*args, "--find", "car"])


def test_cached_comparison_matches_two_images(monkeypatch, tmp_path):
    """Check the real Qwen layers with tiny random weights. No tokenizer or downloaded model needed."""
    from types import SimpleNamespace

    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from transformers import Qwen3VLConfig, Qwen3VLForConditionalGeneration

    from vqengine import engine
    from vqengine.library import FramePass
    from vqengine.questions import TAIL, order_rows

    class Tokenizer:
        pad_token_id = 0

        def convert_tokens_to_ids(self, token):
            return {"<|vision_end|>": 4, "<|image_pad|>": 1, "<|video_pad|>": 2}[token]

        def encode(self, text, **kwargs):
            return [5 + sum(map(ord, word)) % 240 for word in text.split()]

    class Processor:
        tokenizer = Tokenizer()

        def apply_chat_template(self, messages, **kwargs):
            items = messages[-1]["content"]
            n = len(items) - 1
            ids = torch.tensor([[20] + ([3] + [1] * 144 + [4]) * n + self.tokenizer.encode(items[-1]["text"] + TAIL)])
            return dict(input_ids=ids, attention_mask=torch.ones_like(ids), mm_token_type_ids=(ids == 1).long(),
                        image_grid_thw=torch.tensor([[1, 18, 32]] * n))

    config = Qwen3VLConfig(
        text_config=dict(vocab_size=256, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
                         head_dim=16, rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "mrope_section": [3, 3, 2]}),
        vision_config=dict(depth=2, hidden_size=32, intermediate_size=64, num_heads=2, out_hidden_size=32, deepstack_visual_indexes=[0], num_position_embeddings=576),
        image_token_id=1, video_token_id=2, vision_start_token_id=3, vision_end_token_id=4)
    with torch.random.fork_rng(devices=[]), torch.no_grad():
        torch.random.default_generator.manual_seed(123)
        fp = FramePass(None, model=Qwen3VLForConditionalGeneration(config), processor=Processor())
        monkeypatch.setattr(engine, "Models", lambda *args: SimpleNamespace(framepass=lambda: fp))
        e = engine.Engine(engine.Setup(tmp_path, torch.device("cpu"), mode="none"), parts=("frame", "order"))
        pixels = torch.randn(2, 576, 1536)
        for frame, patch in zip((e.ring - 1, e.ring + 2), pixels):
            e.held[frame % e.ring] = e.newest = frame
            e.slot.fill_(frame % e.ring)
            e.ask[e.budget](patch)
        cached = e.compare(3, order_rows(parse_order(RACE)))
        fixed = e.pair.fixed
        fresh = fixed.answers(fixed(pixels.flatten(0, 1)))
        for p, (q, _) in zip(cached, fresh, strict=True):
            torch.testing.assert_close(p, q)
