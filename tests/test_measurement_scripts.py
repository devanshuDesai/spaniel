"""The rules inside the measurement scripts. No model."""
import json
import random
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from PIL import Image

from benchmarks import check_equal
from vqengine.live_tracks import LiveTracks


def test_one_step_moves_each_value_to_a_neighbor():
    """A product with 1 + 2**-23 is not one step: 1.75 moves by two numbers, and 0 does not move."""
    x = torch.tensor([1.75, 1.0, -1.0, 0.0, 0.1, -3.7]).repeat(200)
    y = check_equal.one_step(x, torch.Generator().manual_seed(0))
    up, down = torch.nextafter(x, torch.full_like(x, torch.inf)), torch.nextafter(x, torch.full_like(x, -torch.inf))
    assert ((y == up) | (y == down)).all() and (y != x).all()
    assert 0.4 < float((y == up).float().mean()) < 0.6


def test_an_output_file_holds_one_configuration(tmp_path):
    f, here = tmp_path / "x.json", {"bits": 32, "torch": "a"}
    assert check_equal.older(f, here, ["frame"]) == here
    f.write_text(json.dumps({**here, "frame": {"rule": "old"}, "gap": {"rule": "good"}}))
    assert check_equal.older(f, here, ["frame"]) == {**here, "gap": {"rule": "good"}}  # the section that runs now starts empty
    with pytest.raises(SystemExit):
        check_equal.older(f, {**here, "bits": 16}, ["frame"])


@pytest.mark.parametrize("section", ["frame_section", "gap_section"])
@pytest.mark.parametrize("bits", [16, 32])
def test_the_reference_leaves_the_memory_before_the_other_sides_load(monkeypatch, section, bits):
    """Three copies of the 4B model, one of them in 32-bit, do not fit on a GPU with 32 GB."""
    alive, saved = set(), []

    class Source:
        def __init__(self, *_, **__):
            self.k = -1

        def next(self):
            self.k += 1
            return Image.new("RGB", (64, 36), (self.k, 0, 0))

        def close(self):
            pass

    class Side:
        eight, window = 8, 4

        def __init__(self, a, device, dtype, *_, **__):
            self.name = "reference" if dtype == torch.float32 else "other"
            assert "reference" not in alive
            alive.add(self.name)                              # the reference is the only side in 32-bit here
            self.wrong = self.name == "other" and not isinstance(self, Library)

        def __del__(self):
            alive.discard(self.name)

        def answers(self, n, red):
            p = torch.tensor([0.9, 0.1] if red % 2 else [0.2, 0.8])
            return [(p.flip(0) if self.wrong and red == 9 and i == 0 else p, 1.0) for i in range(n)]

        def boxes(self, frame):
            return {"boxes": torch.tensor([[0.0, 0.0, 9.0, 9.0]]), "scores": torch.tensor([0.9]), "text_labels": ["person"]}

    class Library(Side):
        def ask(self, plan, images):
            return self.answers(plan, images[-1].getpixel((0, 0))[0])

        ask_one_step = ask

        def phrase(self, frame, rows):
            return self.answers(8, frame.getpixel((0, 0))[0])

    class Programs(Side):
        def frame(self, k, image):
            self.red = image.getpixel((0, 0))[0]
            return self.answers(8, self.red)

        def window(self, images):
            return self.answers(4, images[-1].getpixel((0, 0))[0])

        def phrase(self, k, rows):
            return self.answers(8, self.red)

    monkeypatch.setattr(check_equal, "FrameSource", Source), monkeypatch.setattr(check_equal, "LibrarySide", Library), monkeypatch.setattr(check_equal, "EngineSide", Programs)
    a = SimpleNamespace(bits=bits, frames=20, first=0, video="x")
    getattr(check_equal, section)(a, torch.device("cpu"), torch.float16, lambda name, out, complete: saved.append((name, out, complete)))
    name, out, complete = saved[-1]
    assert complete and name == section.removesuffix("_section")
    x = out["compiled"] if name == "frame" else out["compiled"]["window_recent"]
    assert x["changed"] == 1 and out.get("frames", 20) == 20      # frame 9 has one wrong answer, and each other answer has its own reference


def test_both_sides_of_the_equality_test_use_the_selected_model(monkeypatch):
    seen = []
    engine = SimpleNamespace(fp=SimpleNamespace(prepare=lambda *_, **__: None))
    monkeypatch.setattr(check_equal, "Engine", lambda setup, *_, **__: seen.append(setup.decision) or engine)
    check_equal.EngineSide(SimpleNamespace(models_dir="models", mode="none", decision="the small model"), torch.device("cpu"), torch.float32, ("frame",))
    assert seen == ["the small model"]


class Memory:
    """A tracker memory in which the content of a place is the name of its object."""

    def __init__(self, n):
        self.at = [None] * n

    def copy(self, i, source, j):
        self.at[i] = source.at[j]

    def clear(self, i):
        self.at[i] = None


def test_each_object_keeps_its_own_memory_when_others_leave():
    t = LiveTracks.__new__(LiveTracks)
    t.shapes, t.ids, t.memory, t.joining = (1, 2, 4), [], Memory(4), Memory(1)
    rnd, n = random.Random(0), 0
    for _ in range(500):
        if t.ids and (not t.free or rnd.random() < 0.5):
            t.remove(rnd.choice(t.ids))
        else:
            n += 1
            t.joining.at[0] = n
            t.join(n)
        assert t.memory.at == t.ids + [None] * t.free          # live objects first, with no hole, each with its own memory
        assert t.shape() >= len(t.ids) if t.ids else True


def test_the_decoder_runs_on_the_selected_gpu():
    from vqengine.source import gpu_decoder
    assert gpu_decoder(1) == ["-c:v", "h264_cuvid", "-gpu", "1"]


def test_an_option_that_means_cannot_tell_gives_no_vote():
    from vqengine.questions import choice, count_digits, yes_no
    assert yes_no("x", abstain=True)["abstain"] == 2 and yes_no("x")["abstain"] is None and count_digits("x")["abstain"] is None
    assert choice("x", ["a", "b", "cannot tell"])["abstain"] == 2 and choice("x", ["a", "b"])["abstain"] is None
