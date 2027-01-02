"""The shell filter reads video bytes from fd 0, emits only answers on fd 1 and leaves diagnostics on fd 2."""
import json
import os
import shutil
import subprocess
import sys
from types import SimpleNamespace

import pytest

from vqengine.cli import QuestionFile, output_line, parse_args, rows


@pytest.mark.parametrize("argv,kind", [
    (["--output=binary", "Is it red?"], "yes_no"),
    (["--output", "int", "How many?"], "count"),
    (["pipe", "--output=int", "--mode", "none", "# of toys in crib"], "count"),
    (["watch", "-", "-q", "Is it red?", "--output=binary"], "yes_no"),
    (["watch", "-", "--count", "How many?", "--output=int"], "count"),
])
def test_numeric_input(argv, kind):
    a = parse_args(argv)
    assert a.video == "-"
    q, = rows(a).values()
    assert q["type"] == kind


@pytest.mark.parametrize("args", [
    ["--output=int", "  "],
    ["watch", "-", "-q", "A?", "--output=int"],
    ["watch", "-", "--count", "How many?", "--output=binary"],
    ["watch", "-", "-q", "A?", "-q", "B?", "--output=binary"],
    ["watch", "-", "--choice", "Color? orange, blue", "--output=binary"],
])
def test_reject_ambiguous_pipes(args):
    with pytest.raises(ValueError):
        rows(parse_args(args))


def test_integer_file_can_change_the_prompt_but_never_the_type(tmp_path):
    file = tmp_path / "q"
    file.write_text("count How many workers?")
    edits = QuestionFile(file, "int")
    registered = []
    file.write_text("yes Is there a crowd?")
    assert edits.poll(edits.initial, registered.append) is None
    assert registered == []
    file.write_text("count How many customers?")
    assert list(edits.poll(edits.initial, registered.append)) == ["How many customers?"]


def test_unknowns_are_distinct_from_zero():
    change = SimpleNamespace(t=0, question="A?", answer=None, p=None)
    assert json.loads(output_line(change, "json"))["answer"] is None
    assert output_line(change, "binary") is output_line(change, "int") is None
    for mode, values in [("binary", ["no", "yes"]), ("int", list("0123456789"))]:
        for i, answer in enumerate(values):
            change.answer = answer
            assert output_line(change, mode) == str(i)


# Exercise the actual decoder, sampling, vote filter, CLI and output pipe. Only model inference is replaced.
PIPE = """
import sys
from types import SimpleNamespace
import torch
from vqengine import cli, watch
class Engine:
    def __init__(self, *args, **kw):
        self.samples = []
        self.fp = SimpleNamespace(tok=SimpleNamespace(encode=lambda s, **kw: s.split()))
    def register(self, rows):
        self.count = rows[0]['type']=='count'
    def reset(self):
        self.samples.clear()
    def compare(self, gap, probes):
        previous, current = self.samples[-1-gap], self.samples[-1]
        return [torch.eye(3)[int(x == y)] for x, y in zip(previous, current)]
    def frame(self, k, picture):
        self.samples.append((int(picture[500,500,0]) > 100, int(picture[500,500,2]) > 100))
        red = picture[500,500,0] > 100
        p = torch.eye(10)[4 if red else 0] if self.count else torch.eye(3)[0 if red else 1]
        return dict(p=[p], empty=False)
watch.Engine = Engine
cli.main([*sys.argv[1:], '--models-dir', '.', '--device', 'cpu', '--mode', 'none'])
"""


@pytest.mark.skipif(not shutil.which("ffmpeg"), reason="pipe requires ffmpeg")
@pytest.mark.parametrize("mode,question,expected", [
    ("binary", "Is it red?", b"0\n1\n"), ("int", "How many?", b"0\n4\n"),
    ("binary", "Did red turn on before blue turned off?", b"1\n"),
    ("binary", "Did red turn on after blue turned off?", b"0\n"),
])
def test_real_video_over_stdin(tmp_path, mode, question, expected):
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from vqengine.models import DECISION
    (tmp_path / DECISION).mkdir()
    video = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=blue:s=320x180:r=5:d=1.6",
        "-f", "lavfi", "-i", "color=magenta:s=320x180:r=5:d=1.2",
        "-f", "lavfi", "-i", "color=red:s=320x180:r=5:d=1.6", "-filter_complex", "concat=n=3", "-bf", "0",
        "-movflags", "frag_keyframe+empty_moov", "-f", "mp4", "-",
    ])
    args = [sys.executable, "-c", PIPE, "--output=" + mode, question]
    result = subprocess.run(args, cwd=tmp_path, input=video, capture_output=True, timeout=90,
                            env=os.environ | {"PYTHONPATH": os.path.abspath("src")})
    assert result.returncode == 0, result.stderr
    assert result.stdout == expected
    assert b"frames done" in result.stderr


@pytest.mark.parametrize("name,mode,expected", [("warehouse", "int", "0\n2\n"), ("conveyor", "binary", "0\n1\n")])
def test_numeric_replay(monkeypatch, capsys, name, mode, expected):
    from examples import replay
    answers = ["0", "0", "2"] if mode == "int" else ["no", "no", "yes"]
    monkeypatch.setattr(replay, "replay", lambda _: ({"answer": v} for v in [None, *answers, None]))
    monkeypatch.setattr(sys, "argv", ["replay.py", name, "--output=" + mode])
    replay.main()
    assert capsys.readouterr().out == expected
