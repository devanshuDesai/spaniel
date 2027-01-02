"""First-run commands should work without a GPU, a model cache or network access."""
import hashlib
import json
import re
import shlex
import sys
import tomllib
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace

import pytest

from vqcore.settings import Settings
from vqengine import cli, lock
from vqengine.models import DECISION, LOW_BIT_MODES

ROOT = Path(__file__).parents[1]


def test_install_and_help_agree():
    project = tomllib.loads((ROOT / "pyproject.toml").read_text())["project"]
    assert project["scripts"] == {cli.parser().prog: "vqengine.cli:main"} == {"spaniel": "vqengine.cli:main"}
    assert tomllib.loads((ROOT / "settings.example.toml").read_text()) == asdict(Settings())


def test_low_bit_help():
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    from vqengine.low_bit import PLANS
    assert set(PLANS) == set(LOW_BIT_MODES)


def test_offline_inventory(tmp_path, capsys, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setitem(sys.modules, "huggingface_hub", None)
    cli.main(["models", "--list"])
    text = capsys.readouterr().out
    assert "decision_small" in text and "optional" in text and DECISION in text
    for name in lock.DEFAULT:
        assert name in text
    with pytest.raises(SystemExit, match="model check failed"):
        cli.main(["models", "--check"])
    assert not (tmp_path / "models").exists()
    with pytest.raises(SystemExit, match="no model has the name"):
        cli.main(["models", "--only", "decision,typo"])
    with pytest.raises(ValueError, match="decision,detector,heatmap,tracker"):
        lock.require_weights(tmp_path, DECISION, ("detector", "heatmap", "tracker"))


def test_download_and_repair(tmp_path, monkeypatch):
    """Exercise a clean install, reuse, damaged bytes, a missing file and a network failure."""
    content = {"config.json": b"{}", "model.safetensors": b"test"}
    files = {k: {"sha256": hashlib.sha256(v).hexdigest(), "bytes": len(v)} for k, v in content.items()}
    manifest = tmp_path / "fixture.json"
    manifest.write_text(json.dumps({"models": {"decision": {"repo": "test/tiny", "revision": "pinned", "files": files}}}))
    monkeypatch.setattr(lock, "LOCK", manifest)
    calls = []

    def download(repo, *, revision, local_dir, allow_patterns, force_download):
        assert repo == "test/tiny" and revision == "pinned"
        calls.append((allow_patterns, force_download))
        local_dir.mkdir(parents=True, exist_ok=True)
        for name in allow_patterns:
            (local_dir / name).write_bytes(content[name])

    hub = SimpleNamespace(snapshot_download=download)
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    folder = tmp_path / "new models"
    args = ["models", "--only", "decision", "--models-dir", str(folder)]
    cli.main(args)
    lock.require_weights(folder, "tiny", ())
    cli.main([*args, "--check"])
    cli.main(args)
    assert calls == [(list(content), False)]
    weights = folder / "tiny/model.safetensors"
    weights.write_bytes(b"oops")
    with pytest.raises(SystemExit, match="--only decision"):
        cli.main([*args, "--check"])
    assert weights.read_bytes() == b"oops"
    cli.main(args)
    assert calls[-1] == (["model.safetensors"], True)
    assert weights.read_bytes() == b"test"
    weights.unlink()
    with pytest.raises(ValueError, match="missing or incomplete"):
        lock.require_weights(folder, "tiny", ())

    def offline(*args, **kwargs):
        raise OSError("offline")

    hub.snapshot_download = offline
    with pytest.raises(SystemExit, match="offline.*retry spaniel models"):
        cli.main(args)


def test_reference_covers_every_command_and_flag():
    reference = (ROOT / "docs/reference.md").read_text()
    for action in cli.parser()._actions:
        if action.dest != "help":
            for name, parser in action.choices.items():
                assert f"spaniel {name}" in reference
                for option in parser._option_string_actions:
                    assert f"`{option}`" in reference, option
    for setting in asdict(Settings()):
        assert f"`{setting}`" in reference


@pytest.mark.parametrize("path", ["README.md", "docs/install.md", "docs/reference.md", "docs/guide.md", "docs/pipes.md", "examples/README.md",
                                  "docs/python.md", "docs/api.md", "examples/studio/README.md"])
def test_documented_commands_parse(path):
    commands = 0
    for code in re.findall(r"```bash\n(.*?)```", (ROOT / path).read_text(), re.S):
        for line in code.replace("\\\n", " ").splitlines():
            if line.strip().startswith("spaniel "):
                words = shlex.split(line.split("|")[0].split(">")[0])
                if "--help" in words:
                    continue
                args = cli.parse_args(words[1:])
                if hasattr(args, "video"):
                    cli.rows(args)
                commands += 1
    assert commands
