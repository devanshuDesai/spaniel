"""The lock file of the models: for each one its revision, the SHA-256 of each file, its license, and the status of the license check.

Users call `spaniel models`, which gets the models and checks them (`get`). Developers change the lock file:

  python -m vqengine.lock make   [--models-dir models] [--only decision,detector]
  python -m vqengine.lock verify [--models-dir models]

`make` downloads each model at its newest revision, or at the revision that the lock
file already holds. It never changes a revision that is in the lock file.
"""
import argparse
import hashlib
import importlib.metadata
import json
import platform
import shlex
import subprocess
import sys
from pathlib import Path

from vqengine.models import ALLOWED_LICENSES, MODELS, PACKAGES, UPSTREAM_LICENSE_READ

LOCK = Path(__file__).with_name("models.lock.json")
DEFAULT = ("decision", "heatmap", "detector", "tracker")
LICENSE_FILES = ("LICENSE", "LICENSE.txt", "LICENSE.md", "NOTICE", "license.txt")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def file_table(directory: Path) -> dict:
    out = {}
    for p in sorted(directory.rglob("*")):
        if p.is_file() and ".cache" not in p.parts and ".git" not in p.parts:
            out[str(p.relative_to(directory))] = {"bytes": p.stat().st_size, "sha256": sha256(p)}
    return out


def license_section(readme: Path) -> str | None:
    """The text under a heading with the word "license" in a model card, 600 characters at most."""
    if not readme.is_file():
        return None
    lines, out, inside = readme.read_text(errors="replace").splitlines(), [], False
    for line in lines:
        if line.lstrip().startswith("#"):
            if inside:
                break
            inside = "license" in line.lower()
            continue
        if inside and line.strip():
            out.append(line.strip())
    return " ".join(out)[:600] or None


def environment() -> dict:
    env = {"python": platform.python_version(), "platform": platform.platform(), "packages": {}}
    for name in PACKAGES:
        try:
            env["packages"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            env["packages"][name] = None
    try:
        import torch
        env["cuda_available"] = torch.cuda.is_available()
        env["cuda_runtime"] = torch.version.cuda
        env["cudnn"] = torch.backends.cudnn.version() if torch.cuda.is_available() else None
        env["gpu"] = torch.cuda.get_device_name(0) if torch.cuda.is_available() else None
    except Exception as e:                      # the lock file is still useful with no torch
        env["torch_error"] = repr(e)
    try:
        q = subprocess.run(["nvidia-smi", "--query-gpu=driver_version,name,memory.total", "--format=csv,noheader"],
                           capture_output=True, text=True, timeout=10)
        env["nvidia_smi"] = q.stdout.strip() if q.returncode == 0 else None
    except (OSError, subprocess.TimeoutExpired):
        env["nvidia_smi"] = None
    return env


def make(models_dir: Path, lock_path: Path, only: list | None) -> dict:
    from huggingface_hub import HfApi, snapshot_download
    lock = json.loads(lock_path.read_text()) if lock_path.exists() else {"lock_version": 1, "models": {}}
    api = HfApi()
    for name, spec in MODELS.items():
        if only and name not in only:
            continue
        old = lock["models"].get(name, {})
        if old.get("repo") != spec["repo"]:                   # another model in this place: the old revision is not its revision
            old = {}
        info = api.model_info(spec["repo"], revision=old.get("revision"))
        revision = old.get("revision") or info.sha
        target = models_dir / spec["repo"].split("/")[-1]
        snapshot_download(spec["repo"], revision=revision, local_dir=target)
        card = (info.card_data.to_dict() if info.card_data else {}) or {}
        declared = card.get("license")
        declared = declared.lower() if isinstance(declared, str) else declared
        files = file_table(target)
        license_files = [f for f in files if Path(f).name in LICENSE_FILES]
        problems = []
        statement = license_section(target / "README.md")
        if declared != spec["expected_license"]:
            problems.append(f"the model card declares {declared!r}, but this project expects {spec['expected_license']!r}")
        if declared not in ALLOWED_LICENSES:
            problems.append(f"{declared!r} is not on the license allow-list")
        lock["models"][name] = {
            "repo": spec["repo"], "role": spec["role"], "revision": revision, "local_dir": str(target),
            "license_declared_on_card": declared, "license_expected": spec["expected_license"],
            "license_files_in_repo": license_files,
            "license_section_in_card": statement,
            "upstream_repository": spec.get("upstream"),
            "upstream_license_read": UPSTREAM_LICENSE_READ if spec.get("upstream") else None,
            # This tool compares the declared license, and it copies the license section of the card.
            # It does not replace a read of the license terms by a person.
            "license_check": ("declared license matches; " + ("the card has a license section; " if statement else
                              "the card has no license section; ") + ("the repository has a license file"
                              if license_files else "the repository has no license file")) if not problems else "; ".join(problems),
            "gated": bool(getattr(info, "gated", False)),
            "files": files, "total_bytes": sum(f["bytes"] for f in files.values()),
        }
        print(f"{name}: {spec['repo']} @ {revision[:12]}  {lock['models'][name]['total_bytes'] / 1e6:.0f} MB  "
              f"license {declared}  {'OK' if not problems else 'CHECK: ' + '; '.join(problems)}")
    lock["environment"] = environment()
    lock_path.write_text(json.dumps(lock, indent=1, sort_keys=True) + "\n")
    return lock


def file_errors(folder: Path, files: dict) -> dict[str, str]:
    errors = {}
    for rel, want in files.items():
        p = folder / rel
        if not p.is_file():
            errors[rel] = f"missing file {rel}"
        elif p.stat().st_size != want["bytes"] or sha256(p) != want["sha256"]:
            errors[rel] = f"file {rel} differs from the lock file"
    return errors


def wrong_files(folder: Path, files: dict) -> list[str]:
    """The files of a model that are missing or differ from the lock file."""
    return list(file_errors(folder, files).values())


def selected_models(names=None, *, include_optional=False):
    """Validate the entire selection before starting a potentially large download."""
    models = json.loads(LOCK.read_text())["models"]
    selected = names if names is not None else (models if include_optional else DEFAULT)
    for name in selected:
        if name not in models:
            raise ValueError(f"no model has the name {name!r}. The names are {', '.join(models)}")
    return {name: models[name] for name in selected}


def install_command(models_dir, names=None):
    args = ["spaniel", "models", "--models-dir", str(models_dir)]
    if names:
        args.extend(["--only", ",".join(names)])
    return shlex.join(args)


def list_models(models_dir, names=None):
    models = selected_models(names, include_optional=True)
    for name, m in models.items():
        path = models_dir / m["repo"].split("/")[-1]
        group = "default" if name in DEFAULT else "optional"
        print(f"{name:15} {group:8} {m['total_bytes'] / 1e9:5.2f} GB  {path}")
    total = sum(m["total_bytes"] for k, m in models.items() if names or k in DEFAULT)
    print(f"{'Selected' if names else 'Default'} download: {total / 1e9:.2f} GB")


def require_weights(models_dir, decision, companions):
    """Fast startup check of the pinned models. Full hashing belongs in models --check."""
    models = selected_models(include_optional=True)
    missing = []
    for name, m in models.items():
        folder = Path(models_dir) / m["repo"].split("/")[-1]
        if name not in companions and folder != Path(models_dir) / decision:
            continue
        for rel, spec in m["files"].items():
            if rel == "config.json" or rel.endswith(".safetensors"):
                path = folder / rel
                if not path.is_file() or path.stat().st_size != spec["bytes"]:
                    missing.append(name)
                    break
    if missing:
        raise ValueError(f"missing or incomplete models: {', '.join(missing)}. Run {install_command(models_dir, missing)}")


def get(models_dir: Path, names: list | None = None, *, check=False) -> None:
    """Verify pinned files. Downloads and repairs happen only outside offline check mode."""
    failed = []
    for name, m in selected_models(names).items():
        folder = models_dir / m["repo"].split("/")[-1]
        files = m["files"]
        bad = list(file_errors(folder, files))
        if bad and check:
            failed.append(name)
            print(f"{name}: {len(bad)} missing or mismatched in {folder} (first: {bad[0]})")
            continue
        if bad:
            from huggingface_hub import snapshot_download
            size = sum(files[rel]["bytes"] for rel in bad)
            print(f"{name}: {m['repo']}, {size / 1e9:.2f} GB", flush=True)
            try:
                # A cached hub revision alone cannot tell us whether a file was damaged locally.
                snapshot_download(m["repo"], revision=m["revision"], local_dir=folder, allow_patterns=bad,
                                  force_download=any((folder / rel).is_file() for rel in bad))
            except Exception as exc:
                raise ValueError(f"could not download {m['repo']} ({type(exc).__name__}: {exc}). "
                                 f"Check Hugging Face access and free disk space, then retry {install_command(models_dir, names)}") from None
            if wrong := wrong_files(folder, files):
                raise ValueError(f"{folder}: {'; '.join(wrong)}")
        print(f"{name}: {folder} is correct", flush=True)
    if failed:
        raise ValueError(f"model check failed. Run {install_command(models_dir, failed)}")


def verify(models_dir: Path, lock_path: Path) -> bool:
    lock = json.loads(lock_path.read_text())
    ok = True
    for name, m in lock["models"].items():
        for text in wrong_files(models_dir / m["repo"].split("/")[-1], m["files"]):
            print(f"{name}: {text}")
            ok = False
    for pkg, want in lock["environment"]["packages"].items():
        try:
            have = importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            have = None
        if have != want:
            print(f"package {pkg}: installed {have}, lock file {want}")
            ok = False
    print("the lock file matches" if ok else "the lock file does NOT match")
    return ok


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["make", "verify"])
    ap.add_argument("--models-dir", default="models", type=Path)
    ap.add_argument("--lock", default=LOCK, type=Path)
    ap.add_argument("--only", default=None)
    a = ap.parse_args(argv)
    if a.command == "make":
        make(a.models_dir, a.lock, a.only.split(",") if a.only else None)
    else:
        sys.exit(0 if verify(a.models_dir, a.lock) else 1)


if __name__ == "__main__":
    main()
