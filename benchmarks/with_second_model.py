"""Run `benchmarks.live_load` together with the second model, which confirms the events of a question about the past.

The script starts the server of the second model (OneJev in Flide), waits until it is ready, does the live run, and stops the server.
`benchmarks/get_second_model.sh` gets both.

Usage: python -m benchmarks.with_second_model --server-dir second_model -- --video data/test_video.mp4 --frames 2950 --late-store data/search_new/store \
           --late-questions evals.search.questions_new --out out/live.json
All options after `--` go to `benchmarks.live_load`. The second model has work only if `--late-store` is one of them.
"""
import argparse
import os
import signal
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

URL = "http://127.0.0.1:11500"
SERVER = ["flide/bin/flide", "serve", "--model", "onejev-4b", "--host", "127.0.0.1", "--port", "11500"]


def ready(url, server, wait_s=900):
    end = time.time() + wait_s
    while time.time() < end:
        if server.poll() is not None:
            raise RuntimeError(f"the server stopped with exit code {server.returncode}")
        try:
            with urllib.request.urlopen(url, timeout=5) as r:
                if r.status == 200:
                    return
        except OSError:
            pass
        time.sleep(1)
    raise RuntimeError("the server is not ready in time")


def stop(server):
    """The server and the programs that it started: they are one process group."""
    if server.poll() is None:
        os.killpg(server.pid, signal.SIGTERM)
        try:
            server.wait(60)
        except subprocess.TimeoutExpired:
            os.killpg(server.pid, signal.SIGKILL)
            server.wait()


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--server-dir", type=Path, required=True)
    ap.add_argument("live", nargs="+", help="the options of `benchmarks.live_load`")
    a = ap.parse_args(argv)
    if not any(x.split("=")[0] == "--late-store" for x in a.live):
        ap.error("give --late-store after `--`. Without questions about the past, the second model has nothing to do")
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped from outside"))       # so `finally` below also stops the server
    folder = a.server_dir.resolve()
    with open(folder / "server.log", "w") as log:
        server = subprocess.Popen([str(folder / SERVER[0]), *SERVER[1:]], cwd=folder, env=os.environ | {"HF_HUB_OFFLINE": "1"}, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        try:
            ready(URL + "/health", server)
            return subprocess.run([sys.executable, "-m", "benchmarks.live_load", *a.live, "--second-url", URL, "--second-kind", "media", "--second-model", "onejev-4b"]).returncode
        except RuntimeError as e:
            raise SystemExit(f"{e}. See {folder / 'server.log'}") from None
        finally:
            stop(server)


if __name__ == "__main__":
    sys.exit(main())
