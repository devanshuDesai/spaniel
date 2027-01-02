"""Spaniel turns video into answers you can pipe into another program.

  spaniel models --list                          inspect available models
  spaniel models                                 download and verify the default set
  spaniel watch VIDEO -q "Is the gate closed?"    print a JSON line on each change
  spaniel --output=int "How many workers?"        read stdin, print counts
  spaniel --output=binary "Is the door open?"     read stdin, print 1 or 0
  spaniel ask MEMORY "Is there a truck?"          search stored pictures
  spaniel history MEMORY                          read saved answer intervals
  spaniel serve                                   share one engine over loopback HTTP and WebSocket

Run spaniel COMMAND --help for parameters. Use spaniel pipe --help for stdin options.
"""
import argparse
import json
import os
import select
import signal
import sys
import time
from datetime import datetime
from pathlib import Path

from vqcore.settings import Settings, window_ms
from vqengine.memory import PICTURES
from vqengine.models import DECISION, LOW_BIT_MODES, MODELS
from vqengine.prompts import QuestionFile, parse_choice, rows
from vqengine.prompts import check_output as check_output
from vqengine.prompts import file_rows as file_rows

UNREAD_S = 5                                                  # after a stop, the time for a reader of our output that is slow


def when(ms):
    return datetime.fromtimestamp(ms / 1000).astimezone().isoformat(timespec="milliseconds")


def back(text):
    """"90m", "2h", or "7d" in ms: how far to look back."""
    n, unit = text[:-1], text[-1:]
    if not n.isdigit() or unit not in "mhdwy":
        raise argparse.ArgumentTypeError(f'"{text}" is not a time. Use a number with m, h, d, w, or y, for example 2h')
    return int(n) * 60_000 if unit == "m" else int(n) * (window_ms(f"24{unit}") // 24)


def output_line(change, output):
    """An unknown value has no numeric representation. Only JSON reports those transitions."""
    if output == "json":
        event = {"time": when(change.t), "question": change.question, "answer": change.answer, "p": change.p}
        if getattr(change, "id", None) or getattr(change, "type", "") in ("boxes", "points", "moment"):
            event["type"] = change.type
            if change.reason:
                event["reason"] = change.reason
        for name in ("evidence", "id", "heatmap"):
            if (value := getattr(change, name, None)) is not None:
                event[name] = value
        return json.dumps(event)
    if change.answer is None:
        return None
    if output == "binary":
        return {"yes": "1", "no": "0"}[change.answer]
    return change.answer


def models_and_device(a):
    import torch
    device = torch.device(a.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    folder = a.models_dir / a.decision
    if not folder.is_dir():
        from vqengine.lock import install_command
        small = MODELS["decision_small"]["repo"].split("/")[-1]
        selected = ["decision_small", "heatmap", "detector", "tracker"] if a.decision == small else None
        raise SystemExit(f"{folder} does not exist. Install the models with {install_command(a.models_dir, selected)}")
    return a.models_dir, device, a.decision


def do_models(a):
    from vqengine.lock import get, list_models
    names = [name.strip() for name in a.only.split(",")] if a.only is not None else None
    if a.list:
        list_models(a.models_dir, names)
    else:
        get(a.models_dir, names, check=a.check)


def drop_unread_output(*_):
    """Another program can keep our output pipe full, for example `spaniel watch … | less`. After a stop, such a pipe must not hold the end."""
    for fd in (1, 2):
        p = select.poll()
        p.register(fd, select.POLLOUT)
        if not p.poll(0):
            os.dup2(os.open(os.devnull, os.O_WRONLY), fd)     # the write that waits starts again, and goes here


def do_watch(a):
    questions = rows(a)
    from vqengine.engine import Setup
    from vqengine.source import SourceFailed
    from vqengine.watch import Counts, Stop, watch
    settings = Settings.load(a.settings) if a.settings else Settings()
    stop = Stop()

    def line(change):
        value = json.dumps(change.to_dict()) if getattr(a, "raw", False) else output_line(change, a.output)
        if value is not None:
            print(value, flush=True)
        elif getattr(change, "evidence", None):
            print(f"spaniel: temporal answer unknown ({change.evidence['reason']})", file=sys.stderr)

    def end(*_):
        if stop.running and not stop.asked:                   # one time, so more stops do not give the reader more time
            signal.setitimer(signal.ITIMER_REAL, UNREAD_S, UNREAD_S)
        stop()
    signal.signal(signal.SIGALRM, drop_unread_output)
    signal.signal(signal.SIGTERM, end)                        # from systemd or `kill`
    if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:      # a shell script that uses `&` tells the command to ignore Ctrl-C
        signal.signal(signal.SIGINT, end)
    (folder, device, decision), n = models_and_device(a), Counts()
    extra = {k: getattr(a, k) for k in ("raw", "reconnect") if getattr(a, k, False)}
    if isinstance(questions, QuestionFile):
        extra["edits"] = questions
        questions = questions.initial
    try:
        watch(a.video, questions, Setup(folder, device, decision, a.low_bit, a.mode if device.type == "cuda" else "none"), settings, a.memory, line, counts=n, stop=stop, **extra)
    except SourceFailed as e:                                 # no address in a message: it can have the password of the camera
        raise SystemExit(f"spaniel: {e}") from None
    finally:
        print(f"{n.done} frames done, {n.dropped} frames dropped because the engine was late, {n.lost} pictures lost because the disk or the CPU was late", file=sys.stderr)
        if n.reconnects:
            print(f"{n.reconnects} reconnect attempts", file=sys.stderr)
        if n.dropped > n.done:                                # an answer needs 3 frames that agree in a short time
            print("The engine is too slow for this frame rate, so most answers stay unknown. Use a faster GPU or a smaller model", file=sys.stderr)
        signal.setitimer(signal.ITIMER_REAL, 0)               # Python removes our handlers when it closes. A timer or another stop would then be an error
        if stop.asked:
            signal.signal(signal.SIGTERM, signal.SIG_IGN)
    if stop.asked:
        return
    if not n.done:
        raise SystemExit("spaniel: no frame came from the video")
    if "://" in a.video:                                      # a camera has no end. The exit code lets systemd start again
        raise SystemExit("spaniel: the camera stopped")


def do_serve(a):
    from spaniel.client import Client
    from spaniel.server import run
    settings = Settings.load(a.settings) if a.settings else Settings()
    folder, device, decision = models_and_device(a)
    client = Client(models_dir=folder, device=str(device), decision=decision, low_bit=a.low_bit, mode=a.mode, settings=settings)
    run(client, port=a.port, capacity=a.max_streams, idle_seconds=a.idle_seconds, origins=a.origin)


def do_ask(a):
    if not (a.memory / PICTURES).exists():
        raise SystemExit(f"{a.memory} has no stored pictures. `spaniel watch VIDEO -q … --memory {a.memory}` makes them")
    from vqengine.recall import search
    from vqengine.servers import Server
    folder, device, decision = models_and_device(a)
    end = round(time.time() * 1000)
    start = 0 if a.last is None else end - a.last
    verifier = Server(a.second_url, a.second_kind, a.second_model) if a.second_url else None
    try:
        answer = search(a.memory, a.question, a.find, start, end, folder, decision, device, verifier)
    finally:
        if verifier is not None:
            verifier.close()
    for event in answer.get("events", []):
        event.update({"from": when(event["from"]), "to": when(event["to"])})
    print(json.dumps(answer, indent=1))


def do_history(a):
    from vqengine.recall import history
    since = 0 if a.last is None else max(0, round(time.time() * 1000) - a.last)
    for r in history(a.memory, since_ms=since, id=a.id):
        event = {"from": when(r.t_on), "to": None if r.t_off is None else when(r.t_off), "question": r.question, "value": r.value, "end": r.end_cause}
        if r.question_id is not None:
            event["id"] = r.question_id
        if r.question_id is not None or r.question_type == "moment":
            event["type"] = r.question_type
        if r.question_type == "moment":
            event["window_start"] = when(r.t_onset)
        print(json.dumps(event))


def parser():
    ap = argparse.ArgumentParser(prog="spaniel", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True, metavar="COMMAND")

    def command(name, run, text):
        p = sub.add_parser(name, help=text, description=text, allow_abbrev=False)
        p.set_defaults(run=run)
        return p

    def model(p):
        p.add_argument("--models-dir", type=Path, default=Path("models"), help="model directory relative to the current directory or an absolute path (default: %(default)s)")
        p.add_argument("--decision", default=DECISION, help="decision model folder in --models-dir (default: %(default)s)")
        p.add_argument("--device", help="cuda:0, cuda:1, or cpu. The default is the first GPU if available, otherwise CPU")

    p = command("models", do_models, "Get the models at their locked revisions, and check each file.")
    p.add_argument("--models-dir", type=Path, default=Path("models"), help="model directory relative to the current directory or an absolute path (default: %(default)s)")
    p.add_argument("--only", help="comma-separated names from --list, for example decision,heatmap")
    action = p.add_mutually_exclusive_group()
    action.add_argument("--list", action="store_true", help="show names, sizes and paths for all models without downloading")
    action.add_argument("--check", action="store_true", help="verify local files offline and fail on missing files or checksum errors")
    p = command("watch", do_watch, "Answer questions about a video or a camera in real time.")
    p.add_argument("video", help="a video file, a JPEG/PNG photo, an address such as rtsp://…, or - for video on stdin")
    p.add_argument("--output", choices=("json", "binary", "int"), default="json", help="JSON lines by default. Use binary for one -q or --moment, int for one --count")
    p.add_argument("-q", "--question", action="append", default=[], help="a yes/no question, including Did ... before/after ...? Repeat for more questions")
    p.add_argument("--count", action="append", default=[], metavar="QUESTION", help="a question with a number from 0 to 9 as its answer. 9 means 9 or more")
    p.add_argument("--choice", action="append", default=[], type=parse_choice, metavar='"QUESTION? A, B, …"', help="a question with a list of options")
    p.add_argument("--moment", action="append", default=[], metavar="EVENT", help="pulse when a change occurs between two samples")
    p.add_argument("--cooldown-ms", type=int, help="minimum time between moment pulses (default 1000 ms)")
    p.add_argument("--boxes", action="append", default=[], metavar="PHRASE", help="normalized bounding boxes for a phrase on each frame")
    p.add_argument("--points", action="append", default=[], metavar="PHRASE", help="approximate local peaks of a phrase map on each frame")
    p.add_argument("--heatmap", action="store_true", help="include 8-bit patch maps with boxes and points")
    p.add_argument("--raw", action="store_true", help="JSON values for every processed frame plus confirmed changes")
    p.add_argument("--reconnect", type=int, default=0, metavar="N", help="retry a network stream up to N times with backoff (default 0)")
    p.add_argument("--questions-file", type=Path, help="reload on edit. A JSON array or one line per question. Use [id] before a prompt for stable IDs")
    pipe = command("pipe", do_watch, "Read video from stdin and print one number per stable change. The word pipe is optional before --output.")
    pipe.set_defaults(video="-")
    pipe.add_argument("--output", required=True, choices=("binary", "int"), help="binary for yes/no (1/0), int for counts (9 means 9+). Unknowns are skipped")
    pipe.add_argument("prompt", metavar="QUESTION", help="ask about a frame or use Did ... before/after ...?")
    for reader in (p, pipe):
        reader.add_argument("--votes", type=int, help="minimum votes for a frame answer (default 3)")
        reader.add_argument("--window-ms", type=int, help="rolling window for votes (default 5 sample periods, or more for extra votes)")
        reader.add_argument("--hold-ms", type=int, help="minimum time before another known answer (default 1000 ms)")
        reader.add_argument("--ttl-ms", type=int, help="become unknown after this long without a vote (default 2000 ms)")
        reader.add_argument("--threshold", type=float, help="minimum score for a vote or location. Before/after questions use fixed rules")
        reader.add_argument("--memory", type=Path, help="save answers and optional pictures to this directory. Omit to skip recording")
    server = command("serve", do_serve, "Share local inference over loopback HTTP and WebSocket. Set SPANIEL_TOKEN for bearer authentication.")
    server.add_argument("--port", type=int, default=8765, help="loopback port (default 8765)")
    server.add_argument("--max-streams", type=int, default=8, help="maximum simultaneous streams (1–64, default 8)")
    server.add_argument("--idle-seconds", type=int, default=60, help="expire idle streams after this many seconds (default 60)")
    server.add_argument("--origin", action="append", default=[], help="allow this exact browser origin, e.g. http://localhost:5173. Repeat to allow more")
    for reader in (p, pipe, server):
        reader.add_argument("--settings", type=Path, help="a file with the memory window and the rates, see settings.example.toml")
        model(reader)
        reader.add_argument("--low-bit", default="16", choices=LOW_BIT_MODES, help="experimental GPU formats download extra kernels and can change answers (default: %(default)s)")
        reader.add_argument("--mode", default="reduce-overhead", help='the mode of torch.compile. "none" starts faster and runs slower (default: %(default)s)')
    p = command("ask", do_ask, "Search the stored pictures for a thing or an event.")
    p.add_argument("memory", type=Path)
    p.add_argument("question", help="a yes/no question about one picture or Did ... before/after ...? (last 64 pictures)")
    p.add_argument("--find", help='the thing to look for, as a short phrase, for example "a white truck". The search in the index is then better')
    p.add_argument("--last", type=back, help="only this time before now, for example 2h")
    p.add_argument("--second-url", help="send selected pictures and the question to a confirmation server, e.g. http://127.0.0.1:8000")
    p.add_argument("--second-kind", default="media", choices=["chat", "openai", "images", "media"], help="confirmation server protocol (default: %(default)s)")
    p.add_argument("--second-model", default="", help="the name of the second model on the server")
    model(p)
    p = command("history", do_history, "Show the stored answers of spaniel watch, one JSON line for each event.")
    p.add_argument("memory", type=Path)
    p.add_argument("--last", type=back, help="only this time before now, for example 2h")
    p.add_argument("--id", help="show one named signal across edits")
    return ap


def parse_args(argv):
    # Keep the short filter syntax independent of the watch/ask/history positional arguments.
    if argv and argv[0].partition("=")[0] == "--output":
        argv = ["pipe", *argv]
    return parser().parse_args(argv)


def main(argv=None):
    a = parse_args(sys.argv[1:] if argv is None else argv)
    try:
        a.run(a)
    except KeyboardInterrupt:
        pass
    except BrokenPipeError:
        # A short reader such as head has its answer. watch() has already closed its intervals.
        # Keep the interpreter's final flush from writing to that same closed pipe.
        with open(os.devnull, "w") as sink:
            os.dup2(sink.fileno(), sys.stdout.fileno())
    except ModuleNotFoundError as e:
        if a.run is do_serve:
            raise SystemExit(f'spaniel: the package {e.name} is not installed. Run python -m pip install -e ".[engine,server]"') from None
        raise SystemExit(f'spaniel: the package {e.name} is not installed. Run python -m pip install -e ".[engine]"') from None
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"spaniel: {e}") from None


if __name__ == "__main__":
    main()
