"""Spaniel turns video into answers you can pipe into another program.

  spaniel models --list                          inspect available models
  spaniel models                                 download and verify the default set
  spaniel watch VIDEO -q "Is the gate closed?"    print a JSON line on each change
  spaniel --output=int "How many workers?"        read stdin, print counts
  spaniel --output=binary "Is the door open?"     read stdin, print 1 or 0
  spaniel ask MEMORY "Is there a truck?"          search stored pictures
  spaniel history MEMORY                          read saved answer intervals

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

from vqcore.intervals import IntervalStore
from vqcore.settings import Settings, window_ms
from vqengine.memory import ANSWERS, PICTURES, STREAM
from vqengine.models import DECISION, LOW_BIT_MODES, MODELS

UNREAD_S = 5                                                  # after a stop, the time for a reader of our output that is slow


def when(ms):
    return datetime.fromtimestamp(ms / 1000).astimezone().isoformat(timespec="milliseconds")


def back(text):
    """"90m", "2h", or "7d" in ms: how far to look back."""
    n, unit = text[:-1], text[-1:]
    if not n.isdigit() or unit not in "mhdwy":
        raise argparse.ArgumentTypeError(f'"{text}" is not a time. Use a number with m, h, d, w, or y, for example 2h')
    return int(n) * 60_000 if unit == "m" else int(n) * (window_ms(f"24{unit}") // 24)


def parse_choice(text):
    question, mark, rest = text.partition("?")
    options = [x.strip() for x in rest.split(",") if x.strip()]
    if not mark or not 2 <= len(options) <= 16:
        raise argparse.ArgumentTypeError('use a question and 2 to 16 options, for example "What color is the car? red, blue, no car"')
    return question.strip() + "?", options


def file_rows(text):
    """One question per line, with the same choices as --choice."""
    from vqengine.questions import choice, count_digits, yes_no
    result = {}
    for line in text.splitlines():
        if not line.strip():
            continue
        kind, _, question = line.strip().partition(" ")
        question = question.strip()
        if not question or kind not in ("yes", "count", "choice"):
            raise ValueError('start each line with "yes ", "count " or "choice " followed by the question')
        if kind == "choice":
            try:
                question, options = parse_choice(question)
            except argparse.ArgumentTypeError as exc:
                raise ValueError(str(exc)) from exc
            if question == "?" or " Options: " in question:
                raise ValueError("give a question before the choice list")
            if len(set(options)) != len(options) or any("; " in o for o in options):
                raise ValueError("use distinct options without semicolons")
            row = choice(question, options)
        else:
            row = (count_digits if kind == "count" else yes_no)(question)
        if question in result:
            raise ValueError("use different question texts")
        result[question] = row
    if not result:
        raise ValueError("the question file is empty")
    return result


def check_output(questions, output):
    """A stream of bare numbers must always refer to exactly one compatible question."""
    if output == "json":
        return
    kind, flag = {"binary": ("yes_no", "-q"), "int": ("count", "--count")}[output]
    if len(questions) != 1 or next(iter(questions.values()))["type"] != kind:
        raise ValueError(f"--output={output} needs exactly one {flag} question")


def output_line(change, output):
    """An unknown value has no numeric representation. Only JSON reports those transitions."""
    if output == "json":
        event = {"time": when(change.t), "question": change.question, "answer": change.answer, "p": change.p}
        if getattr(change, "evidence", None):
            event["evidence"] = change.evidence
        return json.dumps(event)
    if change.answer is None:
        return None
    if output == "binary":
        return {"yes": "1", "no": "0"}[change.answer]
    return change.answer


class QuestionFile:
    """Read small local files between frames. Report each rejected edit only once."""

    def __init__(self, path, output="json"):
        self.path, self.output = path, output
        self.text = path.read_text(encoding="utf-8")
        self.initial = file_rows(self.text)
        check_output(self.initial, output)
        self.error = None

    def poll(self, current, register):
        try:
            text = self.path.read_text(encoding="utf-8")
            if text == self.text:
                return
            self.text = text
            self.error = None
            updated = file_rows(text)
            check_output(updated, self.output)
            if updated != current:
                register(updated)
                print(f"spaniel: loaded {len(updated)} questions", file=sys.stderr)
                return updated
        except (OSError, ValueError) as exc:
            if str(exc) != self.error:
                print(f"spaniel: keeping previous questions ({exc})", file=sys.stderr)
            self.error = str(exc)


def rows(a):
    from vqengine.questions import choice, count_digits, yes_no
    if hasattr(a, "prompt"):
        if not a.prompt.strip():
            raise ValueError("give a nonempty question")
        return {a.prompt: (yes_no if a.output == "binary" else count_digits)(a.prompt)}
    found = {q: yes_no(q) for q in a.question} | {q: count_digits(q) for q in a.count} | {q: choice(q, o) for q, o in a.choice}
    if a.questions_file:
        if found:
            raise ValueError("use --questions-file on its own, without -q, --count or --choice")
        return QuestionFile(a.questions_file, a.output)
    if not found:
        raise SystemExit("spaniel watch: give one question or more, with -q, --count, or --choice")
    check_output(found, a.output)
    return found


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
        value = output_line(change, a.output)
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
    extra = {}
    if isinstance(questions, QuestionFile):
        extra["edits"] = questions
        questions = questions.initial
    try:
        watch(a.video, questions, Setup(folder, device, decision, a.low_bit, a.mode if device.type == "cuda" else "none"), settings, a.memory, line, counts=n, stop=stop, **extra)
    except SourceFailed as e:                                 # no address in a message: it can have the password of the camera
        raise SystemExit(f"spaniel: {e}") from None
    finally:
        print(f"{n.done} frames done, {n.dropped} frames dropped because the engine was late, {n.lost} pictures lost because the disk or the CPU was late", file=sys.stderr)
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


def do_ask(a):
    if not (a.memory / PICTURES).exists():
        raise SystemExit(f"{a.memory} has no stored pictures. `spaniel watch VIDEO -q … --memory {a.memory}` makes them")
    import torch

    from vqcore.temporal import parse_order
    from vqengine.ask import Asker, ask_order, served
    from vqengine.servers import Server
    folder, device, decision = models_and_device(a)
    dtype = torch.float16 if device.type == "cuda" else torch.bfloat16
    end = round(time.time() * 1000)
    start = 0 if a.last is None else end - a.last
    order = parse_order(a.question)
    if order:
        if a.find or a.second_url:
            raise ValueError("before/after questions use chronological picture pairs and cannot use --find or --second-url")
        print(json.dumps(ask_order(a.memory, STREAM, folder, decision, device, dtype, order, start, end), indent=1))
        return
    asker = Asker(a.memory, STREAM, folder, decision, device, dtype)
    second = served(asker, Server(a.second_url, a.second_kind, a.second_model)) if a.second_url else None
    answer, _, ms = asker.ask(a.question, a.find, start, end, second=second)
    said = "yes" if answer.found else "not found" if answer.looked else "unknown"             # a search of some pictures cannot say "no"
    print(json.dumps({"answer": said, "events": [{"from": when(e.first), "to": when(e.last), "p": round(e.p, 3)} for e in answer.events],
                      "pictures_in_range": answer.pictures, "pictures_looked_at": answer.looked, "longest_gap_s": answer.longest_gap_ms / 1000, "ms": ms}, indent=1))


def do_history(a):
    if not (a.memory / ANSWERS).exists():
        raise SystemExit(f"{a.memory} has no stored answers. `spaniel watch VIDEO -q … --memory {a.memory}` makes them")
    for r in IntervalStore.read(a.memory / ANSWERS, STREAM, 0 if a.last is None else round(time.time() * 1000) - a.last):
        print(json.dumps({"from": when(r.t_on), "to": None if r.t_off is None else when(r.t_off), "question": r.question, "value": r.value, "end": r.end_cause}))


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
    p.add_argument("video", help="a file, an address such as rtsp://…, or - for video on stdin")
    p.add_argument("--output", choices=("json", "binary", "int"), default="json", help="JSON lines by default. Use binary for one -q or int for one --count")
    p.add_argument("-q", "--question", action="append", default=[], help="a yes/no question, including Did ... before/after ...? Repeat for more questions")
    p.add_argument("--count", action="append", default=[], metavar="QUESTION", help="a question with a number from 0 to 9 as its answer. 9 means 9 or more")
    p.add_argument("--choice", action="append", default=[], type=parse_choice, metavar='"QUESTION? A, B, …"', help="a question with a list of options")
    p.add_argument("--questions-file", type=Path, help="reload on edit. One line per question starting with yes, count or choice")
    pipe = command("pipe", do_watch, "Read video from stdin and print one number per stable change. The word pipe is optional before --output.")
    pipe.set_defaults(video="-")
    pipe.add_argument("--output", required=True, choices=("binary", "int"), help="binary for yes/no (1/0), int for counts (9 means 9+). Unknowns are skipped")
    pipe.add_argument("prompt", metavar="QUESTION", help="ask about a frame or use Did ... before/after ...?")
    for reader in (p, pipe):
        reader.add_argument("--memory", type=Path, help="save answers and optional pictures to this directory. Omit to skip recording")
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
        raise SystemExit(f'spaniel: the package {e.name} is not installed. Run python -m pip install -e ".[engine]"') from None
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"spaniel: {e}") from None


if __name__ == "__main__":
    main()
