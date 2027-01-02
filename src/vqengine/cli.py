"""The command `vq`.

  vq models                                  get the models, and check each file against the lock file
  vq watch VIDEO -q "Is there a dog?"        a running answer to each question, one JSON line for each change
  vq ask MEMORY "Did a truck stop here?"     search the stored pictures for a question that nobody asked before
  vq history MEMORY                          the events that `vq watch` stored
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
from vqengine.models import DECISION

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


class QuestionFile:
    """Read small local files between frames. Report each rejected edit only once."""

    def __init__(self, path):
        self.path = path
        self.text = path.read_text(encoding="utf-8")
        self.initial = file_rows(self.text)
        self.error = None

    def poll(self, current, register):
        try:
            text = self.path.read_text(encoding="utf-8")
            if text == self.text:
                return
            self.text = text
            self.error = None
            updated = file_rows(text)
            if updated != current:
                register(updated)
                print(f"vq: loaded {len(updated)} questions", file=sys.stderr)
                return updated
        except (OSError, ValueError) as exc:
            if str(exc) != self.error:
                print(f"vq: keeping previous questions ({exc})", file=sys.stderr)
            self.error = str(exc)


def rows(a):
    from vqengine.questions import choice, count_digits, yes_no
    found = {q: yes_no(q) for q in a.question} | {q: count_digits(q) for q in a.count} | {q: choice(q, o) for q, o in a.choice}
    if a.questions_file:
        if found:
            raise ValueError("use --questions-file on its own, without -q, --count or --choice")
        return QuestionFile(a.questions_file)
    if not found:
        raise SystemExit("vq watch: give one question or more, with -q, --count, or --choice")
    return found


def models_and_device(a):
    import torch
    device = torch.device(a.device or ("cuda:0" if torch.cuda.is_available() else "cpu"))
    folder = a.models_dir / a.decision
    if not folder.is_dir():
        raise SystemExit(f"{folder} does not exist. Get the models with: vq models --models-dir {a.models_dir}")
    return a.models_dir, device, a.decision


def do_models(a):
    from vqengine.lock import get
    get(a.models_dir, a.only.split(",") if a.only else None)


def drop_unread_output(*_):
    """Another program can keep our output pipe full, for example `vq watch … | less`. After a stop, such a pipe must not hold the end."""
    for fd in (1, 2):
        p = select.poll()
        p.register(fd, select.POLLOUT)
        if not p.poll(0):
            os.dup2(os.open(os.devnull, os.O_WRONLY), fd)     # the write that waits starts again, and goes here


def do_watch(a):
    from vqengine.engine import Setup
    from vqengine.source import SourceFailed
    from vqengine.watch import Counts, Stop, watch
    settings = Settings.load(a.settings) if a.settings else Settings()
    line = lambda c: print(json.dumps({"time": when(c.t), "question": c.question, "answer": c.answer, "p": c.p}), flush=True)
    stop = Stop()

    def end(*_):
        if stop.running and not stop.asked:                   # one time, so more stops do not give the reader more time
            signal.setitimer(signal.ITIMER_REAL, UNREAD_S, UNREAD_S)
        stop()
    signal.signal(signal.SIGALRM, drop_unread_output)
    signal.signal(signal.SIGTERM, end)                        # from systemd or `kill`
    if signal.getsignal(signal.SIGINT) is not signal.SIG_IGN:      # a shell script that uses `&` tells the command to ignore Ctrl-C
        signal.signal(signal.SIGINT, end)
    questions, (folder, device, decision), n = rows(a), models_and_device(a), Counts()
    extra = {}
    if isinstance(questions, QuestionFile):
        extra["edits"] = questions
        questions = questions.initial
    try:
        watch(a.video, questions, Setup(folder, device, decision, a.low_bit, a.mode if device.type == "cuda" else "none"), settings, a.memory, line, counts=n, stop=stop, **extra)
    except SourceFailed as e:                                 # no address in a message: it can have the password of the camera
        raise SystemExit(f"vq: {e}") from None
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
        raise SystemExit("vq: no frame came from the video")
    if "://" in a.video:                                      # a camera has no end. The exit code lets systemd start again
        raise SystemExit("vq: the camera stopped")


def do_ask(a):
    if not (a.memory / PICTURES).exists():
        raise SystemExit(f"{a.memory} has no stored pictures. `vq watch VIDEO -q … --memory {a.memory}` makes them")
    import torch

    from vqengine.ask import Asker, served
    from vqengine.servers import Server
    folder, device, decision = models_and_device(a)
    asker = Asker(a.memory, STREAM, folder, decision, device, torch.float16 if device.type == "cuda" else torch.bfloat16)
    end = round(time.time() * 1000)
    second = served(asker, Server(a.second_url, a.second_kind, a.second_model)) if a.second_url else None
    answer, _, ms = asker.ask(a.question, a.find, 0 if a.last is None else end - a.last, end, second=second)
    said = "yes" if answer.found else "not found" if answer.looked else "unknown"             # a search of some pictures cannot say "no"
    print(json.dumps({"answer": said, "events": [{"from": when(e.first), "to": when(e.last), "p": round(e.p, 3)} for e in answer.events],
                      "pictures_in_range": answer.pictures, "pictures_looked_at": answer.looked, "longest_gap_s": answer.longest_gap_ms / 1000, "ms": ms}, indent=1))


def do_history(a):
    if not (a.memory / ANSWERS).exists():
        raise SystemExit(f"{a.memory} has no stored answers. `vq watch VIDEO -q … --memory {a.memory}` makes them")
    for r in IntervalStore.read(a.memory / ANSWERS, STREAM, 0 if a.last is None else round(time.time() * 1000) - a.last):
        print(json.dumps({"from": when(r.t_on), "to": None if r.t_off is None else when(r.t_off), "question": r.question, "value": r.value, "end": r.end_cause}))


def parser():
    ap = argparse.ArgumentParser(prog="vq", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(required=True, metavar="COMMAND")

    def command(name, run, text):
        p = sub.add_parser(name, help=text, description=text, allow_abbrev=False)
        p.set_defaults(run=run)
        return p

    def model(p):
        p.add_argument("--models-dir", type=Path, default=Path("models"))
        p.add_argument("--decision", default=DECISION, help="the folder of the decision model in --models-dir (default: %(default)s)")
        p.add_argument("--device", help="cuda:0, cuda:1, or cpu. The default is the first GPU")

    p = command("models", do_models, "Get the models at their locked revisions, and check each file.")
    p.add_argument("--models-dir", type=Path, default=Path("models"))
    p.add_argument("--only", help="names from the lock file, for example decision,heatmap")
    p = command("watch", do_watch, "Answer questions about a video or a camera in real time.")
    p.add_argument("video", help="a file, or an address that ffmpeg can read, for example rtsp://…")
    p.add_argument("-q", "--question", action="append", default=[], help="a question with the answer yes or no. Repeat it for more questions")
    p.add_argument("--count", action="append", default=[], metavar="QUESTION", help="a question with a number from 0 to 9 as its answer. 9 means 9 or more")
    p.add_argument("--choice", action="append", default=[], type=parse_choice, metavar='"QUESTION? A, B, …"', help="a question with a list of options")
    p.add_argument("--questions-file", type=Path, help="reload on edit. One line per question starting with yes, count or choice")
    p.add_argument("--memory", type=Path, help="the folder for the answers and the pictures. Without it, nothing stays on disk")
    p.add_argument("--settings", type=Path, help="a file with the memory window and the rates, see settings.example.toml")
    model(p)
    p.add_argument("--low-bit", default="16", help='"fp4" is an experiment: it needs half the GPU memory, and it changes some answers. It needs an RTX 50 GPU and PyTorch 2.13 (default: %(default)s)')
    p.add_argument("--mode", default="reduce-overhead", help='the mode of torch.compile. "none" starts faster and runs slower (default: %(default)s)')
    p = command("ask", do_ask, "Search the stored pictures for a thing or an event.")
    p.add_argument("memory", type=Path)
    p.add_argument("question", help="a question with the answer yes or no about one picture, for example \"Is there a white truck?\"")
    p.add_argument("--find", help='the thing to look for, as a short phrase, for example "a white truck". The search in the index is then better')
    p.add_argument("--last", type=back, help="only this time before now, for example 2h")
    p.add_argument("--second-url", help="a server with a second model that must confirm each event, for example http://127.0.0.1:8000")
    p.add_argument("--second-kind", default="media", choices=["chat", "openai", "images", "media"], help="the kind of the server, see vqengine.servers")
    p.add_argument("--second-model", default="", help="the name of the second model on the server")
    model(p)
    p = command("history", do_history, "Show the stored answers of vq watch, one JSON line for each event.")
    p.add_argument("memory", type=Path)
    p.add_argument("--last", type=back, help="only this time before now, for example 2h")
    return ap


def main(argv=None):
    a = parser().parse_args(argv)
    try:
        a.run(a)
    except KeyboardInterrupt:
        pass
    except ModuleNotFoundError as e:
        raise SystemExit(f'vq: the package {e.name} is not installed. Install the engine with: pip install -e ".[engine]"') from None
    except (ValueError, FileNotFoundError) as e:
        raise SystemExit(f"vq: {e}") from None


if __name__ == "__main__":
    main()
