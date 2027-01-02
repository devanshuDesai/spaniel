"""Question input shared by command flags and hot-reloaded text and JSON files."""
from __future__ import annotations

import argparse
import json
import sys

from vqcore.api import SPATIAL, Filter, Question, integer
from vqcore.temporal import parse_order
from vqengine.registry import compile_questions, row_for, validate


def parse_choice(text):
    question, mark, rest = text.partition("?")
    options = [x.strip() for x in rest.split(",") if x.strip()]
    if not mark or not 2 <= len(options) <= 16:
        raise argparse.ArgumentTypeError('use a question and 2 to 16 options, for example "What color is the car? red, blue, no car"')
    return question.strip() + "?", options


def _rows(specs, flags=None):
    filtering = {k: getattr(flags, k) for k in ("votes", "window_ms", "hold_ms", "ttl_ms") if getattr(flags, k, None) is not None}
    threshold = getattr(flags, "threshold", None)
    heat = getattr(flags, "heatmap", False)
    cooldown = getattr(flags, "cooldown_ms", None)
    found = {}
    used = set()
    for kind, text, options in specs:
        text, name = text.strip(), None
        if text.startswith("["):
            name, end, text = text[1:].partition("]")
            if not end:
                raise ValueError("use [id] before the question")
            text = text.strip()
        if kind == "choice" and text == "?":
            raise ValueError("give a question before the choice list")
        key = text if name is None else name
        if key in found:
            raise ValueError("use distinct question IDs or different question texts")
        order = kind == "yes_no" and parse_order(text)
        kwargs = {}
        if filtering and kind in ("yes_no", "count", "choice") and not order:
            kwargs["filter"] = Filter(**filtering)
        if threshold is not None and not order:
            kwargs["threshold"] = threshold
        if heat and kind in SPATIAL:
            kwargs["heatmap"] = True
        if cooldown is not None and kind == "moment":
            kwargs["cooldown_ms"] = cooldown
        used.update(kwargs)
        q = Question("unnamed" if name is None else name, text, kind, options, **kwargs)
        found[key] = row_for(q, named=name is not None)
    validate(found)
    if filtering and "filter" not in used:
        raise ValueError("vote filters need a frame-level yes/no, count or choice question")
    if threshold is not None and "threshold" not in used:
        raise ValueError("before/after comparisons use fixed thresholds")
    if heat and "heatmap" not in used:
        raise ValueError("--heatmap needs at least one --boxes or --points question")
    if cooldown is not None and "cooldown_ms" not in used:
        raise ValueError("--cooldown-ms needs a moment question")
    return found


def file_rows(text, flags=None):
    """One typed question per line or the same JSON array as the SDK and service."""
    if text.lstrip().startswith("["):
        if any(getattr(flags, k, None) is not None for k in ("votes", "window_ms", "hold_ms", "ttl_ms", "threshold", "cooldown_ms")) or getattr(flags, "heatmap", False):
            raise ValueError("set filters, thresholds, heatmap and cooldown_ms inside the JSON questions")
        return compile_questions(Question.from_dict(item) for item in json.loads(text))
    specs = []
    for line in text.splitlines():
        if not line.strip():
            continue
        kind, _, question = line.strip().partition(" ")
        question, options = question.strip(), ()
        if not question or kind not in ("yes", "count", "choice", "moment", *SPATIAL):
            raise ValueError("start each line with yes, count, choice, moment, boxes or points followed by the question")
        if kind == "choice":
            try:
                question, options = parse_choice(question)
            except argparse.ArgumentTypeError as exc:
                raise ValueError(str(exc)) from exc
        specs.append(("yes_no" if kind == "yes" else kind, question, options))
    if not specs:
        raise ValueError("the question file is empty")
    return _rows(specs, flags)


def check_output(questions, output):
    """A stream of bare numbers must always refer to exactly one compatible question."""
    if output == "json":
        return
    kinds, flag = {"binary": (("yes_no", "moment"), "-q or --moment"), "int": (("count",), "--count")}[output]
    if len(questions) != 1 or next(iter(questions.values()))["type"] not in kinds:
        raise ValueError(f"--output={output} needs exactly one {flag} question")


class QuestionFile:
    """Read small local files between frames. Report each rejected edit only once."""

    def __init__(self, path, output="json", flags=None):
        self.path, self.output, self.flags = path, output, flags
        self.text = path.read_text(encoding="utf-8")
        self.initial = file_rows(self.text, self.flags)
        check_output(self.initial, output)
        self.error = None

    def poll(self, current, register):
        try:
            text = self.path.read_text(encoding="utf-8")
            if text == self.text:
                return
            self.text = text
            self.error = None
            updated = file_rows(text, self.flags)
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
    if hasattr(a, "prompt"):
        return _rows([("yes_no" if a.output == "binary" else "count", a.prompt, ())], a)
    if a.raw and a.output != "json":
        raise ValueError("--raw requires --output=json")
    integer("reconnect", a.reconnect, 0, 1000)
    if a.reconnect and "://" not in a.video:
        raise ValueError("--reconnect needs a network video source")
    specs = [("yes_no", q, ()) for q in a.question] + [("count", q, ()) for q in a.count] + [("choice", q, o) for q, o in a.choice]
    for kind in ("moment", *SPATIAL):
        specs.extend((kind, q, ()) for q in getattr(a, kind))
    if a.questions_file:
        if specs:
            raise ValueError("use --questions-file on its own, without question flags")
        return QuestionFile(a.questions_file, a.output, a)
    if not specs:
        raise SystemExit("spaniel watch: give at least one -q, --count, --choice, --moment, --boxes or --points")
    result = _rows(specs, a)
    check_output(result, a.output)
    return result
