"""Rows of the decision model as token lists, with no image processor. A phrase check builds 8 rows in less than 1 ms."""
from vqcore.answer_state import yes_no_vote

SYSTEM = (
    "You answer questions about video frames. Reply with one letter.\n"
    "Yes/no questions: A = yes, B = no, C = cannot tell."
)
LETTERS = "ABCDEFGHIJKLMNOP"
TOKEN_SIZES = {112: (448, 256), 144: (512, 288), 252: (672, 384), 448: (896, 512)}     # visual tokens: (width, height)

TAIL = "<|im_end|>\n<|im_start|>assistant\n"            # the end of the chat turn, after the text of a row


def tokens(tok, rows):
    """For each row of `vqengine.library` (yes_no, choice, count_digits): its token IDs, and the token IDs of its options."""
    ids = [tok.encode(r["suffix"] + TAIL, add_special_tokens=False) for r in rows]
    options = []
    for r in rows:
        enc = [tok.encode(t, add_special_tokens=False) for t in (r.get("tokens") or LETTERS[:r["n"]])]
        if any(len(e) != 1 for e in enc):
            raise ValueError("an option is not one token")
        options.append([e[0] for e in enc])
    return ids, options


def box_row(phrase, box, frame_size=(1080, 1920)):
    """The yes/no row of the phrase check. The model uses coordinates from 0 to 1000."""
    h, w = frame_size
    x1, y1, x2, y2 = (max(0, min(1000, round(v * 1000 / s))) for v, s in zip(box, (w, h, w, h)))
    return {"type": "yes_no", "suffix": f"Question: Is the object in the box [{x1}, {y1}, {x2}, {y2}] the {phrase}? Answer:", "n": 3}


def yes_no(text, abstain=False):
    """The prompt always has three options. By default, the vote compares "yes" with "no" only (see `vqcore.answer_state.yes_no_vote`)."""
    return {"type": "yes_no", "suffix": f"Question: {text} Answer:", "n": 3, "abstain": 2 if abstain else None}


def presence(phrase):
    """The row that says if the object of a phrase is in the picture (see `vqcore.objects`)."""
    return yes_no(f"Is there {'an' if phrase[0].lower() in 'aeiou' else 'a'} {phrase} in the picture?")


def choice(text, options):
    opts = "; ".join(f"{LETTERS[i]} = {o}" for i, o in enumerate(options))
    return {"type": "choice", "suffix": f"Question: {text} Options: {opts} Answer:", "n": len(options),
            "abstain": options.index("cannot tell") if "cannot tell" in options else None}


def count_digits(text):
    """A count with digit tokens: the option tokens are the digits 0 to 9. The value 9 means 9 or more."""
    return {"type": "count", "suffix": f"Question: {text} Reply with one digit. Answer:", "n": 10, "abstain": None,
            "tokens": [str(i) for i in range(10)]}


def readout(row, p, empty=False):
    """One answer for the recorder: the vote, the raw value, and the probability of the raw value.

    The raw value is the best option. Apply any score floor before rounding for display.
    By default a yes/no question compares "yes" with "no" only, and the vote needs 0.6 or more for yes, or 0.4 or
    less. A row of `yes_no(text, abstain=True)` also has no answer when "cannot tell" is the best option.
    In a choice, the option "cannot tell" gives no vote. No question has an answer on an empty picture, for example of a covered camera."""
    if empty:
        return None, None, None
    i = int(p.argmax())
    abstain, best = i == row["abstain"], float(p[i])
    if row["type"] == "yes_no":
        yes, no, other = (float(x) for x in p[:3])
        if abstain or yes + no <= 0:
            return None, None, round(best, 4)
        score = max(yes, no) / (yes + no)
        if "threshold" in row:
            vote = (yes > no) if score >= row["threshold"] and yes + no >= 1e-6 else None
        else:
            vote = yes_no_vote(yes, other, abstain=row["abstain"] is not None)
        return vote, yes > no, round(score, 4)
    raw = i if row["type"] == "count" else f"o{i}"
    return None if abstain or best < row.get("threshold", 0) else raw, raw, round(best, 4)


def options(row):
    """The texts of the options, in the order of the probabilities."""
    if row["type"] == "yes_no":
        return ["yes", "no", "cannot tell"]
    if row["type"] == "count":
        return [str(i) for i in range(10)]
    text = row["suffix"].split(" Options: ", 1)[1].rsplit(" Answer:", 1)[0]
    return [o.split(" = ", 1)[1] for o in text.split("; ")]


def raw_value(row, value):
    """A known answer in the form that the recorder stores."""
    if row["type"] == "choice":
        return f"o{options(row).index(value)}"
    return value


def label(row, raw):
    """A value of the recorder as text."""
    if raw is None:
        return None
    if row["type"] == "yes_no":
        return "yes" if raw else "no"
    return options(row)[int(str(raw).lstrip("o"))]


# The rows of the two loads of the benchmarks: load L4 has 2 yes/no rows,
# 1 count row, and 1 choice row with 8 options. Load L8 has two times these rows.
L4_ROWS = [
    yes_no("Is a person visible?"),
    yes_no("Is a vehicle moving?"),
    count_digits("How many people are visible?"),
    choice("What is the main activity?", ["walking", "standing", "sitting", "running", "driving", "working",
                                          "none of these", "cannot tell"]),
]
L8_ROWS = L4_ROWS + [
    yes_no("Is a door open?"),
    yes_no("Is someone on the floor?"),
    count_digits("How many vehicles are visible?"),
    choice("What is the weather?", ["clear", "rain", "snow", "fog", "night", "indoor", "none of these", "cannot tell"]),
]
LOADS = {"L4": {"rows": L4_ROWS, "objects": 4, "window_rows": 4}, "L8": {"rows": L8_ROWS, "objects": 8, "window_rows": 4}}


def order_rows(order):
    """Independent comparisons of the same two images. Keep time and ordering out of the model's decision."""
    hint = " Ignore camera motion. Choose C if unclear."
    return [yes_no(f"Image 1 is earlier. {order.left} between images 1 and 2?{hint}", abstain=True),
            yes_no(f'Image 1 is earlier. Is this change visible from image 1 to image 2: "{order.right}"?{hint}', abstain=True)]


def order_votes(probabilities):
    """Reject weak answers including cases where the cannot-tell option dominates."""
    return tuple(True if float(p[0]) >= 0.6 else False if float(p[1]) >= 0.6 else None for p in probabilities)
