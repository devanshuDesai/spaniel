"""A short text as the answer: "What does the person hold?" -> "a red bag". It has 8 tokens or less.

The compiled look at one picture (`FixedFramePass(words=True)`) gives the best next token. So a text needs one look for each token, with the tokens
before it at the end of the row. A look calculates the picture again each time. This costs more than a cache of the picture, but it needs no new
program and no more memory, and each look is one short gap job.

A question such as "What is the person doing?" says that a person is there, and the model then describes one also in an empty picture. So a yes/no
question can go first: "Is there a person? What is the person doing?". The text comes only after a "yes".

The probability of a text is the lowest probability of its tokens. A low value says that the model had another good continuation.
"""
from vqengine.questions import tokens, yes_no

LIMIT = 8
RULE = "Reply with one to three words, not with a letter."
SURE = 0.6                                                    # the lowest probability of "yes" for the question that goes first
NO_ANSWER = ("cannot tell", "c")


def text_row(question):
    """The row of a question with a short text as its answer. The option is a dummy: the pass needs one."""
    return {"type": "text", "suffix": f"Question: {question} {RULE} Answer:", "n": 1}


def parts(question):
    """"Is there a dog? What does the dog do?" -> ("Is there a dog?", "What does the dog do?"). With one question, the first part is None."""
    first, mark, rest = question.partition("? ")
    return (first + "?", rest.strip()) if mark and rest.strip() else (None, question)


class ShortText:
    """`look(ids)` takes the tokens of the row and gives (token, probability)."""

    def __init__(self, tok, limit=LIMIT):
        self.tok, self.limit, self.end = tok, limit, {tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id}

    def start(self, question):
        return tokens(self.tok, [text_row(question)])

    def start_if(self, question):
        return tokens(self.tok, [yes_no(question)])

    def grow(self, question, look):
        steps = self.steps(question)
        row = next(steps)
        while True:
            try:
                row = steps.send(look(row))
            except StopIteration as end:
                return end.value

    def steps(self, question):
        """A generator, for a caller that runs each look in a stage of its own. It gives the row of each look and takes (token, probability). Its return
        value is the result."""
        when, question = parts(question)
        if when:
            ids, options = self.start_if(when)
            token, p = yield ids, options
            if token != options[0][0] or p < SURE:
                return {"text": None, "p": round(p, 3), "whole": True}
        (ids,), options = self.start(question)
        said, p, whole = [], 1.0, False
        while len(said) < self.limit:
            token, q = yield [ids + said], options
            if token in self.end:
                whole, p = True, min(p, q)
                break
            said, p = said + [token], min(p, q)
        return self.result(said, p, whole)

    def result(self, said, p, whole):
        """`whole` is False if the text reached the limit before its end. The text is None if the model says that it cannot tell."""
        text = self.tok.decode(said, skip_special_tokens=True).strip().rstrip(".")
        if not text or text.lower() in NO_ANSWER or NO_ANSWER[0] in text.lower():
            text = None
        return {"text": text, "p": round(p, 3), "whole": whole}
