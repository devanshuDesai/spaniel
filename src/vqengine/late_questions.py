"""Late questions about the picture memory in the gaps of a live run: the steps of `vqengine.late_jobs` with the real models.

The search selects pictures from the index (`vqcore.search`). The decision model looks at them, and a second model confirms each event.
"""

import numpy as np

from vqcore.search import Index
from vqengine.encoder import Encoder
from vqengine.images import stored_picture
from vqengine.late_jobs import Desk, Filler, LateWork, Look, Ticket
from vqengine.questions import readout, tokens, yes_no
from vqengine.runtime import now_ms
from vqengine.servers import Server, small
from vqengine.short_text import ShortText

SECOND_TIMEOUT_S = 0.2                 # one frame period: a second model that hangs costs one frame in each pause of `LateWork`


class LateQuestions(LateWork):
    def __init__(self, engine, scheduler, store, stream, server=None, backfill=False, cores=None):
        """`store`: the folder of the picture memory. `server`: a `Server` with the second model, or None. `backfill`: also answer a question for all pictures of a time range."""
        self.e, self.store, self.stream, self.server, self.rows = engine, store, stream, server, {}
        self.encoder, self.index = Encoder(engine.setup.models_dir / "tipsv2-b14", "cpu"), Index(store, stream)
        times = lambda t0, t1: self.index.top(np.ones(768), t0, t1)[3].tolist()
        desk = Desk(self.find, self.prepare, now_ms, second=self.server is not None, cores=cores, writer=ShortText(engine.fp.tok))
        super().__init__(desk, scheduler, {"first": self.first, "second": self.second, "text": lambda look: engine.late_word(look.data, look.row)}, engine._stage, engine.declared, rest_ms=300 / engine.fps)
        self.filler = Filler(desk, times, cores=cores) if backfill else None
        t = next(t for t in times(0, 10**15) if stored_picture(store, stream, t))            # looks for the declared times, at a picture of the memory
        ticket = Ticket("Is there a red car on the road?", "", 0, 0, 0.0, float("inf"))
        self.samples = [Look(ticket, w, self.prepare(w, t)) for w in ("first", *(["second"] if self.server else []))]
        if self.server:
            self.server.timeout = 60                          # the first requests of a server are slow
            for _ in range(8):
                self.second(self.samples[1])
            self.server.timeout = SECOND_TIMEOUT_S
            self.server.link.close()
            self.server.link = None

    # ---- the thread of the desk: CPU only ----

    def find(self, phrase, t0, t1):
        return self.index.best(self.encoder.text(phrase).numpy(), t0, t1, 64)

    def prepare(self, which, t):
        picture = stored_picture(self.store, self.stream, t)
        if picture is None:
            return None
        return self.e.late_pixels(picture) if which != "second" else Server.packed(small(picture))

    # ---- the worker ----

    def row(self, question):
        if question not in self.rows:
            row = yes_no(question)
            self.rows[question] = row, tokens(self.e.fp.tok, [row])
        return self.rows[question]

    def first(self, look):
        row, ids = self.row(look.ticket.question)
        _, yes, p = readout(row, self.e.late_look(look.data, ids))
        return None if yes is None else p if yes else 1 - p

    def second(self, look):
        yes, no = self.server.ask(look.data, [self.row(look.ticket.question)[0]])[0][:2]
        return yes / (yes + no) if yes + no else None

    def start(self):
        self.desk.start()
        if self.filler:
            self.filler.start()
