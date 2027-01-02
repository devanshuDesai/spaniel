"""Turn spaniel watch changes on stdin into kitchen alerts or paper-only race signals."""

import argparse
import json
import sys
from datetime import datetime
from urllib.request import Request, urlopen

CAT = "Is a cat on the kitchen counter?"
RED = "Are the red start lights on?"
ONBOARD = "Is the front tire of the car ahead on the left past its grid line?"
LINE = "Is the front wheel to the right of the white line?"


def alerts(rows, demo):
    """Watch emits changes only. A missing question on one line keeps its previous value."""
    on_counter = False
    lights = wheel = None
    signalled = False
    for row in rows:
        question, answer, when = row["question"], row["answer"], row["time"]
        if demo == "kitchen":
            if question != CAT:
                continue
            if answer == "yes" and not on_counter:
                yield {"time": when, "event": "counter_visit", "message": "Cat on the counter."}
            if answer in ("yes", "no"):
                on_counter = answer == "yes"  # rearm only after a clear counter
        elif question == RED:
            lights = datetime.fromisoformat(when) if answer == "yes" else None
            if answer == "no":
                signalled = False
        elif question == (ONBOARD if demo == "onboard" else LINE):
            # Require a crossing during the short start sequence, not a car already over the line.
            if wheel == "no" and answer == "yes" and lights and not signalled:
                age = (datetime.fromisoformat(when) - lights).total_seconds()
                if 0 < age <= 5:
                    yield {"time": when, "event": "possible_jump_start", "mode": "paper", "action": "review"}
                    signalled = True
            wheel = answer


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("demo", choices=["kitchen", "grid", "onboard"])
    parser.add_argument("--ntfy", metavar="TOPIC_URL", help="also POST kitchen alerts to your own ntfy topic")
    args = parser.parse_args()
    if args.ntfy and args.demo != "kitchen":
        parser.error("--ntfy is for the kitchen demo")
    try:
        for alert in alerts((json.loads(line) for line in sys.stdin if line.strip()), args.demo):
            print(json.dumps(alert), flush=True)
            if args.ntfy:
                request = Request(args.ntfy, data=alert["message"].encode(), headers={"Content-Type": "text/plain"})
                with urlopen(request, timeout=3):
                    pass
    except (ValueError, KeyError, OSError) as exc:
        parser.exit(1, f"alerts: {exc}\n")


if __name__ == "__main__":
    main()
