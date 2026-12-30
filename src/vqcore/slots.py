"""Sample slots, observations, and the limits for old evidence.

"""
import hashlib
from dataclasses import dataclass

MIN_SAMPLE_MS = 1000


def validate_sample_ms(sample_ms: int, inference_period_ms: int) -> None:
    """The sample time is 1,000 ms at least, and never below the inference period."""
    if sample_ms < MIN_SAMPLE_MS:
        raise ValueError(f"sample_ms is {sample_ms}, and the minimum is {MIN_SAMPLE_MS}")
    if sample_ms < inference_period_ms:
        raise ValueError(f"sample_ms is {sample_ms}, below the inference period of {inference_period_ms} ms")


def slot_offset_ms(stream: str, question: str, slot_number: int, seed: int, sample_ms: int) -> int:
    """A fixed offset inside the sample period, from a hash. Repeat runs give the same offsets."""
    text = f"{stream}|{question}|{slot_number}|{seed}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(text).digest()[:8], "big") % sample_ms


def slot_time_ms(stream: str, question: str, slot_number: int, seed: int, sample_ms: int) -> int:
    return slot_number * sample_ms + slot_offset_ms(stream, question, slot_number, seed, sample_ms)


def slots_in(stream: str, question: str, seed: int, sample_ms: int, t_from: int, t_to: int):
    """The slots with a slot time in [t_from, t_to), as (slot_number, slot_time)."""
    out = []
    k = max(0, t_from // sample_ms - 1)
    while k * sample_ms < t_to:
        t = slot_time_ms(stream, question, k, seed, sample_ms)
        if t_from <= t < t_to:
            out.append((k, t))
        k += 1
    return out


# Limit for the age of the evidence at the slot time, for each value source.
# The unit is one period of that source.
EVIDENCE_LIMIT_PERIODS = {
    "readout_frame": 1,    # the newest inference frame
    "tracker": 1,          # the newest inference frame
    "detector": 3,         # the newest detection frame that has a result
    "readout_window": 2,   # the newest frame of the newest window that has an answer
}


@dataclass(frozen=True)
class Observation:
    slot_number: int
    t_slot: int
    stable_state: str          # "known" or "unknown"
    stable_value: object
    raw_value: object
    raw_p: float | None
    value_source: str
    t_evidence: int | None
    unknown_reason: str | None
    stable_censored: bool = False
    raw_censored: bool = False


def observe(slot_number: int, t_slot: int, *, stable_value, raw_value, raw_p, value_source: str,
            t_evidence: int | None, period_ms: int, stable_censored: bool = False,
            raw_censored: bool = False) -> Observation:
    """Build the observation of one slot. This is the only rule for old evidence.

    period_ms is the period of the value source: the inference period, the detection
    period, or the window period.
    """
    if value_source not in EVIDENCE_LIMIT_PERIODS:
        raise ValueError(f"unknown value source: {value_source}")
    reason = None
    if t_evidence is None:
        reason = "no_frame"
    elif t_evidence > t_slot:
        raise ValueError("the evidence of a slot cannot be later than the slot time")
    elif t_slot - t_evidence > EVIDENCE_LIMIT_PERIODS[value_source] * period_ms:
        reason = "stale_evidence"
    elif stable_value is None:
        reason = "no_stable_answer"
    if reason:
        fresh = reason == "no_stable_answer"       # the raw answer is reported only when its evidence is fresh
        return Observation(slot_number, t_slot, "unknown", None, raw_value if fresh else None, raw_p if fresh else None,
                           value_source, t_evidence, reason, False, raw_censored and fresh)
    return Observation(slot_number, t_slot, "known", stable_value, raw_value, raw_p, value_source, t_evidence,
                       None, stable_censored, raw_censored)
