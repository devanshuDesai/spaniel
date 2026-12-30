"""Record contract and configuration versions.

"""
import hashlib
import json

CONTRACT_VERSION = "1.0"
# Size limits. A measurement on CPU showed that the envelope alone has about 400 bytes
# in JSON, with IDs of 32 characters. The limit of 512 bytes therefore applies to the
# stored row: the log stores the envelope fields that repeat one time for each
# combination (see recordslog.py), and a row holds the body and a few numbers.
MAX_RECORD_BYTES = 1024      # the JSON form that the endpoint returns
MAX_BODY_BYTES = 400         # the body, which is the variable part of the stored row
MAX_STORED_ROW_BYTES = 512   # the body plus the fixed columns of the row
MAX_NAME_BYTES = 64          # a stream name, a question ID, and an option value, in UTF-8
RECORD_TYPES = (
    "observation", "event", "interval", "gap", "stats", "question", "config",
    "run", "audit_sample", "loss", "deletion",
)
# A frame message is not a record of the log, so "frame" is not in this list.


def canonical_json(obj) -> str:
    """Canonical JSON for hashing: sorted keys and no spaces.

    This is equal to RFC 8785 for the values that the contract uses: strings,
    integers, booleans, null, lists, and objects. A float is not permitted in a
    hashed object, because its text form is not unique.
    """
    def check(x):
        if isinstance(x, float):
            raise TypeError("a float is not permitted in a hashed object; use an integer or a string")
        if isinstance(x, dict):
            for k, v in x.items():
                if not isinstance(k, str):
                    raise TypeError("an object key must be a string")
                check(v)
        elif isinstance(x, (list, tuple)):
            for v in x:
                check(v)
    check(obj)
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def sha256_hex(obj) -> str:
    return hashlib.sha256(canonical_json(obj).encode("utf-8")).hexdigest()


def config_version(system_parts: dict, question_parts: dict) -> str:
    """The configuration version of one question: a hash of the system hash and the question hash.

    A change of one question does not change the configuration version of a different question.
    """
    return sha256_hex({"question": sha256_hex(question_parts), "system": sha256_hex(system_parts)})[:32]


def make_record(rtype: str, *, producer_id: str, stream: str, execution_id: str, t_event: int,
                time_source: str = "ingest", time_uncertainty_ms: int = 0, body: dict | None = None,
                question: str | None = None, question_version: int | None = None,
                config_version: str | None = None, describes_from: int | None = None,
                checkpoint: bool = False) -> dict:
    """Build one record with its envelope, and check its type and its size."""
    if rtype not in RECORD_TYPES:
        raise ValueError(f"unknown record type: {rtype}")
    rec = {
        "v": CONTRACT_VERSION, "type": rtype, "producer_id": producer_id, "stream": stream,
        "execution_id": execution_id, "t_event": int(t_event), "time_source": time_source,
        "time_uncertainty_ms": int(time_uncertainty_ms),
    }
    if question is not None:
        rec.update(question=question, question_version=question_version, config_version=config_version)
    if describes_from is not None:
        rec["describes_from"] = int(describes_from)   # the earliest time that the record describes
    if checkpoint:
        rec["checkpoint"] = True
    rec["body"] = body or {}
    for name, text in (("stream", stream), ("question", question)):
        if text is not None and len(text.encode("utf-8")) > MAX_NAME_BYTES:
            raise ValueError(f"the {name} name has {len(text.encode('utf-8'))} bytes, and the limit is {MAX_NAME_BYTES}")
    body_size = len(json.dumps(rec["body"], separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if body_size > MAX_BODY_BYTES:
        raise ValueError(f"the body has {body_size} bytes, and the limit is {MAX_BODY_BYTES}")
    size = len(json.dumps(rec, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
    if size > MAX_RECORD_BYTES:
        raise ValueError(f"the record has {size} bytes, and the limit is {MAX_RECORD_BYTES}")
    return rec


def described_from(rec: dict) -> int:
    """The earliest time that a record describes. It can be earlier than the event time."""
    return rec.get("describes_from", rec["t_event"])
