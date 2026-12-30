"""Record contract, configuration versions, the time model, and the slots."""
import json
from pathlib import Path

import pytest

from vqcore.records import MAX_BODY_BYTES, MAX_NAME_BYTES, canonical_json, config_version, described_from, make_record
from vqcore.slots import observe, slot_offset_ms, slot_time_ms, slots_in, validate_sample_ms
from vqcore.timemodel import LiveTimeModel, file_event_time

FIXTURES = Path(__file__).with_name("observation_fixtures.json")
BASE = dict(producer_id="p", stream="s", execution_id="e", t_event=1000)


# ---- records ----

def test_canonical_json_sorts_keys_and_refuses_floats():
    assert canonical_json({"b": 1, "a": [True, None, "x"]}) == '{"a":[true,null,"x"],"b":1}'
    with pytest.raises(TypeError):
        canonical_json({"a": 0.5})


def test_config_version_of_one_question_does_not_depend_on_another_question():
    system = {"model": "m@1", "fps": 5}
    a1 = config_version(system, {"plan": "a", "on": "0.6"})
    b1 = config_version(system, {"plan": "b", "on": "0.6"})
    b2 = config_version(system, {"plan": "b", "on": "0.7"})
    assert a1 != b1 and b1 != b2
    assert a1 == config_version(system, {"on": "0.6", "plan": "a"})        # key order has no effect
    assert a1 != config_version({"model": "m@2", "fps": 5}, {"plan": "a", "on": "0.6"})


def test_record_envelope_and_limits():
    rec = make_record("interval", body={"id": "i1"}, describes_from=400, question="q", question_version=2,
                      config_version="c", **BASE)
    assert rec["v"] == "1.0" and rec["type"] == "interval" and rec["question_version"] == 2
    assert described_from(rec) == 400
    assert described_from(make_record("event", **BASE)) == 1000
    with pytest.raises(ValueError):
        make_record("frame", **BASE)                                       # a frame message is not a record of the log
    with pytest.raises(ValueError):
        make_record("event", body={"text": "x" * MAX_BODY_BYTES}, **BASE)
    with pytest.raises(ValueError):
        make_record("event", **{**BASE, "stream": "s" * (MAX_NAME_BYTES + 1)})


# ---- time model ----

def test_ingest_time_is_the_anchor_plus_monotonic_time():
    m = LiveTimeModel()
    m.anchor(1_000_000, 500)
    assert m.stamp(700).t_event == 1_000_200
    assert file_event_time(5_000_000, 1200) == 5_001_200


def test_backward_step_of_the_clock_source():
    """Event time never goes backward, and the uncertainty is the size of the step at least."""
    m = LiveTimeModel("camera", base_uncertainty_ms=1000)
    m.anchor(1_000_000, 0)
    assert m.stamp(200, camera_utc_ms=1_000_200).t_event == 1_000_200
    s = m.stamp(400, camera_utc_ms=990_400)                                # the camera clock steps back 10 seconds
    assert s.t_event == 1_000_201
    assert s.gap == (1_000_201, 1_000_201, "clock_step_back")
    assert s.time_source == "camera" and s.uncertainty_ms >= 10_000
    s2 = m.stamp(600, camera_utc_ms=990_600)                               # no second jump
    assert s2.gap is None and s2.t_event == 1_000_401


def test_restart_knows_only_the_committed_time():
    """After a restart, the new anchor is above the highest committed time."""
    m = LiveTimeModel(high_committed_ms=2_000_000)
    assert m.anchor(1_999_000, 0) == 1001
    s = m.stamp(0)
    assert s.t_event == 2_000_001 and s.uncertainty_ms >= 1001


def test_forward_jump_gives_one_gap():
    """A jump of more than 2 seconds gives a gap for the jumped range."""
    m = LiveTimeModel("camera")
    m.anchor(1_000_000, 0)
    m.stamp(200, camera_utc_ms=1_000_200)
    s = m.stamp(400, camera_utc_ms=1_005_400)
    assert s.gap == (1_000_200, 1_005_400, "clock_jump") and s.t_event == 1_005_400
    assert m.stamp(600, camera_utc_ms=1_005_600).gap is None
    assert m.stamp(800, camera_utc_ms=1_007_500).gap is None               # 1.7 seconds is below the limit


def test_slow_drift_of_the_camera_clock_is_no_jump():
    m = LiveTimeModel("camera")
    m.anchor(0, 0)
    for i in range(1, 30_000):                                             # 3 seconds of drift in 100 minutes
        s = m.stamp(i * 200, camera_utc_ms=i * 200 + i // 10)
        assert s.gap is None
    assert s.t_event == 29_999 * 200 + 2999


def test_media_time_jump_with_the_host_clock():
    m = LiveTimeModel("ingest")
    m.anchor(1_000_000, 0)
    m.stamp(200, media_ms=200)
    s = m.stamp(400, media_ms=9_400)
    assert s.gap == (1_000_400, 1_000_400, "media_jump") and s.t_event == 1_000_400


# ---- slots ----

def test_sample_time_limits():
    """A sample time below the inference period is refused."""
    validate_sample_ms(1000, 200)
    validate_sample_ms(2000, 1000)
    with pytest.raises(ValueError):
        validate_sample_ms(500, 200)
    with pytest.raises(ValueError):
        validate_sample_ms(1000, 2000)


def test_slot_offsets_are_fixed_and_inside_the_period():
    offsets = {slot_offset_ms("cam1", "q1", k, 7, 1000) for k in range(200)}
    assert all(0 <= o < 1000 for o in offsets) and len(offsets) > 100
    assert slot_offset_ms("cam1", "q1", 5, 7, 1000) == slot_offset_ms("cam1", "q1", 5, 7, 1000)
    assert [slot_offset_ms("cam1", q, 5, 7, 1000) for q in ("q1", "q2", "q3")] != [slot_offset_ms("cam1", "q1", 5, 7, 1000)] * 3
    assert slot_offset_ms("cam1", "q1", 5, 8, 1000) != slot_offset_ms("cam1", "q1", 5, 7, 1000)


def test_one_slot_in_each_sample_period():
    got = slots_in("cam1", "q1", 7, 1000, 10_000, 20_000)
    assert [k for k, _ in got] == list(range(10, 20))
    assert all(k * 1000 <= t < (k + 1) * 1000 for k, t in got)
    assert all(t == slot_time_ms("cam1", "q1", k, 7, 1000) for k, t in got)


def test_observation_fixtures():
    """One case at the limit and one case above it, for each value source."""
    cases = json.loads(FIXTURES.read_text())["cases"]
    assert {c["value_source"] for c in cases} == {"readout_frame", "tracker", "detector", "readout_window"}
    for c in cases:
        o = observe(1, c["t_slot"], stable_value=c["stable_value"], raw_value=c["raw_value"], raw_p=c["raw_p"],
                    value_source=c["value_source"], t_evidence=c["t_evidence"], period_ms=c["period_ms"])
        assert (o.stable_state, o.unknown_reason) == (c["state"], c["reason"]), c["name"]
        if o.stable_state == "unknown":
            assert o.stable_value is None, c["name"]


def test_observation_refuses_evidence_from_after_the_slot():
    with pytest.raises(ValueError):
        observe(1, 1000, stable_value=True, raw_value=True, raw_p=0.9, value_source="readout_frame",
                t_evidence=1001, period_ms=200)
