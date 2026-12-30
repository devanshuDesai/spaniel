"""The limits of the startup checks. No model."""
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from vqengine.startup import StartupError, furthest

GOOD = [(torch.tensor([0.7, 0.3]), 1.0), (torch.tensor([0.2, 0.8]), 1.0)]


def test_the_largest_difference_and_the_changed_answers():
    other = [(torch.tensor([0.4, 0.6]), 1.0), (torch.tensor([0.25, 0.75]), 1.0)]
    d, changed = furthest(GOOD, other)
    assert d == pytest.approx(0.3) and changed == 1


@pytest.mark.parametrize("side", [0, 1])
def test_a_value_that_is_not_a_number_is_an_error(side):
    bad = [GOOD[0], (torch.tensor([float("nan"), 0.8]), 1.0)]
    pair = [GOOD, GOOD]
    pair[side] = bad
    with pytest.raises(StartupError):
        furthest(*pair)


def test_a_reference_in_32_bit_has_the_full_precision():
    import vqengine.library  # noqa: F401
    assert not torch.backends.cudnn.allow_tf32 and not torch.backends.cuda.matmul.allow_tf32


@pytest.mark.parametrize("changed, p99, largest, good", [
    (0, 0.000042, 0.001133, True),          # the frame pass on the RTX 5090, 40,000 answers
    (0, 0.000042, 0.07, False),             # the error of a reference with TF32
    (0, 0.002, 0.004, False),               # many small errors
    (1, 0.000042, 0.001133, False),         # a changed answer
])
def test_the_32_bit_rule_of_ts_02(changed, p99, largest, good):
    from benchmarks.check_equal import rule
    side = {"changed": changed, "p99_difference": p99, "largest_difference": largest}
    assert rule({"compiled": side}, 32, lambda x: x)["pass"] is good
