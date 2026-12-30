"""The number formats of `vqengine.low_bit`, and the low-bit layer with a kernel package that only calculates."""
import types

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("transformers")

from torch import nn

from vqengine import low_bit as L


def test_the_4_bit_numbers():
    x = torch.tensor([0.0, 0.2, 0.3, 0.7, 1.2, 1.3, 1.8, 2.4, 2.6, 3.4, 4.9, 5.1, 9.0])
    want = torch.tensor([0.0, 0.0, 0.5, 0.5, 1.0, 1.5, 2.0, 2.0, 3.0, 3.0, 4.0, 6.0, 6.0])
    assert torch.equal(L.e2m1(x), want)
    assert torch.equal(L.e2m1(-x), -want)


def test_the_largest_of_16_values_stays_almost_exact_in_4_bit():
    x = torch.randn(64, 32, generator=torch.Generator().manual_seed(0)) * 100
    y = L.round_fp4(x)
    top = x.unflatten(-1, (-1, 16)).abs().argmax(-1, keepdim=True)
    a, b = (t.unflatten(-1, (-1, 16)).gather(-1, top) for t in (x, y))
    assert ((a - b).abs() / a.abs()).max() < 0.07                # the scale itself has 8 bits
    assert ((x - y).norm() / x.norm()) < 0.15


def test_a_group_of_zeros_stays_zero():
    x = torch.zeros(2, 32)
    x[0, 20] = 5.0
    y = L.round_fp4(x)
    assert torch.equal(y[1], x[1]) and torch.equal(y[0, :16], x[0, :16]) and abs(float(y[0, 20]) - 5) < 0.4
    assert torch.isfinite(L.Simulated().fp8(torch.zeros(1, 128), L.Simulated().pack(torch.randn(128, 128), "fp8"))).all()


def layers(bias=False):
    torch.manual_seed(1)
    return [m.requires_grad_(False) for m in (nn.Linear(256, 128, bias=bias), nn.Linear(256, 256, bias=bias))]


@pytest.mark.parametrize("kind, limit", [("fp8", 0.045), ("fp4", 0.17)])
@pytest.mark.parametrize("bias", [False, True])
def test_one_product_gives_the_results_of_its_layers(kind, limit, bias):
    ms, x = layers(bias), torch.randn(1, 7, 256)
    low = L.LowBitLinear(ms, kind, float(x.abs().max()), L.Simulated())
    want = torch.cat([m(x) for m in ms], dim=-1)
    got = low(x)
    assert got.shape == want.shape and low.sizes == [128, 256]
    assert (got - want).norm() / want.norm() < limit


def test_4_bit_cuts_off_only_far_above_the_calibration():
    ms, x = layers(), torch.randn(5, 256)
    top = float(x.abs().max())
    err = lambda t: float((L.LowBitLinear(ms, "fp4", t, L.Simulated())(x) - torch.cat([m(x) for m in ms], -1)).norm())
    assert err(top / 1.9) < 1.3 * err(top) and err(top / 20) > 3 * err(top)


class FourBit(types.SimpleNamespace):
    """The functions of the package `fp4_gemm`, with the rounding of `Simulated`. It holds the values and no packed bits."""

    def quantize_fp4_sfa_fp16(self, w, is_sfb=False):
        assert is_sfb and w.dtype == torch.float16 and float(w.abs().max()) <= L.FP4_TOP * 1.001
        return L.round_fp4(w), torch.zeros(1)

    def quantize_fp4_sfa_bf16(self, x):
        assert x.dtype == torch.bfloat16 and x.dim() == 2
        return L.round_fp4(x), torch.zeros(1)

    def nvfp4_gemm_bf16(self, a, b, sfa, sfb, alpha, variant):
        return (alpha * a @ b.T).to(torch.bfloat16)


class EightBit(types.SimpleNamespace):
    def fp8_blockwise_linear_bf16(self, x, w, sx, sw):
        assert x.dtype == w.dtype == torch.float8_e4m3fn and sx.shape == (x.shape[0], x.shape[1] // 128) and sw.shape == (w.shape[0] // 128, w.shape[1] // 128)
        x = x.float() * sx.repeat_interleave(128, 1)
        return (x @ (w.float() * sw.repeat_interleave(128, 0).repeat_interleave(128, 1)).T).to(torch.bfloat16)


@pytest.mark.parametrize("kind", ["fp8", "fp4"])
def test_the_kernels_get_the_same_numbers_as_the_simulation(kind):
    hub = L.Hub.__new__(L.Hub)
    hub.four, hub.eight, hub.variant = FourBit(), EightBit(), -1
    ms, x = layers(True), 30 * torch.randn(3, 256)
    top = float(x.abs().max())
    a, b = (L.LowBitLinear(ms, kind, top, how)(x) for how in (hub, L.Simulated()))
    assert (a - b).norm() / b.norm() < 0.05                      # the inputs in bfloat16 can fall on the other side of a rounding limit


def test_a_package_with_a_wrong_checksum_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(torch.version, "cuda", "13.2")
    v = torch.__version__.split(".")
    d = tmp_path / "build" / f"torch{v[0]}{v[1]}-cxx11-cu132-x86_64-linux"
    d.mkdir(parents=True)
    (d / "__init__.py").write_text("value = 1")
    (d / "metadata.json").write_text('{"digest": {"files": {"__init__.py": "AAAA"}}}')
    with pytest.raises(RuntimeError, match="checksum"):
        L.package("fp4_gemm", tmp_path)


def test_a_change_between_no_and_cannot_tell_is_not_a_change_for_the_engine():
    from benchmarks.check_low_bit import judge
    from vqengine.questions import yes_no
    part = [("dog", yes_no("Is there a dog?"))]
    test = [("clip", part, {"dog": [(0, 10, False)]}, [(1.0, None), (2.0, None), (3.0, None)])]
    answers = lambda *p: [[[(torch.tensor(x), 1.0)] for x in p]]
    ref = answers([0.1, 0.5, 0.4], [0.1, 0.5, 0.4], [0.8, 0.1, 0.1])
    got = judge(test, ref, answers([0.1, 0.4, 0.5], [0.8, 0.1, 0.1], [0.1, 0.8, 0.1]))
    assert (got["changed"], got["engine_answers_changed"], got["right_to_wrong"], got["wrong_to_right"]) == (3, 2, 1, 1)


def small_model():
    """A pass object with one layer of each kind of place and no other part of a model."""
    layer = types.SimpleNamespace(self_attn=types.SimpleNamespace(**{k: layers()[0] for k in ("q_proj", "k_proj", "v_proj", "o_proj")}),
                                  mlp=types.SimpleNamespace(**{k: layers()[0] for k in ("gate_proj", "up_proj", "down_proj")}))
    merger = lambda: types.SimpleNamespace(linear_fc1=layers()[0], linear_fc2=layers()[0])
    block = types.SimpleNamespace(attn=types.SimpleNamespace(qkv=layers()[0], proj=layers()[0]), mlp=types.SimpleNamespace(linear_fc1=layers()[0], linear_fc2=layers()[0]))
    return types.SimpleNamespace(lm=types.SimpleNamespace(layers=[layer]), visual=types.SimpleNamespace(blocks=[block], merger=merger(), deepstack_merger_list=[merger()]))


def test_two_passes_share_the_products_and_the_16_bit_weights_can_go(monkeypatch):
    model = small_model()

    def init(self, frame_pass, **more):
        nn.Module.__init__(self)
        self.packed, self.lm, self.visual = True, model.lm, model.visual
    monkeypatch.setattr(L.FixedFramePass, "__init__", init)
    top = {(kind, i): 4.0 for kind, i, _ in L.sites(model)}
    one = L.LowBitPass(None, L.PLANS["fp4"], top, L.Simulated())
    two = L.LowBitPass(None, L.PLANS["fp4"], None, None, like=one)
    assert two.low is one.low and len(one.low) == len(top)
    x, qkv = torch.randn(1, 3, 256), next(s for s in L.sites(model) if s[0] == "qkv")[2]
    before = two.product("qkv", 0, qkv, x)
    L.drop(qkv)
    assert all(m.weight.numel() == 0 for m in qkv)
    assert all(torch.equal(a, b) for a, b in zip(before, two.product("qkv", 0, qkv, x)))
