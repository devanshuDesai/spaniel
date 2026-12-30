"""The linear layers of the decision model in 8-bit or 4-bit.

A linear layer multiplies the activations of all tokens with a weight matrix. These products are most of the work of the frame pass.
A Blackwell GPU (RTX 50 series) does them faster in 8-bit (FP8) and in 4-bit (NVFP4) than in 16-bit, but PyTorch has no fast
kernel for our small shapes. The kernels here come from the packages `flashrt/fp4-gemm` and `flashrt/fp8-gemm` (Apache-2.0).

  - FP8: each value has 8 bits. 128 values of one token share a scale, and each tile of 128 x 128 weights shares a scale.
  - NVFP4: each value has 4 bits. 16 values share a scale of 8 bits, and one more factor holds for the full tensor. For the
    weights, this factor comes from the largest weight. For the activations, it comes from `Calibration`, with room above it.

Attention, the norms, the first layer of the vision model, and the output layer stay in 16-bit.

`Hub` runs the kernels. `Simulated` calculates the same rounding in PyTorch, on each device. It is slow, and it is for tests and for the
question whether an error comes from the number format or from a kernel.
"""
import base64
import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from torch import nn

from vqengine.fixed_pass import FixedFramePass, rope

RANGES = Path(__file__).parent / "low_bit_ranges"

E4M3_MAX, E2M1_MAX = 448.0, 6.0
FP4_TOP = E4M3_MAX * E2M1_MAX                                 # the largest number that NVFP4 can hold before the factor of the tensor
PACKAGES = {"fp4_gemm": ("flashrt/fp4-gemm", "fa56cd66fea8dddf844e8e0d69e4449b4ae7d42b"),
            "fp8_gemm": ("flashrt/fp8-gemm", "84b03514c3fbed18d032cb380aa8bb7b457eebc0")}
TEXT, VISION = ("qkv", "o", "gate_up", "down"), ("v_qkv", "v_proj", "v_fc1", "v_fc2", "v_merge")


# ---- the number formats ----

def e2m1(x):
    """The nearest number of 0, 0.5, 1, 1.5, 2, 3, 4, 6, with the sign of x."""
    a = x.abs().clamp(max=E2M1_MAX)
    step = torch.where(a < 2, 0.5, torch.where(a < 4, 1.0, 2.0))
    return torch.copysign(torch.round(a / step) * step, x)


def e4m3(x):
    return x.clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).to(x.dtype)


def round_fp4(x):
    """NVFP4 without the factor of the tensor: 16 values share a scale, and the scale is an 8-bit number."""
    b = x.float().unflatten(-1, (-1, 16))
    scale = e4m3(b.abs().amax(-1, keepdim=True) / E2M1_MAX)
    return torch.where(scale > 0, e2m1(b / scale.clamp(min=2.0 ** -9)) * scale, 0.0).flatten(-2)


def scales_fp8(x):
    """One scale for 128 values of a token."""
    return (x.unflatten(-1, (-1, 128)).abs().amax(-1) / E4M3_MAX).clamp(min=1e-12)


def tile_scales_fp8(w):
    """One scale for a tile of 128 x 128 weights."""
    n, k = w.shape
    return (w.view(n // 128, 128, k // 128, 128).abs().amax((1, 3)) / E4M3_MAX).clamp(min=1e-12)


# ---- the two ways to calculate ----

class Simulated:
    """The rounded numbers, multiplied in bfloat16. This type holds each 4-bit number with its scale exactly. For 8-bit it adds a small
    error: a bfloat16 number has 4 bits more than an FP8 number."""

    def pack(self, w, kind):
        if kind == "fp4":
            return (round_fp4(w).to(torch.bfloat16),)
        s = tile_scales_fp8(w).repeat_interleave(128, 0).repeat_interleave(128, 1)
        return ((e4m3(w / s) * s).to(torch.bfloat16),)

    def fp4(self, x, packed, alpha):
        return F.linear(round_fp4(x).to(torch.bfloat16), packed[0]).float() * alpha

    def fp8(self, x, packed):
        s = scales_fp8(x).repeat_interleave(128, -1)
        return F.linear((e4m3(x / s) * s).to(torch.bfloat16), packed[0])


def package(name, root=None):
    """The Python package of a kernel, from a fixed revision. The checksums come from the file `metadata.json` of the package."""
    if name in sys.modules:
        return sys.modules[name]
    repo, revision = PACKAGES[name]
    build = "torch{}{}-cxx11-cu{}-x86_64-linux".format(*torch.__version__.split(".")[:2], torch.version.cuda.replace(".", ""))
    if root is None:
        from huggingface_hub import snapshot_download
        root = snapshot_download(repo, revision=revision, allow_patterns=[f"build/{build}/*"])
    folder = Path(root) / "build" / build
    if not folder.is_dir():
        raise RuntimeError(f"{repo} has no build for {build}")
    files = json.loads((folder / "metadata.json").read_text())["digest"]["files"]
    for file, want in files.items():
        got = base64.b64encode(hashlib.sha256((folder / file).read_bytes()).digest()).decode()
        if got != want:
            raise RuntimeError(f"{repo}: the checksum of {file} is wrong")
    spec = importlib.util.spec_from_file_location(name, folder / "__init__.py", submodule_search_locations=[str(folder)])
    sys.modules[name] = module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class Hub:
    """The kernels. Their result is in bfloat16."""

    def __init__(self, variant=-1):
        self.four, self.eight, self.variant = package("fp4_gemm"), package("fp8_gemm"), variant

    def pack(self, w, kind):
        if kind == "fp4":
            return self.four.quantize_fp4_sfa_fp16(w.to(torch.float16).contiguous(), is_sfb=True)
        s = tile_scales_fp8(w)
        full = s.repeat_interleave(128, 0).repeat_interleave(128, 1)
        return (w / full).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn).contiguous(), s

    def fp4(self, x, packed, alpha):
        a, scales = self.four.quantize_fp4_sfa_bf16(x.to(torch.bfloat16))
        return self.four.nvfp4_gemm_bf16(a, packed[0], scales, packed[1], alpha=alpha, variant=self.variant)

    def fp8(self, x, packed):
        s = scales_fp8(x)
        q = (x.unflatten(-1, (-1, 128)) / s[..., None]).flatten(-2).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        return self.eight.fp8_blockwise_linear_bf16(q, packed[0], s, packed[1])


class LowBitLinear(nn.Module):
    """One or more linear layers with the same input as one product. The result is the results of the layers, side by side.

    `top` is the largest activation of the calibration. A value above `room` times this number is cut off (4-bit only).
    """

    def __init__(self, layers, kind, top, how, room=2.0):
        super().__init__()
        w = torch.cat([m.weight.detach().float() for m in layers])
        self.kind, self.how, self.dtype, self.k = kind, how, layers[0].weight.dtype, w.shape[1]
        self.sizes = [m.weight.shape[0] for m in layers]
        self.a = self.w = 1.0
        if kind == "fp4":
            self.a, self.w = room * top / FP4_TOP, float(w.abs().max()) / FP4_TOP
            w = w / self.w
        for i, t in enumerate(how.pack(w, kind)):
            self.register_buffer(f"packed{i}", t, persistent=False)
        self.parts = i + 1
        bias = [m.bias for m in layers]
        self.register_buffer("bias", torch.cat(bias).detach().clone() if bias[0] is not None else None, persistent=False)

    def forward(self, x):
        flat, packed = x.reshape(-1, self.k).float(), [getattr(self, f"packed{i}") for i in range(self.parts)]
        y = self.how.fp4(flat / self.a, packed, self.a * self.w) if self.kind == "fp4" else self.how.fp8(flat, packed)
        y = y.to(self.dtype)
        return (y if self.bias is None else y + self.bias).view(*x.shape[:-1], -1)


# ---- the frame pass ----

def sites(fixed):
    """Each place where a product runs: the kind of the place, a name, and its layers."""
    out = []
    for i, layer in enumerate(fixed.lm.layers):
        a, m = layer.self_attn, layer.mlp
        out += [("qkv", i, [a.q_proj, a.k_proj, a.v_proj]), ("o", i, [a.o_proj]), ("gate_up", i, [m.gate_proj, m.up_proj]), ("down", i, [m.down_proj])]
    for i, b in enumerate(fixed.visual.blocks):
        out += [("v_qkv", i, [b.attn.qkv]), ("v_proj", i, [b.attn.proj]), ("v_fc1", i, [b.mlp.linear_fc1]), ("v_fc2", i, [b.mlp.linear_fc2])]
    for i, m in enumerate([fixed.visual.merger, *fixed.visual.deepstack_merger_list]):
        out += [("v_merge", 2 * i, [m.linear_fc1]), ("v_merge", 2 * i + 1, [m.linear_fc2])]
    return out


class Calibration:
    """The largest input value of each place, from some passes in 16-bit."""

    def __init__(self, fixed):
        self.top, self.hooks = {}, []
        for kind, i, layers in sites(fixed):
            self.top[kind, i] = 0.0
            self.hooks.append(layers[0].register_forward_pre_hook(lambda m, x, key=(kind, i): self.see(key, x[0])))

    def see(self, key, x):
        self.top[key] = max(self.top[key], float(x.abs().max()))

    def close(self):
        for h in self.hooks:
            h.remove()
        return self.top


def drop(layers):
    """Remove the 16-bit weights of these layers. The new weight has no part of the old memory."""
    for m in layers:
        m.weight.data = m.weight.data.new_zeros(0)


class LowBitPass(FixedFramePass):
    """The frame pass with low-bit products. `plan` gives the format of each kind of place: "fp4", "fp8", or "16".

    `keep` names single places with another format, for example {("down", 2): "fp8"}. `free=True` removes the 16-bit weights of each
    place that has a low-bit form. The other passes of the same model do not work after that. `like` is another low-bit pass: this
    pass then uses its products, and needs no memory of its own for them.
    """

    def __init__(self, frame_pass, plan, top, how, keep=None, room=2.0, free=False, like=None, **more):
        super().__init__(frame_pass, **more)
        if not self.packed:
            raise ValueError("the low-bit pass has the packed form only")
        if like is not None:
            self.low = like.low
            return
        self.low, keep = nn.ModuleDict(), keep or {}
        for kind, i, layers in sites(self):
            form = keep.get((kind, i), plan.get(kind, "16"))
            if form != "16":
                self.low[f"{kind}_{i}"] = LowBitLinear(layers, form, top[kind, i], how, room)
                if free:
                    drop(layers)

    def product(self, kind, i, layers, x):
        """The results of the layers of one place, as a tuple."""
        name = f"{kind}_{i}"
        if name in self.low:
            return self.low[name](x).split(self.low[name].sizes, dim=-1)
        return tuple(m(x) for m in layers)

    def layer(self, layer, x, cos, sin, mask, past=None):
        (B, L, _), a, m = x.shape, layer.self_attn, layer.mlp
        i, n = a.layer_idx, self.heads // self.kv_heads
        q, k, u = self.product("qkv", i, (a.q_proj, a.k_proj, a.v_proj), layer.input_layernorm(x))
        q = rope(a.q_norm(q.view(B, L, self.heads, self.head_dim)).transpose(1, 2), cos, sin)
        k = rope(a.k_norm(k.view(B, L, self.kv_heads, self.head_dim)).transpose(1, 2), cos, sin)
        u = u.view(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        k, u = (t[:, :, None].expand(-1, -1, n, -1, -1).flatten(1, 2) for t in (k, u))
        y = F.scaled_dot_product_attention(q, k, u, attn_mask=mask)
        x = x + self.product("o", i, (a.o_proj,), y.transpose(1, 2).reshape(B, L, -1))[0]
        gate, up = self.product("gate_up", i, (m.gate_proj, m.up_proj), layer.post_attention_layernorm(x))
        return x + self.product("down", i, (m.down_proj,), m.act_fn(gate) * up)[0], None

    def vision_blocks(self, x, first, last):
        v, taps = self.visual, []
        for i in range(first, last):
            b = v.blocks[i]
            q, k, u = self.product("v_qkv", i, (b.attn.qkv,), b.norm1(x))[0].view(self.v_parts, -1, 3, self.v_heads, self.v_dim // self.v_heads).permute(2, 0, 3, 1, 4).unbind(0)
            q, k = rope(q.float(), self.v_cos, self.v_sin).to(u.dtype), rope(k.float(), self.v_cos, self.v_sin).to(u.dtype)
            y = F.scaled_dot_product_attention(q, k, u).transpose(1, 2).reshape(-1, self.v_dim)
            x = x + self.product("v_proj", i, (b.attn.proj,), y)[0]
            h = b.mlp.act_fn(self.product("v_fc1", i, (b.mlp.linear_fc1,), b.norm2(x))[0])
            x = x + self.product("v_fc2", i, (b.mlp.linear_fc2,), h)[0]
            if i in self.taps:
                j = self.taps.index(i)
                taps.append(self.merge(j + 1, v.deepstack_merger_list[j], x))
        return x, taps

    def merge(self, i, m, x):
        x = m.norm(x.view(-1, m.hidden_size) if m.use_postshuffle_norm else x).view(-1, m.hidden_size)
        return self.product("v_merge", 2 * i + 1, (m.linear_fc2,), m.act_fn(self.product("v_merge", 2 * i, (m.linear_fc1,), x)[0]))[0]

    def merged(self, x):
        return self.merge(0, self.visual.merger, x)


PLANS = {
    "16": {},
    "fp8": {k: "fp8" for k in TEXT + VISION},
    "fp4": {k: "fp4" for k in TEXT + VISION},
    "fp4_text": {k: "fp4" for k in TEXT},
    "fp4_text_fp8_vision": {**{k: "fp4" for k in TEXT}, **{k: "fp8" for k in VISION}},
    "fp4_mlp_fp8_rest": {**{k: "fp8" for k in TEXT + VISION}, "gate_up": "fp4", "down": "fp4"},
}


def read_ranges(model):
    """The largest input value of each layer. `benchmarks.make_low_bit_ranges` writes the file."""
    path = RANGES / f"{model}.json"
    if not path.exists():
        raise FileNotFoundError(f"{path} does not exist. Make it with `python -m benchmarks.make_low_bit_ranges --decision {model} --video …`")
    return {(k.rsplit("_", 1)[0], int(k.rsplit("_", 1)[1])): v for k, v in json.loads(path.read_text())["top"].items()}
