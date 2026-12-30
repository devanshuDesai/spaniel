"""The frame pass of the decision model as one function with fixed shapes: pixels in, option probabilities out.

The library runs the vision model, a prefix pass, a copy of
the cache, and a row batch, and it builds positions and masks from the input each time. In our workload, all of them
are the same for each frame, because a registration of questions fixes the prompt. This module computes them one time.

It uses the weights of the library model and writes the forward pass again, with three differences:

  - No cache object. The prefix pass returns the keys and values of each layer, and the row batch gets them as tensors.
  - The last layer norm and the output layer run on one token for each row, and not on each token.
  - The option probabilities are calculated on the GPU, in 32-bit, and go to the CPU in one copy.

`packed=True` puts the prefix and all rows in one sequence, with no empty places between the rows. A mask lets each row
see the prefix and itself only. The model then runs one time through its layers, and not two times. The result is the
same calculation. The shape depends on the token budget for all rows together, and not on the length of each row.

`load` puts a new question set into the same tensors. No shape changes, so a compiled pass stays valid. `load_rows` does the
same from token lists, with a few operations and no processor. The phrase check uses it, because its rows change each second.

With `store`, the pass writes the visual features of each frame into a ring of the last frames. The phrase check reads them
and needs no vision model. `slot` is the place of the frame in the ring.

With `words=True`, the result also has the best next token of each row and its probability. `vqengine.short_text` makes a short text with it.
"""
import torch
import torch.nn.functional as F
from torch import nn
from transformers.models.qwen3_vl import modeling_qwen3_vl as lib


def rotate_half(x):
    a, b = x.chunk(2, dim=-1)
    return torch.cat((-b, a), dim=-1)


def rope(x, cos, sin):
    return x * cos + rotate_half(x) * sin


class FixedFramePass(nn.Module):
    """Build it from a `vqengine.library.FramePass` after `prepare`.

    `budget` is the number of tokens for all rows together (packed form). `max_rows` and `max_options` give the size of
    the result. The defaults fit the question set of the frame pass, and the budget is a multiple of 64.
    """

    def __init__(self, frame_pass, packed=True, budget=None, max_rows=None, max_options=None, store=None, words=False):
        super().__init__()
        self.words = words
        self.loaded = None                                    # the tokens and the options of the last `load_rows`
        m, p = frame_pass.model, frame_pass.plan
        self.budget = budget or -(-sum(p["lengths"]) // 64) * 64
        self.max_rows = max_rows or len(p["rows"])
        self.max_options = max_options or max(len(o) for o in p["option_ids"])
        self.packed, self.dtype = packed, frame_pass.dtype
        self.visual, self.lm, self.lm_head = m.model.visual, m.model.language_model, m.lm_head
        text, vision = m.config.text_config, m.config.vision_config
        self.heads, self.kv_heads, self.head_dim = text.num_attention_heads, text.num_key_value_heads, text.head_dim
        self.v_heads, self.v_dim = vision.num_heads, vision.hidden_size
        self.taps = list(vision.deepstack_visual_indexes)
        self.row_len, self.cut = p["row_len"], p["cut"]
        with torch.no_grad():
            self._vision_constants(m, p["grid"])
            self._text_constants(m, p, frame_pass)
            self._row_places(m, p)
        if store is not None:
            self.register_buffer("store", store, persistent=False)
            self.register_buffer("slot", torch.zeros(1, dtype=torch.long, device=store.device), persistent=False)
        else:
            self.store = None

    def _row_places(self, m, p):
        """The rotation values of a row. Token j of each row has the same place, because each row comes after the prefix."""
        first, n = int(p["pos"][0, 0, 0]), p["row_len"]
        for i, length in enumerate(p["lengths"]):
            if not torch.equal(p["pos"][:, i, :length], (first + torch.arange(length, device=p["pos"].device)).expand(3, -1)):
                raise ValueError("the tokens of a row do not have places in sequence")
        at = (first + torch.arange(n, device=p["pos"].device))[None].expand(3, 1, -1)
        cos, sin = self.lm.rotary_emb(self.x if self.packed else self.x_rows, at)
        self._const("place_cos", cos[0]), self._const("place_sin", sin[0])

    @torch.no_grad()
    def load_rows(self, tokens, options):
        """Take a new question set: a list of token IDs and a list of option token IDs for each row (packed form)."""
        P, R, K = self.cut, self.max_rows, self.max_options
        used = sum(len(t) for t in tokens)
        if max(len(t) for t in tokens) > self.row_len:
            raise ValueError(f"a row has {max(len(t) for t in tokens)} tokens, and the limit for one row is {self.row_len}")
        if used > self.budget or len(tokens) > R or max(len(o) for o in options) > K:
            raise ValueError(f"{len(tokens)} rows with {used} tokens do not fit in {R} rows and {self.budget} tokens")
        empty = self.budget - used
        ids = [t for row in tokens for t in row] + [0] * empty
        row = [i for i, t in enumerate(tokens) for _ in t] + [-1] * empty
        place = [j for t in tokens for j in range(len(t))] + [0] * empty
        read, a = [], P
        for t in tokens:
            a += len(t)
            read.append(a - 1)
        read += [0] * (R - len(tokens))
        fill = lambda o: list(o) + [0] * (K - len(o))
        opts = [x for o in options for x in fill(o)] + [0] * (K * (R - len(options)))
        good = [int(k < len(o)) for o in options for k in range(K)] + [0] * (K * (R - len(options)))
        all_ = torch.tensor(ids + row + place + read + opts + good).to(self.x.device)
        ids, row, place, read, opts, good = all_.split([self.budget] * 3 + [R, R * K, R * K])
        there = row >= 0
        self.x[0, P:] = self.lm.embed_tokens(ids).to(self.dtype) * there[:, None]
        self.cos[0, 0, P:], self.sin[0, 0, P:] = self.place_cos[place] * there[:, None], self.place_sin[place] * there[:, None]
        order = torch.arange(self.budget, device=row.device)
        self.mask[0, 0, P:, :P] = there[:, None]
        self.mask[0, 0, P:, P:] = ((row[:, None] == row[None]) & there[:, None] & (order[:, None] >= order[None])) | (order[:, None] == order[None])
        self.read_at.copy_(read), self.options.copy_(opts.view(R, K)), self.valid.copy_(good.view(R, K).bool())
        self.n_options, self.loaded = [len(o) for o in options], (tokens, options)

    @torch.no_grad()
    def load(self, frame_pass):
        """Take the question set that `frame_pass.prepare` built. The frame size and the budgets stay as they are."""
        p = frame_pass.plan
        if p["cut"] != self.cut or p["row_len"] != self.row_len:
            raise ValueError("the prefix or the row length is different")
        self.loaded = None
        self._text_constants(frame_pass.model, p, frame_pass)

    # ---- values that a question set fixes ----

    def _const(self, name, value):
        if name in self._buffers:                 # a new question set: the same memory, so the recorded graph stays valid
            old = self._buffers[name]
            if old.shape != value.shape or old.dtype != value.dtype:
                raise ValueError(f"{name} has the shape {tuple(value.shape)}, and the compiled pass has {tuple(old.shape)}")
            old.copy_(value)
        else:
            self.register_buffer(name, value.clone(), persistent=False)

    def _vision_constants(self, m, grid):
        v = self.visual
        index, weight = lib.get_vision_interpolation_indices_and_weights(
            grid, num_grid_per_side=v.num_grid_per_side, mode=v.interpolation_mode, align_corners=v.interpolation_align_corners,
            spatial_merge_size=v.config.spatial_merge_size, kwargs={})
        self._const("v_pos", (v.pos_embed(index) * weight[:, :, None]).sum(1).to(self.dtype))
        cos, sin = v.rotary_emb(self.v_pos, lib.get_vision_position_ids(grid, v.spatial_merge_size, kwargs={}))
        seqlens, _ = lib.get_vision_attention_seqlens(grid, v.config, kwargs={})
        lengths = (seqlens[1:] - seqlens[:-1]).tolist()
        if len(set(lengths)) != 1:
            raise ValueError("the images of one pass must have one size")
        self.v_parts, n = len(lengths), lengths[0]        # attention stays inside an image, or inside a pair of video frames
        self._const("v_cos", cos.float().view(self.v_parts, 1, n, -1))
        self._const("v_sin", sin.float().view(self.v_parts, 1, n, -1))

    def _text_constants(self, m, p, fp):
        d, P, B, L = p["ids"].device, self.cut, len(p["rows"]), self.row_len
        if B > self.max_rows or max(len(o) for o in p["option_ids"]) > self.max_options:
            raise ValueError("too many rows or options for this pass")
        ids = p["prefix_ids"]
        is_visual = (ids[0] == fp.image_pad) | (ids[0] == fp.video_pad)
        self._const("visual_at", is_visual.nonzero()[:, 0])
        key = "image_grid_thw" if p["video_gap_s"] is None else "video_grid_thw"
        pos, _ = m.model.get_rope_index(ids, **{key: p["grid"]}, attention_mask=p["prefix_mask"], mm_token_type_ids=p["prefix_types"])
        embed = m.get_input_embeddings()
        x_prefix, x_rows = embed(ids).to(self.dtype), embed(p["ids"]).to(self.dtype)
        cos_p, sin_p = self.lm.rotary_emb(x_prefix, pos.to(d))
        cos_r, sin_r = self.lm.rotary_emb(x_rows, p["pos"])
        tril = lambda n: torch.ones(n, n, dtype=torch.bool, device=d).tril()
        read_at = torch.zeros(self.max_rows, dtype=torch.long, device=d)
        if self.packed:
            used = sum(p["lengths"])
            if used > self.budget:
                raise ValueError(f"the rows have {used} tokens, and the budget is {self.budget}")
            S = P + self.budget
            mask = torch.eye(S, dtype=torch.bool, device=d)       # an empty place at the end sees itself only
            mask[:P, :P] = tril(P)
            x, cos, sin = [x_prefix[0]], [cos_p[0]], [sin_p[0]]
            a = P
            for i, n in enumerate(p["lengths"]):
                mask[a:a + n, :P] = True
                mask[a:a + n, a:a + n] = tril(n)
                x.append(x_rows[i, :n]), cos.append(cos_r[i, :n]), sin.append(sin_r[i, :n])
                a += n
                read_at[i] = a - 1
            fill = lambda parts: torch.cat(parts + [parts[0].new_zeros(S - a, parts[0].shape[-1])])[None]
            self._const("x", fill(x))
            self._const("cos", fill(cos)[:, None])
            self._const("sin", fill(sin)[:, None])
            self._const("mask", mask[None, None])
        else:
            self._const("x", x_prefix)
            self._const("cos", cos_p[:, None])
            self._const("sin", sin_p[:, None])
            self._const("mask", tril(P)[None, None])
            self._const("x_rows", x_rows)
            self._const("cos_rows", cos_r[:, None])
            self._const("sin_rows", sin_r[:, None])
            self._const("mask_rows", torch.cat([torch.ones(L, P, dtype=torch.bool, device=d), tril(L)], dim=1)[None, None])
            read_at[:B] = torch.arange(B, device=d) * L + p["last"]
        self._const("read_at", read_at)
        options = torch.zeros(self.max_rows, self.max_options, dtype=torch.long, device=d)
        valid = torch.zeros(self.max_rows, self.max_options, dtype=torch.bool, device=d)
        for i, o in enumerate(p["option_ids"]):
            options[i, :len(o)], valid[i, :len(o)] = o, True
        self._const("options", options)
        self._const("valid", valid)
        self.n_options = [len(o) for o in p["option_ids"]]

    # ---- the forward pass ----

    def vision_start(self, pixels):
        w = self.visual.patch_embed.proj
        return F.linear(pixels, w.weight.flatten(1), w.bias) + self.v_pos       # a convolution with stride = kernel is a matrix product

    def vision_blocks(self, x, first, last):
        """The blocks from `first` up to, and not including, `last`. Returns the state and the features for the language model."""
        v, taps = self.visual, []
        for i in range(first, last):
            block = v.blocks[i]
            h = block.norm1(x)
            q, k, u = block.attn.qkv(h).view(self.v_parts, -1, 3, self.v_heads, self.v_dim // self.v_heads).permute(2, 0, 3, 1, 4).unbind(0)
            q, k = rope(q.float(), self.v_cos, self.v_sin).to(u.dtype), rope(k.float(), self.v_cos, self.v_sin).to(u.dtype)
            a = F.scaled_dot_product_attention(q, k, u)
            x = x + block.attn.proj(a.transpose(1, 2).reshape(-1, self.v_dim))
            x = x + block.mlp(block.norm2(x))
            if i in self.taps:
                taps.append(v.deepstack_merger_list[self.taps.index(i)](x))
        return x, taps

    def merged(self, x):
        """The visual tokens for the language model, from the state after the last block."""
        return self.visual.merger(x)

    def vision(self, pixels):
        x, taps = self.vision_blocks(self.vision_start(pixels), 0, len(self.visual.blocks))
        return self.merged(x), taps

    def layer(self, layer, x, cos, sin, mask, past=None):
        B, L, _ = x.shape
        a = layer.self_attn
        h = layer.input_layernorm(x)
        q = a.q_norm(a.q_proj(h).view(B, L, self.heads, self.head_dim)).transpose(1, 2)
        k = a.k_norm(a.k_proj(h).view(B, L, self.kv_heads, self.head_dim)).transpose(1, 2)
        u = a.v_proj(h).view(B, L, self.kv_heads, self.head_dim).transpose(1, 2)
        q, k = rope(q, cos, sin), rope(k, cos, sin)
        own = (k, u)
        if past is not None:
            k = torch.cat([past[0].expand(B, -1, -1, -1), k], dim=2)
            u = torch.cat([past[1].expand(B, -1, -1, -1), u], dim=2)
        n = self.heads // self.kv_heads
        k = k[:, :, None].expand(-1, -1, n, -1, -1).flatten(1, 2)
        u = u[:, :, None].expand(-1, -1, n, -1, -1).flatten(1, 2)
        y = F.scaled_dot_product_attention(q, k, u, attn_mask=mask)
        x = x + a.o_proj(y.transpose(1, 2).reshape(B, L, -1))
        return x + layer.mlp(layer.post_attention_layernorm(x)), own

    def forward(self, pixels):
        """Returns the option probabilities (rows, most options) and the share of all probability on the options (rows)."""
        visual, taps = self.vision(pixels)
        if self.store is not None:
            self.store.index_copy_(0, self.slot, torch.stack([visual, *taps])[None].to(self.store.dtype))
        x = self.x.index_copy(1, self.visual_at, visual[None].to(self.dtype))
        past = []
        for i, layer in enumerate(self.lm.layers):
            x, own = self.layer(layer, x, self.cos, self.sin, self.mask)
            if i < len(taps):
                x = x.index_add(1, self.visual_at, taps[i][None].to(self.dtype))
            if not self.packed:
                past.append(own)
        if not self.packed:
            x = self.x_rows
            for layer, own in zip(self.lm.layers, past):
                x, _ = self.layer(layer, x, self.cos_rows, self.sin_rows, self.mask_rows, own)
        return self.read(x)

    def read(self, x):
        """The option probabilities from the state after the last layer."""
        x = x.reshape(-1, x.shape[-1])[self.read_at]
        logits = self.lm_head(self.lm.norm(x)).float()
        chosen = logits.gather(1, self.options)
        every = torch.softmax(logits, dim=-1)
        share = every.gather(1, self.options).masked_fill(~self.valid, 0.0).sum(-1)
        p = torch.softmax(chosen.masked_fill(~self.valid, float("-inf")), dim=-1)
        if self.words:
            best, token = every.max(dim=-1)
            return p, share, token, best
        return p, share

    @torch.no_grad()
    def answers(self, out):
        """The result in the form of `FramePass.run`: a list of (probabilities, option mass)."""
        both = torch.cat([out[0], out[1][:, None]], dim=1).cpu()
        return [(both[i, :n], float(both[i, -1])) for i, n in enumerate(self.n_options)]
