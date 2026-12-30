"""The tracker (EdgeTAM) as one function with fixed shapes: a frame in, a mask for each object out.

The library runs the memory attention, the mask decoder, and
the memory encoder one time for each object, and the length of the memory changes in the first 16 frames. This module
runs all objects as one batch, with a memory of a fixed size and a mask for the places that are still empty.

The memory of an object, as in the library:

  - 7 slots of 512 tokens. Slot 0 is the frame on which the object was marked. Slots 1 to 6 are the last 6 frames.
  - 16 object pointers. Pointer 0 is from the first frame. Pointers 1 to 15 are from the last 15 frames.

Each frame moves the memory by one place. The memory does not grow. The image encoder, the mask decoder, and the memory
encoder are the modules of the library.
"""
import torch
import torch.nn.functional as F
from torch import nn

POINTER_TOKENS = 4             # a pointer of 256 values is 4 tokens of 64 values


def rotate(x, cos, sin):
    x = x.float()
    a, b = x.unflatten(-1, (-1, 2)).unbind(-1)
    return x * cos + torch.stack((-b, a), dim=-1).flatten(-2) * sin


class TrackMemory:
    """The memory of the tracker for a number of places. `first(n)` gives the first n places as the same memory."""

    NAMES = ("mem", "mem_valid", "ptr", "ptr_valid")

    def __init__(self, model, places, dtype, tokens=512):
        c, d = model.config, model.device
        self.places = places
        self.mem = torch.zeros(places, c.num_maskmem, tokens, model.mem_dim, dtype=dtype, device=d)
        self.mem_valid = torch.zeros(places, c.num_maskmem, dtype=torch.bool, device=d)
        self.ptr = torch.zeros(places, c.max_object_pointers_in_encoder, model.hidden_dim, dtype=dtype, device=d)
        self.ptr_valid = torch.zeros(places, c.max_object_pointers_in_encoder, dtype=torch.bool, device=d)
        for i in range(places):
            self.clear(i)

    def first(self, n):
        return {k: getattr(self, k)[:n] for k in self.NAMES}

    def clear(self, i):
        """An empty place. Slot 0 stays valid with zeros, because an attention with no valid token gives no number."""
        for k in self.NAMES:
            getattr(self, k)[i].zero_()
        self.mem_valid[i, 0] = self.ptr_valid[i, 0] = True

    def copy(self, i, other, j):
        for k in self.NAMES:
            getattr(self, k)[i].copy_(getattr(other, k)[j])


class FixedTracker(nn.Module):
    def __init__(self, model, objects, dtype, memory=None):
        super().__init__()
        c = model.config
        if c.enable_temporal_pos_encoding_for_object_pointers or c.enable_occlusion_spatial_embedding:
            raise ValueError("this module does not have the time code of pointers or the code for hidden objects")
        if c.memory_attention_num_attention_heads != 1:
            raise ValueError("this module has one attention head for the memory")
        self.model, self.objects, self.dtype = model, objects, dtype
        self.slots, self.pointers = c.num_maskmem, c.max_object_pointers_in_encoder
        d = model.device
        att = model.memory_attention
        cos, sin = att.rotary_emb(torch.zeros(1, device=d), att.position_ids)
        cos_k, sin_k = att.rotary_emb(torch.zeros(1, device=d), att.position_ids_k)
        self._buffer("cos", cos), self._buffer("sin", sin), self._buffer("cos_k", cos_k), self._buffer("sin_k", sin_k)
        self.tokens = 512
        for name, value in (memory or TrackMemory(model, objects, dtype)).first(objects).items():
            self._buffer(name, value)
        self._buffer("mem_code", torch.zeros(1, self.slots, self.tokens, model.mem_dim, dtype=dtype, device=d))

        # a tracked frame has no click: the prompt is one empty point, which gives the same values for each frame
        point = torch.zeros(1, 1, 1, 2, dtype=dtype, device=d), -torch.ones(1, 1, 1, dtype=torch.int32, device=d)
        with torch.no_grad():
            sparse, dense = model.prompt_encoder(input_points=point[0], input_labels=point[1], input_boxes=None, input_masks=None)
            self._buffer("sparse", sparse.expand(objects, -1, -1, -1).clone()), self._buffer("dense", dense.expand(objects, -1, -1, -1).clone())
            self._buffer("image_code", model.get_image_wide_positional_embeddings().expand(objects, -1, -1, -1).clone().to(dtype))
            # the position code of a memory is the same for each frame and each object
            top = torch.zeros(model.backbone_feature_sizes[-1][0] * model.backbone_feature_sizes[-1][1], 1, model.hidden_dim, dtype=dtype, device=d)
            _, code = model._encode_new_memory(top, torch.zeros(1, 1, model.image_size, model.image_size, dtype=dtype, device=d),
                                               torch.zeros(1, 1, 1, dtype=dtype, device=d), is_mask_from_pts=False)
            self.code_of_time(code.reshape(self.tokens, -1))
        self._buffer("each", torch.arange(objects, device=d))

    def _buffer(self, name, value):
        self.register_buffer(name, value, persistent=False)

    @torch.no_grad()
    def start(self, session):
        """Take the objects of a library session after its first frame, on which the objects were marked."""
        if len(session.output_dict_per_obj) != self.objects:
            raise ValueError("the session has a different number of objects")
        for i, out in session.output_dict_per_obj.items():
            (first,) = out["cond_frame_outputs"].values()
            self.mem[i].zero_(), self.ptr[i].zero_(), self.mem_valid[i].fill_(False), self.ptr_valid[i].fill_(False)
            self.mem[i, 0] = first["maskmem_features"][0]
            self.ptr[i, 0] = first["object_pointer"].reshape(-1)
            self.mem_valid[i, 0] = self.ptr_valid[i, 0] = True
            code = first["maskmem_pos_enc"].reshape(self.tokens, -1)
        self.code_of_time(code)

    def code_of_time(self, code):
        when = self.model.memory_temporal_positional_encoding                        # slot 0 uses the last entry, as in the library
        order = [self.slots - 1] + list(range(self.slots - 2, -1, -1))               # slot i > 0 is 7 - i frames old
        self.mem_code.copy_((code[None] + when[order].reshape(self.slots, 1, -1))[None])

    def attend(self, x):
        """The memory attention for all objects: x is (objects, places of the image, 256)."""
        B, n = self.objects, self.slots * self.tokens
        memory = torch.cat([self.mem.flatten(1, 2), self.ptr.reshape(B, self.pointers * POINTER_TOKENS, -1)], dim=1)
        code = self.mem_code.expand(B, -1, -1, -1).flatten(1, 2)
        code = torch.cat([code, code.new_zeros(B, self.pointers * POINTER_TOKENS, code.shape[-1])], dim=1)
        seen = torch.cat([self.mem_valid.repeat_interleave(self.tokens, 1, output_size=n),
                          self.ptr_valid.repeat_interleave(POINTER_TOKENS, 1, output_size=self.pointers * POINTER_TOKENS)], dim=1)[:, None, None]
        half = self.tokens // 2                        # only the second half of the tokens of a slot has a place in the image
        for layer in self.model.memory_attention.layers:
            a = layer.self_attn
            h = layer.layer_norm1(x)
            q, k = rotate(a.q_proj(h), self.cos, self.sin).to(h.dtype), rotate(a.k_proj(h), self.cos, self.sin).to(h.dtype)
            x = x + a.o_proj(F.scaled_dot_product_attention(q[:, None], k[:, None], a.v_proj(h)[:, None])[:, 0])
            a = layer.cross_attn_image
            h = layer.layer_norm2(x)
            q = rotate(a.q_proj(h), self.cos, self.sin).to(h.dtype)
            k = a.k_proj(memory + code)
            slots = k[:, :n].unflatten(1, (self.slots, self.tokens))
            placed = rotate(slots[:, :, half:], self.cos_k, self.sin_k).to(k.dtype)
            k = torch.cat([torch.cat([slots[:, :, :half], placed], dim=2).flatten(1, 2), k[:, n:]], dim=1)
            x = x + a.o_proj(F.scaled_dot_product_attention(q[:, None], k[:, None], a.v_proj(memory)[:, None], attn_mask=seen)[:, 0])
            x = x + layer.mlp(layer.layer_norm3(x))
        return self.model.memory_attention.layer_norm(x)

    def masks(self, x, sharp, many, sparse, dense):
        """The mask decoder for all objects. The library selects the best of 3 masks for one object at a time only."""
        m = self.model
        low, iou, tokens, score = m.mask_decoder(
            image_embeddings=x, image_positional_embeddings=self.image_code, sparse_prompt_embeddings=sparse,
            dense_prompt_embeddings=dense, multimask_output=many, high_resolution_features=sharp,
            attention_similarity=None, target_embedding=None)
        there = score > 0
        low = torch.where(there[:, None, None], low, -1024.0)            # the value of the library for "no object"
        best = iou[:, 0].argmax(-1) if many else torch.zeros_like(self.each)
        low = low[self.each, 0, best][:, None]
        token = tokens[self.each, 0, best if tokens.shape[2] > 1 else torch.zeros_like(self.each)]
        high = F.interpolate(low.float(), size=(m.image_size, m.image_size), mode="bilinear", align_corners=False).to(low.dtype)
        there = there.to(token.dtype).reshape(-1, 1)
        pointer = m.object_pointer_proj(token)
        return low, high, there * pointer + (1 - there) * m.no_object_pointer, score

    def remember(self, top, mask):
        """The memory of the new frame, 512 tokens for each object: the memory encoder, and then its compressor."""
        m, B = self.model, self.objects
        image = top.permute(1, 2, 0).reshape(1, m.hidden_dim, *m.backbone_feature_sizes[-1]).expand(B, -1, -1, -1)
        mask = mask * m.config.sigmoid_scale_for_mem_enc + m.config.sigmoid_bias_for_mem_enc
        feats, code = m.memory_encoder(image, mask)
        code = code.to(mask.dtype)
        press = m.spatial_perceiver
        whole, _ = press._forward_1d(feats, code)                 # 256 tokens that see the whole image
        n, dim = press.num_latents_2d, feats.shape[1]            # 256 tokens that see one window of the image each
        side = int(n ** 0.5)
        w = feats.shape[2] // side
        windows = feats.reshape(B, dim, side, w, side, w).permute(0, 2, 4, 3, 5, 1).reshape(B * n, w * w, dim)
        part = press.latents_2d[None].expand(B, -1, -1).reshape(B * n, 1, dim)
        for layer in press.layers:
            part = layer(part, windows, positional_encoding=None)
        return torch.cat([whole, press.layer_norm(part.reshape(B, n, dim))], dim=1)

    def forward(self, pixels):
        """One frame, (1, 3, 1024, 1024). Returns the masks (objects, 1, 256, 256) and the object scores (objects, 1)."""
        m, B = self.model, self.objects
        image = m.get_image_features(pixels, return_dict=True)
        feats, codes = image.fpn_hidden_states, image.fpn_position_encoding
        sharp = [f.permute(1, 2, 0).reshape(1, -1, *s).expand(B, -1, -1, -1) for f, s in zip(feats[:-1], m.backbone_feature_sizes[:-1])]
        x = self.attend((feats[-1] + 0.1 * codes[-1]).transpose(0, 1).expand(B, -1, -1))
        x = x.transpose(1, 2).reshape(B, m.hidden_dim, *m.backbone_feature_sizes[-1])
        low, high, pointer, score = self.masks(x, sharp, m._use_multimask(False, None), self.sparse, self.dense)
        new = self.remember(feats[-1], torch.sigmoid(high))
        new_ptr = pointer.reshape(B, 1, -1).to(self.dtype)
        yes = torch.ones(B, 1, dtype=torch.bool, device=x.device)
        for name, value in (("mem", new[:, None].to(self.dtype)), ("mem_valid", yes), ("ptr", new_ptr), ("ptr_valid", yes)):
            old = getattr(self, name)
            old.copy_(torch.cat([old[:, :1], old[:, 2:], value], dim=1))
        return low, score.reshape(B, 1)
