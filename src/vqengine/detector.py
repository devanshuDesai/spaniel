"""The detector as three compiled stages with fixed shapes: backbone, encoder, decoder.

The detector is a gap job: a frame job can run
between two of its stages. Each stage therefore writes its result into memory of its own, and the next stage reads it.

The module uses the weights of the library model (OmDet-Turbo) and writes the forward pass again:

  - The text of the classes and of the task changes at a registration only. `load` computes everything that depends on it.
    A set of classes fills a fixed number of places, and masks mark the empty places, so a new set gives no new compile.
  - The positions and the anchors are constants.
  - The boxes are calculated in 32-bit, also when the weights are 16-bit. The library calculates them in the type of the
    weights, and a 16-bit value near 1 has steps of 0.0005 (1 pixel of a 1080p frame).
  - The box head of the encoder runs on the 900 selected places, and not on all 8,400.

`forward` of each stage has no result. The decoder leaves `boxes` (900, 4) and `logits` (900, classes) in its memory, and
`FixedDetector.result` gives them in the form that the library uses for its box selection.
"""
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

from vqengine.images import Resize

SCALE = 1 / 0.07                                             # the fixed scale of the class similarity in the library


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(0, 1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


def unit(x, dim):
    return x / x.norm(dim=dim, keepdim=True).clamp_min(1e-12)


class DetectorImage(nn.Module):
    """The image of the detector from one 8-bit frame (height, width, 3). It runs beside the frame job of a detection frame."""

    def __init__(self, processor, device, dtype, source=(1080, 1920)):
        super().__init__()
        ip = processor.image_processor
        size = (ip.size["height"], ip.size["width"])
        self.resize = Resize(source, size, device)
        f = 1.0 if ip.do_rescale is False else 1.0 / ip.rescale_factor
        value = lambda v: torch.tensor(v, dtype=torch.float32, device=device).view(3, 1, 1) * f
        self.register_buffer("mean", value(ip.image_mean), persistent=False)
        self.register_buffer("std", value(ip.image_std), persistent=False)
        self.register_buffer("pixels", torch.zeros(1, 3, *size, dtype=dtype, device=device), persistent=False)

    def forward(self, frame):
        x = self.resize(frame.permute(2, 0, 1).float())
        self.pixels.copy_(((x - self.mean) / self.std)[None])


class Backbone(nn.Module):
    def __init__(self, model, image, maps):
        super().__init__()
        self.net = model.vision_backbone
        self.register_buffer("pixels", image, persistent=False)
        for i, m in enumerate(maps):
            self.register_buffer(f"map{i}", m, persistent=False)

    def forward(self):
        a, b, c = self.net(self.pixels)
        self.map0.copy_(a), self.map1.copy_(b), self.map2.copy_(c)


class Encoder(nn.Module):
    """The hybrid encoder: attention on the smallest map, then the two paths that join the three maps."""

    def __init__(self, model, maps, memory):
        super().__init__()
        e = self.net = model.encoder
        for i, m in enumerate(maps):
            self.register_buffer(f"map{i}", m, persistent=False)
        self.register_buffer("memory", memory, persistent=False)
        self.project = model.decoder.channel_projection_layers
        h, w = maps[2].shape[2:]
        pos = e.build_2d_sincos_position_embedding(w, h, e.encoder_hidden_dim, e.positional_encoding_temperature, device=memory.device)
        self.register_buffer("pos", pos.to(memory.dtype), persistent=False)

    def attention(self, x):
        for layer in self.net.encoder[0].layers:
            a = layer.self_attn
            x = layer.self_attn_layer_norm(x + attend(a, x + self.pos, x, None))
            x = layer.final_layer_norm(x + layer.fc2(layer.activation_fn(layer.fc1(x))))
        return x

    def forward(self):
        e = self.net
        low, mid, high = [p(m) for p, m in zip(e.channel_projection_layers, (self.map0, self.map1, self.map2))]
        n, d, h, w = high.shape
        high = self.attention(high.flatten(2).transpose(1, 2)).transpose(1, 2).reshape(n, d, h, w)
        double = lambda x: F.interpolate(x, scale_factor=2.0, mode="nearest")
        high = e.lateral_convs[0](high)
        mid = e.lateral_convs[1](e.fpn_blocks[0](torch.cat([double(high), mid], dim=1)))
        low = e.fpn_blocks[1](torch.cat([double(mid), low], dim=1))
        mid = e.pan_blocks[0](torch.cat([e.downsample_convs[0](low), mid], dim=1))
        high = e.pan_blocks[1](torch.cat([e.downsample_convs[1](mid), high], dim=1))
        self.memory.copy_(torch.cat([p(m).flatten(2).transpose(1, 2) for p, m in zip(self.project, (low, mid, high))], dim=1))


def attend(a, q, v, mask):
    """The attention of the library, with queries and keys from `q`, and values from `v`."""
    B, L, _ = q.shape
    split = lambda x: x.view(B, L, a.num_attention_heads, -1).transpose(1, 2)
    y = F.scaled_dot_product_attention(split(a.query(q)), split(a.key(q)), split(a.value(v)), attn_mask=mask)
    return a.out_proj(y.transpose(1, 2).reshape(B, L, -1))


class Decoder(nn.Module):
    def __init__(self, model, shapes, memory, max_classes, max_task):
        super().__init__()
        d = self.net = model.decoder
        self.shapes, self.sizes = shapes, [h * w for h, w in shapes]
        self.queries, self.max_classes, self.max_task = d.num_queries, max_classes, max_task
        device, dtype, dim = memory.device, memory.dtype, memory.shape[-1]
        anchors, valid = d.generate_anchors(tuple(shapes), device=device, dtype=torch.float32)
        for name, value in (("memory", memory), ("anchors", anchors.clone()), ("valid", valid.clone()),
                            ("task", torch.zeros(1, max_task, dim, dtype=dtype, device=device)),
                            ("seen", torch.ones(1, 1, 1, self.queries + max_task, dtype=torch.bool, device=device)),
                            ("class_encoder", torch.zeros(dim, max_classes, device=device)),
                            ("class_decoder", torch.zeros(dim, max_classes, device=device)),
                            ("no_class", torch.ones(max_classes, dtype=torch.bool, device=device)),
                            ("boxes", torch.zeros(self.queries, 4, device=device)),
                            ("logits", torch.zeros(self.queries, max_classes, device=device))):
            self.register_buffer(name, value, persistent=False)

    @torch.no_grad()
    def load(self, class_features, task_features, task_mask):
        """class_features: (classes, 1, 512). task_features: (tokens, 1, 512). task_mask: (1, tokens)."""
        d = self.net
        C, T = class_features.shape[0], int((task_mask != 0).sum())
        if C > self.max_classes or T > self.max_task:
            raise ValueError(f"{C} classes and {T} task tokens do not fit in {self.max_classes} and {self.max_task}")
        if not bool((task_mask[0, :T] != 0).all()):
            raise ValueError("the task tokens must come first")
        task = d.task_encoder(task_features)
        if d.task_project is not None:
            task = d.task_project(task)
        self.task.zero_()
        self.task[0, :T] = task[:T, 0]
        self.seen[..., self.queries:] = torch.arange(self.max_task, device=self.seen.device) < T
        self.no_class.copy_(torch.arange(self.max_classes, device=self.seen.device) >= C)
        for name, head in (("class_encoder", d.encoder_class_head), ("class_decoder", d.decoder_class_head[-1])):
            getattr(self, name).zero_()
            getattr(self, name)[:, :C] = unit(head(class_features)[:, 0].float(), 1).T

    def similarity(self, x, classes):
        return (SCALE * (unit(x.float(), -1) @ classes)).masked_fill(self.no_class, float("-inf"))

    def look(self, attn, x, ref, values):
        """The deformable attention: each query reads 4 points in each of the 3 maps."""
        Q, H, L, P = self.queries, attn.n_heads, attn.n_levels, attn.n_points
        offsets = attn.sampling_offsets(x).view(Q, H, L, P, 2).float()
        weights = attn.attention_weights(x).view(Q, H, L * P).softmax(-1)
        at = ref[:, None, None, None, :2] + offsets / P * ref[:, None, None, None, 2:] * 0.5
        grid = (2 * at - 1).to(x.dtype).transpose(0, 1)      # heads, queries, maps, points, 2
        v = attn.value_proj(values)[0].split(self.sizes)
        out = [F.grid_sample(p.view(h * w, H, -1).permute(1, 2, 0).reshape(H, -1, h, w), grid[:, :, i], mode="bilinear",
                             padding_mode="zeros", align_corners=False) for i, (p, (h, w)) in enumerate(zip(v, self.shapes))]
        out = (torch.cat(out, dim=-1) * weights.transpose(0, 1)[:, None]).sum(-1)      # heads, width, queries
        return attn.output_proj(out.permute(2, 0, 1).reshape(1, Q, -1))

    def forward(self):
        d, Q, dtype = self.net, self.queries, self.memory.dtype
        x = d.encoder_vision_features(self.memory.masked_fill(~self.valid, 0.0))
        top = self.similarity(x, self.class_encoder)[0].max(-1).values.topk(Q).indices
        x = x[:, top]
        ref = (d.encoder_bbox_head(x)[0].float() + self.anchors[0, top]).sigmoid()
        task = self.task
        for layer, box in zip(d.layers, d.decoder_bbox_head):
            pos = d.query_position_head(ref.to(dtype))[None]
            both = torch.cat([x, task], dim=1)
            both = layer.norm1(both + attend(layer.self_attn, torch.cat([x + pos, task], dim=1), both, self.seen))
            x, task = both[:, :Q], both[:, Q:]
            x = layer.norm2(x + self.look(layer.cross_attn, x + pos, ref, self.memory))
            x = layer.norm3(x + layer.linear2(layer.act(layer.linear1(x))))
            ref = (box(x)[0].float() + inverse_sigmoid(ref)).sigmoid()
        self.boxes.copy_(ref)
        self.logits.copy_(self.similarity(x, self.class_decoder)[0])


class FixedDetector:
    """The image step and the three stages. `run` maps the name of a stage to its function, compiled or not."""

    def __init__(self, model, processor, dtype, max_classes=8, max_task=32, source=(1080, 1920)):
        device = next(model.parameters()).device
        self.model, self.proc = model, processor
        self.image = DetectorImage(processor, device, dtype, source).eval()
        with torch.no_grad():
            maps = [torch.zeros_like(m) for m in model.vision_backbone(self.image.pixels)]
        shapes = [tuple(m.shape[2:]) for m in maps]
        memory = torch.zeros(1, sum(h * w for h, w in shapes), model.config.d_model, dtype=dtype, device=device)
        self.backbone = Backbone(model, self.image.pixels, maps).eval()
        self.encoder = Encoder(model, maps, memory).eval()
        self.decoder = Decoder(model, shapes, memory, max_classes, max_task).eval()
        self.stages = {"backbone": self.backbone, "encoder": self.encoder, "decoder": self.decoder}
        self.classes = None

    @torch.no_grad()
    def features(self, classes):
        """Encode a vocabulary once, including for interleaved streams."""
        from PIL import Image
        x = self.proc(Image.new("RGB", (64, 64)), text=classes, task="Detect {}.".format(", ".join(classes)), return_tensors="pt")
        x = {k: v.to(self.decoder.memory.device) for k, v in x.items()}
        if x["tasks_attention_mask"].sum() > self.decoder.max_task:
            raise ValueError(f"shorten the box phrases to fit the {self.decoder.max_task}-token detector task")
        return self.model.get_language_embedding(
            x["classes_input_ids"], x["classes_attention_mask"], x["tasks_input_ids"], x["tasks_attention_mask"], x["classes_structure"])

    @torch.no_grad()
    def load(self, classes, features=None):
        self.decoder.load(*(self.features(classes) if features is None else features))
        self.classes = classes

    def result(self):
        """The boxes and the class values of the last run on the CPU, in the form of the library."""
        d = self.decoder
        both = torch.cat([d.boxes, d.logits], dim=1).cpu()
        return SimpleNamespace(decoder_coord_logits=both[None, :, :4], decoder_class_logits=both[None, :, 4:],
                               classes_structure=torch.tensor([len(self.classes)]))

    def select(self, size, threshold=0.3):
        """The box selection of the library. `size` is the (height, width) of the frame."""
        return self.proc.post_process_grounded_object_detection(self.result(), text_labels=[self.classes], threshold=threshold, target_sizes=[size])[0]
