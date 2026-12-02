"""Fine-tuned student: EfficientViT-SAM L0 image encoder (fine-tuned with SAM 3 distillation) + a small
DETR-style grounding decoder + the FROZEN EfficientViT-SAM prompt encoder / mask decoder. See FINETUNE.md.

Inference is still one encoder pass:
    image -> encoder -> F (256x64x64, the SAM embedding) and stage1 (64x128x128, stride 4)
    (F, stage1, CLIP text embedding) -> GroundingDecoder -> box + presence
    (F, box) -> frozen prompt encoder + mask decoder -> mask

GroundingDecoder (two-stage, DINO-like, ~4M params):
  1. memory: F projected to d (64x64 tokens), FiLM-modulated by the text vector (zero-init, so it
     starts as identity), plus 2D sine positions. High-res level: simple FPN, stage1 (stride 4, 64 ch)
     + upsampled level 0 -> 64 ch x 128x128, read by each query with RoIAlign (7x7) inside its current
     reference box (small objects; cross-attention over all 16K stride-4 tokens per (image, category)
     was 6x slower than the whole encoder fwd+bwd).
  2. proposals: per level-0 cell a text-conditioned score and an ltrb box (as in the old head); the
     top-Q cells give the queries' reference boxes (detached).
  3. Q queries = learned embedding + projected text; L decoder layers (self-attn, cross-attn over the
     4,096 level-0 tokens with the padding masked, RoIAlign high-res feature, FFN), each refines the reference
     box (DAB-style positional query from the box) and predicts a score (dot product with the text).
  Presence = max query score logit; box = highest-scoring query's box.

Boxes everywhere are xyxy normalised by 512, the encoder frame: with no scale augmentation that is
the box divided by the image's long side (the grounding head's convention).
"""

import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision.ops import generalized_box_iou_loss, roi_align, sigmoid_focal_loss

from .head import ENC_INPUT

MEAN = torch.tensor([123.675, 116.28, 103.53]).view(3, 1, 1) / 255
STD = torch.tensor([58.395, 57.12, 57.375]).view(3, 1, 1) / 255


# ---------------------------------------------------------------- preprocessing / encoder

def resized_hw(height: int, width: int, long_side: float = ENC_INPUT) -> tuple[int, int]:
    """EfficientViT-SAM's SamResize rounding."""
    scale = long_side / max(height, width)
    return int(height * scale + 0.5), int(width * scale + 0.5)


def preprocess(img: Image.Image, long_side: int = ENC_INPUT) -> tuple[torch.Tensor, int, int]:
    """PIL RGB -> (3, 512, 512) normalised + bottom/right zero-padded, as EfficientViTSam.transform
    (which resizes with torchvision's PIL bilinear resize) when long_side == 512."""
    rh, rw = resized_hw(img.height, img.width, long_side)
    x = torch.from_numpy(np.asarray(img.resize((rw, rh), Image.BILINEAR), dtype=np.float32) / 255).permute(2, 0, 1)
    x = (x - MEAN) / STD
    out = torch.zeros(3, ENC_INPUT, ENC_INPUT)
    out[:, :rh, :rw] = x
    return out, rh, rw


def encode_parts(image_encoder: nn.Module, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Same computation as EfficientViTSamImageEncoder.forward, also returning backbone stage1."""
    fd = image_encoder.backbone(x)
    s1 = fd["stage1"]
    fd = image_encoder.neck(fd)
    return image_encoder.norm(fd["sam_encoder"]), s1


def set_bn_eval(module: nn.Module) -> None:
    """Keep the pretrained BatchNorm running stats (batch 16 stats would shift F away from what the
    frozen mask decoder expects); the affine parameters still train."""
    for m in module.modules():
        if isinstance(m, nn.modules.batchnorm._BatchNorm):
            m.eval()


def decode_logits(sam_model, feats: torch.Tensor, boxes_norm: torch.Tensor) -> torch.Tensor:
    """Differentiable batched box -> low-res mask logits (B,256,256) through the frozen prompt encoder +
    mask decoder (from origin/main src/tgsam/evit.py, Priyanka's mask loss). One box per image;
    boxes_norm (B,4) xyxy in the 512 encoder frame; output covers the padded square frame."""
    pe, md = sam_model.prompt_encoder, sam_model.mask_decoder
    boxes = boxes_norm * pe.input_image_size[0]
    sparse, dense = pe(points=None, boxes=boxes, masks=None)
    B = feats.shape[0]
    tokens = torch.cat([md.iou_token.weight, md.mask_tokens.weight], 0)[None].expand(B, -1, -1)
    tokens = torch.cat([tokens, sparse.to(tokens.dtype)], 1)
    src = feats + dense
    pos = pe.get_dense_pe().expand(B, -1, -1, -1)
    b, c, h, w = src.shape
    hs, src = md.transformer(src, pos, tokens)
    up = md.output_upscaling(src.transpose(1, 2).reshape(b, c, h, w))
    hyper = md.output_hypernetworks_mlps[0](hs[:, 1, :])
    _, c2, h2, w2 = up.shape
    return (hyper[:, None, :] @ up.reshape(b, c2, h2 * w2)).reshape(b, h2, w2)


# ---------------------------------------------------------------- box utils

def cxcywh_to_xyxy(b):
    cx, cy, w, h = b.unbind(-1)
    return torch.stack([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], -1)


def xyxy_to_cxcywh(b):
    x0, y0, x1, y1 = b.unbind(-1)
    return torch.stack([(x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0], -1)


def inverse_sigmoid(x, eps=1e-4):
    x = x.clamp(eps, 1 - eps)
    return torch.log(x / (1 - x))


def pairwise_giou(a, b):
    """a (...,4), b (...,4) xyxy, elementwise GIoU."""
    lt = torch.maximum(a[..., :2], b[..., :2]); rb = torch.minimum(a[..., 2:], b[..., 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[..., 2:] - x[..., :2]).clamp(min=0).prod(-1)  # noqa: E731
    union = area(a) + area(b) - inter
    iou = inter / union.clamp(min=1e-9)
    clt = torch.minimum(a[..., :2], b[..., :2]); crb = torch.maximum(a[..., 2:], b[..., 2:])
    carea = (crb - clt).clamp(min=0).prod(-1)
    return iou - (carea - union) / carea.clamp(min=1e-9), iou


# ---------------------------------------------------------------- model

def sine_embed(coords: torch.Tensor, d_per: int, temperature: float = 10000.0) -> torch.Tensor:
    """coords (..., k) in [0, 1] -> (..., k * d_per) sin/cos features (DETR style, scale 2*pi)."""
    dim_t = torch.arange(d_per // 2, device=coords.device, dtype=torch.float32)
    dim_t = temperature ** (2 * dim_t / d_per)
    x = coords.float()[..., None] * 2 * math.pi / dim_t
    return torch.cat([x.sin(), x.cos()], -1).flatten(-2)


def grid_pos(h: int, w: int, d: int, device) -> torch.Tensor:
    """(h*w, d) sine positions of cell centres, coordinates normalised to [0, 1] (shared by both levels)."""
    ys = (torch.arange(h, device=device) + 0.5) / h
    xs = (torch.arange(w, device=device) + 0.5) / w
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    return sine_embed(torch.stack([xx, yy], -1).reshape(-1, 2), d // 2)


class MLP(nn.Module):
    def __init__(self, i, h, o, n):
        super().__init__()
        dims = [i] + [h] * (n - 1) + [o]
        self.layers = nn.ModuleList(nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:]))

    def forward(self, x):
        for k, l in enumerate(self.layers):
            x = l(x) if k == len(self.layers) - 1 else F.relu(l(x))
        return x


class DecoderLayer(nn.Module):
    def __init__(self, d, heads, ffn, dropout):
        super().__init__()
        self.heads = heads
        self.self_attn = nn.MultiheadAttention(d, heads, dropout=dropout, batch_first=True)
        self.q_proj, self.k_proj, self.v_proj, self.o_proj = (nn.Linear(d, d) for _ in range(4))
        self.ffn = nn.Sequential(nn.Linear(d, ffn), nn.ReLU(), nn.Dropout(dropout), nn.Linear(ffn, d))
        self.n1, self.n2, self.n3 = nn.LayerNorm(d), nn.LayerNorm(d), nn.LayerNorm(d)
        self.drop = nn.Dropout(dropout)

    def forward(self, q, qpos, mem, mem_pos, attn_mask):
        """q, qpos (E,Q,d); mem, mem_pos (E,N,d); attn_mask (E,1,1,N) bool, True = attend."""
        x = q + qpos
        q = self.n1(q + self.drop(self.self_attn(x, x, q, need_weights=False)[0]))
        E, Q, d = q.shape
        h = self.heads
        qq = self.q_proj(q + qpos).view(E, Q, h, d // h).transpose(1, 2)
        kk = self.k_proj(mem + mem_pos).view(E, -1, h, d // h).transpose(1, 2)
        vv = self.v_proj(mem).view(E, -1, h, d // h).transpose(1, 2)
        a = F.scaled_dot_product_attention(qq, kk, vv, attn_mask=attn_mask)
        q = self.n2(q + self.drop(self.o_proj(a.transpose(1, 2).reshape(E, Q, d))))
        return self.n3(q + self.drop(self.ffn(q)))


class GroundingDecoder(nn.Module):
    def __init__(self, feat_dim=256, hr_dim=64, text_dim=512, d=256, n_queries=10, n_layers=3, heads=8,
                 ffn=768, dropout=0.0, use_hr=True, hr_ch=64, roi_size=7):
        super().__init__()
        self.d, self.nq, self.use_hr = d, n_queries, use_hr
        self.in0 = nn.Sequential(nn.Conv2d(feat_dim, d, 1), nn.GroupNorm(32, d))
        if use_hr:   # stride-4 FPN level, read per query by RoIAlign inside its reference box
            self.in1_hr = nn.Conv2d(hr_dim, hr_ch, 1)
            self.in1_lr = nn.Conv2d(d, hr_ch, 1)
            self.in1_fuse = nn.Sequential(nn.Conv2d(hr_ch, hr_ch, 3, padding=1), nn.GroupNorm(8, hr_ch), nn.GELU())
            self.roi_size = roi_size
            self.roi_proj = nn.Linear(hr_ch * roi_size * roi_size, d)
            self.roi_layer = nn.ModuleList(nn.Linear(d, d) for _ in range(n_layers))
            self.roi_norm = nn.ModuleList(nn.LayerNorm(d) for _ in range(n_layers))
        self.level_embed = nn.Parameter(torch.zeros(2, d))
        self.text_proj = nn.Sequential(nn.Linear(text_dim, d), nn.GELU(), nn.Linear(d, d), nn.LayerNorm(d))
        self.film0 = nn.Linear(d, 2 * d)
        self.prop_mlp = MLP(d, d, d, 2)
        self.prop_box = MLP(d, d, 4, 3)
        self.prop_scale = nn.Parameter(torch.tensor(1.0 / math.sqrt(d)))
        self.prop_bias = nn.Parameter(torch.tensor(-4.0))
        self.query_embed = nn.Embedding(n_queries, d)
        self.ref_pos = MLP(2 * d, d, d, 2)
        self.layers = nn.ModuleList(DecoderLayer(d, heads, ffn, dropout) for _ in range(n_layers))
        self.box_heads = nn.ModuleList(MLP(d, d, 4, 3) for _ in range(n_layers))
        self.score_proj = nn.ModuleList(nn.Linear(d, d) for _ in range(n_layers))
        self.score_bias = nn.Parameter(torch.full((n_layers,), -4.0))
        for f in [self.film0]:
            nn.init.zeros_(f.weight); nn.init.zeros_(f.bias)
        for bh in self.box_heads:
            nn.init.zeros_(bh.layers[-1].weight); nn.init.zeros_(bh.layers[-1].bias)
        nn.init.constant_(self.prop_box.layers[-1].bias, -2.5)   # ~8% of the frame per side at init

    @staticmethod
    def _film(x, film, t):
        g, b = film(t).chunk(2, -1)
        return x * (1 + g[:, None]) + b[:, None]

    def forward(self, feats, s1, text, img_idx, valid_hw):
        """feats (B,256,64,64), s1 (B,64,128,128) per image; text (E,512), img_idx (E,) long and
        valid_hw (E,2) = resized (h, w) in pixels of the 512 frame, per entry (image x category).
        Returns dict with per-layer boxes (L,E,Q,4) xyxy, scores (L,E,Q), proposal outputs, presence."""
        dev = feats.device
        E = text.shape[0]
        t = self.text_proj(text)
        m0 = self.in0(feats)                                                        # (B,d,64,64)
        g0 = m0.shape[-1]
        tok0 = self._film(m0.flatten(2).transpose(1, 2)[img_idx], self.film0, t)     # (E,4096,d)
        pos0 = grid_pos(g0, g0, self.d, dev).to(tok0.dtype) + self.level_embed[0]
        cells = (torch.arange(g0, device=dev) + 0.5) * (ENC_INPUT / g0)
        valid0 = ((cells[None, :, None] < valid_hw[:, 0, None, None]) &
                  (cells[None, None, :] < valid_hw[:, 1, None, None])).flatten(1)      # (E,4096)
        # ensure at least the first cell is valid (degenerate tiny images)
        valid0[:, 0] = True

        # proposals on level 0
        ptok = self.prop_mlp(tok0)
        prop_logit = (F.normalize(ptok, dim=-1) * F.normalize(t, dim=-1)[:, None]).sum(-1) * (self.d ** 0.5) \
            * self.prop_scale + self.prop_bias
        prop_logit = prop_logit.masked_fill(~valid0, -1e4)
        ctr = (torch.arange(g0, device=dev) + 0.5) / g0
        cy, cx = torch.meshgrid(ctr, ctr, indexing="ij")
        centers = torch.stack([cx, cy, cx, cy], -1).reshape(-1, 4)
        sign = torch.tensor([-1.0, -1.0, 1.0, 1.0], device=dev)
        prop_boxes = (centers[None] + sign * self.prop_box(tok0).float().sigmoid()).clamp(0, 1)  # (E,4096,4)
        top = prop_logit.float().topk(self.nq, dim=1).indices
        ref = xyxy_to_cxcywh(torch.gather(prop_boxes, 1, top[..., None].expand(-1, -1, 4))).detach()
        ref = torch.cat([ref[..., :2], ref[..., 2:].clamp(min=1e-3)], -1)

        mem, mem_pos, valid = tok0, pos0[None].expand(E, -1, -1), valid0
        hr = None
        if self.use_hr:
            hr = self.in1_hr(s1) + F.interpolate(self.in1_lr(m0), size=s1.shape[-2:], mode="bilinear",
                                                 align_corners=False)
            hr = self.in1_fuse(hr).float()                                          # (B,hr_ch,128,128)
        attn_mask = valid[:, None, None, :]

        q = self.query_embed.weight[None].expand(E, -1, -1) + t[:, None]
        boxes, scores = [], []
        for k, layer in enumerate(self.layers):
            qpos = self.ref_pos(sine_embed(ref, self.d // 2).to(q.dtype))
            q = layer(q, qpos, mem, mem_pos.to(mem.dtype), attn_mask)
            if hr is not None:
                rb = cxcywh_to_xyxy(ref).clamp(0, 1) * hr.shape[-1]                 # (E,Q,4) in hr cells
                rois = torch.cat([img_idx.float()[:, None, None].expand(-1, self.nq, 1), rb], -1).reshape(-1, 5)
                r = roi_align(hr, rois, self.roi_size, spatial_scale=1.0, sampling_ratio=2, aligned=True)
                r = F.relu(self.roi_proj(r.flatten(1).to(q.dtype)))
                q = self.roi_norm[k](q + self.roi_layer[k](r).view(E, self.nq, -1))
            new = (inverse_sigmoid(ref) + self.box_heads[k](q).float()).sigmoid()
            boxes.append(cxcywh_to_xyxy(new).clamp(0, 1))
            s = (self.score_proj[k](q).float() * t.float()[:, None]).sum(-1) / math.sqrt(self.d) + self.score_bias[k]
            scores.append(s)
            ref = new.detach()
        boxes, scores = torch.stack(boxes), torch.stack(scores)
        presence = scores[-1].max(-1).values
        best = scores[-1].argmax(-1)
        box = boxes[-1][torch.arange(E, device=dev), best]
        return {"boxes": boxes, "scores": scores, "prop_logit": prop_logit, "prop_boxes": prop_boxes,
                "valid0": valid0, "presence_logit": presence, "box": box}


# ---------------------------------------------------------------- losses

def _match(bp, tp, tm, sp, w):
    """One-to-one min-cost matching of queries to targets for each positive query-set.
    bp (P,Q,4) predicted boxes, tp (P,K,4) targets, tm (P,K) target mask, sp (P,Q) logits.
    Cost = l1 * L1 - giou * GIoU - cls * sigmoid(score) (DETR). With one target per set this is the argmin
    over queries (identical to the original single-target matching); otherwise Hungarian per set.
    Returns (pi, qi, ki) index tensors of the matched (set, query, target) triples."""
    P, Q, _ = bp.shape
    K = tp.shape[1]
    with torch.no_grad():
        bq = bp[:, :, None].expand(-1, -1, K, -1)
        tk = tp[:, None].expand(-1, Q, -1, -1)
        giou, _ = pairwise_giou(bq.reshape(P, Q * K, 4), tk.reshape(P, Q * K, 4))
        cost = (w["l1"] * (bq - tk).abs().sum(-1) - w["giou"] * giou.reshape(P, Q, K)
                - w["cls"] * sp.sigmoid()[:, :, None])
        if K == 1:
            m = cost[:, :, 0].argmin(-1)
            ar = torch.arange(P, device=bp.device)
            return ar, m, torch.zeros_like(m)
        from scipy.optimize import linear_sum_assignment
        cost = cost.float().cpu().numpy()
        nk = tm.sum(1).cpu().tolist()
        pi, qi, ki = [], [], []
        for e in range(P):
            n = int(nk[e])
            r, c = linear_sum_assignment(cost[e, :, :n])
            pi += [e] * len(r); qi += r.tolist(); ki += c.tolist()
        t = lambda v: torch.tensor(v, dtype=torch.long, device=bp.device)
        return t(pi), t(qi), t(ki)


def decoder_losses(out, tgt_box, pos, presence_target, w, tgt_mask=None):
    """tgt_box (E,4) xyxy (zeros for negatives) -- or (E,K,4) with tgt_mask (E,K) for several target
    instances per query-set (each matched to a distinct query, Hungarian over L1+GIoU+cls); pos (E,) bool,
    presence_target (E,) in [0,1]. w: dict of weights (l1, giou, cls, pres, prop).
    Returns total, parts, matched index (E,) of last layer (query matched to the first target)."""
    dev = tgt_box.device
    if tgt_box.dim() == 2:
        tgt_box, tgt_mask = tgt_box[:, None], pos[:, None].clone()
    tgt_mask = tgt_mask & pos[:, None]
    L, E, Q, _ = out["boxes"].shape
    n_tgt = max(1, int(tgt_mask.sum()))
    parts = {}
    total = torch.zeros((), device=dev)
    matched_last = torch.zeros(E, dtype=torch.long, device=dev)
    pidx = pos.nonzero().squeeze(1)
    for k in range(L):
        b, s = out["boxes"][k], out["scores"][k]
        target_cls = torch.zeros_like(s)
        l_l1 = l_giou = torch.zeros((), device=dev)
        if pos.any():
            tp, tm = tgt_box[pos], tgt_mask[pos]
            pi, qi, ki = _match(b[pos], tp, tm, s[pos], w)
            mb, mt = b[pidx[pi], qi], tp[pi, ki]
            l_l1 = (mb - mt).abs().sum(-1).mean()
            l_giou = generalized_box_iou_loss(mb, mt, reduction="mean")
            target_cls[pidx[pi], qi] = 1.0
            if k == L - 1:
                first = ki == 0
                matched_last[pidx[pi[first]]] = qi[first]
        l_cls = sigmoid_focal_loss(s, target_cls, reduction="sum") / n_tgt
        total = total + w["l1"] * l_l1 + w["giou"] * l_giou + w["cls"] * l_cls
        if k == L - 1:
            parts.update({"l1": l_l1.item(), "giou": l_giou.item(), "cls": l_cls.item()})
    l_pres = F.binary_cross_entropy_with_logits(out["presence_logit"], presence_target)
    total = total + w["pres"] * l_pres
    parts["pres"] = l_pres.item()

    # proposal (encoder-output) losses on level-0 cells: cells whose centre lies in a target box (each
    # target's centre cell always counts); a cell inside several targets regresses the smallest one
    pl, pb, valid = out["prop_logit"].float(), out["prop_boxes"], out["valid0"]
    g = int(round(math.sqrt(pl.shape[1])))
    K = tgt_box.shape[1]
    tb = tgt_box.reshape(E * K, 4)
    c = (torch.arange(g, device=dev) + 0.5) / g
    inx = (c[None] >= tb[:, 0:1]) & (c[None] <= tb[:, 2:3])
    iny = (c[None] >= tb[:, 1:2]) & (c[None] <= tb[:, 3:4])
    cxi = ((tb[:, 0] + tb[:, 2]) / 2 * g).long().clamp(0, g - 1)
    cyi = ((tb[:, 1] + tb[:, 3]) / 2 * g).long().clamp(0, g - 1)
    ar = torch.arange(E * K, device=dev)
    inside = iny[:, :, None] & inx[:, None, :]
    inside[ar, cyi, cxi] = True
    inside = inside.flatten(1).reshape(E, K, g * g) & tgt_mask[:, :, None] & valid[:, None]
    if K == 1:
        which = torch.zeros(E, g * g, dtype=torch.long, device=dev)
    else:
        area = ((tgt_box[..., 2] - tgt_box[..., 0]) * (tgt_box[..., 3] - tgt_box[..., 1]))[:, :, None]
        which = torch.where(inside, area.expand(-1, -1, g * g), torch.full_like(area, float("inf")).expand(-1, -1, g * g)).argmin(1)
    inside = inside.any(1)
    l_pcls = (sigmoid_focal_loss(pl, inside.float(), reduction="none") * valid).sum() / max(1, int(inside.sum()))
    l_pbox = torch.zeros((), device=dev)
    if inside.any():
        ei = inside.nonzero()
        pbx = pb[ei[:, 0], ei[:, 1]]
        tbx = tgt_box[ei[:, 0], which[ei[:, 0], ei[:, 1]]]
        l_pbox = w["l1"] * (pbx - tbx).abs().sum(-1).mean() + w["giou"] * generalized_box_iou_loss(pbx, tbx, reduction="mean")
    total = total + w["prop"] * (l_pcls + l_pbox)
    parts.update({"prop_cls": l_pcls.item(), "prop_box": l_pbox.item()})
    return total, parts, matched_last


def mask_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = logits.sigmoid().flatten(1); t = target.flatten(1)
    dice = 1 - (2 * (p * t).sum(-1) + 1) / (p.sum(-1) + t.sum(-1) + 1)
    return bce + dice.mean()


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- inference wrapper (eval / benchmark)

class FTSystem:
    """FrozenEfficientViTSam whose image encoder may hold fine-tuned weights + a GroundingDecoder.
    encode() runs the (fine-tuned) encoder via the SAM predictor, so decode_box() afterwards uses the
    fine-tuned features with the frozen prompt encoder / mask decoder, exactly as experiments/01_grounding_head/scripts/evaluate.py."""

    def __init__(self, sam, decoder, text_emb, text_idx):
        self.sam, self.dec = sam, decoder
        self.text_emb, self.text_idx = text_emb.to(sam.device), text_idx
        self._s1 = None
        sam.model.image_encoder.backbone.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self._s1 = output["stage1"].detach()

    @torch.inference_mode()
    def encode(self, img_np):
        f = self.sam.encode(img_np)
        return f, self._s1

    @torch.inference_mode()
    def query(self, f, s1, height, width, categories):
        """Returns boxes in original pixels (K,4) list and presence probs (K,) for each category."""
        dev = f.device
        K = len(categories)
        text = self.text_emb[[self.text_idx[c] for c in categories]]
        rh, rw = resized_hw(height, width)
        out = self.dec(f.float(), s1.float(), text, torch.zeros(K, dtype=torch.long, device=dev),
                       torch.tensor([[rh, rw]] * K, device=dev, dtype=torch.float32))
        L = max(height, width)
        return (out["box"] * L).tolist(), out["presence_logit"].sigmoid().tolist()


def load_ft_system(run_dir, device=None, which="best"):
    """Load outputs/runs_ft/<run>/<which>.pt -> FTSystem (+ ckpt dict)."""
    from .evit import FrozenEfficientViTSam
    from .features import load_text_embeddings
    sam = FrozenEfficientViTSam("l0", device=device)
    ckpt = torch.load(run_dir / f"{which}.pt", map_location=sam.device, weights_only=False)
    a = ckpt["args"]
    dec = GroundingDecoder(d=a["d"], n_queries=a["queries"], n_layers=a["layers"], use_hr=not a["no_hr"]).to(sam.device)
    dec.load_state_dict(ckpt["decoder"])
    dec.eval()
    if ckpt.get("encoder") is not None:
        sam.model.image_encoder.load_state_dict(ckpt["encoder"])
    sam.model.eval()
    text_idx, text_emb = load_text_embeddings(center=True)
    return FTSystem(sam, dec, text_emb, text_idx), ckpt
