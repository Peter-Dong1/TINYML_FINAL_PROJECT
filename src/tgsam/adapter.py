"""EfficientViT-SAM L0 encoder + trained adapter -> SAM 3's FROZEN detector (fusion encoder, DETR decoder,
presence head) for boxes + presence; masks from EfficientViT-SAM's frozen prompt encoder + mask decoder.
See ADAPTER.md.

SAM 3 interface (third_party/sam3, read from source):
  backbone.forward_image(x 1x3x1008x1008) -> backbone_out with
      backbone_fpn   = [256x288x288 (s3.5), 256x144x144 (s7), 256x72x72 (s14)]   (scalp=1 drops 36x36)
      vision_pos_enc = sine PE of the same shapes (PositionEmbeddingSine, normalised, no params)
  forward_grounding reads ONLY backbone_fpn[-1] / vision_pos_enc[-1] (num_feature_levels=1) for the
  fusion encoder + decoder + scoring; the other two levels feed only the mask (segmentation) head, which
  we do not use. backbone_fpn[-1] = neck.convs[2](trunk(x)[-1]) (1x1 + 3x3 conv on the ViT's 1024x72x72).
  Text: backbone.forward_text(captions) -> language_features (L, N, 256), language_mask (N, L).

So the adapter only has to produce one tensor: 256x72x72 in SAM 3's square (squashed) 1008 frame.
"""

import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .distill import CATS
from .ft import resized_hw
from .head import ENC_INPUT
from .paths import THIRD_PARTY

S3_RES, S3_GRID, S3_DIM = 1008, 72, 256


# ---------------------------------------------------------------- adapter

class LayerNorm2d(nn.Module):
    def __init__(self, c, eps=1e-6):
        super().__init__()
        self.weight, self.bias, self.eps = nn.Parameter(torch.ones(c)), nn.Parameter(torch.zeros(c)), eps

    def forward(self, x):
        u = x.mean(1, keepdim=True)
        s = (x - u).pow(2).mean(1, keepdim=True)
        x = (x - u) / torch.sqrt(s + self.eps)
        return self.weight[:, None, None] * x + self.bias[:, None, None]


class ConvNeXtBlock(nn.Module):
    def __init__(self, d, expand=4):
        super().__init__()
        self.dw = nn.Conv2d(d, d, 7, padding=3, groups=d)
        self.norm = LayerNorm2d(d)
        self.pw1, self.pw2 = nn.Conv2d(d, d * expand, 1), nn.Conv2d(d * expand, d, 1)
        self.gamma = nn.Parameter(torch.full((d, 1, 1), 1e-1))

    def forward(self, x):
        return x + self.gamma * self.pw2(F.gelu(self.pw1(self.norm(self.dw(x)))))


class AttnBlock(nn.Module):
    """Pre-norm global self-attention + MLP over all 72x72 tokens (SDPA), with sine positions on q/k."""

    def __init__(self, d, heads=8, expand=4):
        super().__init__()
        self.n1, self.n2 = nn.LayerNorm(d), nn.LayerNorm(d)
        self.qkv, self.proj = nn.Linear(d, 3 * d), nn.Linear(d, d)
        self.mlp = nn.Sequential(nn.Linear(d, d * expand), nn.GELU(), nn.Linear(d * expand, d))
        self.heads = heads
        self.g1 = nn.Parameter(torch.full((d,), 1e-1))
        self.g2 = nn.Parameter(torch.full((d,), 1e-1))

    def forward(self, x, pos):
        B, C, H, W = x.shape
        t = x.flatten(2).transpose(1, 2)                   # B,N,C
        p = pos.flatten(2).transpose(1, 2).to(t.dtype)
        h = self.n1(t)
        q, k, v = self.qkv(h).chunk(3, -1)
        q, k = q + p, k + p
        sh = lambda z: z.view(B, -1, self.heads, C // self.heads).transpose(1, 2)  # noqa: E731
        a = F.scaled_dot_product_attention(sh(q), sh(k), sh(v)).transpose(1, 2).reshape(B, -1, C)
        t = t + self.g1 * self.proj(a)
        t = t + self.g2 * self.mlp(self.n2(t))
        return t.transpose(1, 2).reshape(B, C, H, W)


class Adapter(nn.Module):
    """EfficientViT-SAM L0 features (F: 256x64x64 stride 8, stage3: 256x32x32, stage4: 512x16x16, all in the
    padded 512 frame) -> SAM 3 backbone_fpn[-1] (256x72x72 in SAM 3's squashed 1008 frame).

    1. FPN-style fusion at 64x64: proj(F) + up(proj(stage3)) + up(proj(stage4))
    2. exact geometric resampling of the valid (unpadded) region to 72x72 (grid_sample), i.e. the same
       squash SAM 3's own Resize((1008,1008)) applies
    3. n_conv ConvNeXt blocks + n_attn global attention blocks at 72x72, then a 1x1 + 3x3 conv out
       (mirroring SAM 3's neck conv_1x1 + conv_3x3).
    """

    def __init__(self, d=256, n_conv=4, n_attn=2, heads=8, use_stages=True):
        super().__init__()
        self.use_stages = use_stages
        self.p_f = nn.Sequential(nn.Conv2d(256, d, 1), LayerNorm2d(d))
        if use_stages:
            self.p_s3 = nn.Sequential(nn.Conv2d(256, d, 1), LayerNorm2d(d))
            self.p_s4 = nn.Sequential(nn.Conv2d(512, d, 1), LayerNorm2d(d))
        self.convs = nn.ModuleList([ConvNeXtBlock(d) for _ in range(n_conv)])
        self.attns = nn.ModuleList([AttnBlock(d, heads) for _ in range(n_attn)])
        self.out = nn.Sequential(LayerNorm2d(d), nn.Conv2d(d, S3_DIM, 1), nn.Conv2d(S3_DIM, S3_DIM, 3, padding=1))
        self.register_buffer("pos", sine_pos(S3_GRID, S3_GRID, d), persistent=False)

    def forward(self, f, s3, s4, valid_hw):
        """valid_hw: (B,2) resized (h, w) of the image inside the 512 padded frame."""
        x = self.p_f(f)
        if self.use_stages:
            x = x + F.interpolate(self.p_s3(s3), size=x.shape[-2:], mode="bilinear", align_corners=False)
            x = x + F.interpolate(self.p_s4(s4), size=x.shape[-2:], mode="bilinear", align_corners=False)
        x = F.grid_sample(x, squash_grid(valid_hw, S3_GRID, x.dtype), mode="bilinear", align_corners=False)
        for blk in self.convs:
            x = blk(x)
        for blk in self.attns:
            x = blk(x, self.pos)
        return self.out(x)


def squash_grid(valid_hw, n, dtype):
    """grid_sample grid (B,n,n,2) mapping SAM 3's square n x n frame onto the valid region of the padded
    512 frame: output cell centre u = (j + .5)/n of the image -> padded-frame x = u * w_valid."""
    dev = valid_hw.device
    u = (torch.arange(n, device=dev, dtype=torch.float32) + 0.5) / n
    h = valid_hw[:, 0].float()[:, None] / ENC_INPUT
    w = valid_hw[:, 1].float()[:, None] / ENC_INPUT
    gx = (2 * u[None] * w - 1)[:, None, :].expand(-1, n, -1)    # B,n(rows),n(cols)
    gy = (2 * u[None] * h - 1)[:, :, None].expand(-1, -1, n)
    return torch.stack([gx, gy], -1).to(dtype)


def sine_pos(h, w, d, temperature=10000.0):
    y = (torch.arange(h, dtype=torch.float32) + 0.5) / h
    x = (torch.arange(w, dtype=torch.float32) + 0.5) / w
    dt = temperature ** (2 * (torch.arange(d // 4) // 1) / (d // 2))
    py = y[:, None] * 2 * np.pi / dt[None]
    px = x[:, None] * 2 * np.pi / dt[None]
    py = torch.cat([py.sin(), py.cos()], -1)[:, None, :].expand(h, w, -1)
    px = torch.cat([px.sin(), px.cos()], -1)[None, :, :].expand(h, w, -1)
    return torch.cat([py, px], -1).permute(2, 0, 1)[None]  # 1,d,h,w


def count_params(m):
    return sum(p.numel() for p in m.parameters())


# ---------------------------------------------------------------- EfficientViT-SAM side

def evit_feats(image_encoder, x):
    """(B,3,512,512) normalised padded -> F (B,256,64,64), stage3 (B,256,32,32), stage4 (B,512,16,16).
    Same computation as EfficientViTSamImageEncoder.forward."""
    fd = image_encoder.backbone(x)
    s3, s4 = fd["stage3"], fd["stage4"]
    fd = image_encoder.neck(fd)
    return image_encoder.norm(fd["sam_encoder"]), s3, s4


class StageHook:
    """Captures stage3/stage4 from the backbone when the encoder runs through the SAM predictor."""

    def __init__(self, image_encoder):
        self.s3 = self.s4 = None
        image_encoder.backbone.register_forward_hook(self)

    def __call__(self, module, inputs, output):
        self.s3, self.s4 = output["stage3"].detach(), output["stage4"].detach()


# ---------------------------------------------------------------- SAM 3 side

def autocast():
    return torch.autocast(device_type="cuda", dtype=torch.bfloat16)


class Sam3Head:
    """Frozen SAM 3 image model, used as (a) the online teacher (ViT trunk + neck level 2 only) and (b) the
    detector head (geometry/prompt encoding + fusion encoder + DETR decoder + dot-product scoring +
    presence) run on arbitrary 256x72x72 features. Text features are cached once for the 5 categories."""

    def __init__(self, device="cuda"):
        if str(device) != "cuda" or not torch.cuda.is_available():
            raise RuntimeError("SAM 3 needs device 'cuda' exactly")
        repo = THIRD_PARTY / "sam3"
        if repo.exists() and str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from sam3.model.data_misc import FindStage
        from sam3.model_builder import build_sam3_image_model
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        self.FindStage = FindStage
        self.model = build_sam3_image_model(device="cuda").eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.vb = self.model.backbone.vision_backbone           # Sam3DualViTDetNeck (trunk + convs)
        with torch.inference_mode(), autocast():
            t = self.model.backbone.forward_text(list(CATS), device="cuda")
        self.text_feats = t["language_features"].clone()        # (L, 5, 256)
        self.text_mask = t["language_mask"].clone()              # (5, L)
        self._pos = None
        self.mean = torch.tensor([0.5, 0.5, 0.5], device="cuda").view(1, 3, 1, 1)

    def param_counts(self):
        m = self.model
        c = count_params
        out = {"vision_trunk_vit": c(self.vb.trunk), "vision_neck_all_levels": c(self.vb.convs),
               "vision_neck_level2_used_by_detector": c(self.vb.convs[2]),
               "text_encoder": c(m.backbone.language_backbone),
               "geometry_encoder": c(m.geometry_encoder),
               "fusion_encoder": c(m.transformer.encoder), "detr_decoder": c(m.transformer.decoder),
               "dot_prod_scoring": c(m.dot_prod_scoring) if m.dot_prod_scoring is not None else 0,
               "segmentation_head": c(m.segmentation_head) if m.segmentation_head is not None else 0,
               "total": c(m)}
        if self.vb.sam2_convs is not None:
            out["sam2_neck"] = c(self.vb.sam2_convs)
        if m.inst_interactive_predictor is not None:
            out["inst_interactive_predictor"] = c(m.inst_interactive_predictor)
        out["detector_head_used"] = (out["geometry_encoder"] + out["fusion_encoder"] + out["detr_decoder"]
                                     + out["dot_prod_scoring"])
        return out

    def pos(self, feat):
        if self._pos is None or self._pos.shape[-2:] != feat.shape[-2:]:
            self._pos = self.vb.position_encoding(feat[:1]).to(feat.dtype).detach()
        return self._pos

    def preprocess(self, img_u8):
        """(B,3,1008,1008) uint8 already resized (v2.Resize antialias) -> normalised float."""
        return (img_u8.float() / 255 - 0.5) / 0.5

    def teacher_feats(self, x):
        """x normalised (B,3,1008,1008) -> backbone_fpn[-1] (B,256,72,72). Call under no_grad + autocast."""
        xs = self.vb.trunk(x)
        return self.vb.convs[2](xs[-1])

    def detect(self, feat, img_idx, cat_idx, return_memory=False):
        """feat (B,256,72,72); img_idx (Q,) rows of feat; cat_idx (Q,) into CATS. Call under autocast.
        Returns dict pred_logits (Q,200), presence_logit (Q,), pred_boxes (Q,200,4) cxcywh normalised to
        the whole image, prob = sigmoid(logit) * sigmoid(presence) exactly as Sam3Processor."""
        m = self.model
        Q = img_idx.shape[0]
        dev = feat.device
        pos = self.pos(feat).expand(feat.shape[0], -1, -1, -1)
        backbone_out = {"backbone_fpn": [feat], "vision_pos_enc": [pos],
                        "language_features": self.text_feats, "language_mask": self.text_mask}
        find = self.FindStage(img_ids=img_idx.to(dev).long(), text_ids=cat_idx.to(dev).long(), input_boxes=None,
                              input_boxes_mask=None, input_boxes_label=None, input_points=None,
                              input_points_mask=None)
        prompt, prompt_mask, backbone_out = m._encode_prompt(backbone_out, find, m._get_dummy_prompt(Q))
        backbone_out, enc, _ = m._run_encoder(backbone_out, find, prompt, prompt_mask)
        out = {}
        out, _ = m._run_decoder(memory=enc["encoder_hidden_states"], pos_embed=enc["pos_embed"],
                                src_mask=enc["padding_mask"], out=out, prompt=prompt, prompt_mask=prompt_mask,
                                encoder_out=enc)
        logits = out["pred_logits"].squeeze(-1)                 # Q,200
        pres = out["presence_logit_dec"].reshape(Q)
        r = {"pred_logits": logits, "presence_logit": pres, "pred_boxes": out["pred_boxes"],
             "prob": logits.float().sigmoid() * pres.float().sigmoid()[:, None]}
        if return_memory:
            r["memory"] = enc["encoder_hidden_states"]          # (HW, Q, 256)
        return r


def top_box(det, k, width, height):
    """Best query of row k -> (box xyxy in original pixels, prob)."""
    p = det["prob"][k]
    j = int(p.argmax())
    cx, cy, w, h = det["pred_boxes"][k, j].float().tolist()
    return [(cx - w / 2) * width, (cy - h / 2) * height, (cx + w / 2) * width, (cy + h / 2) * height], float(p[j])


def valid_hw_tensor(sizes, device):
    """sizes: list of (height, width) original -> (B,2) resized (h, w) in the 512 frame."""
    return torch.tensor([resized_hw(h, w) for h, w in sizes], device=device, dtype=torch.float32)
