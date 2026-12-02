"""Split-encoder ("grounding branch") student + dense SAM 3 map distillation. See DENSE.md.

    image -> frozen L0 backbone stages 0..(4-k) --------------------------------+
                 |                                                              |
                 +--> frozen stages (5-k)..4 + frozen neck + norm -> F ---------+--> frozen prompt enc + mask dec
                 |                                                              |      (box -> mask)
                 +--> TRAINABLE copy of stages (5-k)..4 + neck + norm -> G -----+
                                                                                |
    (G, stage1, CLIP text) -> GroundingDecoder -> box + presence ---------------+
    (G, CLIP text of the 5 categories) -> MapHead -> 5 x 64 x 64 "where" logits  (training signal; optional prior)

The mask decoder always reads the ORIGINAL frozen F, so box -> mask quality (e.g. human box -> mask, 0.79 on
val) is unchanged by construction; only the grounding decoder sees the trainable branch features G.
At init G == F exactly (the branch is a copy), so a decoder trained on F (run A) works from step 0.

k = --branch-stages (1: stage4 + neck, 2: stage3 + stage4 + neck); k = 0 means no branch (G = F, run A).
The neck reads stage2/3/4: with k = 1 it gets the frozen stage2 and stage3 and the branch's stage4.

MapHead: 1x1 conv -> GN -> GELU -> 3x3 conv (d_map channels) on the grounding features, dot product with an
MLP projection of each category's CLIP text vector -> per-category logit map in the head's padded 64x64
frame (the frame of data/distill/sam3_*_maps.npy). Trained with BCE (+ soft Dice on non-empty maps) to SAM 3's
all-instance soft maps on every training image, negatives included.
"""

import copy
import math

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .ft import GroundingDecoder, count_params, resized_hw, set_bn_eval  # noqa: F401
from .head import ENC_INPUT

N_STAGES = 5   # L0 backbone stages 0..4


# ---------------------------------------------------------------- encoder pieces

def frozen_backbone_upto(image_encoder: nn.Module, x: torch.Tensor, last_stage: int) -> dict:
    """Run backbone stages 0..last_stage (inclusive); returns {"stageK": tensor}."""
    fd = {}
    for i, st in enumerate(image_encoder.backbone.stages[: last_stage + 1]):
        fd[f"stage{i}"] = x = st(x)
    return fd


class GroundingBranch(nn.Module):
    """Trainable copy of the last k backbone stages + neck + final norm of an EfficientViT-SAM image encoder."""

    def __init__(self, image_encoder: nn.Module, k: int):
        super().__init__()
        assert 1 <= k <= N_STAGES - 1
        self.k = k
        self.first = N_STAGES - k
        self.stages = copy.deepcopy(image_encoder.backbone.stages[self.first:])
        self.neck = copy.deepcopy(image_encoder.neck)
        self.norm = copy.deepcopy(image_encoder.norm)
        for p in self.parameters():
            p.requires_grad_(True)

    @property
    def needs_upto(self) -> int:
        """Last frozen backbone stage the branch needs."""
        return self.first - 1

    def forward(self, fd: dict) -> torch.Tensor:
        d = {k: v for k, v in fd.items() if k.startswith("stage")}
        x = d[f"stage{self.first - 1}"]
        for i, st in enumerate(self.stages):
            d[f"stage{self.first + i}"] = x = st(x)
        return self.norm(self.neck(d)["sam_encoder"])

    def train(self, mode: bool = True):
        super().train(mode)
        set_bn_eval(self)      # keep pretrained BN stats (G == F at init); affine params still train
        return self


class MapHead(nn.Module):
    def __init__(self, in_dim=256, d=128, text_dim=512):
        super().__init__()
        self.d = d
        self.conv = nn.Sequential(nn.Conv2d(in_dim, d, 1), nn.GroupNorm(16, d), nn.GELU(),
                                  nn.Conv2d(d, d, 3, padding=1))
        self.text = nn.Sequential(nn.Linear(text_dim, d), nn.GELU(), nn.Linear(d, d))
        self.bias = nn.Parameter(torch.tensor(-3.0))

    def forward(self, feats, text):
        """feats (B,C,64,64), text (K,512) -> logits (B,K,64,64)."""
        f = self.conv(feats)
        t = self.text(text.to(f.dtype))
        return torch.einsum("bdhw,kd->bkhw", f, t) / math.sqrt(self.d) + self.bias


def valid_cells(hw: torch.Tensor, g: int = 64) -> torch.Tensor:
    """hw (B,2) resized (h, w) in px of the 512 frame -> (B,g,g) bool, cell centre inside the image."""
    c = (torch.arange(g, device=hw.device) + 0.5) * (ENC_INPUT / g)
    return (c[None, :, None] < hw[:, 0, None, None]) & (c[None, None, :] < hw[:, 1, None, None])


def map_loss(logits, target, valid, w_dice=1.0, dice_min=1.0):
    """logits/target (B,K,g,g), valid (B,g,g). BCE (soft targets) over valid cells + soft Dice on maps whose
    target mass >= dice_min cells. Returns total, parts."""
    v = valid[:, None].float().expand_as(target)
    bce = (F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none") * v).sum() / v.sum().clamp(min=1)
    p = logits.float().sigmoid() * v
    t = target * v
    mass = t.flatten(2).sum(-1)
    sel = mass >= dice_min
    dice = torch.zeros((), device=logits.device)
    if sel.any() and w_dice > 0:
        inter = (p * t).flatten(2).sum(-1)
        den = p.flatten(2).sum(-1) + mass
        dice = (1 - (2 * inter + 1) / (den + 1))[sel].mean()
    return bce + w_dice * dice, {"map_bce": bce.item(), "map_dice": dice.item()}


@torch.no_grad()
def map_metrics(logits, target, valid, thr=0.5):
    """Soft-IoU-ish diagnostic: IoU between (sigmoid > 0.5) and (target > 0.5) over non-empty targets."""
    v = valid[:, None].expand_as(target)
    p = (logits.float().sigmoid() > thr) & v
    t = (target > thr) & v
    inter = (p & t).flatten(2).sum(-1).float(); union = (p | t).flatten(2).sum(-1).float()
    sel = t.flatten(2).sum(-1) > 0
    return float((inter[sel] / union[sel].clamp(min=1)).mean()) if sel.any() else float("nan")


def augment_map(m_u8: np.ndarray, height: int, width: int, rh: int, rw: int, flip: bool) -> torch.Tensor:
    """m_u8 (K,64,64) uint8 in the head's padded frame of the un-augmented image (long side 512) -> (K,64,64)
    float map for the augmented image (resized to (rh, rw) inside the 512 frame, optionally h-flipped)."""
    t = torch.from_numpy(np.asarray(m_u8, dtype=np.float32) / 255.0)[None]
    rh0, rw0 = resized_hw(height, width)
    if not flip and (rh, rw) == (rh0, rw0):
        return t[0]
    up = F.interpolate(t, size=(ENC_INPUT, ENC_INPUT), mode="bilinear", align_corners=False)[..., :rh0, :rw0]
    if flip:
        up = up.flip(-1)
    r = F.interpolate(up, size=(rh, rw), mode="bilinear", align_corners=False)
    canvas = torch.zeros(1, t.shape[1], ENC_INPUT, ENC_INPUT)
    canvas[..., :rh, :rw] = r
    return F.avg_pool2d(canvas, ENC_INPUT // t.shape[-1])[0]


# ---------------------------------------------------------------- model wrapper

class DenseGrounder(nn.Module):
    """branch (optional) + GroundingDecoder + MapHead (optional).
    map_src: 'branch' = map head on the grounding features G (branch output, or frozen F when k = 0);
             'dec'    = on the decoder's projected level-0 features (in0(G)), so the map loss shapes the decoder."""

    def __init__(self, image_encoder, branch_stages=1, d=256, queries=10, layers=3, use_hr=True,
                 map_head=True, map_src="branch", map_dim=128, map_prior=False):
        super().__init__()
        self.branch = GroundingBranch(image_encoder, branch_stages) if branch_stages > 0 else None
        self.dec = GroundingDecoder(d=d, n_queries=queries, n_layers=layers, use_hr=use_hr)
        self.map_src = map_src
        self.map = MapHead(in_dim=256 if map_src == "branch" else d, d=map_dim) if map_head else None
        self.map_prior = map_prior and map_head
        if self.map_prior:
            assert map_src == "branch", "the proposal prior needs the map before the decoder"
            self.prior_scale = nn.Parameter(torch.zeros(()))

    def ground(self, G, s1, text, img_idx, hw, text_all, cat_idx):
        """G (B,256,64,64) grounding features; text (E,512) per entry; text_all (K,512) the K categories;
        cat_idx (E,) index into text_all. Returns decoder out dict (+ 'map_logits' (B,K,64,64))."""
        ml = None
        prior = None
        if self.map is not None and self.map_src == "branch":
            ml = self.map(G, text_all)
            if self.map_prior and text.shape[0]:
                prior = self.prior_scale * ml[img_idx, cat_idx].flatten(1).float()
        out = self.dec(G, s1, text, img_idx, hw, prior=prior) if text.shape[0] else {}
        if self.map is not None and self.map_src == "dec":
            ml = self.map(self.dec.in0(G), text_all)
        out["map_logits"] = ml
        return out


class DenseSystem:
    """Same interface as tgsam.ft.FTSystem (encode / query, sam.decode_box on the FROZEN features)."""

    def __init__(self, sam, model: DenseGrounder, text_emb, text_idx):
        self.sam, self.model, self.dec = sam, model, model.dec
        self.text_emb, self.text_idx = text_emb.to(sam.device), text_idx
        self._fd = None
        sam.model.image_encoder.backbone.register_forward_hook(self._hook)
        self.branch_ms = []

    def _hook(self, module, inputs, output):
        self._fd = {k: v.detach() for k, v in output.items() if k.startswith("stage")}

    @torch.inference_mode()
    def encode(self, img_np, time_branch=False):
        f = self.sam.encode(img_np)            # frozen F, cached in the predictor for decode_box
        s1 = self._fd["stage1"]
        if self.model.branch is None:
            return f, s1
        if time_branch and f.is_cuda:
            torch.cuda.synchronize(); ev0 = torch.cuda.Event(enable_timing=True); ev1 = torch.cuda.Event(enable_timing=True)
            ev0.record()
        g = self.model.branch(self._fd)
        if time_branch and f.is_cuda:
            ev1.record(); torch.cuda.synchronize(); self.branch_ms.append(ev0.elapsed_time(ev1))
        return g, s1

    @torch.inference_mode()
    def query(self, g, s1, height, width, categories):
        dev = g.device
        K = len(categories)
        ci = [self.text_idx[c] for c in categories]
        text = self.text_emb[ci]
        rh, rw = resized_hw(height, width)
        out = self.model.ground(g.float(), s1.float(), text, torch.zeros(K, dtype=torch.long, device=dev),
                                torch.tensor([[rh, rw]] * K, device=dev, dtype=torch.float32),
                                text, torch.arange(K, device=dev)) if self.model.map_prior else \
            self.dec(g.float(), s1.float(), text, torch.zeros(K, dtype=torch.long, device=dev),
                     torch.tensor([[rh, rw]] * K, device=dev, dtype=torch.float32))
        L = max(height, width)
        return (out["box"] * L).tolist(), out["presence_logit"].sigmoid().tolist()


def build_grounder(sam, a: dict) -> DenseGrounder:
    return DenseGrounder(sam.model.image_encoder, branch_stages=a["branch_stages"], d=a["d"], queries=a["queries"],
                         layers=a["layers"], use_hr=not a["no_hr"], map_head=a["w_map"] > 0 or a.get("map_prior", False),
                         map_src=a["map_src"], map_dim=a["map_dim"], map_prior=a.get("map_prior", False))


def load_dense_system(run_dir, device=None, which="best"):
    from .evit import FrozenEfficientViTSam
    from .features import load_text_embeddings
    sam = FrozenEfficientViTSam("l0", device=device)
    ckpt = torch.load(run_dir / f"{which}.pt", map_location=sam.device, weights_only=False)
    model = build_grounder(sam, ckpt["args"]).to(sam.device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    sam.model.eval()
    text_idx, text_emb = load_text_embeddings(center=True)
    return DenseSystem(sam, model, text_emb, text_idx), ckpt
