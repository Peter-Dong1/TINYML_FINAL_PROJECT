"""Lightweight grounding head: (EfficientViT-SAM features F, CLIP text embedding t) -> (box, presence).

Design (proposal §3.1, "the category embedding is a query that attends over the spatial image
features, followed by a small MLP that outputs the box and presence score"):

  1. Adapter: 1x1 + 3x3 conv on F (256x64x64) -> d channels, plus 2D sinusoidal positions.
  2. Text conditioning: t -> MLP -> q (d). FiLM-modulate the pixel features with q, one 3x3 conv.
  3. Attention: the text query q attends over all valid (non-padded) pixels -> weights a (softmax).
  4. Box: every pixel regresses a box around itself (distances to the 4 sides, MLP). The output
     box is the attention-weighted average of those boxes, so the attention map *is* the
     localisation and the whole thing is trainable end-to-end with L1 + GIoU.
  5. Presence: MLP on [attention-pooled feature, q, max attention logit, pooled logsumexp].

Boxes are xyxy normalised by the image's long side (EfficientViT-SAM resizes the long side and
pads bottom/right, so feature cell (i, j) covers [(j)/64, (j+1)/64] x [(i)/64, (i+1)/64]).
"""

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

GRID = 64           # EfficientViT-SAM feature map is 64x64
ENC_INPUT = 512     # L-series encoders take a 512 long side (padded to 512x512)


def valid_grid(height: int, width: int, grid: int = GRID, enc_input: int = ENC_INPUT) -> tuple[int, int]:
    """Number of feature rows / cols that cover real image (rest is padding)."""
    scale = enc_input / max(height, width)
    h, w = int(height * scale + 0.5), int(width * scale + 0.5)
    stride = enc_input / grid
    return min(grid, math.ceil(h / stride)), min(grid, math.ceil(w / stride))


def sincos_2d(d: int, grid: int) -> torch.Tensor:
    assert d % 4 == 0
    y, x = torch.meshgrid(torch.arange(grid), torch.arange(grid), indexing="ij")
    omega = 1.0 / (10000 ** (torch.arange(d // 4) / (d // 4)))
    out = []
    for c in (x, y):
        arg = c.flatten()[:, None].float() * omega[None]
        out += [arg.sin(), arg.cos()]
    return torch.cat(out, 1).T.reshape(d, grid, grid)


class GroundingHead(nn.Module):
    def __init__(self, feat_dim: int = 256, text_dim: int = 512, d: int = 128, grid: int = GRID,
                 dropout: float = 0.1):
        super().__init__()
        self.d, self.grid = d, grid
        gn = lambda: nn.GroupNorm(8, d)  # noqa: E731
        self.adapter = nn.Sequential(
            nn.Conv2d(feat_dim, d, 1), gn(), nn.GELU(),
            nn.Conv2d(d, d, 3, padding=1), gn(), nn.GELU(), nn.Dropout2d(dropout),
        )
        self.text_mlp = nn.Sequential(nn.Linear(text_dim, d), nn.GELU(), nn.Linear(d, d))
        self.film = nn.Linear(d, 2 * d)
        self.fuse = nn.Sequential(nn.Conv2d(d, d, 3, padding=1), gn(), nn.GELU())
        self.key = nn.Conv2d(d, d, 1)
        self.query = nn.Linear(d, d)
        self.box_mlp = nn.Sequential(nn.Conv2d(d, d, 1), nn.GELU(), nn.Conv2d(d, 4, 1))
        self.presence_mlp = nn.Sequential(nn.Linear(2 * d + 2, d), nn.GELU(), nn.Linear(d, 1))
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))  # cosine-attention temperature

        self.register_buffer("pos", sincos_2d(d, grid), persistent=False)
        c = (torch.arange(grid) + 0.5) / grid
        cy, cx = torch.meshgrid(c, c, indexing="ij")
        self.register_buffer("centers", torch.stack([cx, cy, cx, cy]).reshape(4, -1), persistent=False)

        nn.init.zeros_(self.film.weight)
        nn.init.zeros_(self.film.bias)
        nn.init.constant_(self.box_mlp[-1].bias, -2.0)  # start with small boxes (~0.12 of frame)

    def forward(self, feats: torch.Tensor, text: torch.Tensor, valid_hw: torch.Tensor) -> dict:
        """feats (B,256,64,64); text (B,512); valid_hw (B,2) long = valid feature rows/cols."""
        B, g = feats.shape[0], self.grid
        q = self.text_mlp(text)
        x = self.adapter(feats) + self.pos
        gamma, beta = self.film(q).chunk(2, dim=-1)
        x = x * (1 + gamma[:, :, None, None]) + beta[:, :, None, None]
        x = self.fuse(x)                                               # (B,d,g,g)
        xf = x.flatten(2)                                              # (B,d,N)

        qn = F.normalize(self.query(q), dim=-1)
        kn = F.normalize(self.key(x).flatten(2), dim=1)
        logits = self.logit_scale.exp().clamp(max=100) * torch.einsum("bd,bdn->bn", qn, kn)
        rows = torch.arange(g, device=feats.device)
        valid = (rows[None, :, None] < valid_hw[:, 0, None, None]) & (rows[None, None, :] < valid_hw[:, 1, None, None])
        logits = logits.masked_fill(~valid.flatten(1), float("-inf"))
        attn = logits.softmax(-1)                                      # (B,N)

        ltrb = self.box_mlp(x).flatten(2).sigmoid()                    # (B,4,N), fraction of frame
        sign = torch.tensor([-1.0, -1.0, 1.0, 1.0], device=feats.device)[None, :, None]
        boxes = (self.centers[None] + sign * ltrb).clamp(0, 1)         # (B,4,N) xyxy per pixel
        box = torch.einsum("bn,bkn->bk", attn, boxes)

        pooled = torch.einsum("bn,bdn->bd", attn, xf)
        n_valid = valid.flatten(1).sum(-1).clamp(min=1).float()
        finite = logits.masked_fill(~valid.flatten(1), -1e4)
        stats = torch.stack([finite.max(-1).values, torch.logsumexp(finite, -1) - n_valid.log()], -1)
        presence_logit = self.presence_mlp(torch.cat([pooled, q, stats], -1)).squeeze(-1)
        return {"box": box, "presence_logit": presence_logit, "attn": attn.view(B, g, g)}


def attention_in_box_loss(attn: torch.Tensor, boxes: torch.Tensor) -> torch.Tensor:
    """-log(attention mass on feature cells whose centre lies inside the target box).

    attn (B,g,g) softmax weights; boxes (B,4) xyxy normalised by the long side. Cells are
    always included if the box is smaller than one cell (the cell containing its centre)."""
    B, g, _ = attn.shape
    c = (torch.arange(g, device=attn.device) + 0.5) / g
    inx = (c[None] >= boxes[:, 0:1]) & (c[None] <= boxes[:, 2:3])            # (B,g) columns
    iny = (c[None] >= boxes[:, 1:2]) & (c[None] <= boxes[:, 3:4])            # (B,g) rows
    cx = ((boxes[:, 0] + boxes[:, 2]) / 2 * g).long().clamp(0, g - 1)
    cy = ((boxes[:, 1] + boxes[:, 3]) / 2 * g).long().clamp(0, g - 1)
    ar = torch.arange(B, device=attn.device)
    inx[ar, cx] = True
    iny[ar, cy] = True
    inside = iny[:, :, None] & inx[:, None, :]
    return -(attn * inside).sum((1, 2)).clamp(min=1e-6).log().mean()


def count_params(m: nn.Module) -> int:
    return sum(p.numel() for p in m.parameters())
