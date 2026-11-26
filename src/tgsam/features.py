"""In-memory bank of frozen EfficientViT-SAM features, so the encoder runs once per image.

Features are stored as per-channel symmetric int8 (+ fp32 scales): 2,300 images ~= 2.4 GB
instead of 4.8 GB in fp16, at 0.65% relative reconstruction error. On an 18 GB Mac the fp16
bank pushed the machine into heavy swap (5x slower epochs). Kept on the compute device
(unified memory on Apple silicon). Not written to disk on purpose.

The bank is split into chunks of CHUNK images: on MPS (torch 2.5.1), index_select on a single
tensor larger than 4 GB silently returns zeros for rows past 4 GB.
"""

import json

import torch
from tqdm import tqdm

from .data import load_image
from .head import valid_grid
from .paths import DATA

CHUNK = 512  # images per chunk -> 512 x 2 MB = 1 GB


class FeatureBank:
    def __init__(self, sam, pairs: list[dict], device: torch.device, store: str = "auto"):
        images = {}
        for p in pairs:
            images.setdefault(p["image_id"], p)
        self.index = {iid: i for i, iid in enumerate(images)}
        n = len(images)
        where = device if store == "auto" else torch.device(store)
        sizes = [min(CHUNK, n - s) for s in range(0, n, CHUNK)]
        self.chunks = [torch.empty(k, 256, 64, 64, dtype=torch.int8, device=where) for k in sizes]
        self.scales = torch.empty(n, 256, 1, 1, dtype=torch.float32, device=where)
        self.where = where
        self.valid = torch.empty(n, 2, dtype=torch.long, device=device)
        for iid, p in tqdm(images.items(), desc=f"encoding {n} images"):
            i = self.index[iid]
            f = sam.encode(load_image(p))[0].float()
            # symmetric per-channel int8: 0.65% relative error, half the memory of fp16
            scale = f.abs().amax((1, 2), keepdim=True).clamp(min=1e-6) / 127
            self.chunks[i // CHUNK][i % CHUNK] = (f / scale).round().clamp(-127, 127).to(where, torch.int8)
            self.scales[i] = scale.to(where)
            self.valid[i] = torch.tensor(valid_grid(p["height"], p["width"]))
        self.device = device

    def get(self, image_ids: list[int]):
        idx = torch.tensor([self.index[i] for i in image_ids])
        out = torch.empty(len(idx), 256, 64, 64, dtype=torch.int8, device=self.where)
        chunk_of = idx // CHUNK
        for c in chunk_of.unique().tolist():
            sel = (chunk_of == c).nonzero().squeeze(1)
            rows = (idx[sel] % CHUNK).to(self.where)
            # index_select is ~7x faster than advanced indexing on MPS
            out[sel.to(self.where)] = self.chunks[c].index_select(0, rows)
        scales = self.scales.index_select(0, idx.to(self.where))
        feats = out.to(self.device).float() * scales.to(self.device)
        return feats, self.valid.index_select(0, idx.to(self.valid.device))


def load_text_embeddings(name: str = "clip_vitb32_laion", center: bool = True) -> tuple[dict[str, int], torch.Tensor]:
    """CLIP embeddings of the category names. With center=True the mean over categories is
    removed and vectors re-normalised: raw CLIP vectors for these 5 names have cosine 0.72-0.87,
    so most of each vector is shared 'kitchen object' signal the head cannot use."""
    d = json.loads((DATA / "text_embeddings" / f"{name}.json").read_text())["embeddings"]
    names = sorted(d)
    emb = torch.tensor([d[c] for c in names])
    if center:
        emb = torch.nn.functional.normalize(emb - emb.mean(0, keepdim=True), dim=-1)
    return {c: i for i, c in enumerate(names)}, emb
