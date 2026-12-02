"""Label store for full distillation (see experiments/archive/full_distill/README.md): per (image, category) a presence score,
instance boxes and a 64x64 soft "where is it" map, in the grounding head's own frame.

The head's frame: EfficientViT-SAM resizes the long side to 512 (int(+0.5) rounding, as in
`valid_grid`), pads bottom/right to 512x512 and its features are 64x64 cells of 8x8 px. A map is
built by resizing an HxW (or SAM 3 square-frame) mask to that resized size, padding, and 8x8
average pooling, so map[i, j] = fraction of cell (i, j) covered (x instance score for SAM 3).

Files, for source in {sam3, coco} and set in {pool, dev, poolx, pooly}:
    data/distill/{source}_{set}.jsonl      one line per image, in set order:
        {"image_id", "rank", "cats": {cat: {"score": float, "inst": [[x0, y0, x1, y1, score], ...]}}}
        boxes in original pixels, instances sorted by score (desc)
    data/distill/{source}_{set}_maps.npy   uint8 (n_images, 2, 5, 64, 64), map * 255, row = rank;
        [:, 0] = TOP instance only (the box target's object: SAM 3's best query / COCO's largest instance),
        [:, 1] = ALL instances (max over instances of score * mask)
Categories are always in CATS order (sorted names, the same order as load_text_embeddings).
"""

import json

import numpy as np
import torch
import torch.nn.functional as F

from .head import ENC_INPUT, GRID
from .paths import CATEGORIES, DATA

CATS = sorted(CATEGORIES)
MAP_TOP, MAP_ALL = 0, 1
DISTILL = DATA / "distill"


def resized_hw(height: int, width: int, enc_input: int = ENC_INPUT) -> tuple[int, int]:
    scale = enc_input / max(height, width)
    return int(height * scale + 0.5), int(width * scale + 0.5)


def to_head_frame(masks: torch.Tensor, height: int, width: int) -> torch.Tensor:
    """masks (K, h, w) float in [0, 1], covering the whole image (any aspect, e.g. SAM 3's square
    frame or the original HxW) -> (K, 64, 64) coverage in the head's padded frame."""
    if masks.numel() == 0:
        return masks.new_zeros(0, GRID, GRID)
    rh, rw = resized_hw(height, width)
    m = F.interpolate(masks[:, None].float(), size=(rh, rw), mode="bilinear", align_corners=False)
    canvas = m.new_zeros(m.shape[0], 1, ENC_INPUT, ENC_INPUT)
    canvas[:, :, :rh, :rw] = m.clamp(0, 1)
    return F.avg_pool2d(canvas, ENC_INPUT // GRID)[:, 0]


def paths(source: str, set_name: str):
    return DISTILL / f"{source}_{set_name}.jsonl", DISTILL / f"{source}_{set_name}_maps.npy"


def load_images(set_name: str) -> list[dict]:
    with open(DISTILL / f"{set_name}.jsonl") as f:
        return [json.loads(line) for line in f]


def read_done(jsonl_path, repair: bool = True) -> dict[int, dict]:
    """Records by rank. A truncated last line (killed mid-write) is dropped. With repair=True (the
    labeler, before it appends) the file is rewritten without it, and a missing final newline is
    restored, so the next append starts on a fresh line. Readers of a set that may still be being
    labelled must pass repair=False: they never write, and a half-written last line is just skipped."""
    if not jsonl_path.exists():
        return {}
    text = jsonl_path.read_text()
    lines = text.splitlines()
    recs, good, dirty = {}, [], bool(text) and not text.endswith("\n")
    for i, line in enumerate(lines):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            if i == len(lines) - 1:
                dirty = True
                break
            raise RuntimeError(f"{jsonl_path}: corrupt line {i + 1} (not the last one)")
        recs[r["rank"]] = r
        good.append(line)
    if dirty and repair:
        jsonl_path.write_text("".join(g + "\n" for g in good))
    return recs


class Labels:
    """Read-only view of one label set: records + maps (memory-mapped)."""

    def __init__(self, source: str, set_name: str, n: int | None = None):
        jp, mp = paths(source, set_name)
        if not jp.exists() or not mp.exists():
            raise FileNotFoundError(f"{jp} / {mp} missing: run experiments/00_data/scripts/distill_label.py --source {source} --set {set_name}")
        recs = read_done(jp, repair=False)
        images = load_images(set_name)
        n = len(images) if n is None else n
        missing = [r for r in range(n) if r not in recs]
        if missing:
            raise RuntimeError(f"{jp}: {len(missing)} of the first {n} images are not labelled yet (e.g. rank {missing[0]})")
        self.images = images[:n]
        self.recs = [recs[r] for r in range(n)]
        self.maps = np.load(mp, mmap_mode="r")
        self.source, self.set_name = source, set_name
