"""Sanity check / upper bound: prompt the frozen EfficientViT-SAM with the *human* box.

This is the b = b_GT row of the localization-vs-segmentation analysis (proposal eq. 3):
mask IoU here is the best our pipeline can do if the grounding head boxes were perfect.

Writes results/sanity_gt_box_{split}.json (summary, committed) and
outputs/sanity_gt_box_{split}_per_pair.jsonl + a few overlay PNGs (gitignored).

Usage:
    python experiments/01_grounding_head/scripts/sanity_gt_box_masks.py [--split val] [--variant l0] [--limit N]
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401  (must precede torch: sets the MPS fallback flag)

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from tgsam.data import gt_mask, load_image, load_pairs, mask_iou  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.paths import OUTPUTS  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def save_overlay(img, pred, gt, box, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    for a, m, t in zip(ax, (gt, pred), ("human mask", "EfficientViT-SAM from human box")):
        a.imshow(img)
        a.imshow(np.ma.masked_where(~m, m), alpha=0.55, cmap="autumn")
        x0, y0, x1, y1 = box
        a.add_patch(plt.Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, color="lime", lw=2))
        a.set_title(t)
        a.axis("off")
    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(path, dpi=80)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="val")
    ap.add_argument("--variant", default="l0")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--n-overlays", type=int, default=8)
    args = ap.parse_args()

    sam = FrozenEfficientViTSam(args.variant)
    pairs = [p for p in load_pairs(args.split) if p["label"] == 1][: args.limit]

    out_dir = OUTPUTS / "sanity_gt_box"
    out_dir.mkdir(parents=True, exist_ok=True)
    RESULTS.mkdir(exist_ok=True)

    # warm-up so the first timings are not dominated by kernel compilation
    warm = load_image(pairs[0])
    for _ in range(3):
        sam.encode(warm)
        sam.decode_box(pairs[0]["bbox_xyxy"])

    rows, t_enc, t_dec = [], [], []
    for i, p in enumerate(tqdm(pairs, desc=f"{args.split} GT-box → mask")):
        img = load_image(p)
        sync(sam.device); t0 = time.perf_counter()
        sam.encode(img)
        sync(sam.device); t1 = time.perf_counter()
        pred, pred_iou = sam.decode_box(p["bbox_xyxy"])
        sync(sam.device); t2 = time.perf_counter()
        t_enc.append(t1 - t0); t_dec.append(t2 - t1)

        gt = gt_mask(p)
        iou = mask_iou(pred, gt)
        rows.append({"pair_id": p["pair_id"], "category": p["category"], "size": p["size"],
                     "mask_iou": iou, "decoder_pred_iou": pred_iou})
        if i < args.n_overlays:
            save_overlay(img, pred, gt, p["bbox_xyxy"], f"{p['category']} ({p['size']}) IoU={iou:.2f}",
                         out_dir / f"{p['pair_id']}.png")

    with open(out_dir / f"{args.split}_per_pair.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")

    def agg(key):
        g = defaultdict(list)
        for r in rows:
            g[r[key]].append(r["mask_iou"])
        return {k: {"n": len(v), "mIoU": round(float(np.mean(v)), 4)} for k, v in sorted(g.items())}

    ious = [r["mask_iou"] for r in rows]
    small = [r["mask_iou"] for r in rows if r["size"] == "small"]
    larger = [r["mask_iou"] for r in rows if r["size"] != "small"]
    summary = {
        "split": args.split,
        "model": f"efficientvit-sam-{args.variant}",
        "device": str(sam.device),
        "prompt": "human (COCO) box",
        "n": len(rows),
        "mIoU": round(float(np.mean(ious)), 4),
        "mIoU_small": round(float(np.mean(small)), 4) if small else None,
        "mIoU_medium_large": round(float(np.mean(larger)), 4) if larger else None,
        "by_size": agg("size"),
        "by_category": agg("category"),
        "latency_ms_median": {"image_encoder": round(1e3 * float(np.median(t_enc)), 2),
                              "prompt+mask_decoder": round(1e3 * float(np.median(t_dec)), 2)},
        "params": sam.num_params(),
    }
    out = RESULTS / f"sanity_gt_box_{args.split}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
