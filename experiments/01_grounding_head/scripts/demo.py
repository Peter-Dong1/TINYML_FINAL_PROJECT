"""Run a trained grounding head (the distilled model) on images and draw what it predicts.

For each (image, category): EfficientViT-SAM encodes the image once, the head turns the category's
CLIP embedding into a box + presence score, and the frozen SAM decoder turns the box into a mask.
Only the five trained categories work (bottle, bowl, cup, fork, spoon): their text embeddings are
precomputed in data/text_embeddings/.

Usage:
    # your own image, any of the 5 categories
    python experiments/01_grounding_head/scripts/demo.py --run sam3 --image path/to/photo.jpg --categories cup bottle
    # random val pairs (positives and negatives), with the human box/mask shown for comparison
    python experiments/01_grounding_head/scripts/demo.py --run sam3 --val 8 --seed 0
Writes outputs/demo/<run>_*.png (CPU is fine: ~0.3 s per image for L0).
"""

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402
from PIL import Image  # noqa: E402

from tgsam.data import box_iou, gt_mask, load_image, load_pairs, mask_iou  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.features import load_text_embeddings  # noqa: E402
from tgsam.head import GroundingHead, valid_grid  # noqa: E402
from tgsam.paths import OUTPUTS  # noqa: E402


class Distilled:
    def __init__(self, run, device=None):
        self.sam = FrozenEfficientViTSam("l0", device=device)
        self.device = self.sam.device
        ckpt = torch.load(OUTPUTS / "runs" / run / "head.pt", map_location=self.device, weights_only=False)
        self.head = GroundingHead(d=ckpt["args"]["d"]).to(self.device).eval()
        self.head.load_state_dict(ckpt["state_dict"])
        self.idx, emb = load_text_embeddings(center=not ckpt["args"].get("no_center_text", False))
        self.emb = emb.to(self.device)
        self.thr = ckpt.get("presence_threshold", 0.5)

    @torch.inference_mode()
    def __call__(self, img: np.ndarray, categories):
        H, W = img.shape[:2]
        feats = self.sam.encode(img)
        outs = {}
        for c in categories:
            o = self.head(feats.float(), self.emb[self.idx[c]][None],
                          torch.tensor([valid_grid(H, W)], device=self.device))
            box = (o["box"][0] * max(H, W)).tolist()
            prob = float(o["presence_logit"][0].sigmoid())
            outs[c] = {"box": box, "prob": prob, "present": prob >= self.thr, "mask": self.sam.decode_box(box)[0]}
        return outs


def draw(ax, img, out, title, gt=None):
    ax.imshow(img)
    if out["present"]:
        overlay = np.zeros((*out["mask"].shape, 4))
        overlay[out["mask"]] = (0.16, 0.47, 0.84, 0.5)
        ax.imshow(overlay)
    x0, y0, x1, y1 = out["box"]
    ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fill=False, lw=2,
                           ec="#eb6834" if out["present"] else "#999999", ls="-" if out["present"] else "--"))
    if gt is not None:
        g = gt
        ax.add_patch(Rectangle((g[0], g[1]), g[2] - g[0], g[3] - g[1], fill=False, lw=1.5, ec="white", ls=":"))
    ax.set_title(title, fontsize=8)
    ax.axis("off")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="sam3", help="outputs/runs/<run>/head.pt")
    ap.add_argument("--image", type=Path, nargs="*", default=[])
    ap.add_argument("--categories", nargs="+", default=["bottle", "bowl", "cup", "fork", "spoon"])
    ap.add_argument("--val", type=int, default=0, help="also run on N random val pairs (half positive)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default=None)
    args = ap.parse_args()
    model = Distilled(args.run, args.device)
    outdir = OUTPUTS / "demo"
    outdir.mkdir(parents=True, exist_ok=True)
    print(f"run {args.run}: presence threshold {model.thr:.2f} (chosen on dev), device {model.device}")

    for path in args.image:
        img = np.asarray(Image.open(path).convert("RGB"))
        outs = model(img, args.categories)
        fig, axes = plt.subplots(1, len(outs), figsize=(3.2 * len(outs), 3.2), squeeze=False)
        for ax, (c, o) in zip(axes[0], outs.items()):
            draw(ax, img, o, f"'{c}': p={o['prob']:.2f} {'FOUND' if o['present'] else 'not found'}")
            print(f"{path.name} '{c}': p={o['prob']:.3f} present={o['present']} box={[round(v) for v in o['box']]}")
        f = outdir / f"{args.run}_{path.stem}.png"
        fig.savefig(f, dpi=150, bbox_inches="tight")
        print("wrote", f)

    if args.val:
        rng = random.Random(args.seed)
        pairs = load_pairs("val")
        pos = rng.sample([p for p in pairs if p["label"] == 1], (args.val + 1) // 2)
        neg = rng.sample([p for p in pairs if p["label"] == 0], args.val // 2)
        sel = pos + neg
        cols = 4
        rows = (len(sel) + cols - 1) // cols
        fig, axes = plt.subplots(rows, cols, figsize=(3.4 * cols, 3.4 * rows), squeeze=False)
        for ax in axes.flat:
            ax.axis("off")
        for ax, p in zip(axes.flat, sel):
            img = load_image(p)
            o = model(img, [p["category"]])[p["category"]]
            if p["label"] == 1:
                gt = gt_mask(p)
                miou = mask_iou(o["mask"], gt) if o["present"] else 0.0
                res = f"box IoU {box_iou(o['box'], p['bbox_xyxy']):.2f}, mask IoU {miou:.2f}"
                verdict = "found" if o["present"] else "MISSED"
                draw(ax, img, o, f"'{p['category']}' (present, {p['size']}) p={o['prob']:.2f} {verdict}\n{res}",
                     gt=p["bbox_xyxy"])
            else:
                verdict = "correctly absent" if not o["present"] else "FALSE POSITIVE"
                draw(ax, img, o, f"'{p['category']}' (absent) p={o['prob']:.2f}\n{verdict}")
                res = ""
            print(f"{p['pair_id']:22s} label={p['label']} p={o['prob']:.3f} present={o['present']} {res}")
        fig.suptitle(f"Distilled head '{args.run}' on random val pairs — orange box/blue mask = ours, "
                     f"white dotted = human box, grey dashed = below threshold", fontsize=9)
        fig.tight_layout()
        f = outdir / f"{args.run}_val_seed{args.seed}.png"
        fig.savefig(f, dpi=150, bbox_inches="tight")
        print("wrote", f)


if __name__ == "__main__":
    main()
