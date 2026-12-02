"""Qualitative examples: the same frozen EfficientViT-SAM decoder fed the human box, the Grounding
DINO box and our head's box, on val positives. Successes and failures are picked automatically from
outputs/eval/head_<run>_val_per_pair.jsonl (written by evaluate.py --analysis).

    python experiments/01_grounding_head/scripts/qualitative.py --run human
"""

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from tgsam.data import box_iou, gt_mask, load_image, load_pairs, load_teacher_boxes, mask_iou  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.paths import OUTPUTS  # noqa: E402

MASK, BOX, GT_INK, INK = "#2a78d6", "#eb6834", "#ffffff", "#0b0b0b"


def pick(rows, gd, pairs, n=4):
    for r in rows:
        if r["label"] == 1:
            r["gt_box"] = pairs[r["pair_id"]]["bbox_xyxy"]
    pos = [r for r in rows if r["label"] == 1 and "analysis" in r and gd.get(r["pair_id"], {}).get("box_xyxy")]
    succ, fail = [], []
    for cat in ["cup", "bottle", "bowl", "spoon", "fork"]:
        c = sorted([r for r in pos if r["category"] == cat and r["size"] != "small" and r["present"]
                    and r["analysis"]["human_box"] > 0.7], key=lambda r: -r["e2e_iou"])
        if c and len(succ) < n:
            succ.append(c[0])
    for cat in ["fork", "spoon", "cup", "bottle", "bowl"]:
        c = sorted([r for r in pos if r["category"] == cat and r["size"] == "small" and r["box_iou"] < 0.05
                    and r["analysis"]["human_box"] > 0.75
                    and box_iou(gd[r["pair_id"]]["box_xyxy"], r["gt_box"]) > 0.6],
                   key=lambda r: -r["analysis"]["human_box"])
        if c and len(fail) < n:
            fail.append(c[0])
    return succ, fail


def crop_box(boxes, W, H, pad=0.6, min_side=160):
    b = np.array([x for x in boxes if x is not None])
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    side = max(x1 - x0, y1 - y0) * (1 + pad)
    side = max(side, min_side)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, x1 = np.clip([cx - side / 2, cx + side / 2], 0, W)
    y0, y1 = np.clip([cy - side / 2, cy + side / 2], 0, H)
    return int(x0), int(y0), int(x1), int(y1)


def panel(ax, img, mask, box, gt, crop, title):
    x0, y0, x1, y1 = crop
    ov = img.astype(float) / 255
    m = mask.astype(bool)
    ov[m] = 0.45 * ov[m] + 0.55 * np.array([0x2a, 0x78, 0xd6]) / 255
    ax.imshow(ov[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    ax.contour(np.arange(x0, x1), np.arange(y0, y1), gt[y0:y1, x0:x1].astype(float), levels=[0.5],
               colors=GT_INK, linewidths=1.0, linestyles="dashed")
    ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ec=BOX, lw=1.8))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_title(title, fontsize=8.5, color=INK, loc="left")


def make(sam, rows_sel, pairs, gd, title, path, run):
    cols = ["Human box", "Grounding DINO box", f"Our head ({run}-supervised)"]
    fig, axes = plt.subplots(len(rows_sel), 3, figsize=(7.2, 2.35 * len(rows_sel)))
    for i, r in enumerate(rows_sel):
        p = pairs[r["pair_id"]]
        img = load_image(p); gt = gt_mask(p)
        H, W = gt.shape
        sam.encode(img)
        boxes = [p["bbox_xyxy"], gd[r["pair_id"]]["box_xyxy"], r["box"]]
        crop = crop_box(boxes, W, H)
        for j, (col, b) in enumerate(zip(cols, boxes)):
            m = sam.decode_box(b)[0]
            iou = mask_iou(m, gt)
            extra = ""
            if j == 2:
                extra = f", box IoU {box_iou(b, p['bbox_xyxy']):.2f}"
                if not r["present"]:
                    extra += " (abstains)"
            lab = f"{col}\n" if i == 0 else ""
            panel(axes[i, j], img, m, b, gt, crop, f"{lab}{p['category']} ({p['size']}): mask IoU {iou:.2f}{extra}")
    fig.suptitle(title, x=0.01, ha="left", fontsize=10, fontweight="bold", color=INK)
    fig.text(0.01, -0.005, "Blue fill = predicted mask from the frozen decoder; orange = input box; "
             "white dashed = human mask. COCO val2017.", fontsize=7.5, color="#52514e")
    fig.tight_layout()
    for ext in ("png", "pdf"):
        fig.savefig(path.with_suffix(f".{ext}"), dpi=200, bbox_inches="tight")
    plt.close(fig)
    print("wrote", path.with_suffix(".png"), [r["pair_id"] for r in rows_sel])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="human")
    ap.add_argument("--n", type=int, default=4)
    args = ap.parse_args()
    rows = [json.loads(line) for line in open(OUTPUTS / "eval" / f"head_{args.run}_val_per_pair.jsonl")]
    pairs = {p["pair_id"]: p for p in load_pairs("val")}
    gd = load_teacher_boxes("groundingdino", "val")
    succ, fail = pick(rows, gd, pairs, args.n)
    sam = FrozenEfficientViTSam("l0")
    out = Path(__file__).resolve().parents[1] / "figures"
    out.mkdir(exist_ok=True)
    make(sam, succ, pairs, gd, "Examples where our head localizes the object", out / "fig8_qualitative_success", args.run)
    make(sam, fail, pairs, gd, "Failure cases: small objects the head misses (decoder is fine given a good box)",
         out / "fig9_qualitative_failure", args.run)


if __name__ == "__main__":
    main()
