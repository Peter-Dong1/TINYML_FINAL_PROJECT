"""Poster Fig. 4: human box vs Grounding DINO vs our Large head (B) on the same val images.

Both rows use the same frozen EfficientViT-SAM mask decoder; only the box differs:
  top    = SAM 3's box   (the "SAM 3 -> EViT-SAM" system, 0.633 mIoU, 75.7 ms)
  bottom = Large head's box (B; experiments/02_detr_decoder run A_big_single, seed 0, 118K images, 11.7 ms)
Boxes come from cached files, so no detector is re-run:
  data/teacher_boxes/sam3_val.jsonl and outputs/eval/ft_A_big_single_val_per_pair.jsonl (evaluate_ft.py).

    python poster/make_fig4_examples.py [--per-pair PATH] [--ids val-..-cup,...]
"""

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import tgsam  # noqa: E402,F401

import matplotlib  # noqa: E402

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from matplotlib.patches import Rectangle  # noqa: E402

from tgsam.data import box_iou, gt_mask, load_image, load_pairs, load_teacher_boxes, mask_iou  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.paths import OUTPUTS  # noqa: E402

SAM3_THR = 0.44  # SAM 3 presence threshold used in every eval
ORANGE, DARK, WHITE, INK, INK2 = "#f47230", "#4a4a4a", "#ffffff", "#191919", "#555555"
SAM3_FILL = "#5b6ee1"  # gray is invisible on photos; label text stays DARK
GDINO_THR = 0.33  # Grounding DINO presence threshold (01_grounding_head/results/eval_teacher_groundingdino_val.json)
ROW_DEFS = {
    "human": ("Human box\n(upper bound)", "#2f9e5f"),
    "gdino": ("Grounding\nDINO\n58.2 ms", "#5b6ee1"),
    "sam3": ("SAM 3\n(teacher)\n75.7 ms", "#8e5bd6"),
    "ours": ("Large head\n(ours)\n11.7 ms", ORANGE),
}

plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"]})


QUANTILES = [0.85, 0.65, 0.50]  # columns 1-3: decoder IoU at these percentiles of all val positives


def pick(rows, s3, pairs, seed=0):
    """Representative, not best-case: columns 1-3 sit at fixed percentiles of the decoder's per-object
    mask IoU over all 793 val positives; column 4 is a random typical miss (the most common miss type:
    small object, decoder says "not present"). Only filters: distinct categories / images, and the object
    not touching the photo border (so the crop has context). SAM 3's result is NOT used for picking."""
    import random
    def interior(r, m=0.05):
        q = pairs[r["pair_id"]]; x0, y0, x1, y1 = q["bbox_xyxy"]; W, H = q["width"], q["height"]
        return x0 > m * W and y0 > m * H and x1 < (1 - m) * W and y1 < (1 - m) * H
    allpos = [r for r in rows if r["label"] == 1]
    vals = sorted(r["e2e_iou"] for r in allpos)
    pos = [r for r in allpos if interior(r)]
    used_cat, used_img, out = set(), set(), []
    for q in QUANTILES:
        target = vals[int(q * (len(vals) - 1))]
        c = [r for r in pos if r["category"] not in used_cat and r["pair_id"].split("-")[1] not in used_img]
        r = min(c, key=lambda r: (abs(r["e2e_iou"] - target), r["pair_id"]))
        r["_tag"] = f"{round(q * 100)}th percentile" if q != 0.5 else "median"
        used_cat.add(r["category"]); used_img.add(r["pair_id"].split("-")[1]); out.append(r)
    miss = [r for r in pos if not r["present"] and r["size"] == "small" and r["category"] not in used_cat
            and r["pair_id"].split("-")[1] not in used_img]
    r = random.Random(seed).choice(sorted(miss, key=lambda r: r["pair_id"]))
    r["_tag"] = f"typical miss ({sum(v == 0 for v in vals) / len(vals):.0%} of all objects score 0)"
    out.append(r)
    return out


def crop_box(boxes, W, H, pad=1.1, min_side=200):
    b = np.array([x for x in boxes if x is not None])
    x0, y0, x1, y1 = b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()
    side = max(max(x1 - x0, y1 - y0) * (1 + pad), min_side)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    side = min(side, W, H)  # keep the crop square: shift it inside the image instead of clipping
    x0 = float(np.clip(cx - side / 2, 0, W - side)); y0 = float(np.clip(cy - side / 2, 0, H - side))
    x1, y1 = x0 + side, y0 + side
    return int(x0), int(y0), int(x1), int(y1)


def panel(ax, img, mask, box, gt, crop, color):
    x0, y0, x1, y1 = (int(round(v)) for v in crop)
    ov = img.astype(float) / 255
    if mask is not None:
        m = mask.astype(bool)
        rgb = np.array([int(color[i:i + 2], 16) for i in (1, 3, 5)]) / 255
        ov[m] = 0.45 * ov[m] + 0.55 * rgb
    ax.imshow(ov[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
    xs, ys = np.arange(x0, x1), np.arange(y0, y1)
    ax.contour(xs + 0.5, ys + 0.5, gt[y0:y1, x0:x1].astype(float), levels=[0.5], colors=WHITE, linewidths=1.6,
               linestyles="dashed")
    if mask is not None:
        ax.contour(xs + 0.5, ys + 0.5, mask[y0:y1, x0:x1].astype(float), levels=[0.5], colors=[color], linewidths=2.2)
    if box is not None:
        ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ec=color, lw=1.6, ls=(0, (4, 2)), alpha=0.9))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-pair", default=str(OUTPUTS / "eval" / "ft_A_big_single_val_per_pair.jsonl"))
    ap.add_argument("--ids", default="", help="comma-separated pair_ids to use instead of automatic picks")
    ap.add_argument("--rows", default="human,gdino,ours", help="any of human,gdino,sam3,ours")
    ap.add_argument("--out", default="fig4_example_masks")
    args = ap.parse_args()
    row_keys = args.rows.split(",")
    torch.set_num_threads(4)

    rows = {(r := json.loads(line))["pair_id"]: r for line in open(args.per_pair)}
    pairs = {p["pair_id"]: p for p in load_pairs("val")}
    s3 = load_teacher_boxes("sam3", "val")
    gd = load_teacher_boxes("groundingdino", "val")
    sel = [rows[i] for i in args.ids.split(",")] if args.ids else pick(list(rows.values()), s3, pairs)
    print("picked:", [r["pair_id"] for r in sel])

    sam = FrozenEfficientViTSam("l0", device="cuda" if torch.cuda.is_available() else "cpu")
    FH = 3.75 * len(row_keys) + 1.1
    fig, axes = plt.subplots(len(row_keys), len(sel), figsize=(3.6 * len(sel) + 1.9, FH),
                             gridspec_kw=dict(wspace=0.05, hspace=0.07, left=0.135, right=0.995, top=1 - 0.75 / FH, bottom=1.0 / FH))
    for j, r in enumerate(sel):
        p = pairs[r["pair_id"]]
        img, gt = load_image(p), gt_mask(p)
        H, W = gt.shape
        sam.encode(img)
        ours_box = r["box"] if r["present"] else None
        def thr(src, th):
            d = src[r["pair_id"]]
            return d["box_xyxy"] if (d["score"] or 0) >= th else None
        boxes = {"human": p["bbox_xyxy"], "gdino": thr(gd, GDINO_THR), "sam3": thr(s3, SAM3_THR), "ours": ours_box}
        crop = tuple(int(round(v)) for v in crop_box([boxes[k] for k in row_keys] + [p["bbox_xyxy"]], W, H))
        axes[0, j].set_title(f"“{p['category']}”", fontsize=19, color=INK, loc="left", pad=30, fontweight="bold")
        axes[0, j].text(0.0, 1.015, r.get("_tag", ""), transform=axes[0, j].transAxes, ha="left", va="bottom",
                        fontsize=13.5, color=INK2, style="italic")
        for i, key in enumerate(row_keys):
            color = ROW_DEFS[key][1]
            b = boxes[key]
            m = sam.decode_box(b)[0] if b is not None else None
            iou = mask_iou(m, gt) if m is not None else 0.0
            panel(axes[i, j], img, m, b, gt, crop, color)
            note = f"IoU {iou:.2f}" if b is not None else "says “not present”"
            axes[i, j].text(0.03, 0.04, note, transform=axes[i, j].transAxes, fontsize=14, color=WHITE,
                            fontweight="bold", va="bottom",
                            bbox=dict(boxstyle="round,pad=0.25", fc=color, ec="none", alpha=0.9))
            print(f"  {r['pair_id']:28s} {key:5s} mask IoU {iou:.3f}"
                  + (f"  box IoU {box_iou(b, p['bbox_xyxy']):.2f}" if b is not None else "  (abstains)"))
    for i, key in enumerate(row_keys):
        name, color = ROW_DEFS[key]
        axes[i, 0].text(-0.05, 0.5, name, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=16,
                        color=color if key == "ours" else DARK, fontweight="bold")
    fig.text(0.135, 0.5 / FH, "Fill + outline = predicted mask   ·   dashed box = model's box   ·   white dashes = human mask",
             fontsize=13.5, color=INK2, va="bottom")
    fig.text(0.135, 0.12 / FH, "Not cherry-picked: columns sit at fixed percentiles of the Large head's mask IoU over all 793 "
             "val objects; the last is a random typical miss.", fontsize=13.5, color=INK2, va="bottom")
    out = REPO / "poster" / "figures" / args.out
    # The poster (v9) uses a crop of this image without the row labels and footer:
    # run `python poster/make_figures.py` afterwards to write fig4_example_masks_grid.png.
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=250)
    plt.close(fig)
    print("wrote", out.with_suffix(".png").relative_to(REPO))


if __name__ == "__main__":
    main()
