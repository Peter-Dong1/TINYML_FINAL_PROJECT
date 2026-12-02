"""Poster Fig. 4: SAM 3 vs our ② decoder on the same val images (3 successes + 1 small-object failure).

Both rows use the same frozen EfficientViT-SAM mask decoder; only the box differs:
  top    = SAM 3's box   (the "SAM 3 -> EViT-SAM" system, 0.633 mIoU, 75.7 ms)
  bottom = ② decoder's box (run A_big_single, seed 0, 118K images, 11.7 ms)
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
ROWS = [("sam3", "SAM 3\n(teacher)\n75.7 ms", SAM3_FILL), ("ours", "② Decoder\n(ours)\n11.7 ms", ORANGE)]

plt.rcParams.update({"font.family": ["Arial", "Liberation Sans", "DejaVu Sans"]})


def pick(rows, s3, pairs):
    pos = [r for r in rows if r["label"] == 1 and "analysis" in r and s3.get(r["pair_id"], {}).get("box_xyxy")
           and (s3[r["pair_id"]]["score"] or 0) >= SAM3_THR]
    def interior(r, m=0.12):  # object away from the photo border, so the square crop shows context on all sides
        q = pairs[r["pair_id"]]; x0, y0, x1, y1 = q["bbox_xyxy"]; W, H = q["width"], q["height"]
        return x0 > m * W and y0 > m * H and x1 < (1 - m) * W and y1 < (1 - m) * H
    pos = [r for r in pos if interior(r)]
    used, out = set(), []
    for cat in ["cup", "bottle", "bowl"]:
        c = [r for r in pos if r["category"] == cat and r["size"] == "medium" and r["present"]
             and 0.8 < r["e2e_iou"] < 0.95 and r["analysis"]["sam3_box"] > 0.8]
        c.sort(key=lambda r: -min(r["e2e_iou"], r["analysis"]["sam3_box"]))
        for r in c:
            img = r["pair_id"].split("-")[1]
            if img not in used:
                used.add(img); out.append(r); break
    for cat in ["fork", "spoon"]:  # failure: small object SAM 3 finds and we miss
        c = [r for r in pos if r["category"] == cat and r["size"] == "small" and r["e2e_iou"] < 0.1
             and r["analysis"]["sam3_box"] > 0.7 and r["pair_id"].split("-")[1] not in used]
        c.sort(key=lambda r: -r["analysis"]["sam3_box"])
        if c:
            out.append(c[0]); break
    return out


def crop_box(boxes, W, H, pad=1.6, min_side=220):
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
    if box is not None:
        ax.add_patch(Rectangle((box[0], box[1]), box[2] - box[0], box[3] - box[1], fill=False, ec=color, lw=2.5))
    ax.set_xlim(x0, x1); ax.set_ylim(y1, y0)
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_visible(False)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-pair", default=str(OUTPUTS / "eval" / "ft_A_big_single_val_per_pair.jsonl"))
    ap.add_argument("--ids", default="", help="comma-separated pair_ids to use instead of automatic picks")
    args = ap.parse_args()
    torch.set_num_threads(4)

    rows = {(r := json.loads(line))["pair_id"]: r for line in open(args.per_pair)}
    pairs = {p["pair_id"]: p for p in load_pairs("val")}
    s3 = load_teacher_boxes("sam3", "val")
    sel = [rows[i] for i in args.ids.split(",")] if args.ids else pick(list(rows.values()), s3, pairs)
    print("picked:", [r["pair_id"] for r in sel])

    sam = FrozenEfficientViTSam("l0", device="cuda" if torch.cuda.is_available() else "cpu")
    fig, axes = plt.subplots(2, len(sel), figsize=(3.6 * len(sel) + 1.9, 7.9),
                             gridspec_kw=dict(wspace=0.04, hspace=0.16, left=0.12, right=0.995, top=0.9, bottom=0.03))
    for j, r in enumerate(sel):
        p = pairs[r["pair_id"]]
        img, gt = load_image(p), gt_mask(p)
        H, W = gt.shape
        sam.encode(img)
        ours_box = r["box"] if r["present"] else None
        boxes = {"sam3": s3[r["pair_id"]]["box_xyxy"], "ours": ours_box}
        crop = tuple(int(round(v)) for v in crop_box([p["bbox_xyxy"], boxes["sam3"], ours_box], W, H))
        fail = r["e2e_iou"] < 0.1
        axes[0, j].set_title(f"“{p['category']}”" + ("  (small: failure)" if fail else ""), fontsize=17,
                             color=INK, loc="left", pad=6)
        for i, (key, _, color) in enumerate(ROWS):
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
    for i, (key, name, color) in enumerate(ROWS):
        axes[i, 0].text(-0.05, 0.5, name, transform=axes[i, 0].transAxes, ha="right", va="center", fontsize=16,
                        color=DARK if key == "sam3" else color, fontweight="bold")
    out = REPO / "poster" / "figures" / "fig4_example_masks"
    for ext in ("png", "pdf"):
        fig.savefig(out.with_suffix(f".{ext}"), dpi=250)
    plt.close(fig)
    print("wrote", out.with_suffix(".png").relative_to(REPO))


if __name__ == "__main__":
    main()
