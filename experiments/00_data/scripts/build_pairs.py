"""Build (image, category) pairs and train/dev/val splits.

Definitions (from the proposal):
  * positive pair: the image has exactly one non-crowd instance of the category
    and no crowd annotation of it.
  * negative pair: the image has no annotation (crowd or not) of the category.
  * every other (image, category) combination (2+ instances, or crowd) is excluded.

Splits:
  * train / dev: disjoint images from COCO train2017. Images are chosen round-robin
    over the five categories so rare ones (fork, spoon) are not drowned out.
  * val: all eligible pairs from COCO val2017 (the human-annotated test set).
Negatives are sampled per category to `--neg-ratio` x that category's positives,
drawn from the same selected images (tabletop scenes, so negatives are hard).

Outputs data/pairs/{train,dev,val}.jsonl and data/pairs/stats.json.

Usage:
    python experiments/00_data/scripts/build_pairs.py [--n-train-images 2000 --n-dev-images 300 --seed 0]
"""

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from tgsam.paths import ANNOTATIONS, CATEGORIES, PAIRS  # noqa: E402

ID2NAME = {v: k for k, v in CATEGORIES.items()}
SMALL_AREA, MEDIUM_AREA = 32 ** 2, 96 ** 2  # COCO size thresholds on mask area


def size_bucket(area: float) -> str:
    if area < SMALL_AREA:
        return "small"
    return "medium" if area < MEDIUM_AREA else "large"


def index_coco(path: Path):
    coco = json.loads(path.read_text())
    images = {im["id"]: im for im in coco["images"]}
    by_img_cat = defaultdict(list)  # (image_id, cat_id) -> [ann]
    for a in coco["annotations"]:
        by_img_cat[(a["image_id"], a["category_id"])].append(a)
    return images, by_img_cat


def pair_status(anns):
    """Return ('pos', ann) | ('neg', None) | ('skip', None) for one image+category."""
    if not anns:
        return "neg", None
    if len(anns) == 1 and not anns[0]["iscrowd"]:
        return "pos", anns[0]
    return "skip", None


def make_pair(split, coco_split, im, cat_id, ann):
    rec = {
        "pair_id": f"{split}-{im['id']}-{ID2NAME[cat_id]}",
        "split": split,
        "coco_split": coco_split,
        "image_id": im["id"],
        "file_name": im["file_name"],
        "width": im["width"],
        "height": im["height"],
        "category": ID2NAME[cat_id],
        "category_id": cat_id,
        "label": int(ann is not None),
    }
    if ann is not None:
        x, y, w, h = ann["bbox"]
        rec.update({
            "ann_id": ann["id"],
            "bbox_xywh": [x, y, w, h],
            "bbox_xyxy": [x, y, x + w, y + h],
            "area": ann["area"],
            "size": size_bucket(ann["area"]),
        })
    return rec


def pairs_for_images(split, coco_split, image_ids, images, by_img_cat, neg_ratio, rng):
    pos, neg = defaultdict(list), defaultdict(list)
    for iid in image_ids:
        for cid in CATEGORIES.values():
            status, ann = pair_status(by_img_cat.get((iid, cid), []))
            if status == "pos":
                pos[cid].append(make_pair(split, coco_split, images[iid], cid, ann))
            elif status == "neg":
                neg[cid].append(make_pair(split, coco_split, images[iid], cid, None))
    out = []
    for cid in CATEGORIES.values():
        n_neg = min(len(neg[cid]), round(neg_ratio * len(pos[cid])))
        out += pos[cid] + rng.sample(neg[cid], n_neg)
    rng.shuffle(out)
    return out


def select_train_images(images, by_img_cat, n_total, rng):
    """Round-robin over categories, taking images that hold a positive for that category."""
    per_cat = defaultdict(list)
    for iid in images:
        for cid in CATEGORIES.values():
            if pair_status(by_img_cat.get((iid, cid), []))[0] == "pos":
                per_cat[cid].append(iid)
    for cid in per_cat:
        per_cat[cid].sort()
        rng.shuffle(per_cat[cid])
    chosen, seen = [], set()
    cursors = {cid: 0 for cid in per_cat}
    while len(chosen) < n_total and any(cursors[c] < len(per_cat[c]) for c in per_cat):
        for cid in sorted(per_cat):
            lst = per_cat[cid]
            while cursors[cid] < len(lst) and lst[cursors[cid]] in seen:
                cursors[cid] += 1
            if cursors[cid] < len(lst) and len(chosen) < n_total:
                iid = lst[cursors[cid]]
                chosen.append(iid)
                seen.add(iid)
                cursors[cid] += 1
    return chosen


def summarize(pairs):
    s = {"n_pairs": len(pairs), "n_images": len({p["image_id"] for p in pairs})}
    s["positives"] = dict(Counter(p["category"] for p in pairs if p["label"]))
    s["negatives"] = dict(Counter(p["category"] for p in pairs if not p["label"]))
    s["positive_sizes"] = dict(Counter(p["size"] for p in pairs if p["label"]))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-train-images", type=int, default=2000)
    ap.add_argument("--n-dev-images", type=int, default=300)
    ap.add_argument("--neg-ratio", type=float, default=1.0)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    rng = random.Random(args.seed)

    tr_images, tr_idx = index_coco(ANNOTATIONS / "tabletop_train2017.json")
    va_images, va_idx = index_coco(ANNOTATIONS / "tabletop_val2017.json")

    chosen = select_train_images(tr_images, tr_idx, args.n_train_images + args.n_dev_images, rng)
    rng.shuffle(chosen)
    dev_ids, train_ids = chosen[: args.n_dev_images], chosen[args.n_dev_images:]

    splits = {
        "train": pairs_for_images("train", "train2017", train_ids, tr_images, tr_idx, args.neg_ratio, rng),
        "dev": pairs_for_images("dev", "train2017", dev_ids, tr_images, tr_idx, args.neg_ratio, rng),
        "val": pairs_for_images("val", "val2017", sorted(va_images), va_images, va_idx, args.neg_ratio, rng),
    }
    assert not set(train_ids) & set(dev_ids)

    PAIRS.mkdir(parents=True, exist_ok=True)
    stats = {"args": vars(args)}
    for name, pairs in splits.items():
        with open(PAIRS / f"{name}.jsonl", "w") as f:
            for p in pairs:
                f.write(json.dumps(p) + "\n")
        stats[name] = summarize(pairs)
    (PAIRS / "stats.json").write_text(json.dumps(stats, indent=2))
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
