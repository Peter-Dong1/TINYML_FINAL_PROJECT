"""Build the unlabeled image pool for full distillation (see experiments/archive/full_distill/README.md).

The pool is chosen from COCO train2017 *image metadata only* (id, file name, size): no annotation
is used to decide which images go in. It is ordered and nested:
  1. the images of data/pairs/train.jsonl (the 2,000 images the original heads trained on), in a
     fixed shuffled order, so pool[:2000] == the original training images;
  2. then random other train2017 images (seeded), excluding every dev image.
Val images come from val2017 and can never appear.

Separately, for the *human-label comparison arm only*, it writes the COCO annotations of the pool
images for the five categories (boxes, areas, segmentation, crowd flag). The distillation arm
never reads that file.

Outputs:
    data/distill/pool.jsonl       one image per line: image_id, file_name, width, height, coco_split, rank
    data/distill/pool_coco.jsonl  one image per line: image_id, {category: [instances]} (human arm only)
    data/distill/dev.jsonl, dev_coco.jsonl   the same for the 300 dev images (model selection; the
                                  distillation arm labels them with SAM 3 instead of using dev_coco)

Usage:
    python experiments/00_data/scripts/build_distill_pool.py --size 20000 [--seed 0]
"""

import argparse
import json
import random
import sys
import zipfile
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from tgsam.data import load_pairs  # noqa: E402
from tgsam.paths import CATEGORIES, DATA, RAW  # noqa: E402

OUT = DATA / "distill"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--size", type=int, default=20000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zip", type=Path, default=RAW / "annotations_trainval2017.zip")
    args = ap.parse_args()

    with zipfile.ZipFile(args.zip) as zf, zf.open("annotations/instances_train2017.json") as f:
        coco = json.load(f)
    images = {im["id"]: im for im in coco["images"]}

    train_ids = sorted({p["image_id"] for p in load_pairs("train")})
    dev_ids = {p["image_id"] for p in load_pairs("dev")}
    assert not set(train_ids) & dev_ids, "train/dev overlap"
    rng = random.Random(args.seed)
    rng.shuffle(train_ids)
    rest = sorted(set(images) - set(train_ids) - dev_ids)
    rng.shuffle(rest)
    order = (train_ids + rest)[: args.size]
    if len(order) < args.size:
        sys.exit(f"ERROR: only {len(order)} images available")

    OUT.mkdir(parents=True, exist_ok=True)
    dev_order = sorted(dev_ids)
    cat_name = {cid: name for name, cid in CATEGORIES.items()}
    wanted = set(order) | dev_ids
    anns = defaultdict(lambda: {c: [] for c in CATEGORIES})
    for a in coco["annotations"]:
        if a["image_id"] in wanted and a["category_id"] in cat_name:
            x, y, w, h = a["bbox"]
            anns[a["image_id"]][cat_name[a["category_id"]]].append(
                {"ann_id": a["id"], "bbox_xyxy": [x, y, x + w, y + h], "area": a["area"],
                 "iscrowd": a["iscrowd"], "segmentation": a["segmentation"]})
    for name, ids in (("pool", order), ("dev", dev_order)):
        with open(OUT / f"{name}.jsonl", "w") as f:
            for rank, iid in enumerate(ids):
                im = images[iid]
                f.write(json.dumps({"image_id": iid, "file_name": im["file_name"], "width": im["width"],
                                    "height": im["height"], "coco_split": "train2017", "rank": rank}) + "\n")
        with open(OUT / f"{name}_coco.jsonl", "w") as f:  # human-label comparison arm only
            for iid in ids:
                f.write(json.dumps({"image_id": iid, "categories": anns[iid] if iid in anns else
                                    {c: [] for c in CATEGORIES}}) + "\n")

    n_train = sum(1 for i in order if i in set(train_ids))
    pos = {c: sum(1 for i in order if anns.get(i, {}).get(c)) for c in CATEGORIES}
    print(f"pool: {len(order)} images ({n_train} from the original train split, 0 dev, 0 val)")
    print("images containing each category (COCO, for reference only):",
          {c: f"{n} ({n / len(order):.1%})" for c, n in pos.items()})


if __name__ == "__main__":
    main()
