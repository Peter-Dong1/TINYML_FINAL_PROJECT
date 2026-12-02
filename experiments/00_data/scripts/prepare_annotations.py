"""Filter COCO 2017 instance annotations down to the five tabletop categories.

Reads instances_{train,val}2017.json directly out of annotations_trainval2017.zip
(no extraction to disk) and writes small COCO-format files:

    data/annotations/tabletop_train2017.json
    data/annotations/tabletop_val2017.json

Each keeps every image that contains any of the five categories or a dining
table, and every annotation (crowd included) of the five categories.

Usage:
    python experiments/00_data/scripts/prepare_annotations.py [--zip data/raw/annotations_trainval2017.zip]
"""

import argparse
import json
import sys
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from tgsam.paths import ANNOTATIONS, CATEGORIES, DINING_TABLE_ID, RAW  # noqa: E402


def filter_split(zf: zipfile.ZipFile, split: str) -> dict:
    with zf.open(f"annotations/instances_{split}.json") as f:
        coco = json.load(f)

    target_ids = set(CATEGORIES.values())
    pool_ids = target_ids | {DINING_TABLE_ID}

    names = {c["id"]: c["name"] for c in coco["categories"]}
    for name, cid in CATEGORIES.items():
        assert names[cid] == name, f"COCO id {cid} is {names[cid]!r}, expected {name!r}"

    pool_images = {a["image_id"] for a in coco["annotations"] if a["category_id"] in pool_ids}
    images = [im for im in coco["images"] if im["id"] in pool_images]
    anns = [a for a in coco["annotations"] if a["category_id"] in target_ids]
    cats = [c for c in coco["categories"] if c["id"] in target_ids]

    # Record which pool images contain a dining table (context only, no boxes kept).
    table_imgs = {a["image_id"] for a in coco["annotations"] if a["category_id"] == DINING_TABLE_ID}
    for im in images:
        im["has_dining_table"] = im["id"] in table_imgs

    print(f"{split}: {len(images)} pool images, {len(anns)} target annotations")
    return {"info": coco.get("info", {}), "licenses": coco.get("licenses", []),
            "images": images, "annotations": anns, "categories": cats}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--zip", type=Path, default=RAW / "annotations_trainval2017.zip")
    args = ap.parse_args()

    ANNOTATIONS.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(args.zip) as zf:
        for split in ("train2017", "val2017"):
            out = ANNOTATIONS / f"tabletop_{split}.json"
            with open(out, "w") as f:
                json.dump(filter_split(zf, split), f)
            print(f"  wrote {out} ({out.stat().st_size / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
