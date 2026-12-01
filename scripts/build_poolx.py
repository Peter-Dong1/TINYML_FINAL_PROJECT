"""Extend the distillation pool past data/distill/pool.jsonl WITHOUT touching it (see LABEL_MORE.md).

Regenerates the exact pool order of build_distill_pool.py (same seed, original train images first,
then all other train2017 images except dev, shuffled), checks that its first len(pool.jsonl) entries
equal the existing pool.jsonl, and writes ranks [--start, --start + --size) to a NEW image list
data/distill/{--name}.jsonl, re-ranked 0..size-1 with the original pool rank kept as "pool_rank".
Label it with:  python scripts/distill_label.py --source sam3 --set poolx

Usage:
    python scripts/build_poolx.py --start 20000 --size 50000 [--name poolx] [--seed 0]
"""

import argparse
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from tgsam.data import load_pairs  # noqa: E402
from tgsam.paths import DATA, RAW  # noqa: E402

OUT = DATA / "distill"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--start", type=int, default=20000)
    ap.add_argument("--size", type=int, default=50000)
    ap.add_argument("--name", default="poolx")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--zip", type=Path, default=RAW / "annotations_trainval2017.zip")
    args = ap.parse_args()
    assert args.name not in ("pool", "dev"), "refusing to overwrite an existing set"
    out = OUT / f"{args.name}.jsonl"
    if out.exists():
        sys.exit(f"ERROR: {out} exists; delete it first if you really want to rebuild it")

    with zipfile.ZipFile(args.zip) as zf, zf.open("annotations/instances_train2017.json") as f:
        images = {im["id"]: im for im in json.load(f)["images"]}

    # --- identical to build_distill_pool.py ---
    train_ids = sorted({p["image_id"] for p in load_pairs("train")})
    dev_ids = {p["image_id"] for p in load_pairs("dev")}
    assert not set(train_ids) & dev_ids, "train/dev overlap"
    rng = random.Random(args.seed)
    rng.shuffle(train_ids)
    rest = sorted(set(images) - set(train_ids) - dev_ids)
    rng.shuffle(rest)
    order = train_ids + rest
    # ------------------------------------------

    with open(OUT / "pool.jsonl") as f:
        old = [json.loads(line)["image_id"] for line in f]
    if order[: len(old)] != old:
        sys.exit("ERROR: regenerated order does not reproduce data/distill/pool.jsonl")
    print(f"regenerated order reproduces pool.jsonl ({len(old)} images); {len(order)} candidates total")
    if args.start < len(old):
        sys.exit(f"ERROR: --start {args.start} overlaps the existing pool ({len(old)} images)")
    sel = order[args.start: args.start + args.size]
    if len(sel) < args.size:
        sys.exit(f"ERROR: only {len(sel)} images available after rank {args.start}")
    assert not set(sel) & dev_ids and not set(sel) & set(old)

    with open(out, "w") as f:
        for rank, iid in enumerate(sel):
            im = images[iid]
            f.write(json.dumps({"image_id": iid, "file_name": im["file_name"], "width": im["width"],
                                "height": im["height"], "coco_split": "train2017", "rank": rank,
                                "pool_rank": args.start + rank}) + "\n")
    print(f"wrote {out}: {len(sel)} images (pool ranks {args.start}..{args.start + len(sel) - 1})")


if __name__ == "__main__":
    main()
