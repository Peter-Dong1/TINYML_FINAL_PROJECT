"""Extend the distillation pool past data/distill/pool.jsonl WITHOUT touching it (see experiments/00_data/LABEL_MORE.md).

Regenerates the exact pool order of build_distill_pool.py (same seed, original train images first,
then all other train2017 images except dev, shuffled), checks that its first len(pool.jsonl) entries
equal the existing pool.jsonl, and writes ranks [--start, --start + --size) to a NEW image list
data/distill/{--name}.jsonl, re-ranked 0..size-1 with the original pool rank kept as "pool_rank".
Any existing extension set (data/distill/pool?.jsonl with "pool_rank", e.g. poolx) must also agree
with the regenerated order, and the new set must not overlap pool, the extension sets, dev or val2017.
--size 0 takes ALL remaining images; --max-gb caps the size so the download stays under that many GB
(estimated at --avg-kb per image).
Label it with:  python experiments/00_data/scripts/distill_label.py --source sam3 --set poolx

Usage:
    python experiments/00_data/scripts/build_poolx.py --start 20000 --size 50000 [--name poolx] [--seed 0]
    python experiments/00_data/scripts/build_poolx.py --start 70000 --size 0 --max-gb 10 --name pooly   # all the rest
"""

import argparse
import json
import random
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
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
    ap.add_argument("--max-gb", type=float, default=None, help="cap the size at max_gb / avg_kb images")
    ap.add_argument("--avg-kb", type=float, default=160.0, help="average train2017 JPEG size for --max-gb")
    ap.add_argument("--zip", type=Path, default=RAW / "annotations_trainval2017.zip")
    args = ap.parse_args()
    assert args.name not in ("pool", "dev", "coco", "sam3"), "refusing to overwrite an existing set"
    out = OUT / f"{args.name}.jsonl"
    if out.exists():
        sys.exit(f"ERROR: {out} exists; delete it first if you really want to rebuild it")

    with zipfile.ZipFile(args.zip) as zf, zf.open("annotations/instances_train2017.json") as f:
        images = {im["id"]: im for im in json.load(f)["images"]}
    with zipfile.ZipFile(args.zip) as zf, zf.open("annotations/instances_val2017.json") as f:
        val_ids = {im["id"] for im in json.load(f)["images"]}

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
    # every existing extension set must sit at its pool ranks in the regenerated order
    taken = set(old)
    for ext in sorted(OUT.glob("pool?.jsonl")):
        if ext == out:
            continue
        with open(ext) as f:
            recs = [json.loads(line) for line in f]
        if not all(order[r["pool_rank"]] == r["image_id"] for r in recs):
            sys.exit(f"ERROR: {ext} does not match the regenerated order")
        lo, hi = recs[0]["pool_rank"], recs[-1]["pool_rank"]
        print(f"{ext.name}: {len(recs)} images match the regenerated order (pool ranks {lo}..{hi})")
        if args.start <= hi and args.start + (args.size or len(order)) > lo:
            sys.exit(f"ERROR: requested ranks overlap {ext.name} ({lo}..{hi})")
        taken |= {r["image_id"] for r in recs}
    size = args.size if args.size > 0 else len(order) - args.start
    if args.max_gb is not None:
        cap = int(args.max_gb * 1024 * 1024 / args.avg_kb)
        if size > cap:
            print(f"capping {size} -> {cap} images (--max-gb {args.max_gb} at {args.avg_kb} KB/image)")
            size = cap
    sel = order[args.start: args.start + size]
    if len(sel) < size:
        sys.exit(f"ERROR: only {len(sel)} images available after rank {args.start}")
    assert len(set(sel)) == len(sel), "duplicate image ids"
    assert not set(sel) & dev_ids, "overlap with dev"
    assert not set(sel) & taken, "overlap with pool / an extension set"
    assert not set(sel) & val_ids, "overlap with val2017"
    assert all(images[i]["file_name"] for i in sel)
    print(f"checked: 0 overlap with pool+extensions ({len(taken)}), dev ({len(dev_ids)}), val2017 ({len(val_ids)}); "
          f"{len(order) - args.start - len(sel)} train2017 images left after this set; "
          f"est. download {len(sel) * args.avg_kb / 1024 ** 2:.1f} GB")

    with open(out, "w") as f:
        for rank, iid in enumerate(sel):
            im = images[iid]
            f.write(json.dumps({"image_id": iid, "file_name": im["file_name"], "width": im["width"],
                                "height": im["height"], "coco_split": "train2017", "rank": rank,
                                "pool_rank": args.start + rank}) + "\n")
    print(f"wrote {out}: {len(sel)} images (pool ranks {args.start}..{args.start + len(sel) - 1})")


if __name__ == "__main__":
    main()
