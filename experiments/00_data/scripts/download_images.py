"""Download only the COCO images referenced by data/pairs/*.jsonl.

Images go to data/images/{train2017,val2017}/. Already-downloaded files are skipped,
so the script is safe to re-run.

Usage:
    python experiments/00_data/scripts/download_images.py [--splits train dev val] [--workers 16]
    python experiments/00_data/scripts/download_images.py --splits --distill-pool 20000   # first N images of data/distill/pool.jsonl
    python experiments/00_data/scripts/download_images.py --splits --distill-pool 50000 --distill-set poolx
"""

import argparse
import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "src"))
from tgsam.paths import DATA, PAIRS, image_path  # noqa: E402

BASE_URL = "http://images.cocodataset.org"


def fetch(coco_split: str, file_name: str, retries: int = 3) -> str | None:
    dst = image_path(file_name, coco_split)
    if dst.exists() and dst.stat().st_size > 0:
        return None
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(".part")
    for attempt in range(retries):
        try:
            urllib.request.urlretrieve(f"{BASE_URL}/{coco_split}/{file_name}", tmp)
            tmp.rename(dst)
            return None
        except Exception as e:  # noqa: BLE001
            err = f"{file_name}: {e}"
            time.sleep(1 + attempt)
    tmp.unlink(missing_ok=True)
    return err


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", nargs="*", default=["train", "dev", "val"])
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--distill-pool", type=int, default=0, help="also fetch the first N pool images")
    ap.add_argument("--distill-set", default="pool", help="image list for --distill-pool (pool, poolx or pooly)")
    args = ap.parse_args()

    todo = set()
    if args.distill_pool:
        with open(DATA / "distill" / f"{args.distill_set}.jsonl") as f:
            for _, line in zip(range(args.distill_pool), f):
                p = json.loads(line)
                todo.add((p["coco_split"], p["file_name"]))
    for split in args.splits:
        for line in open(PAIRS / f"{split}.jsonl"):
            p = json.loads(line)
            todo.add((p["coco_split"], p["file_name"]))

    errors = []
    with ThreadPoolExecutor(args.workers) as ex:
        futs = [ex.submit(fetch, s, f) for s, f in sorted(todo)]
        for fut in tqdm(as_completed(futs), total=len(futs), desc="images"):
            if (err := fut.result()) is not None:
                errors.append(err)
    print(f"{len(todo) - len(errors)}/{len(todo)} images present; {len(errors)} failed")
    for e in errors[:20]:
        print("  ", e)
    sys.exit(1 if errors else 0)


if __name__ == "__main__":
    main()
