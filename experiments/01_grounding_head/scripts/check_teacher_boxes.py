"""Validate cached teacher boxes; exit non-zero on any problem. CPU only, seconds.

Checks, per split: the file exists and is non-empty, every line parses, no duplicate pair_ids,
boxes are finite xyxy and scores in [0, 1], and the file covers the split (one record per pair).
With --allow-partial (used for smoke tests / in-progress caches) only the records present are
checked, but there must be at least --min-records of them.

Also prints a quick quality summary for positives (top-1 box IoU vs the human box, null rate)
and, with --reference, compares to another cache of the same teacher (e.g. the colab-sam3 dev
file) on the pair_ids both contain.

Usage:
    python experiments/01_grounding_head/scripts/check_teacher_boxes.py --teacher sam3 --splits dev val train
    python experiments/01_grounding_head/scripts/check_teacher_boxes.py --teacher sam3 --splits dev --dir outputs/smoke/bf16 \
        --allow-partial --min-records 3 --reference outputs/reference/colab_sam3_dev.jsonl
"""

import argparse
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from tgsam.data import box_iou, load_pairs, read_teacher_file, teacher_boxes_path  # noqa: E402
from tgsam.paths import TEACHER_BOXES  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--splits", nargs="+", default=["dev", "val", "train"])
    ap.add_argument("--dir", type=Path, default=TEACHER_BOXES)
    ap.add_argument("--allow-partial", action="store_true")
    ap.add_argument("--min-records", type=int, default=1)
    ap.add_argument("--reference", type=Path, default=None, help="another jsonl of the same teacher to compare with")
    args = ap.parse_args()

    ok = True
    for split in args.splits:
        path = teacher_boxes_path(args.teacher, split, root=args.dir)
        if not path.exists() or path.stat().st_size == 0:
            print(f"FAIL {split}: {path} {'missing' if not path.exists() else 'is EMPTY (0 bytes)'}")
            ok = False
            continue
        recs, problems = read_teacher_file(path)
        pairs = {p["pair_id"]: p for p in load_pairs(split)}
        extra = recs.keys() - pairs.keys()
        missing = pairs.keys() - recs.keys()
        if extra:
            problems.append(f"{len(extra)} pair_ids not in {split} (e.g. {sorted(extra)[:2]})")
        if not args.allow_partial and missing:
            problems.append(f"{len(missing)} of {len(pairs)} pairs missing")
        if len(recs) < args.min_records:
            problems.append(f"only {len(recs)} records (< {args.min_records})")

        pos = [(pairs[k], r) for k, r in recs.items() if k in pairs and pairs[k]["label"] == 1]
        neg = [r for k, r in recs.items() if k in pairs and pairs[k]["label"] == 0]
        ious = [box_iou(r["box_xyxy"], p["bbox_xyxy"]) if r["box_xyxy"] else 0.0 for p, r in pos]
        nulls = sum(r["box_xyxy"] is None for r in recs.values())
        msg = (f"{split}: {len(recs)}/{len(pairs)} records, {len(pos)} pos / {len(neg)} neg, null boxes {nulls}")
        if ious:
            msg += f", pos top-1 box mIoU vs human {np.mean(ious):.3f}"
        if pos:
            msg += f", pos mean score {np.mean([r['score'] or 0 for _, r in pos]):.3f}"
        if neg:
            msg += f", neg mean score {np.mean([r['score'] or 0 for r in neg]):.3f}"
        print(("FAIL " if problems else "OK   ") + msg)
        for pr in problems[:10]:
            print("     -", pr)
        ok &= not problems

        if args.reference:
            ref, ref_problems = read_teacher_file(args.reference)
            common = sorted(recs.keys() & ref.keys())
            if not common:
                print(f"     reference {args.reference}: no pair_ids in common")
            for k in common:
                a, b = recs[k], ref[k]
                iou = box_iou(a["box_xyxy"], b["box_xyxy"]) if a["box_xyxy"] and b["box_xyxy"] else float("nan")
                print(f"     vs reference {k:24s} box IoU {iou:.3f}  score {a['score']:.4f} vs {b['score']:.4f}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
