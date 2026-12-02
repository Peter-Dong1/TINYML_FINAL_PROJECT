"""How reliable is a teacher as a label source? (proposal §4.1, "before training").

On a split with human labels (default: dev), using data/teacher_boxes/{teacher}_{split}.jsonl:
  * box IoU of the teacher's top box vs the human box, by object size
  * presence precision / recall / F1 of "score >= threshold" over positives + negatives
  * the confidence threshold maximising presence F1 -> `chosen_threshold`, which
    train_head.py --teacher-thr auto uses
  * at that threshold: fraction of positives skipped (no confident box), small vs larger
  * if the teacher stored its own masks' IoU (SAM 3): teacher mask mIoU

Writes results/teacher_{teacher}_{split}.json.

Usage:
    python experiments/01_grounding_head/scripts/teacher_reliability.py --teacher sam3 [--split dev]
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
from tgsam.data import box_iou, load_pairs, load_teacher_boxes  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def presence_stats(scores, labels, thr):
    pred = scores >= thr
    tp = int((pred & (labels == 1)).sum()); fp = int((pred & (labels == 0)).sum())
    fn = int((~pred & (labels == 1)).sum())
    prec = tp / max(1, tp + fp); rec = tp / max(1, tp + fn)
    return {"threshold": round(float(thr), 3), "precision": round(prec, 4), "recall": round(rec, 4),
            "f1": round(2 * prec * rec / max(1e-9, prec + rec), 4)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True)
    ap.add_argument("--split", default="dev")
    args = ap.parse_args()

    cache = load_teacher_boxes(args.teacher, args.split)
    pairs = [p for p in load_pairs(args.split) if p["pair_id"] in cache]
    if not pairs:
        sys.exit(f"no cached {args.teacher} predictions for {args.split}")

    scores = np.array([cache[p["pair_id"]]["score"] or 0.0 for p in pairs])
    labels = np.array([p["label"] for p in pairs])
    grid = np.round(np.linspace(0.05, 0.95, 91), 3)
    sweep = [presence_stats(scores, labels, t) for t in grid]
    chosen = max(sweep, key=lambda s: s["f1"])
    thr = chosen["threshold"]

    pos = [p for p in pairs if p["label"] == 1]
    rows = []
    for p in pos:
        r = cache[p["pair_id"]]
        iou = box_iou(r["box_xyxy"], p["bbox_xyxy"]) if r["box_xyxy"] else 0.0
        rows.append({"size": p["size"], "iou": iou, "kept": (r["score"] or 0) >= thr, "mask_iou": r.get("mask_iou_gt")})

    def group(sel):
        g = [r for r in rows if sel(r)]
        if not g:
            return None
        ious = np.array([r["iou"] for r in g])
        out = {"n": len(g), "box_mIoU_top1": round(float(ious.mean()), 4),
               "recall@0.5_top1": round(float((ious >= 0.5).mean()), 4),
               "skipped_frac": round(float(np.mean([not r["kept"] for r in g])), 4),
               "box_mIoU_kept": round(float(np.mean([r["iou"] for r in g if r["kept"]] or [0])), 4)}
        m = [r["mask_iou"] for r in g if r["mask_iou"] is not None]
        if m:
            out["teacher_mask_mIoU"] = round(float(np.mean(m)), 4)
        return out

    summary = {
        "teacher": args.teacher, "split": args.split, "n_pairs": len(pairs), "n_positives": len(pos),
        "chosen_threshold": thr, "presence_at_chosen": chosen,
        "presence_at_0.5": presence_stats(scores, labels, 0.5),
        "positives_all": group(lambda r: True),
        "positives_small": group(lambda r: r["size"] == "small"),
        "positives_medium_large": group(lambda r: r["size"] != "small"),
        "threshold_sweep": sweep[::5],
    }
    RESULTS.mkdir(exist_ok=True)
    out = RESULTS / f"teacher_{args.teacher}_{args.split}.json"
    out.write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k != "threshold_sweep"}, indent=2))


if __name__ == "__main__":
    main()
