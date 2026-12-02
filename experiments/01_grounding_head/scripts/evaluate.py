"""Evaluate a text-prompted system on val2017 pairs against human annotations (proposal §4).

Systems (--system):
  head:<run>          our grounding head (outputs/runs/<run>/head.pt) on frozen EfficientViT-SAM
  teacher:<name>      cached teacher box (data/teacher_boxes/<name>_<split>.jsonl) -> frozen
                      EfficientViT-SAM decoder; presence = score >= threshold chosen on dev.
                      teacher:groundingdino == the "Grounding DINO + EfficientViT-SAM" baseline.
                      For teacher:sam3 the teacher's *own* masks are also scored ("native").

Metrics (positives and negatives of the split):
  end-to-end mask IoU   positives; 0 if the system abstains (the headline number)
  conditional mask IoU  positives; mask from the predicted box regardless of presence
  box IoU / box acc@0.5 positives, predicted box vs human box
  presence P/R/F1       positives + negatives, "present" is the positive class
all overall, by size (small / medium / large, and small vs medium+large) and by category.

Localization-vs-segmentation analysis (proposal eq. 3), --analysis: on positives also decode the
human box and every available teacher box with the same frozen decoder and report mask IoU.

Writes results/eval_<system>_<split>.json and outputs/eval/<system>_<split>_per_pair.jsonl.

Usage:
    python experiments/01_grounding_head/scripts/evaluate.py --system head:human --analysis
    python experiments/01_grounding_head/scripts/evaluate.py --system teacher:groundingdino
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from tgsam.data import box_iou, gt_mask, load_image, load_pairs, load_teacher_boxes, mask_iou  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.features import load_text_embeddings  # noqa: E402
from tgsam.head import GroundingHead, count_params, valid_grid  # noqa: E402
from tgsam.paths import DATA, OUTPUTS, TEACHER_BOXES  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def teacher_thr(name):
    """Dev-chosen threshold. No silent 0.5 fallback: that would score val at a threshold never
    chosen on dev (the colab-sam3 eval did exactly that). Use --presence-thr to override."""
    f = RESULTS / f"teacher_{name}_dev.json"
    if not f.exists():
        sys.exit(f"ERROR: {f} missing — run experiments/01_grounding_head/scripts/teacher_reliability.py --teacher {name} first "
                 f"(or pass --presence-thr explicitly)")
    return json.loads(f.read_text())["chosen_threshold"]


def summarize(rows):
    pos = [r for r in rows if r["label"] == 1]

    def pos_stats(g):
        if not g:
            return None
        return {"n": len(g),
                "e2e_mIoU": round(float(np.mean([r["e2e_iou"] for r in g])), 4),
                "cond_mIoU": round(float(np.mean([r["cond_iou"] for r in g])), 4),
                "box_mIoU": round(float(np.mean([r["box_iou"] for r in g])), 4),
                "box_acc@0.5": round(float(np.mean([r["box_iou"] >= 0.5 for r in g])), 4),
                "presence_recall": round(float(np.mean([r["present"] for r in g])), 4)}

    tp = sum(r["present"] for r in pos)
    fp = sum(r["present"] for r in rows if r["label"] == 0)
    fn = len(pos) - tp
    prec, rec = tp / max(1, tp + fp), tp / max(1, tp + fn)
    by_size = {s: pos_stats([r for r in pos if r["size"] == s]) for s in ("small", "medium", "large")}
    by_size["medium+large"] = pos_stats([r for r in pos if r["size"] != "small"])
    cats = sorted({r["category"] for r in rows})
    by_cat = {}
    for c in cats:
        cr = [r for r in rows if r["category"] == c]
        cp = [r for r in cr if r["label"] == 1]
        ctp = sum(r["present"] for r in cp); cfp = sum(r["present"] for r in cr if r["label"] == 0)
        by_cat[c] = {**pos_stats(cp), "presence_precision": round(ctp / max(1, ctp + cfp), 4)}
    return {"positives": pos_stats(pos),
            "presence": {"precision": round(prec, 4), "recall": round(rec, 4),
                         "f1": round(2 * prec * rec / max(1e-9, prec + rec), 4),
                         "accuracy": round(float(np.mean([r["present"] == r["label"] for r in rows])), 4)},
            "by_size": by_size, "by_category": by_cat}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--system", required=True)
    ap.add_argument("--split", default="val")
    ap.add_argument("--variant", default="l0")
    ap.add_argument("--analysis", action="store_true", help="also decode human + teacher boxes (eq. 3)")
    ap.add_argument("--presence-thr", type=float, default=None, help="override the dev-chosen threshold")
    args = ap.parse_args()
    kind, name = args.system.split(":", 1)

    sam = FrozenEfficientViTSam(args.variant)
    device = sam.device
    pairs = load_pairs(args.split)

    head = teacher = None
    if kind == "head":
        ckpt = torch.load(OUTPUTS / "runs" / name / "head.pt", map_location=device, weights_only=False)
        targs = ckpt["args"]
        head = GroundingHead(d=targs["d"]).to(device).eval()
        head.load_state_dict(ckpt["state_dict"])
        text_idx, text_emb = load_text_embeddings(center=not targs.get("no_center_text", False))
        text_emb = text_emb.to(device)
        thr = args.presence_thr if args.presence_thr is not None else ckpt.get("presence_threshold", 0.5)
    elif kind == "teacher":
        teacher = load_teacher_boxes(name, args.split)
        thr = args.presence_thr if args.presence_thr is not None else teacher_thr(name)
        pairs = [p for p in pairs if p["pair_id"] in teacher]
    else:
        sys.exit("--system must be head:<run> or teacher:<name>")

    analysis_teachers = {}
    if args.analysis:
        suffix = f"_{args.split}.jsonl"
        for f in sorted(TEACHER_BOXES.glob(f"*{suffix}")):
            tname = f.name[: -len(suffix)]
            analysis_teachers[tname] = load_teacher_boxes(tname, args.split)

    by_image = defaultdict(list)
    for p in pairs:
        by_image[p["image_id"]].append(p)

    rows, head_ms = [], []
    for _, ps in tqdm(by_image.items(), desc=f"eval {args.system} {args.split}"):
        img = load_image(ps[0])
        H, W = ps[0]["height"], ps[0]["width"]
        feats = sam.encode(img)
        for p in ps:
            if head is not None:
                with torch.inference_mode():
                    sync(device); t0 = time.perf_counter()
                    out = head(feats.float(), text_emb[text_idx[p["category"]]][None],
                               torch.tensor([valid_grid(H, W)], device=device))
                    sync(device); head_ms.append(1e3 * (time.perf_counter() - t0))
                box = (out["box"][0] * max(H, W)).tolist()
                prob = float(out["presence_logit"][0].sigmoid())
            else:
                r = teacher[p["pair_id"]]
                box, prob = r["box_xyxy"], r["score"] or 0.0
            present = prob >= thr
            row = {"pair_id": p["pair_id"], "category": p["category"], "label": p["label"],
                   "size": p.get("size"), "prob": round(prob, 4), "present": bool(present and box is not None),
                   "box": [round(c, 1) for c in box] if box else None}
            if p["label"] == 1:
                gt = gt_mask(p)
                cond = mask_iou(sam.decode_box(box)[0], gt) if box else 0.0
                row.update({"cond_iou": cond, "e2e_iou": cond if row["present"] else 0.0,
                            "box_iou": box_iou(box, p["bbox_xyxy"]) if box else 0.0})
                if kind == "teacher" and r.get("mask_iou_gt") is not None:
                    row["native_iou"] = r["mask_iou_gt"]
                if args.analysis:
                    row["analysis"] = {"human_box": mask_iou(sam.decode_box(p["bbox_xyxy"])[0], gt)}
                    for tname, tc in analysis_teachers.items():
                        tr = tc.get(p["pair_id"])
                        if tr and tr["box_xyxy"]:
                            row["analysis"][f"{tname}_box"] = mask_iou(sam.decode_box(tr["box_xyxy"])[0], gt)
            rows.append(row)

    if len(rows) != len(load_pairs(args.split)):
        sys.exit(f"ERROR: evaluated {len(rows)} pairs but {args.split} has {len(load_pairs(args.split))}; not writing results")
    summary = {"system": args.system, "split": args.split, "presence_threshold": thr,
               "n_pairs": len(rows), **summarize(rows)}
    if kind == "head":
        summary["efficiency"] = {
            "head_params": count_params(head),
            "efficientvit_sam_params": sam.num_params()["total"],
            "text_encoder_params": json.loads((DATA / "text_embeddings" / "clip_vitb32_laion.json").read_text())["text_encoder_params"],
            "head_latency_ms_median": round(float(np.median(head_ms)), 3),
            "device": str(device),
            "note": "category embeddings are precomputed, so the text encoder does not run per query",
        }
    native = [r["native_iou"] for r in rows if "native_iou" in r]
    if native:
        e2e = [r["native_iou"] if r["present"] else 0.0 for r in rows if "native_iou" in r]
        summary["teacher_native_masks"] = {"cond_mIoU": round(float(np.mean(native)), 4),
                                           "e2e_mIoU": round(float(np.mean(e2e)), 4)}
        for g, keep in (("small", lambda s: s == "small"), ("medium+large", lambda s: s != "small")):
            sel = [r for r in rows if "native_iou" in r and keep(r["size"])]
            if sel:
                summary["teacher_native_masks"][g] = {
                    "n": len(sel), "cond_mIoU": round(float(np.mean([r["native_iou"] for r in sel])), 4),
                    "e2e_mIoU": round(float(np.mean([r["native_iou"] if r["present"] else 0.0 for r in sel])), 4)}
    if args.analysis:
        an = defaultdict(lambda: defaultdict(list))
        for r in rows:
            if r["label"] == 1:
                srcs = {**r["analysis"], "predicted_box": r["cond_iou"]}
                for k, v in srcs.items():
                    an[k]["all"].append(v)
                    an[k]["small" if r["size"] == "small" else "medium+large"].append(v)
        summary["localization_vs_segmentation"] = {
            k: {g: {"n": len(v), "mIoU": round(float(np.mean(v)), 4)} for g, v in d.items()} for k, d in an.items()}

    safe = args.system.replace(":", "_")
    (OUTPUTS / "eval").mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS / "eval" / f"{safe}_{args.split}_per_pair.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"eval_{safe}_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in summary if k not in ("by_category",)}, indent=2))


if __name__ == "__main__":
    main()
