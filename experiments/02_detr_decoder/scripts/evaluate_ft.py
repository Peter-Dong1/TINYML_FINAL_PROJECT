"""Evaluate a fine-tuned student (experiments/02_detr_decoder/scripts/train_ft.py) on human-labelled pairs, with exactly the metrics
and JSON layout of experiments/01_grounding_head/scripts/evaluate.py (its summarize() is reused): e2e / cond / box mIoU, by size and
category, presence P/R/F1 at the threshold chosen on the SAM 3-labelled dev set.

Also (always on positives, "segmentation preserved" check): human box -> (fine-tuned) encoder features
-> frozen prompt encoder + mask decoder, and the same for every cached teacher box
(data/teacher_boxes/*_<split>.jsonl), reported under "localization_vs_segmentation" like
evaluate.py --analysis. Baseline with the original encoder: human box 0.7905 (results/final_ref/sanity_gt_box_val.json).

Writes results/eval_ft_<run>_<split>.json and outputs/eval/ft_<run>_<split>_per_pair.jsonl.

Usage:
    python experiments/02_detr_decoder/scripts/evaluate_ft.py --run B
    python experiments/02_detr_decoder/scripts/evaluate_ft.py --run B --limit 100        # smoke test (not written to results/)
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/01_grounding_head/scripts"))  # evaluate, cache_teacher_boxes
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from evaluate import summarize  # noqa: E402
from tgsam.data import box_iou, gt_mask, load_image, load_pairs, load_teacher_boxes, mask_iou  # noqa: E402
from tgsam.ft import count_params, load_ft_system  # noqa: E402
from tgsam.paths import DATA, OUTPUTS, TEACHER_BOXES  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="outputs/runs_ft/<run>")
    ap.add_argument("--which", default="best", choices=["best", "last"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--presence-thr", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N pairs only; prints, does not write results/")
    args = ap.parse_args()

    system, ckpt = load_ft_system(OUTPUTS / "runs_ft" / args.run, which=args.which)
    sam, dev = system.sam, system.sam.device
    thr = args.presence_thr if args.presence_thr is not None else ckpt["presence_threshold"]
    pairs = load_pairs(args.split)
    if args.limit:
        pairs = pairs[: args.limit]
    suffix = f"_{args.split}.jsonl"
    teachers = {f.name[: -len(suffix)]: load_teacher_boxes(f.name[: -len(suffix)], args.split)
                for f in sorted(TEACHER_BOXES.glob(f"*{suffix}"))}

    by_image = defaultdict(list)
    for p in pairs:
        by_image[p["image_id"]].append(p)
    rows, dec_ms = [], []
    for _, ps in tqdm(by_image.items(), desc=f"eval ft:{args.run} {args.split}"):
        img = load_image(ps[0])
        H, W = ps[0]["height"], ps[0]["width"]
        f, s1 = system.encode(img)
        for p in ps:
            if dev.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()
            boxes, probs = system.query(f, s1, H, W, [p["category"]])
            if dev.type == "cuda":
                torch.cuda.synchronize()
            dec_ms.append(1e3 * (time.perf_counter() - t0))
            box, prob = boxes[0], probs[0]
            present = prob >= thr
            row = {"pair_id": p["pair_id"], "category": p["category"], "label": p["label"],
                   "size": p.get("size"), "prob": round(prob, 4), "present": bool(present),
                   "box": [round(c, 1) for c in box]}
            if p["label"] == 1:
                gt = gt_mask(p)
                cond = mask_iou(sam.decode_box(box)[0], gt)
                row.update({"cond_iou": cond, "e2e_iou": cond if present else 0.0,
                            "box_iou": box_iou(box, p["bbox_xyxy"])})
                row["analysis"] = {"human_box": mask_iou(sam.decode_box(p["bbox_xyxy"])[0], gt)}
                for tname, tc in teachers.items():
                    tr = tc.get(p["pair_id"])
                    if tr and tr["box_xyxy"]:
                        row["analysis"][f"{tname}_box"] = mask_iou(sam.decode_box(tr["box_xyxy"])[0], gt)
            rows.append(row)

    summary = {"system": f"ft:{args.run}", "checkpoint": args.which, "checkpoint_epoch": ckpt["epoch"],
               "split": args.split, "presence_threshold": thr, "n_pairs": len(rows), **summarize(rows)}
    a = ckpt["args"]
    summary["efficiency"] = {
        "decoder_params": count_params(system.dec),
        "efficientvit_sam_params": sam.num_params()["total"],
        "encoder_finetuned": ckpt.get("encoder") is not None,
        "text_encoder_params": json.loads((DATA / "text_embeddings" / "clip_vitb32_laion.json").read_text())["text_encoder_params"],
        "decoder_latency_ms_median": round(float(np.median(dec_ms)), 3),
        "device": str(dev),
    }
    summary["train_args"] = {k: a[k] for k in ("labels", "epochs", "freeze_encoder", "w_feat", "w_mask", "lr", "enc_lr")}
    an = defaultdict(lambda: defaultdict(list))
    for r in rows:
        if r["label"] == 1:
            for k, v in {**r["analysis"], "predicted_box": r["cond_iou"]}.items():
                an[k]["all"].append(v)
                an[k]["small" if r["size"] == "small" else "medium+large"].append(v)
    summary["localization_vs_segmentation"] = {
        k: {g: {"n": len(v), "mIoU": round(float(np.mean(v)), 4)} for g, v in d.items()} for k, d in an.items()}
    summary["segmentation_preserved"] = {
        "human_box_mIoU_finetuned_encoder": summary["localization_vs_segmentation"]["human_box"]["all"]["mIoU"],
        "human_box_mIoU_original_encoder": 0.7905,
        "note": "original-encoder value from results/final_ref/sanity_gt_box_val.json (full val)"}

    printable = {k: summary[k] for k in summary if k not in ("by_category",)}
    if args.limit:
        print(json.dumps(printable, indent=2))
        print(f"(--limit {args.limit}: not writing results)")
        return
    if len(rows) != len(load_pairs(args.split)):
        sys.exit("ERROR: incomplete evaluation")
    (OUTPUTS / "eval").mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS / "eval" / f"ft_{args.run}_{args.split}_per_pair.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"eval_ft_{args.run}_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
