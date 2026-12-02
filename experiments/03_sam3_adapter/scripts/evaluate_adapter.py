"""Evaluate EViT-SAM L0 + adapter + frozen SAM 3 detector head (experiments/03_sam3_adapter/scripts/train_adapter.py) on human pairs.

Presence threshold: three rules are evaluated on val (val_by_threshold); the headline (top-level metrics,
--headline, default sam3dev_f1) is LABEL-FREE:
  human_dev    : max presence F1 on the full human dev split (938 pairs), grid 0.01..0.99 (the rule
                 teacher_reliability.py used for SAM 3's own threshold, 0.44)
  sam3dev_f1   : max presence F1 against SAM 3 pseudo-labels on the 300 SAM 3-labelled distill dev images
                 (single-instance positives, confident negatives); no human labels
  sam3dev_rate : match SAM 3's own presence rate (default threshold 0.5) on those 1,500 queries Then val, with exactly the metrics
and JSON layout of experiments/01_grounding_head/scripts/evaluate.py (its summarize() is reused), plus agreement with SAM 3's own cached
boxes (data/teacher_boxes/sam3_<split>.jsonl) and localization_vs_segmentation (human / SAM 3 / predicted
box -> frozen EViT-SAM decoder).

Writes results/eval_adapter_<run>_val.json and outputs/eval/adapter_<run>_{dev,val}_per_pair.jsonl.

    python experiments/03_sam3_adapter/scripts/evaluate_adapter.py --run main
    python experiments/03_sam3_adapter/scripts/evaluate_adapter.py --run main --reuse-rows     # re-threshold saved per-pair rows
    python experiments/03_sam3_adapter/scripts/evaluate_adapter.py --run full --which best     # -> eval_adapter_full_best_val.json
    python experiments/03_sam3_adapter/scripts/evaluate_adapter.py --run smoke --limit 60      # prints only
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

from evaluate import summarize  # noqa: E402
from tgsam.adapter import Adapter, Sam3Head, StageHook, autocast, count_params, top_box, valid_hw_tensor  # noqa: E402
from tgsam.data import box_iou, gt_mask, load_image, load_pairs, load_teacher_boxes, mask_iou  # noqa: E402
from tgsam.distill import CATS, Labels  # noqa: E402
from tgsam.paths import image_path  # noqa: E402
from PIL import Image  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.paths import OUTPUTS  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
SAM3_THR = 0.44  # SAM 3's dev-chosen threshold (results/teacher_sam3_dev.json)


def best_f1(probs, labels):
    best = (0.5, -1.0)
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        pred = probs >= t
        tp = (pred & (labels == 1)).sum(); fp = (pred & (labels == 0)).sum(); fn = (~pred & (labels == 1)).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


@torch.no_grad()
def run_pairs(adapter, head, sam, hook, pairs, split, decode=True, sam3_decode=False, gt_cache=None):
    """One row per pair: prob, box, and (positives) box IoU vs human, conditional mask IoU through the
    frozen EViT-SAM decoder, plus SAM 3's cached box/score and agreement."""
    s3c = load_teacher_boxes("sam3", split, require_complete=False)
    by_image = defaultdict(list)
    for p in pairs:
        by_image[p["image_id"]].append(p)
    rows, ms = [], []
    was_training = adapter.training
    adapter.eval()
    for ps in by_image.values():
        img = load_image(ps[0])
        H, W = img.shape[:2]
        torch.cuda.synchronize(); t0 = time.perf_counter()
        f = sam.encode(img)
        with autocast():
            feat = adapter(f, hook.s3, hook.s4, valid_hw_tensor([(H, W)], f.device))
            det = head.detect(feat, torch.zeros(len(ps), dtype=torch.long), torch.tensor([CATS.index(p["category"]) for p in ps]))
        torch.cuda.synchronize(); ms.append(1e3 * (time.perf_counter() - t0) / len(ps))
        for k, p in enumerate(ps):
            box, prob = top_box(det, k, W, H)
            t = s3c.get(p["pair_id"]) or {}
            row = {"pair_id": p["pair_id"], "category": p["category"], "label": p["label"], "size": p.get("size"),
                   "prob": round(prob, 5), "box": [round(c, 1) for c in box],
                   "sam3_score": t.get("score"), "sam3_box": t.get("box_xyxy"), "sam3_mask_iou": t.get("mask_iou_gt")}
            if t.get("box_xyxy"):
                row["agree_box_iou"] = box_iou(box, t["box_xyxy"])
            if p["label"] == 1:
                row["box_iou"] = box_iou(box, p["bbox_xyxy"])
                if t.get("box_xyxy"):
                    row["sam3_box_iou"] = box_iou(t["box_xyxy"], p["bbox_xyxy"])
                if decode:
                    gt = gt_cache.setdefault(p["pair_id"], gt_mask(p)) if gt_cache is not None else gt_mask(p)
                    row["cond_iou"] = mask_iou(sam.decode_box(box)[0], gt)
                    if sam3_decode:
                        row["analysis"] = {"human_box": mask_iou(sam.decode_box(p["bbox_xyxy"])[0], gt)}
                        if t.get("box_xyxy"):
                            row["analysis"]["sam3_box"] = mask_iou(sam.decode_box(t["box_xyxy"])[0], gt)
            rows.append(row)
    adapter.train(was_training)
    return rows, float(np.median(ms))


# ---------------------------------------------------------------- label-free threshold (no human labels)

def sam3_dev_queries(pos_thr=0.5, second_max=0.3, neg_max=0.1):
    """SAM 3-labelled distill dev (data/distill/sam3_dev.jsonl, 300 COCO train2017 images disjoint from every
    training pool and from the human dev/val images) x 5 categories. Pseudo-label per query, the rule of
    train_ft / train_distill_v2 dev selection: positive = single instance (top score >= pos_thr, 2nd < second_max),
    negative = confident absence (score < neg_max), else None (ambiguous: used only by the rate rule).
    pos_thr = 0.5 is SAM 3's default confidence threshold, so no human label enters."""
    lab = Labels("sam3", "dev")
    out = []
    for im, rec in zip(lab.images, lab.recs):
        qs = []
        for c in CATS:
            r = rec["cats"][c]
            s, inst = r["score"], r["inst"]
            s2 = inst[1][4] if len(inst) > 1 else 0.0
            if s >= pos_thr and s2 < second_max and len(inst) > 0:
                y, box = 1, inst[0][:4]
            elif s < neg_max:
                y, box = 0, None
            else:
                y, box = None, (inst[0][:4] if inst else None)
            qs.append({"category": c, "sam3_score": s, "pseudo_label": y, "sam3_box": box})
        out.append((im, qs))
    return out


@torch.no_grad()
def run_sam3_dev(adapter, head, sam, hook, queries):
    rows = []
    was_training = adapter.training
    adapter.eval()
    for im, qs in queries:
        img = np.asarray(Image.open(image_path(im["file_name"], im["coco_split"])).convert("RGB"))
        H, W = img.shape[:2]
        f = sam.encode(img)
        with autocast():
            feat = adapter(f, hook.s3, hook.s4, valid_hw_tensor([(H, W)], f.device))
            det = head.detect(feat, torch.zeros(len(qs), dtype=torch.long), torch.tensor([CATS.index(q["category"]) for q in qs]))
        for k, q in enumerate(qs):
            box, prob = top_box(det, k, W, H)
            r = {"image_id": im["image_id"], **q, "prob": round(prob, 5)}
            if q["sam3_box"] is not None:
                r["box_iou_vs_sam3"] = box_iou(box, q["sam3_box"])
            rows.append(r)
    adapter.train(was_training)
    return rows


def labelfree_thresholds(rows, sam3_default=0.5):
    """Two label-free rules on SAM 3-dev rows:
    sam3dev_f1   : max presence F1 against the SAM 3 pseudo-labels (confident queries only), grid 0.01
    sam3dev_rate : the grid threshold whose presence rate over ALL 1,500 queries is closest to SAM 3's own
                   rate at its default threshold 0.5."""
    lab = [r for r in rows if r["pseudo_label"] is not None]
    thr_f1, f1 = best_f1(np.array([r["prob"] for r in lab]), np.array([r["pseudo_label"] for r in lab]))
    probs = np.array([r["prob"] for r in rows])
    rate = float(np.mean([r["sam3_score"] >= sam3_default for r in rows]))
    grid = np.round(np.arange(0.01, 1.0, 0.01), 2)
    rates = np.array([(probs >= t).mean() for t in grid])
    thr_rate = float(grid[int(np.argmin(np.abs(rates - rate)))])
    pos = [r for r in lab if r["pseudo_label"] == 1]
    box = float(np.mean([r["box_iou_vs_sam3"] for r in pos])) if pos else 0.0
    return {"sam3dev_f1": {"threshold": thr_f1, "pseudo_f1": round(f1, 4)},
            "sam3dev_rate": {"threshold": thr_rate, "sam3_rate_at_0.5": round(rate, 4),
                             "adapter_rate": round(float((probs >= thr_rate).mean()), 4)},
            "n_queries": len(rows), "n_pseudo_pos": len(pos), "n_pseudo_neg": len(lab) - len(pos),
            "box_mIoU_vs_sam3_pseudo_pos": round(box, 4),
            "selection_score": round((box + f1) / 2, 4)}


def apply_thr(rows, thr):
    for r in rows:
        r["present"] = bool(r["prob"] >= thr)
        if r["label"] == 1 and "cond_iou" in r:
            r["e2e_iou"] = r["cond_iou"] if r["present"] else 0.0
    return rows


def quick_metrics(rows, thr=None):
    """Compact dev metrics for training curves."""
    probs = np.array([r["prob"] for r in rows]); labels = np.array([r["label"] for r in rows])
    bt, bf = best_f1(probs, labels)
    thr = bt if thr is None else thr
    apply_thr(rows, thr)
    pos = [r for r in rows if r["label"] == 1]
    s3 = [r for r in rows if r["sam3_score"] is not None]
    out = {"n": len(rows), "best_f1_thr": bt, "presence_f1_best": round(bf, 4), "thr_used": thr,
           "presence_f1_at_0.44": round(best_f1_at(probs, labels, SAM3_THR), 4),
           "box_mIoU": round(float(np.mean([r["box_iou"] for r in pos])), 4),
           "box_acc@0.5": round(float(np.mean([r["box_iou"] >= 0.5 for r in pos])), 4)}
    if pos and "cond_iou" in pos[0]:
        out["cond_mIoU"] = round(float(np.mean([r["cond_iou"] for r in pos])), 4)
        out["e2e_mIoU"] = round(float(np.mean([r["e2e_iou"] for r in pos])), 4)
    ag = [r["agree_box_iou"] for r in pos if "agree_box_iou" in r]
    out["agree_box_iou_pos"] = round(float(np.mean(ag)), 4) if ag else None
    if s3:
        sp = np.array([r["sam3_score"] >= SAM3_THR for r in s3]); ap_ = np.array([r["present"] for r in s3])
        out["agree_presence"] = round(float((sp == ap_).mean()), 4)
        out["score_corr_vs_sam3"] = round(float(np.corrcoef([r["prob"] for r in s3], [r["sam3_score"] for r in s3])[0, 1]), 4)
        sp_pos = [r for r in pos if r["sam3_score"] is not None]
        out["sam3_e2e_mIoU_same_pairs"] = round(float(np.mean(
            [(r["sam3_mask_iou"] or 0.0) if r["sam3_score"] >= SAM3_THR else 0.0 for r in sp_pos])), 4)
        sb = [r["sam3_box_iou"] for r in pos if "sam3_box_iou" in r]
        out["sam3_box_mIoU_same_pairs"] = round(float(np.mean(sb)), 4) if sb else None
    return out


def best_f1_at(probs, labels, t):
    pred = probs >= t
    tp = (pred & (labels == 1)).sum(); fp = (pred & (labels == 0)).sum(); fn = (~pred & (labels == 1)).sum()
    return 2 * tp / max(1, 2 * tp + fp + fn)


def load_system(run_dir, which="last"):
    ck = torch.load(run_dir / f"{which}.pt", map_location="cuda", weights_only=False)
    a = ck["args"]
    adapter = Adapter(n_conv=a["n_conv"], n_attn=a["n_attn"], use_stages=not a["no_stages"]).cuda()
    adapter.load_state_dict(ck["adapter"])
    adapter.eval()
    sam = FrozenEfficientViTSam("l0", device="cuda")
    hook = StageHook(sam.model.image_encoder)
    head = Sam3Head("cuda")
    return adapter, head, sam, hook, ck


def load_rows(path):
    with open(path) as fh:
        return [json.loads(line) for line in fh]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--which", default="last", help="checkpoint file stem in outputs/runs_adapter/<run>")
    ap.add_argument("--tag", default=None, help="output name suffix (default: '' for last, else --which)")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--reuse-rows", action="store_true",
                    help="reuse outputs/eval/adapter_<name>_{dev,val}_per_pair.jsonl (same checkpoint) and only "
                         "run the SAM 3-dev label-free threshold pass")
    ap.add_argument("--headline", default="sam3dev_f1", choices=["sam3dev_f1", "sam3dev_rate", "human_dev"])
    args = ap.parse_args()
    run_dir = OUTPUTS / "runs_adapter" / args.run
    adapter, head, sam, hook, ck = load_system(run_dir, args.which)
    tag = args.tag if args.tag is not None else ("" if args.which == "last" else args.which)
    name = args.run + (f"_{tag}" if tag else "")

    dev = load_pairs("dev"); val = load_pairs("val")
    if args.limit:
        dev, val = dev[: args.limit], val[: args.limit]
    ms = None
    per = {k: OUTPUTS / "eval" / f"adapter_{name}_{k}_per_pair.jsonl" for k in ("dev", "val")}
    if args.reuse_rows:
        dev_rows, val_rows = load_rows(per["dev"]), load_rows(per["val"])
        print(f"reusing {per['dev']} / {per['val']}", flush=True)
    else:
        dev_rows, _ = run_pairs(adapter, head, sam, hook, dev, "dev", decode=True)
        val_rows, ms = run_pairs(adapter, head, sam, hook, val, "val", decode=True, sam3_decode=True)

    # thresholds: human dev (F1 on 938 human pairs) and two label-free rules on the SAM 3-labelled dev
    thr_h, f1_h = best_f1(np.array([r["prob"] for r in dev_rows]), np.array([r["label"] for r in dev_rows]))
    q = sam3_dev_queries()
    if args.limit:
        q = q[: max(1, args.limit // 5)]
    lf_rows = run_sam3_dev(adapter, head, sam, hook, q)
    lf = labelfree_thresholds(lf_rows)
    thresholds = {"human_dev": {"threshold": thr_h, "rule": "max presence F1 on human dev (938 pairs), grid 0.01",
                                "dev_f1": round(f1_h, 4)},
                  "sam3dev_f1": {**lf["sam3dev_f1"], "rule": "max presence F1 vs SAM 3 pseudo-labels on the SAM 3-labelled "
                                 "distill dev (300 images x 5; pos: score>=0.5 & 2nd<0.3, neg: score<0.1); no human labels"},
                  "sam3dev_rate": {**lf["sam3dev_rate"], "rule": "presence rate on all SAM 3-dev queries matched to SAM 3's "
                                   "rate at its default 0.5; no human labels"}}
    print("thresholds:", json.dumps({k: v["threshold"] for k, v in thresholds.items()}), flush=True)

    by_thr = {}
    for k, t in thresholds.items():
        apply_thr(val_rows, t["threshold"])
        sm = summarize(val_rows)
        by_thr[k] = {"presence_threshold": t["threshold"], "positives": sm["positives"], "presence": sm["presence"],
                     "by_size": sm["by_size"], "dev_human_metrics": quick_metrics(dev_rows, t["threshold"])}
        p = sm["positives"]
        print(f"VAL thr={k} ({t['threshold']}): e2e {p['e2e_mIoU']} cond {p['cond_mIoU']} box {p['box_mIoU']} "
              f"F1 {sm['presence']['f1']} small {sm['by_size']['small']['e2e_mIoU']} "
              f"m+l {sm['by_size']['medium+large']['e2e_mIoU']}", flush=True)

    hl = thresholds[args.headline]["threshold"]
    apply_thr(dev_rows, hl)
    apply_thr(val_rows, hl)
    val_q = quick_metrics(val_rows, hl)
    summary = {"system": f"adapter:{args.run}", "checkpoint": args.which, "checkpoint_step": ck["step"],
               "train_hours": round(ck["train_seconds"] / 3600, 3), "split": "val",
               "presence_threshold": hl, "presence_threshold_source": args.headline,
               "threshold_rule": thresholds[args.headline]["rule"], "n_pairs": len(val_rows), **summarize(val_rows)}
    summary["thresholds"] = thresholds
    summary["val_by_threshold"] = by_thr
    summary["labelfree_dev"] = {k: v for k, v in lf.items() if k not in ("sam3dev_f1", "sam3dev_rate")}
    summary["dev_metrics"] = quick_metrics(dev_rows, hl)
    summary["agreement_with_sam3"] = {k: val_q[k] for k in ("agree_box_iou_pos", "agree_presence", "score_corr_vs_sam3",
                                                         "sam3_e2e_mIoU_same_pairs", "sam3_box_mIoU_same_pairs")}
    an = defaultdict(lambda: defaultdict(list))
    for r in val_rows:
        if r["label"] == 1:
            for k, v in {**r.get("analysis", {}), "predicted_box": r["cond_iou"]}.items():
                an[k]["all"].append(v)
                an[k]["small" if r["size"] == "small" else "medium+large"].append(v)
    summary["localization_vs_segmentation"] = {
        k: {g: {"n": len(v), "mIoU": round(float(np.mean(v)), 4)} for g, v in d.items()} for k, d in an.items()}
    summary["efficiency"] = {"adapter_params": count_params(adapter),
                             "sam3_detector_head_params": head.param_counts()["detector_head_used"],
                             "efficientvit_sam_params": sam.num_params()["total"],
                             "device": torch.cuda.get_device_name(),
                             "note": "see results/benchmark_adapter_cuda_l40s.json for end-to-end latency"}
    if ms is not None:
        summary["efficiency"]["per_query_ms_median_incl_encoder_amortised"] = round(ms, 3)
    summary["train_args"] = ck["args"]
    printable = {k: v for k, v in summary.items() if k not in ("by_category", "train_args", "val_by_threshold")}
    print(json.dumps(printable, indent=2))
    if args.limit:
        print(f"(--limit {args.limit}: not writing results)")
        return
    (OUTPUTS / "eval").mkdir(parents=True, exist_ok=True)
    for k, rows in (("dev", dev_rows), ("val", val_rows), ("sam3dev", lf_rows)):
        with open(OUTPUTS / "eval" / f"adapter_{name}_{k}_per_pair.jsonl", "w") as fh:
            for r in rows:
                fh.write(json.dumps(r) + "\n")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"eval_adapter_{name}_val.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
