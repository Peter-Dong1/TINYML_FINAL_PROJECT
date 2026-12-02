"""[evaluate_dense.py: scripts/evaluate_ft.py adapted to the split-encoder students of scripts/train_dense.py
(outputs/runs_dense/<run>; tgsam.dense). Metrics and JSON layout unchanged; the "fine-tuned encoder" fields
here mean the frozen F that the mask decoder reads (unchanged by construction). Adds "latency": median GPU
time of the frozen encoder, the extra grounding branch, and the decoder (1 category), batch 1, fp32.
Writes results/eval_dense_<run>_<split>.json and outputs/eval/dense_<run>_<split>_per_pair.jsonl.]

Evaluate a fine-tuned student (scripts/train_ft.py) on human-labelled pairs, with exactly the metrics
and JSON layout of scripts/evaluate.py (its summarize() is reused): e2e / cond / box mIoU, by size and
category, presence P/R/F1 at the threshold chosen on the SAM 3-labelled dev set.

Also (always on positives, "segmentation preserved" check): human box -> (fine-tuned) encoder features
-> frozen prompt encoder + mask decoder, and the same for every cached teacher box
(data/teacher_boxes/*_<split>.jsonl), reported under "localization_vs_segmentation" like
evaluate.py --analysis. Baseline with the original encoder: human box 0.7905 (results/final_ref/sanity_gt_box_val.json).

Writes results/eval_ft_<run>_<split>.json and outputs/eval/ft_<run>_<split>_per_pair.jsonl.

Usage:
    python scripts/evaluate_ft.py --run B
    python scripts/evaluate_ft.py --run B --limit 100        # smoke test (not written to results/)
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
from tqdm import tqdm  # noqa: E402

from evaluate import summarize  # noqa: E402
from tgsam.data import box_iou, gt_mask, load_image, load_pairs, load_teacher_boxes, mask_iou  # noqa: E402
from tgsam.dense import count_params, frozen_backbone_upto, load_dense_system  # noqa: E402
from tgsam.paths import DATA, OUTPUTS, TEACHER_BOXES  # noqa: E402

RESULTS = ROOT / "results"


@torch.inference_mode()
def benchmark(system, iters=200, warmup=30):
    """Median GPU ms, batch 1, fp32 (as the eval path): frozen encoder; frozen backbone up to the branch point;
    extra branch; grounding decoder for 1 category. CUDA events."""
    dev = system.sam.device
    if dev.type != "cuda":
        return {"device": str(dev), "note": "no GPU"}
    enc, m = system.sam.model.image_encoder, system.model
    x = torch.randn(1, 3, 512, 512, device=dev)
    text = system.text_emb[:1]
    hw = torch.tensor([[384.0, 512.0]], device=dev)
    zero = torch.zeros(1, dtype=torch.long, device=dev)

    def t(fn):
        for _ in range(warmup):
            fn()
        ts = []
        for _ in range(iters):
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); fn(); b.record(); torch.cuda.synchronize(); ts.append(a.elapsed_time(b))
        return round(float(np.median(ts)), 3)

    fd = enc.backbone(x)
    f = enc.norm(enc.neck(dict(fd))["sam_encoder"])
    res = {"device": torch.cuda.get_device_name(), "dtype": "fp32", "batch": 1,
           "encoder_ms": t(lambda: enc(x))}
    if m.branch is not None:
        up = m.branch.needs_upto
        res["shared_backbone_upto_branch_ms"] = t(lambda: frozen_backbone_upto(enc, x, up))
        res["branch_ms"] = t(lambda: m.branch(fd))
        g = m.branch(fd)
    else:
        res["branch_ms"] = 0.0
        g = f
    res["decoder_1cat_ms"] = t(lambda: m.dec(g, fd["stage1"], text, zero, hw))
    res["extra_over_A_ms"] = res["branch_ms"]
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="outputs/runs_dense/<run>")
    ap.add_argument("--which", default="best", choices=["best", "last"])
    ap.add_argument("--split", default="val")
    ap.add_argument("--presence-thr", type=float, default=None)
    ap.add_argument("--limit", type=int, default=0, help="first N pairs only; prints, does not write results/")
    args = ap.parse_args()

    system, ckpt = load_dense_system(OUTPUTS / "runs_dense" / args.run, which=args.which)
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
        f, s1 = system.encode(img, time_branch=True)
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

    summary = {"system": f"dense:{args.run}", "checkpoint": args.which, "checkpoint_epoch": ckpt["epoch"],
               "split": args.split, "presence_threshold": thr, "n_pairs": len(rows), **summarize(rows)}
    a = ckpt["args"]
    summary["efficiency"] = {
        "decoder_params": count_params(system.dec),
        "efficientvit_sam_params": sam.num_params()["total"],
        "encoder_finetuned": False,
        "branch_stages": ckpt["args"]["branch_stages"],
        "branch_params": count_params(system.model.branch) if system.model.branch is not None else 0,
        "map_head_params": count_params(system.model.map) if system.model.map is not None else 0,
        "branch_latency_ms_median_in_eval": round(float(np.median(system.branch_ms)), 3) if system.branch_ms else 0.0,
        "text_encoder_params": json.loads((DATA / "text_embeddings" / "clip_vitb32_laion.json").read_text())["text_encoder_params"],
        "decoder_latency_ms_median": round(float(np.median(dec_ms)), 3),
        "device": str(dev),
    }
    summary["train_args"] = {k: a[k] for k in ("labels", "epochs", "branch_stages", "branch_lr", "w_map", "map_src",
                                               "map_prior", "map_img_frac", "lr", "init_from")}
    summary["latency"] = benchmark(system)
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
        "by_construction": "the mask decoder reads the frozen original F; only the grounding decoder reads the branch",
        "note": "original-encoder value from results/final_ref/sanity_gt_box_val.json (full val)"}

    printable = {k: summary[k] for k in summary if k not in ("by_category",)}
    if args.limit:
        print(json.dumps(printable, indent=2))
        print(f"(--limit {args.limit}: not writing results)")
        return
    if len(rows) != len(load_pairs(args.split)):
        sys.exit("ERROR: incomplete evaluation")
    (OUTPUTS / "eval").mkdir(parents=True, exist_ok=True)
    with open(OUTPUTS / "eval" / f"dense_{args.run}_{args.split}_per_pair.jsonl", "w") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"eval_dense_{args.run}_{args.split}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(printable, indent=2))


if __name__ == "__main__":
    main()
