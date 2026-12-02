"""Full distillation, v2 recipe: a clean data-scaling curve for "does more SAM 3-labelled data help
the tiny head?" (see DISTILL_V2.md). v1 (scripts/train_distill.py) is left unchanged.

v2 matches the original recipe (scripts/train_head.py on data/pairs/train.jsonl) as closely as an
unlabelled pool allows. Every choice below is a flag, defaults = v2:

  (a) where-loss    --attn-target box     attention mass inside the target box (train_head.py);
                    'map' = v1's soft SAM 3 / COCO top-instance map cross-entropy
  (b) pairs         --single-only         keep only single-instance positives and clean negatives:
                      sam3: positive  = top score >= --pos-thr AND no other (non-duplicate) instance
                                        scores >= --single-cut   (default: exactly one instance >= 0.5)
                            negative  = top score < --neg-thr (0.1)
                            dropped   = multi-instance positives and ambiguous scores in [neg_thr, pos_thr)
                      coco: positive  = exactly one non-crowd instance and no crowd (build_pairs.py)
                            negative  = no annotation; everything else dropped
                    --no-single-only = v1 pairs (score >= pos_thr positive with the top box, rest negative)
  (c) negatives     per category, as many negatives as that category has positives (build_pairs.py
                    neg_ratio 1, per category), resampled every epoch, "hard" first: negatives from
                    images where another of the 5 categories is confidently present (by the arm's own
                    labels), random negatives only if there are not enough hard ones (--no-hard-neg off)
  presence          --presence hard (0/1, train_head.py) | soft (SAM 3 score, v1)
  (d) compute       --total-steps 7960 = 40 epochs x ceil(6340 / 32) batches of the original 2K run, for
                    every N (bigger N = fewer passes, same optimiser steps). OneCycle over those steps.
                    Dev is evaluated every --eval-every 199 steps (= one original epoch): 40 checkpoints
                    per run regardless of N.
  (e) ordering      --order nested (v1: pool.jsonl order: 2K curated train images, then random COCO)
                    | filtered: the same 2K first, then the remaining images where SAM 3's max score over
                    the 5 categories is >= 0.5 (shuffled), then the rest (shuffled). Label-free.
  (f) selection     each eval computes two dev scores = mean(dev box IoU, dev presence acc@0.5) as in
                    train_head.py, and the presence threshold = max-F1 on the same dev set:
                      'own'   = the 300 dev images labelled by the arm's source with the same single-instance
                                rules, negatives sampled 1:1 per category (sam3 arm: never sees a human label;
                                coco arm: this is exactly data/pairs/dev.jsonl, the human dev pairs)
                      'human' = data/pairs/dev.jsonl (938 human pairs; REFERENCE ONLY for the sam3 arm)
                    outputs/runs/<name>/head.pt is the 'own' selection; for the sam3 arm the 'human'
                    selection is also written to outputs/runs/<name>_hdev/head.pt.

All runs of one invocation share one feature bank (the encoder runs once per image).
Run name: v2_{order}_{labels}_{N/1000}k{tag}_s{seed}. Finished runs (head.pt + results json) are skipped.

Usage:
    python scripts/train_distill_v2.py --labels coco --order nested --sizes 2000 --seeds 0 1 2   # sanity
    python scripts/train_distill_v2.py --labels sam3 coco --order filtered --sizes 2000 5000 10000 20000
"""

import argparse
import json
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.ops import generalized_box_iou_loss  # noqa: E402

from tgsam.data import box_iou as box_iou_px, load_pairs  # noqa: E402
from tgsam.distill import CATS, DISTILL, MAP_TOP, Labels  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.features import FeatureBank, load_text_embeddings  # noqa: E402
from tgsam.head import GroundingHead, attention_in_box_loss, count_params  # noqa: E402
from tgsam.paths import OUTPUTS  # noqa: E402

RESULTS = ROOT / "results"
DUP_IOU = 0.8   # a lower-scored SAM 3 query whose box overlaps the top box this much is the same object


# ----------------------------------------------------------------------------- labels -> examples

def coco_crowd_info(set_name):
    """image_id -> {cat: (n_instances, any_crowd)} from data/distill/{set}_coco.jsonl."""
    out = {}
    with open(DISTILL / f"{set_name}_coco.jsonl") as f:
        for line in f:
            r = json.loads(line)
            out[r["image_id"]] = {c: (len(a), any(x["iscrowd"] for x in a)) for c, a in r["categories"].items()}
    return out


def second_score(inst):
    if len(inst) < 2:
        return 0.0
    top = inst[0][:4]
    other = [i[4] for i in inst[1:] if box_iou_px(i[:4], top) < DUP_IOU]
    return max(other) if other else 0.0


def build_examples(labels: Labels, args, crowd=None):
    """One dict per kept (image, category). kind in {pos, neg}; dropped pairs are counted, not returned.
    'present' = the category is confidently there (for hard-negative mining of the *other* categories)."""
    out, dropped = [], defaultdict(int)
    for row, (im, rec) in enumerate(zip(labels.images, labels.recs)):
        L = max(im["width"], im["height"])
        present = {c: rec["cats"][c]["score"] >= args.pos_thr for c in CATS}
        for ci, c in enumerate(CATS):
            r = rec["cats"][c]
            s1 = float(r["score"])
            if labels.source == "coco":
                n, crowd_c = crowd[im["image_id"]][c]
                if n == 0:
                    kind = "neg"
                elif n == 1 and not crowd_c:
                    kind = "pos"
                else:
                    kind = "pos" if not args.single_only else "drop_multi"
            else:
                if s1 >= args.pos_thr and len(r["inst"]) > 0:
                    kind = "pos" if (not args.single_only or second_score(r["inst"]) < args.single_cut) else "drop_multi"
                elif s1 < args.neg_thr or not args.single_only:
                    kind = "neg"
                else:
                    kind = "drop_ambiguous"
            box = None
            if kind == "pos":
                box = [min(max(v / L, 0.0), 1.0) for v in r["inst"][0][:4]]
                if box[2] <= box[0] or box[3] <= box[1]:
                    kind = "drop_degenerate"
            if kind.startswith("drop"):
                dropped[kind] += 1
                continue
            hard = kind == "neg" and any(present[o] for o in CATS if o != c)
            out.append({"image_id": im["image_id"], "row": row, "ci": ci, "category": c, "score": s1,
                        "label": int(kind == "pos"), "box": box, "hard": hard})
    return out, dict(dropped)


def balanced_dev(exs, seed=0):
    """Positives + as many negatives per category (fixed sample), as build_pairs.py does for dev."""
    rng = random.Random(seed)
    out = []
    for c in CATS:
        pos = [e for e in exs if e["category"] == c and e["label"] == 1]
        neg = [e for e in exs if e["category"] == c and e["label"] == 0]
        out += pos + rng.sample(neg, min(len(neg), len(pos)))
    return out


def human_dev(dev_images):
    rows = {im["image_id"]: i for i, im in enumerate(dev_images)}
    out = []
    for p in load_pairs("dev"):
        L = max(p["width"], p["height"])
        out.append({"image_id": p["image_id"], "row": rows[p["image_id"]], "ci": CATS.index(p["category"]),
                    "category": p["category"], "score": float(p["label"]), "label": p["label"],
                    "box": [v / L for v in p["bbox_xyxy"]] if p["label"] else None, "hard": False})
    return out


def pool_order(labels: Labels, kind: str, seed: int = 0):
    """Row order of the full pool. nested = file order; filtered = first 2K, then confident, then rest."""
    n = len(labels.recs)
    if kind == "nested":
        return list(range(n))
    head = list(range(min(2000, n)))
    conf = [r for r in range(2000, n) if max(labels.recs[r]["cats"][c]["score"] for c in CATS) >= 0.5]
    cs = set(conf)
    rest = [r for r in range(2000, n) if r not in cs]
    rng = random.Random(seed)
    rng.shuffle(conf); rng.shuffle(rest)
    return head + conf + rest


# ----------------------------------------------------------------------------- training

def batch(exs, bank, labels, text_emb, text_idx, device, args):
    feats, valid = bank.get([e["image_id"] for e in exs])
    text = text_emb[[text_idx[e["category"]] for e in exs]].to(device)
    label = torch.tensor([e["label"] for e in exs], dtype=torch.float32, device=device)
    if args.presence == "soft" and labels is not None and labels.source == "sam3":
        target = torch.tensor([e["score"] for e in exs], dtype=torch.float32, device=device).clamp(0, 1)
    else:
        target = label
    has = label > 0.5
    box = torch.tensor([e["box"] if e["box"] else [0.0] * 4 for e in exs], dtype=torch.float32, device=device)
    maps = None
    if args.attn_target == "map" and labels is not None:
        maps = torch.from_numpy(np.stack([labels.maps[e["row"], MAP_TOP, e["ci"]] for e in exs])).to(device).float() / 255
    return feats, valid, text, target, label, has, box, maps


def losses(out, target, has, box, maps, args):
    l_pres = F.binary_cross_entropy_with_logits(out["presence_logit"], target)
    zero = torch.zeros((), device=target.device)
    l_l1 = l_giou = l_attn = zero
    if has.any():
        pb, tb = out["box"][has], box[has]
        l_l1 = F.l1_loss(pb, tb, reduction="none").sum(-1).mean()
        l_giou = generalized_box_iou_loss(pb, tb, reduction="mean")
        if args.attn_target == "box" or maps is None:
            l_attn = attention_in_box_loss(out["attn"][has], tb)
        else:
            m = maps[has].flatten(1)
            ok = m.sum(-1) > 1e-6
            if ok.any():
                t = m[ok] / m[ok].sum(-1, keepdim=True)
                l_attn = -(t * out["attn"][has][ok].flatten(1).clamp(min=1e-12).log()).sum(-1).mean()
    total = args.w_box * (args.w_l1 * l_l1 + args.w_giou * l_giou) + args.w_pres * l_pres + args.w_attn * l_attn
    return total, {"l1": l_l1.item(), "giou": l_giou.item(), "pres": l_pres.item(), "attn": l_attn.item()}


def box_iou(a, b):
    lt = torch.maximum(a[:, :2], b[:, :2]); rb = torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(-1)  # noqa: E731
    return inter / (area(a) + area(b) - inter).clamp(min=1e-9)


def best_f1_threshold(probs, labels):
    """As train_head.py."""
    best = (0.5, -1.0)
    for t in np.linspace(0.05, 0.95, 91):
        pred = probs >= t
        tp = (pred & (labels == 1)).sum(); fp = (pred & (labels == 0)).sum(); fn = (~pred & (labels == 1)).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


@torch.no_grad()
def evaluate_dev(head, dev, bank, text_emb, text_idx, device, args, bs=128):
    head.eval()
    ious, probs, ys = [], [], []
    for i in range(0, len(dev), bs):
        exs = dev[i:i + bs]
        feats, valid, text, _, label, has, box, _ = batch(exs, bank, None, text_emb, text_idx, device, args)
        out = head(feats, text, valid)
        if has.any():
            ious += box_iou(out["box"][has], box[has]).tolist()
        probs += out["presence_logit"].sigmoid().tolist(); ys += label.tolist()
    head.train()
    probs, ys = np.array(probs), np.array(ys)
    iou = float(np.mean(ious)) if ious else 0.0
    acc = float(((probs >= 0.5) == ys).mean())
    thr, f1 = best_f1_threshold(probs, ys)
    return {"box_iou": round(iou, 4), "acc": round(acc, 4), "score": round((iou + acc) / 2, 4),
            "thr": round(thr, 4), "f1": round(f1, 4)}


def epoch_data(pos_by_cat, hard_by_cat, easy_by_cat, rng, hard_first):
    data = []
    for c in CATS:
        pos = pos_by_cat[c]
        k = len(pos)
        hard, easy = hard_by_cat[c], easy_by_cat[c]
        if hard_first:
            neg = rng.sample(hard, min(k, len(hard)))
            if len(neg) < k:
                neg += rng.sample(easy, min(k - len(neg), len(easy)))
        else:
            allneg = hard + easy
            neg = rng.sample(allneg, min(k, len(allneg)))
        data += pos + neg
    rng.shuffle(data)
    return data


def train_one(name, rows, all_ex, devs, bank, labels, text_emb, text_idx, device, args, seed, total_steps):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    rng = random.Random(seed)
    keep = set(rows)
    exs = [e for e in all_ex if e["row"] in keep]
    pos_by_cat = {c: [e for e in exs if e["label"] == 1 and e["category"] == c] for c in CATS}
    hard_by_cat = {c: [e for e in exs if e["label"] == 0 and e["hard"] and e["category"] == c] for c in CATS}
    easy_by_cat = {c: [e for e in exs if e["label"] == 0 and not e["hard"] and e["category"] == c] for c in CATS}
    n_pos = sum(len(v) for v in pos_by_cat.values())
    stats = {"n_images": len(rows), "n_examples_kept": len(exs), "n_pos": n_pos,
             "pos_by_cat": {c: len(pos_by_cat[c]) for c in CATS},
             "hard_neg_by_cat": {c: len(hard_by_cat[c]) for c in CATS},
             "easy_neg_by_cat": {c: len(easy_by_cat[c]) for c in CATS},
             "per_epoch": 2 * n_pos, "total_steps": total_steps,
             "positive_passes": round(total_steps * args.bs / max(1, 2 * n_pos), 2)}
    print(f"== {name}: {json.dumps(stats)}", flush=True)

    head = GroundingHead(d=args.d).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=total_steps, pct_start=0.05)
    run_dirs = {sel: OUTPUTS / "runs" / (name if sel == "own" else f"{name}_hdev") for sel in devs}
    for d in run_dirs.values():
        d.mkdir(parents=True, exist_ok=True)
    log = open(run_dirs["own"] / "log.jsonl", "w")
    best = {sel: (-1.0, None) for sel in devs}
    t0 = time.time()
    buf, step, parts, nb = [], 0, defaultdict(float), 0
    while step < total_steps:
        if len(buf) < args.bs:
            buf += epoch_data(pos_by_cat, hard_by_cat, easy_by_cat, rng, args.hard_neg)
        b, buf = buf[:args.bs], buf[args.bs:]
        feats, valid, text, target, _, has, box, maps = batch(b, bank, labels, text_emb, text_idx, device, args)
        loss, part = losses(head(feats, text, valid), target, has, box, maps, args)
        opt.zero_grad(set_to_none=True); loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
        opt.step(); sched.step(); step += 1
        for k, v in part.items():
            parts[k] += v
        nb += 1
        if step % args.eval_every == 0 or step == total_steps:
            rec = {"step": step, "eval": (step + args.eval_every - 1) // args.eval_every,
                   **{k: round(v / nb, 4) for k, v in parts.items()}}
            for sel, dev in devs.items():
                d = evaluate_dev(head, dev, bank, text_emb, text_idx, device, args)
                rec.update({f"{sel}_{k}": v for k, v in d.items()})
                if d["score"] > best[sel][0]:
                    best[sel] = (d["score"], {**rec, "selection": sel})
                    torch.save({"state_dict": head.state_dict(), "epoch": rec["eval"], "step": step,
                                "presence_threshold": d["thr"],
                                "args": {**vars(args), "d": args.d, "no_center_text": False, "n_images": len(rows),
                                         "seed": seed, "total_steps": total_steps, "selection": sel}},
                               run_dirs[sel] / "head.pt")
            rec["elapsed_s"] = round(time.time() - t0, 1)
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
            parts, nb = defaultdict(float), 0
    if device.type == "cuda":
        torch.cuda.empty_cache()
    summary = {"name": name, "labels": labels.source, "order": args.order, "seed": seed, **stats,
               "dropped": args._dropped, "selection": {
                   sel: {"run": run_dirs[sel].name, "best_step": best[sel][1]["step"],
                         "best_eval": best[sel][1]["eval"],
                         "dev_presence_threshold": best[sel][1][f"{sel}_thr"],
                         "dev_n": len(devs[sel]), "dev_n_pos": sum(e["label"] for e in devs[sel]),
                         "best": best[sel][1]} for sel in devs},
               "head_params": count_params(head), "train_time_s": round(time.time() - t0, 1),
               "device": str(device), "args": {k: v for k, v in vars(args).items() if not k.startswith("_")}}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"train_{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({"name": name, **{s: (v["best_step"], v["dev_presence_threshold"])
                                        for s, v in summary["selection"].items()}}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True, choices=["sam3", "coco"])
    ap.add_argument("--order", default="filtered", choices=["nested", "filtered"])
    ap.add_argument("--sizes", type=int, nargs="+", default=[2000, 5000, 10000, 20000])
    ap.add_argument("--seeds", type=int, nargs="+", default=[0])
    ap.add_argument("--tag", default="", help="suffix for variants, e.g. _2x")
    ap.add_argument("--pos-thr", type=float, default=0.5)
    ap.add_argument("--neg-thr", type=float, default=0.1)
    ap.add_argument("--single-cut", type=float, default=0.5,
                    help="sam3: a positive is single-instance if no other non-duplicate instance scores >= this")
    ap.add_argument("--no-single-only", dest="single_only", action="store_false")
    ap.add_argument("--no-hard-neg", dest="hard_neg", action="store_false")
    ap.add_argument("--presence", default="hard", choices=["hard", "soft"])
    ap.add_argument("--attn-target", default="box", choices=["box", "map"])
    ap.add_argument("--total-steps", type=int, default=7960, help="40 x ceil(6340/32): the original 2K run")
    ap.add_argument("--steps-mult", type=float, default=1.0)
    ap.add_argument("--eval-every", type=int, default=199)
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--w-box", type=float, default=1.0)
    ap.add_argument("--w-l1", type=float, default=5.0)
    ap.add_argument("--w-giou", type=float, default=2.0)
    ap.add_argument("--w-pres", type=float, default=1.0)
    ap.add_argument("--w-attn", type=float, default=1.0)
    ap.add_argument("--bank-store", default="auto", help="auto: GPU up to 8000 images, else cpu")
    ap.add_argument("--dry-run", action="store_true", help="print example statistics only (CPU)")
    args = ap.parse_args()
    total_steps = int(round(args.total_steps * args.steps_mult))

    def name(lab, n, seed):
        return f"v2_{args.order}_{lab}_{n // 1000}k{args.tag}_s{seed}"

    todo = [(lab, n, s) for lab in args.labels for n in args.sizes for s in args.seeds
            if not ((OUTPUTS / "runs" / name(lab, n, s) / "head.pt").exists()
                    and (RESULTS / f"train_{name(lab, n, s)}.json").exists())]
    print("todo:", [name(*t) for t in todo], flush=True)
    if not todo:
        return
    n_max = max(n for _, n, _ in todo)

    sam3_full = Labels("sam3", "pool")                  # ordering is label-free (SAM 3 only)
    order = pool_order(sam3_full, args.order)
    data = {}
    for lab in sorted({t[0] for t in todo}):
        L = sam3_full if lab == "sam3" else Labels("coco", "pool")
        crowd = coco_crowd_info("pool") if lab == "coco" else None
        ex, dropped = build_examples(L, args, crowd)
        dL = Labels(lab, "dev")
        dex, ddropped = build_examples(dL, args, coco_crowd_info("dev") if lab == "coco" else None)
        devs = {"own": balanced_dev(dex)} if lab == "sam3" else {"own": human_dev(dL.images)}
        if lab == "sam3":
            devs["human"] = human_dev(dL.images)
        data[lab] = (L, ex, dropped, devs)
        print(f"[{lab}] pool examples kept {len(ex)}, dropped {dropped}; dev: "
              + ", ".join(f"{k} {len(v)} pairs ({sum(e['label'] for e in v)} pos)" for k, v in devs.items())
              + f"; dev dropped {ddropped}", flush=True)
        for n in sorted({t[1] for t in todo}):
            rows = set(order[:n])
            pos = sum(1 for e in ex if e["row"] in rows and e["label"] == 1)
            hard = sum(1 for e in ex if e["row"] in rows and e["label"] == 0 and e["hard"])
            print(f"   N={n}: positives {pos}, hard negatives {hard}", flush=True)
    if args.dry_run:
        return

    sam = FrozenEfficientViTSam("l0")
    device = sam.device
    rows_needed = order[:n_max]
    imgs = [sam3_full.images[r] for r in rows_needed] + Labels("sam3", "dev").images
    store = args.bank_store if args.bank_store != "auto" else ("cpu" if n_max > 8000 else "auto")
    bank = FeatureBank(sam, imgs, device, store=store)
    del sam
    if device.type == "cuda":
        torch.cuda.empty_cache()
    text_idx, text_emb = load_text_embeddings(center=True)
    for lab, n, seed in todo:
        L, ex, dropped, devs = data[lab]
        args._dropped = dropped
        train_one(name(lab, n, seed), order[:n], ex, devs, bank, L, text_emb, text_idx, device, args, seed, total_steps)


if __name__ == "__main__":
    main()
