"""Full distillation: train the grounding head on an unlabeled image pool, with every target from
one label source (see experiments/archive/full_distill/README.md, src/tgsam/distill.py).

Each training example is (pool image, one of the 5 categories). From the label source (sam3 or coco):
  presence   BCE against the source's score (soft; --hard-presence uses score >= --pos-thr)
  box        L1 + GIoU against the top instance box, on positives (score >= --pos-thr)
  where      cross-entropy between the head's attention and the source's 64x64 map (normalised),
             on positives: --attn-target top (top instance, default) | all (all instances) | box
             (the original attention-in-box loss on the top box)
Random COCO images are mostly negatives, so every epoch uses all positives plus an equal number of
freshly sampled negatives (--neg-ratio).

Model selection and the presence threshold use the 300 dev images x 5 categories, labelled by
--dev-labels (default: the same source, so the sam3 arm never sees a human label). Evaluation is
unchanged: experiments/01_grounding_head/scripts/evaluate.py --system head:<name> on human-labelled val.

All --sizes share one feature bank (the encoder runs once per pool image) and are trained in turn;
the first N pool images form size N. Runs whose head.pt and results/train_<name>.json exist are skipped.

Usage:
    python experiments/archive/full_distill/scripts/train_distill.py --labels sam3 --sizes 2000 5000 10000 20000 --prefix fd
    python experiments/archive/full_distill/scripts/train_distill.py --labels coco --sizes 2000 --prefix fd   # human-label arm
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.ops import generalized_box_iou_loss  # noqa: E402

from tgsam.distill import CATS, MAP_ALL, MAP_TOP, Labels  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.features import FeatureBank, load_text_embeddings  # noqa: E402
from tgsam.head import GroundingHead, attention_in_box_loss, count_params  # noqa: E402
from tgsam.paths import OUTPUTS  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def examples(labels: Labels, pos_thr: float):
    """One dict per (image, category): score, top box (normalised xyxy or None), map row/col."""
    out = []
    for i, (im, rec) in enumerate(zip(labels.images, labels.recs)):
        L = max(im["width"], im["height"])
        for ci, c in enumerate(CATS):
            r = rec["cats"][c]
            pos = r["score"] >= pos_thr and len(r["inst"]) > 0
            box = [v / L for v in r["inst"][0][:4]] if pos else None
            if box is not None:  # clamp to the image (SAM 3 boxes can poke slightly outside)
                box = [min(max(v, 0.0), 1.0) for v in box]
                if box[2] <= box[0] or box[3] <= box[1]:
                    box, pos = None, False
            out.append({"image_id": im["image_id"], "row": i, "ci": ci, "category": c,
                        "score": float(r["score"]), "pos": pos, "box": box})
    return out


def batch(exs, bank, labels, text_emb, text_idx, device, args):
    feats, valid = bank.get([e["image_id"] for e in exs])
    text = text_emb[[text_idx[e["category"]] for e in exs]].to(device)
    score = torch.tensor([e["score"] for e in exs], dtype=torch.float32, device=device)
    target = (score >= args.pos_thr).float() if args.hard_presence else score.clamp(0, 1)
    pos = torch.tensor([e["pos"] for e in exs], device=device)
    box = torch.tensor([e["box"] if e["box"] else [0.0] * 4 for e in exs], dtype=torch.float32, device=device)
    which = MAP_ALL if args.attn_target == "all" else MAP_TOP
    maps = torch.from_numpy(np.stack([labels.maps[e["row"], which, e["ci"]] for e in exs])).to(device).float() / 255
    return feats, valid, text, target, pos, box, maps


def losses(out, target, pos, box, maps, args):
    l_pres = F.binary_cross_entropy_with_logits(out["presence_logit"], target)
    zero = torch.zeros((), device=target.device)
    l_l1 = l_giou = l_attn = zero
    if pos.any():
        pb, tb = out["box"][pos], box[pos]
        l_l1 = F.l1_loss(pb, tb, reduction="none").sum(-1).mean()
        l_giou = generalized_box_iou_loss(pb, tb, reduction="mean")
        if args.attn_target == "box":
            l_attn = attention_in_box_loss(out["attn"][pos], tb)
        else:
            m = maps[pos].flatten(1)
            ok = m.sum(-1) > 1e-6
            if ok.any():
                t = m[ok] / m[ok].sum(-1, keepdim=True)
                l_attn = -(t * out["attn"][pos][ok].flatten(1).clamp(min=1e-12).log()).sum(-1).mean()
    total = args.w_box * (args.w_l1 * l_l1 + args.w_giou * l_giou) + args.w_pres * l_pres + args.w_attn * l_attn
    return total, {"l1": l_l1.item(), "giou": l_giou.item(), "pres": l_pres.item(), "attn": l_attn.item()}


def box_iou(a, b):
    lt = torch.maximum(a[:, :2], b[:, :2]); rb = torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(-1)  # noqa: E731
    return inter / (area(a) + area(b) - inter).clamp(min=1e-9)


def best_f1(probs, labels):
    best = (0.5, 0.0)
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        pred = probs >= t
        tp = (pred & (labels == 1)).sum(); fp = (pred & (labels == 0)).sum(); fn = (~pred & (labels == 1)).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


def auroc(probs, labels):
    pos, neg = probs[labels == 1], probs[labels == 0]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    order = np.argsort(np.concatenate([pos, neg]))
    ranks = np.empty(len(order)); ranks[order] = np.arange(1, len(order) + 1)
    return float((ranks[: len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))


@torch.no_grad()
def evaluate_dev(head, dev, bank, labels, text_emb, text_idx, device, args, bs=128):
    head.eval()
    ious, probs, ys = [], [], []
    for i in range(0, len(dev), bs):
        exs = dev[i:i + bs]
        feats, valid, text, _, pos, box, _ = batch(exs, bank, labels, text_emb, text_idx, device, args)
        out = head(feats, text, valid)
        if pos.any():
            ious += box_iou(out["box"][pos], box[pos]).tolist()
        probs += out["presence_logit"].sigmoid().tolist(); ys += [float(e["pos"]) for e in exs]
    head.train()
    probs, ys = np.array(probs), np.array(ys)
    thr, f1 = best_f1(probs, ys)
    return {"dev_box_iou": round(float(np.mean(ious)), 4) if ious else 0.0, "dev_f1": round(f1, 4),
            "dev_thr": thr, "dev_auroc": round(auroc(probs, ys), 4), "dev_n_pos": int(ys.sum())}


def epochs_for(n, args):
    return args.epochs if args.epochs else int(min(40, max(args.min_epochs, round(40 * 2000 / n))))


def train_one(name, n, pool_ex, dev_ex, bank, train_labels, dev_labels, text_emb, text_idx, device, args):
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    exs = [e for e in pool_ex if e["row"] < n]
    pos = [e for e in exs if e["pos"]]
    neg = [e for e in exs if not e["pos"]]
    n_neg = min(len(neg), int(round(args.neg_ratio * len(pos))))
    epochs = epochs_for(n, args)
    per_epoch = len(pos) + n_neg
    print(f"== {name}: {n} images, {len(exs)} examples, {len(pos)} positives, {len(neg)} negatives "
          f"({n_neg}/epoch), {epochs} epochs", flush=True)

    head = GroundingHead(d=args.d).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = epochs * ((per_epoch + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    run_dir = OUTPUTS / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "log.jsonl", "w")
    best, t0 = (-1.0, None), time.time()
    for ep in range(epochs):
        data = pos + random.sample(neg, n_neg)
        random.shuffle(data)
        parts, nb = {"l1": 0.0, "giou": 0.0, "pres": 0.0, "attn": 0.0}, 0
        for i in range(0, len(data), args.bs):
            feats, valid, text, target, p, box, maps = batch(data[i:i + args.bs], bank, train_labels, text_emb,
                                                             text_idx, device, args)
            loss, part = losses(head(feats, text, valid), target, p, box, maps, args)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step()
            for k in parts:
                parts[k] += part[k]
            nb += 1
        d = evaluate_dev(head, dev_ex, bank, dev_labels, text_emb, text_idx, device, args)
        score = (d["dev_box_iou"] + d["dev_f1"]) / 2
        rec = {"epoch": ep + 1, **{k: round(v / nb, 4) for k, v in parts.items()}, **d,
               "dev_select_score": round(score, 4), "elapsed_s": round(time.time() - t0, 1)}
        print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if score > best[0]:
            best = (score, rec)
            torch.save({"state_dict": head.state_dict(), "epoch": ep + 1, "presence_threshold": d["dev_thr"],
                        "args": {**vars(args), "d": args.d, "no_center_text": False, "n_images": n}},
                       run_dir / "head.pt")
    summary = {"name": name, "labels": args.labels, "dev_labels": args.dev_labels, "n_images": n,
               "n_train_examples": len(exs), "n_train_positives": len(pos), "neg_per_epoch": n_neg,
               "epochs": epochs, "best_epoch": best[1]["epoch"], "best": best[1],
               "dev_presence_threshold": best[1]["dev_thr"], "head_params": count_params(head),
               "train_time_s": round(time.time() - t0, 1), "device": str(device), "args": vars(args)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"train_{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps({k: summary[k] for k in ("name", "best_epoch", "dev_presence_threshold", "train_time_s")}), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", required=True, choices=["sam3", "coco"])
    ap.add_argument("--dev-labels", default=None, choices=["sam3", "coco"], help="default: same as --labels")
    ap.add_argument("--sizes", type=int, nargs="+", default=[2000, 5000, 10000, 20000])
    ap.add_argument("--prefix", default="fd")
    ap.add_argument("--tag", default="", help="suffix for ablations, e.g. _attnbox")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pos-thr", type=float, default=0.5, help="score >= this is a positive (box/where losses)")
    ap.add_argument("--hard-presence", action="store_true")
    ap.add_argument("--attn-target", default="top", choices=["top", "all", "box"])
    ap.add_argument("--neg-ratio", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=0, help="0 = 40 at 2K images, scaled down with size")
    ap.add_argument("--min-epochs", type=int, default=12)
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
    args = ap.parse_args()
    args.dev_labels = args.dev_labels or args.labels

    names = {n: f"{args.prefix}_{args.labels}_{n // 1000}k{args.tag}" + (f"_s{args.seed}" if args.seed else "")
             for n in args.sizes}
    todo = [n for n in args.sizes if not ((OUTPUTS / "runs" / names[n] / "head.pt").exists()
                                          and (RESULTS / f"train_{names[n]}.json").exists())]
    print("runs:", {names[n]: ("todo" if n in todo else "done, skipping") for n in args.sizes}, flush=True)
    if not todo:
        return
    n_max = max(todo)
    train_labels = Labels(args.labels, "pool", n_max)
    dev_labels = Labels(args.dev_labels, "dev")
    pool_ex, dev_ex = examples(train_labels, args.pos_thr), examples(dev_labels, args.pos_thr)

    sam = FrozenEfficientViTSam("l0")
    device = sam.device
    store = args.bank_store if args.bank_store != "auto" else ("cpu" if n_max > 8000 else "auto")
    imgs = [{**im, "image_id": im["image_id"]} for im in train_labels.images + dev_labels.images]
    bank = FeatureBank(sam, imgs, device, store=store)
    del sam
    torch.cuda.empty_cache() if device.type == "cuda" else None
    text_idx, text_emb = load_text_embeddings(center=True)
    for n in sorted(todo):
        train_one(names[n], n, pool_ex, dev_ex, bank, train_labels, dev_labels, text_emb, text_idx, device, args)


if __name__ == "__main__":
    main()
