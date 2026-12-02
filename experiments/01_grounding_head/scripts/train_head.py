"""Train the grounding head on frozen EfficientViT-SAM features (proposal §3.2, eq. 2).

    L = λ_box (λ_l1 L1 + λ_giou GIoU)(b̂, b_target)  on retained positives
      + λ_pres BCE(ŝ, y)                             on positives and negatives
      + λ_attn (-log attention mass inside b_target)  on retained positives  (auxiliary; same labels)

Supervision (--supervision):
  human          COCO boxes
  sam3 | groundingdino | <any teacher>   cached boxes from data/teacher_boxes/{teacher}_{split}.jsonl;
                 positives whose teacher score < --teacher-thr (or no box) are dropped from the box
                 loss *and* from presence (the proposal skips them), negatives are all kept.
--retain-from <teacher>  restrict human-supervised training to the positives that teacher retained,
                 so "Ours (human)" and "Ours (teacher)" see exactly the same pairs (proposal §4.1).
--teacher-thr auto   read the threshold chosen on dev by experiments/01_grounding_head/scripts/teacher_reliability.py.

Model selection: highest mean(dev box IoU, dev presence accuracy@0.5), with dev boxes from the same
supervision source (dev labels of a teacher run never use human boxes). The presence threshold is then picked on dev (max F1).

Outputs: outputs/runs/<name>/{head.pt, log.jsonl}  and  results/train_<name>.json

Usage:
    python experiments/01_grounding_head/scripts/train_head.py --supervision human --name human
    python experiments/01_grounding_head/scripts/train_head.py --supervision sam3 --teacher-thr auto --name sam3
    python experiments/01_grounding_head/scripts/train_head.py --supervision human --retain-from sam3 --teacher-thr auto --name human_matched
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.ops import generalized_box_iou_loss  # noqa: E402

from tgsam.data import load_pairs, load_teacher_boxes  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.features import FeatureBank, load_text_embeddings  # noqa: E402
from tgsam.head import GroundingHead, attention_in_box_loss, count_params  # noqa: E402
from tgsam.paths import OUTPUTS  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


def teacher_threshold(teacher: str, thr: str) -> float:
    if thr != "auto":
        return float(thr)
    f = RESULTS / f"teacher_{teacher}_dev.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing — run experiments/01_grounding_head/scripts/teacher_reliability.py --teacher {teacher}")
    return json.loads(f.read_text())["chosen_threshold"]


def attach_targets(pairs, split, supervision, retain_from, thr):
    """Return training examples: dicts with 'target' (xyxy px or None) and 'label'."""
    teacher = None if supervision == "human" else supervision
    keep_src = teacher or retain_from
    cache = load_teacher_boxes(keep_src, split) if keep_src else None
    out, dropped = [], {"small": 0, "medium": 0, "large": 0}
    for p in pairs:
        if p["label"] == 0:
            out.append({**p, "target": None})
            continue
        if cache is not None:
            r = cache.get(p["pair_id"])
            if r is None or r["box_xyxy"] is None or (r["score"] or 0) < thr:
                dropped[p["size"]] += 1
                continue
        target = cache[p["pair_id"]]["box_xyxy"] if teacher else p["bbox_xyxy"]
        out.append({**p, "target": target})
    return out, dropped


def batch_tensors(batch, bank, text_idx, text_emb, device):
    feats, valid = bank.get([p["image_id"] for p in batch])
    text = text_emb[[text_idx[p["category"]] for p in batch]].to(device)
    label = torch.tensor([p["label"] for p in batch], dtype=torch.float32)
    tgt = torch.tensor([[c / max(p["width"], p["height"]) for c in p["target"]] if p["target"] is not None
                        else [0.0] * 4 for p in batch])
    has = torch.tensor([p["target"] is not None for p in batch])
    return feats, valid, text, label.to(device), tgt.to(device), has.to(device)


def losses(out, label, tgt, has, w):
    l_pres = F.binary_cross_entropy_with_logits(out["presence_logit"], label)
    if has.any():
        pb, tb = out["box"][has], tgt[has]
        l_l1 = F.l1_loss(pb, tb, reduction="none").sum(-1).mean()
        l_giou = generalized_box_iou_loss(pb, tb, reduction="mean")
        l_attn = attention_in_box_loss(out["attn"][has], tb)
    else:
        l_l1 = l_giou = l_attn = torch.zeros((), device=label.device)
    total = w.box * (w.l1 * l_l1 + w.giou * l_giou) + w.pres * l_pres + w.attn * l_attn
    return total, {"l1": l_l1.item(), "giou": l_giou.item(), "pres": l_pres.item(), "attn": l_attn.item()}


def box_iou_norm(a, b):
    lt = torch.maximum(a[:, :2], b[:, :2]); rb = torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(-1)  # noqa: E731
    return inter / (area(a) + area(b) - inter).clamp(min=1e-9)


@torch.no_grad()
def evaluate(head, data, bank, text_idx, text_emb, device, w, bs=32):
    head.eval()
    tot, n, ious, probs, labels = 0.0, 0, [], [], []
    for i in range(0, len(data), bs):
        batch = data[i:i + bs]
        feats, valid, text, label, tgt, has = batch_tensors(batch, bank, text_idx, text_emb, device)
        out = head(feats, text, valid)
        loss, _ = losses(out, label, tgt, has, w)
        tot += loss.item() * len(batch); n += len(batch)
        if has.any():
            ious += box_iou_norm(out["box"][has], tgt[has]).tolist()
        probs += out["presence_logit"].sigmoid().tolist(); labels += label.tolist()
    head.train()
    free_cache(device)
    return tot / n, float(np.mean(ious)) if ious else 0.0, np.array(probs), np.array(labels)


def free_cache(device):
    """The MPS caching allocator otherwise holds several GB of freed activations (swap on 18 GB Macs)."""
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def best_f1_threshold(probs, labels):
    best = (0.5, -1.0)
    for t in np.linspace(0.05, 0.95, 91):
        pred = probs >= t
        tp = (pred & (labels == 1)).sum(); fp = (pred & (labels == 0)).sum(); fn = (~pred & (labels == 1)).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--supervision", default="human")
    ap.add_argument("--retain-from", default=None)
    ap.add_argument("--teacher-thr", default="auto")
    ap.add_argument("--name", default=None)
    ap.add_argument("--variant", default="l0")
    ap.add_argument("--d", type=int, default=128)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--bs", type=int, default=32)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--w-box", type=float, default=1.0)
    ap.add_argument("--w-l1", type=float, default=5.0)
    ap.add_argument("--w-giou", type=float, default=2.0)
    ap.add_argument("--w-pres", type=float, default=1.0)
    ap.add_argument("--w-attn", type=float, default=1.0, help="auxiliary: attention mass inside target box")
    ap.add_argument("--no-center-text", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-images", type=int, default=None, help="debug: use only N train images")
    args = ap.parse_args()
    name = args.name or args.supervision
    w = argparse.Namespace(box=args.w_box, l1=args.w_l1, giou=args.w_giou, pres=args.w_pres, attn=args.w_attn)

    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)
    src = None if args.supervision == "human" else args.supervision
    thr = teacher_threshold(src or args.retain_from, args.teacher_thr) if (src or args.retain_from) else None

    train_pairs, dev_pairs = load_pairs("train"), load_pairs("dev")
    if args.limit_images:
        keep = set(sorted({p["image_id"] for p in train_pairs})[: args.limit_images])
        train_pairs = [p for p in train_pairs if p["image_id"] in keep]
    train, dropped_tr = attach_targets(train_pairs, "train", args.supervision, args.retain_from, thr)
    dev, dropped_dev = attach_targets(dev_pairs, "dev", args.supervision, args.retain_from, thr)
    n_pos = sum(p["label"] for p in train)
    print(f"train: {len(train)} pairs ({n_pos} pos), dropped positives {dropped_tr}; dev: {len(dev)} pairs")

    sam = FrozenEfficientViTSam(args.variant)
    device = sam.device
    bank = FeatureBank(sam, train + dev, device)
    free_cache(device)
    text_idx, text_emb = load_text_embeddings(center=not args.no_center_text)

    head = GroundingHead(d=args.d).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=args.lr, weight_decay=args.wd)
    steps = args.epochs * ((len(train) + args.bs - 1) // args.bs)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=args.lr, total_steps=steps, pct_start=0.05)

    run_dir = OUTPUTS / "runs" / name
    run_dir.mkdir(parents=True, exist_ok=True)
    log = open(run_dir / "log.jsonl", "w")
    best = (-1.0, None)
    t_start = time.time()
    for ep in range(args.epochs):
        random.shuffle(train)
        parts = {"l1": 0.0, "giou": 0.0, "pres": 0.0, "attn": 0.0}; nb = 0
        for i in range(0, len(train), args.bs):
            feats, valid, text, label, tgt, has = batch_tensors(train[i:i + args.bs], bank, text_idx, text_emb, device)
            loss, part = losses(head(feats, text, valid), label, tgt, has, w)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step()
            for k in parts:
                parts[k] += part[k]
            nb += 1
        dev_loss, dev_iou, probs, labels = evaluate(head, dev, bank, text_idx, text_emb, device, w)
        acc = float(((probs >= 0.5) == labels).mean())
        rec = {"epoch": ep + 1, **{k: round(v / nb, 4) for k, v in parts.items()},
               "dev_loss": round(dev_loss, 4), "dev_box_iou": round(dev_iou, 4), "dev_presence_acc@0.5": round(acc, 4),
               "elapsed_s": round(time.time() - t_start, 1)}
        print(json.dumps(rec)); log.write(json.dumps(rec) + "\n"); log.flush()
        score = (dev_iou + acc) / 2  # selection: mean of dev box IoU and dev presence accuracy
        rec["dev_select_score"] = round(score, 4)
        if score > best[0]:
            best = (score, rec)
            torch.save({"state_dict": head.state_dict(), "args": vars(args), "epoch": ep + 1}, run_dir / "head.pt")

    ckpt = torch.load(run_dir / "head.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["state_dict"])
    _, dev_iou, probs, labels = evaluate(head, dev, bank, text_idx, text_emb, device, w)
    pres_thr, pres_f1 = best_f1_threshold(probs, labels)
    ckpt["presence_threshold"] = pres_thr
    torch.save(ckpt, run_dir / "head.pt")

    summary = {
        "name": name, "supervision": args.supervision, "retain_from": args.retain_from, "teacher_thr": thr,
        "n_train_pairs": len(train), "n_train_positives": n_pos, "dropped_train_positives": dropped_tr,
        "dropped_dev_positives": dropped_dev, "head_params": count_params(head),
        "best_epoch": ckpt["epoch"], "best": best[1], "dev_presence_threshold": pres_thr, "dev_presence_f1": round(pres_f1, 4),
        "train_time_s": round(time.time() - t_start, 1), "device": str(device), "args": vars(args),
    }
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"train_{name}.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
