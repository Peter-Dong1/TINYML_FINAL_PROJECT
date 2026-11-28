"""Train the grounding head on frozen EfficientViT-SAM features (proposal §3.2, eq. 2).

    L = λ_box (λ_l1 L1 + λ_giou GIoU)(b̂, b_target)  on retained positives
      + λ_pres BCE(ŝ, y)                             on positives and negatives
      + λ_attn (-log attention mass inside b_target)  on retained positives  (auxiliary; same labels)
      + λ_mask (BCE + Dice)(D(F, b̂), m_target)         on retained positives  (--w-mask > 0)

Mask loss through the frozen decoder (--w-mask): the predicted box b̂ is passed through the frozen
EfficientViT-SAM prompt encoder + mask decoder D (differentiable, weights stay frozen), and the
resulting mask is compared with a target mask, so the head learns the box the decoder segments
best rather than only imitating the label box. --mask-target:
  decoded   D(F, b_target) thresholded: the decoder's own mask from the supervision box. Needs no
            mask labels, so it works for teacher supervision with only cached teacher boxes.
  gt        human COCO mask (only for --supervision human).

Supervision (--supervision):
  human          COCO boxes
  sam3 | groundingdino | <any teacher>   cached boxes from data/teacher_boxes/{teacher}_{split}.jsonl;
                 positives whose teacher score < --teacher-thr (or no box) are dropped from the box
                 loss *and* from presence (the proposal skips them), negatives are all kept.
--retain-from <teacher>  restrict human-supervised training to the positives that teacher retained,
                 so "Ours (human)" and "Ours (teacher)" see exactly the same pairs (proposal §4.1).
--teacher-thr auto   read the threshold chosen on dev by scripts/teacher_reliability.py.

Model selection: highest mean(dev box IoU, dev presence accuracy@0.5), with dev boxes from the same
supervision source (dev labels of a teacher run never use human boxes). The presence threshold is then picked on dev (max F1).

Outputs: outputs/runs/<name>/{head.pt, log.jsonl}  and  results/train_<name>.json

Usage:
    python scripts/train_head.py --supervision human --name human
    python scripts/train_head.py --supervision sam3 --teacher-thr auto --name sam3
    python scripts/train_head.py --supervision human --retain-from sam3 --teacher-thr auto --name human_matched
"""

import argparse
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from torchvision.ops import generalized_box_iou_loss  # noqa: E402

from tgsam.data import gt_mask, load_pairs, load_teacher_boxes  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.features import FeatureBank, load_text_embeddings  # noqa: E402
from tgsam.head import GroundingHead, attention_in_box_loss, count_params  # noqa: E402
from tgsam.paths import OUTPUTS  # noqa: E402

RESULTS = ROOT / "results"


def teacher_threshold(teacher: str, thr: str) -> float:
    if thr != "auto":
        return float(thr)
    f = RESULTS / f"teacher_{teacher}_dev.json"
    if not f.exists():
        raise FileNotFoundError(f"{f} missing — run scripts/teacher_reliability.py --teacher {teacher}")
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


MASK_RES = 256  # low-res decoder output covers the padded square input, same frame as the boxes


class GtMaskTargets:
    """Human masks resampled to the decoder's 256x256 low-res frame (padded square), uint8 0-255."""

    def __init__(self, pairs, device):
        cache = OUTPUTS / "mask_targets.pt"
        store = torch.load(cache, weights_only=True) if cache.exists() else {}
        todo = [p for p in pairs if p["label"] == 1 and p["pair_id"] not in store]
        for p in todo:
            m = torch.from_numpy(gt_mask(p)).float()
            L = max(m.shape)
            m = F.pad(m, (0, L - m.shape[1], 0, L - m.shape[0]))[None, None]
            store[p["pair_id"]] = (F.interpolate(m, (MASK_RES, MASK_RES), mode="area")[0, 0] * 255).round().to(torch.uint8)
        if todo:
            torch.save(store, cache)
        ids = [p["pair_id"] for p in pairs if p["label"] == 1]
        self.index = {k: i for i, k in enumerate(ids)}
        self.masks = torch.stack([store[k] for k in ids]).to(device)

    def get(self, pair_ids):
        idx = torch.tensor([self.index[k] for k in pair_ids], device=self.masks.device)
        return self.masks.index_select(0, idx).float() / 255


def mask_target(sam, feats, tgt, batch, has, mode, gt_targets):
    if mode == "gt":
        return gt_targets.get([p["pair_id"] for p, h in zip(batch, has.tolist()) if h])
    with torch.no_grad():
        return (sam.decode_logits(feats[has], tgt[has]) > 0).float()


def mask_loss(logits, target):
    bce = F.binary_cross_entropy_with_logits(logits, target)
    p = logits.sigmoid().flatten(1); t = target.flatten(1)
    dice = 1 - (2 * (p * t).sum(-1) + 1) / (p.sum(-1) + t.sum(-1) + 1)
    return bce + dice.mean()


def soft_mask_iou(logits, target):
    p, t = logits > 0, target >= 0.5
    inter = (p & t).flatten(1).sum(-1).float(); union = (p | t).flatten(1).sum(-1).float()
    return (inter / union.clamp(min=1)).tolist()


def losses(out, label, tgt, has, w, mask_logits=None, mask_tgt=None):
    l_pres = F.binary_cross_entropy_with_logits(out["presence_logit"], label)
    if has.any():
        pb, tb = out["box"][has], tgt[has]
        l_l1 = F.l1_loss(pb, tb, reduction="none").sum(-1).mean()
        l_giou = generalized_box_iou_loss(pb, tb, reduction="mean")
        l_attn = attention_in_box_loss(out["attn"][has], tb)
    else:
        l_l1 = l_giou = l_attn = torch.zeros((), device=label.device)
    l_mask = mask_loss(mask_logits, mask_tgt) if mask_logits is not None else torch.zeros((), device=label.device)
    total = w.box * (w.l1 * l_l1 + w.giou * l_giou) + w.pres * l_pres + w.attn * l_attn + w.mask * l_mask
    return total, {"l1": l_l1.item(), "giou": l_giou.item(), "pres": l_pres.item(), "attn": l_attn.item(),
                   "mask": l_mask.item()}


def box_iou_norm(a, b):
    lt = torch.maximum(a[:, :2], b[:, :2]); rb = torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).clamp(min=0).prod(-1)  # noqa: E731
    return inter / (area(a) + area(b) - inter).clamp(min=1e-9)


@torch.no_grad()
def evaluate(head, data, bank, text_idx, text_emb, device, w, bs=32, sam=None, mask_mode=None, gt_targets=None):
    """Returns dev loss, box IoU vs target boxes, mask IoU vs mask targets (None without --w-mask),
    presence probabilities and labels."""
    head.eval()
    tot, n, ious, mious, probs, labels = 0.0, 0, [], [], [], []
    for i in range(0, len(data), bs):
        batch = data[i:i + bs]
        feats, valid, text, label, tgt, has = batch_tensors(batch, bank, text_idx, text_emb, device)
        out = head(feats, text, valid)
        ml = mt = None
        if w.mask > 0 and has.any():
            mt = mask_target(sam, feats, tgt, batch, has, mask_mode, gt_targets)
            ml = sam.decode_logits(feats[has], out["box"][has])
            mious += soft_mask_iou(ml, mt)
        loss, _ = losses(out, label, tgt, has, w, ml, mt)
        tot += loss.item() * len(batch); n += len(batch)
        if has.any():
            ious += box_iou_norm(out["box"][has], tgt[has]).tolist()
        probs += out["presence_logit"].sigmoid().tolist(); labels += label.tolist()
    head.train()
    free_cache(device)
    return (tot / n, float(np.mean(ious)) if ious else 0.0, float(np.mean(mious)) if mious else None,
            np.array(probs), np.array(labels))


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
    ap.add_argument("--w-mask", type=float, default=0.0, help="mask loss through the frozen decoder (0 = off)")
    ap.add_argument("--mask-target", choices=["decoded", "gt"], default="decoded")
    ap.add_argument("--no-center-text", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--limit-images", type=int, default=None, help="debug: use only N train images")
    args = ap.parse_args()
    name = args.name or args.supervision
    w = argparse.Namespace(box=args.w_box, l1=args.w_l1, giou=args.w_giou, pres=args.w_pres, attn=args.w_attn,
                           mask=args.w_mask)
    if args.w_mask > 0 and args.mask_target == "gt" and args.supervision != "human":
        sys.exit("--mask-target gt uses human masks; with teacher supervision use --mask-target decoded")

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

    t0 = time.time(); stamp = lambda m: print(f"[{time.time() - t0:7.1f}s] {m}", flush=True)  # noqa: E731
    sam = FrozenEfficientViTSam(args.variant)
    device = sam.device
    bank = FeatureBank(sam, train + dev, device)
    stamp("features encoded")
    free_cache(device)
    text_idx, text_emb = load_text_embeddings(center=not args.no_center_text)
    gt_targets = GtMaskTargets(train + dev, device) if args.w_mask > 0 and args.mask_target == "gt" else None
    stamp("mask targets ready")
    ev = dict(sam=sam, mask_mode=args.mask_target, gt_targets=gt_targets)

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
        parts = {"l1": 0.0, "giou": 0.0, "pres": 0.0, "attn": 0.0, "mask": 0.0}; nb = 0
        for i in range(0, len(train), args.bs):
            batch = train[i:i + args.bs]
            feats, valid, text, label, tgt, has = batch_tensors(batch, bank, text_idx, text_emb, device)
            out = head(feats, text, valid)
            ml = mt = None
            if w.mask > 0 and has.any():
                mt = mask_target(sam, feats, tgt, batch, has, args.mask_target, gt_targets)
                ml = sam.decode_logits(feats[has], out["box"][has])
            loss, part = losses(out, label, tgt, has, w, ml, mt)
            opt.zero_grad(set_to_none=True); loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0)
            opt.step(); sched.step()
            for k in parts:
                parts[k] += part[k]
            nb += 1
            if w.mask > 0 and nb % 25 == 0:
                free_cache(device)  # varying positive counts per batch otherwise grow the MPS cache into swap
        dev_loss, dev_iou, dev_miou, probs, labels = evaluate(head, dev, bank, text_idx, text_emb, device, w, **ev)
        acc = float(((probs >= 0.5) == labels).mean())
        rec = {"epoch": ep + 1, **{k: round(v / nb, 4) for k, v in parts.items()},
               "dev_loss": round(dev_loss, 4), "dev_box_iou": round(dev_iou, 4), "dev_presence_acc@0.5": round(acc, 4),
               "elapsed_s": round(time.time() - t_start, 1)}
        if dev_miou is not None:
            rec["dev_mask_iou"] = round(dev_miou, 4)
        print(json.dumps(rec)); log.write(json.dumps(rec) + "\n"); log.flush()
        # selection: mean of dev localisation quality and dev presence accuracy; with the mask loss the
        # box is no longer meant to copy the target, so localisation is scored by mask IoU vs the target
        score = ((dev_miou if dev_miou is not None else dev_iou) + acc) / 2
        rec["dev_select_score"] = round(score, 4)
        if score > best[0]:
            best = (score, rec)
            torch.save({"state_dict": head.state_dict(), "args": vars(args), "epoch": ep + 1}, run_dir / "head.pt")

    stamp("training done")
    ckpt = torch.load(run_dir / "head.pt", map_location=device, weights_only=False)
    head.load_state_dict(ckpt["state_dict"])
    _, dev_iou, _, probs, labels = evaluate(head, dev, bank, text_idx, text_emb, device, w, **ev)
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
