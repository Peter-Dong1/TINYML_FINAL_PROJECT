"""Train the fine-tuned student (src/tgsam/ft.py, experiments/02_detr_decoder/README.md): GroundingDecoder on top of the
EfficientViT-SAM L0 image encoder, optionally fine-tuning the encoder with a feature-preservation loss
against a frozen copy of itself, and optionally a mask loss through the frozen prompt encoder + decoder.

Training data (--labels sam3 is label-free in the box sense: every box is a SAM 3 box):
  * curated train pairs (data/pairs/train.jsonl, 2,000 images): positives with the cached SAM 3 teacher
    box, kept if the teacher score >= the dev-chosen threshold (results/teacher_sam3_dev.json, 0.44),
    exactly the pairs the `final` "head on SAM 3 boxes" saw; all negative pairs. Presence target 1/0.
    Other categories of these images use the SAM 3 pool labels below.
  * SAM 3 pool labels (data/distill/sam3_pool.jsonl, 20K COCO train2017 images): per image x category,
    single-instance positives (top score >= --pos-thr and 2nd instance < --second-max; soft presence
    target = SAM 3 score, box = top instance) and confident negatives (score < --neg-max).
  --labels coco: same images, human COCO boxes (curated positives all kept, pool = coco_pool with
    exactly one instance) -- run D, the "distillation vs human labels" control.
Each epoch: every image with a usable positive (<= --max-pos queries each, plus as many negatives from
the same image, i.e. negatives where another tabletop category is present), plus --neg-img-frac x as
many negative-only images (weighted 3:1 towards images where some tabletop category scores >= 0.5).
Augmentation: hflip, scale jitter (long side 512 * U[--min-scale, 1], padded), colour jitter.

Losses: decoder (per layer, best-query matching: L1 + GIoU + focal on query scores), presence BCE on the
max query logit, proposal focal + box losses; --w-feat MSE(F_ft, F_frozen) when the encoder trains;
--w-mask BCE+Dice between decode(F_ft, predicted box) and (decode(F_frozen, label box) > 0).

Model selection: SAM 3-labelled dev (300 images x 5 categories, single-instance positives + confident
negatives; label-free): mean(box mIoU, best presence F1). Human dev pairs are logged for reference
(box mIoU, e2e/cond mask mIoU at the SAM 3-dev threshold, and GT-box -> fine-tuned features -> frozen
decoder mIoU, the "segmentation preserved" check).

Outputs: outputs/runs_ft/<name>/{best.pt,last.pt,log.jsonl,done.json}, results/train_ft_<name>.json.
Resumable: reruns continue from last.pt; --max-hours stops cleanly (exit 0, no done.json) for chaining.

Usage:
    python experiments/02_detr_decoder/scripts/train_ft.py --name A --freeze-encoder --epochs 40
    python experiments/02_detr_decoder/scripts/train_ft.py --name B --epochs 40 --w-feat 1.0
    python experiments/02_detr_decoder/scripts/train_ft.py --name C --epochs 40 --w-feat 1.0 --w-mask 1.0
    python experiments/02_detr_decoder/scripts/train_ft.py --name D --labels coco --epochs 40 --w-feat 1.0
"""

import argparse
import copy
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision.transforms import ColorJitter  # noqa: E402

from tgsam.data import box_iou, gt_mask, load_image, load_pairs, load_teacher_boxes, mask_iou  # noqa: E402
from tgsam.distill import CATS, Labels  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.features import load_text_embeddings  # noqa: E402
from tgsam.ft import (FTSystem, GroundingDecoder, count_params, decode_logits, decoder_losses,  # noqa: E402
                      encode_parts, mask_loss, preprocess, set_bn_eval)
from tgsam.paths import OUTPUTS, image_path  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"
RUNS = OUTPUTS / "runs_ft"


# ---------------------------------------------------------------- data

def clamp_box(b, L):
    b = [min(max(v / L, 0.0), 1.0) for v in b[:4]]
    return b if b[2] > b[0] and b[3] > b[1] else None


def dedupe(boxes, thr):
    """Greedy NMS on boxes already sorted by score: drop a box with IoU >= thr to a kept one."""
    keep = []
    for b in boxes:
        if all(box_iou(b, k) < thr for k in keep):
            keep.append(b)
    return keep


def build_train(args):
    """List of image records {file_name, coco_split, width, height, image_id, pos: [q], neg: [q], ctx}.
    A query q = {cat, box (first target, normalised xyxy), boxes (all targets), pres, score}."""
    imgs, pool_inst = {}, {}
    multi = args.pos_mode == "multi"
    per_set = {}
    for set_name in args.pool_sets.split(","):
        lab = Labels(args.labels, set_name)
        n_pos0 = 0
        for im, rec in zip(lab.images, lab.recs):
            L = max(im["width"], im["height"])
            pos, neg = {}, {}
            for c in CATS:
                r = rec["cats"][c]
                s, inst = r["score"], r["inst"]
                if set_name == "pool":
                    pool_inst[(im["image_id"], c)] = inst
                if args.labels == "sam3":
                    s2 = inst[1][4] if len(inst) > 1 else 0.0
                    ok = s >= args.pos_thr and len(inst) > 0 and (multi or s2 < args.second_max)
                else:
                    ok = len(inst) == 1 or (multi and len(inst) > 1)
                if ok:
                    if multi:
                        raw = [i[:4] for i in inst if args.labels != "sam3" or i[4] >= args.multi_thr]
                        bs = [b for b in (clamp_box(x, L) for x in dedupe(raw, args.dedupe_iou)) if b is not None]
                        bs = bs[: args.max_targets]
                    else:
                        b = clamp_box(inst[0], L)
                        bs = [b] if b is not None else []
                    if bs:
                        pos[c] = {"cat": c, "box": bs[0], "boxes": bs,
                                  "pres": float(min(1.0, s)) if args.labels == "sam3" else 1.0}
                elif s < args.neg_max:
                    neg[c] = {"cat": c, "box": None, "pres": 0.0, "score": float(s)}
            n_pos0 += len(pos)
            ctx = any(rec["cats"][c]["score"] >= 0.5 for c in CATS)
            assert im["image_id"] not in imgs, f"image {im['image_id']} in two pool sets"
            imgs[im["image_id"]] = {**{k: im[k] for k in ("image_id", "file_name", "coco_split", "width", "height")},
                                    "pos": pos, "neg": neg, "ctx": ctx, "set": set_name}
        per_set[set_name] = {"images": len(lab.images), "positives": n_pos0}
        del lab
    # curated train pairs override the pool labels of their (image, category)
    teacher = load_teacher_boxes("sam3", "train") if args.labels == "sam3" else None
    thr = json.loads((ROOT / "experiments/01_grounding_head/results/teacher_sam3_dev.json").read_text())["chosen_threshold"]
    n_drop = 0
    for p in load_pairs("train"):
        r = imgs[p["image_id"]]
        c = p["category"]
        r["pos"].pop(c, None); r["neg"].pop(c, None)
        L = max(p["width"], p["height"])
        if p["label"] == 0:
            r["neg"][c] = {"cat": c, "box": None, "pres": 0.0, "score": 0.0}
            continue
        if teacher is not None:
            t = teacher[p["pair_id"]]
            if t["box_xyxy"] is None or (t["score"] or 0) < thr:
                n_drop += 1
                continue
            raw = t["box_xyxy"]
        else:
            raw = p["bbox_xyxy"]
        b = clamp_box(raw, L)
        if b is not None:
            bs = [b]
            if multi:   # the curated box first, then the other SAM 3 instances of the pool labels
                extra = [i[:4] for i in pool_inst.get((p["image_id"], c), [])
                         if args.labels != "sam3" or i[4] >= args.multi_thr]
                bs = [x for x in (clamp_box(x, L) for x in dedupe([raw[:4]] + extra, args.dedupe_iou))
                      if x is not None][: args.max_targets]
            r["pos"][c] = {"cat": c, "box": b, "boxes": bs, "pres": 1.0}
    out = list(imgs.values())
    for r in out:
        r["pos"], r["neg"] = list(r["pos"].values()), list(r["neg"].values())
    ntg = [len(q["boxes"]) for r in out for q in r["pos"]]
    stats = {"pool_sets": args.pool_sets, "pos_mode": args.pos_mode, "per_set": per_set,
             "images": len(out), "pos_images": sum(1 for r in out if r["pos"]),
             "positives": sum(len(r["pos"]) for r in out), "negatives": sum(len(r["neg"]) for r in out),
             "targets": int(sum(ntg)), "multi_target_positives": int(sum(n > 1 for n in ntg)),
             "curated_teacher_dropped": n_drop, "teacher_thr": thr}
    return out, stats


def wsample(rng, lst, k, hard):
    """k items without replacement; hard > 0 weights negatives by 1 + hard * SAM 3 score (hard negatives:
    the category scored close to the negative threshold). hard == 0: uniform (original behaviour)."""
    k = min(k, len(lst))
    if hard <= 0 or k == 0:
        return rng.sample(lst, k)
    keys = [rng.random() ** (1.0 / (1.0 + hard * q.get("score", 0.0))) for q in lst]
    order = sorted(range(len(lst)), key=lambda i: -keys[i])
    return [lst[i] for i in order[:k]]


def epoch_items(train, args, rng):
    items = []
    pos_imgs = [r for r in train if r["pos"]]
    for r in pos_imgs:
        ps = rng.sample(r["pos"], min(len(r["pos"]), args.max_pos))
        ns = wsample(rng, r["neg"], len(ps), args.hard_neg)
        items.append((r, ps + ns))
    neg_only = [r for r in train if not r["pos"] and r["neg"]]
    n = min(len(neg_only), int(args.neg_img_frac * len(pos_imgs)))
    if n:
        w = np.array([3.0 if r["ctx"] else 1.0 for r in neg_only])
        idx = np.random.default_rng(rng.randrange(1 << 30)).choice(len(neg_only), n, replace=False, p=w / w.sum())
        for i in idx:
            r = neg_only[i]
            items.append((r, wsample(rng, r["neg"], args.max_pos, args.hard_neg)))
    rng.shuffle(items)
    return items


class TrainSet(Dataset):
    def __init__(self, items, args, seed):
        self.items, self.args, self.seed = items, args, seed
        self.jitter = ColorJitter(0.3, 0.3, 0.3, 0.02)

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        r, qs = self.items[i]
        rng = random.Random(self.seed * 1000003 + i)
        img = Image.open(image_path(r["file_name"], r["coco_split"])).convert("RGB")
        a = self.args
        if a.aug:
            if rng.random() < 0.8:
                torch.manual_seed(rng.randrange(1 << 30))
                img = self.jitter(img)
            flip = rng.random() < 0.5
            s = rng.uniform(a.min_scale, 1.0) if rng.random() < 0.5 else 1.0
        else:
            flip, s = False, 1.0
        if flip:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        x, rh, rw = preprocess(img, long_side=int(round(512 * s)))
        s_eff = max(rh, rw) / 512                      # boxes are normalised by the long side
        wn = rw / 512
        K = max([len(q.get("boxes") or [q["box"]]) for q in qs if q["box"] is not None] or [1])
        boxes, tmask, pres, pos, cats = [], [], [], [], []
        for q in qs:
            bs = (q.get("boxes") or [q["box"]]) if q["box"] is not None else []
            row = []
            for b in bs:
                b = [v * s_eff for v in b]
                if flip:
                    b = [wn - b[2], b[1], wn - b[0], b[3]]
                row.append(b)
            tmask.append([True] * len(row) + [False] * (K - len(row)))
            boxes.append(row + [[0.0] * 4] * (K - len(row)))
            pos.append(q["box"] is not None); pres.append(q["pres"]); cats.append(CATS.index(q["cat"]))
        return x, torch.tensor([rh, rw], dtype=torch.float32), torch.tensor(boxes), torch.tensor(pres), \
            torch.tensor(pos), torch.tensor(cats), torch.tensor(tmask, dtype=torch.uint8)


def collate(batch):
    """boxes (E,K,4) and target mask (E,K), K = most targets of any query in the batch (valid first)."""
    xs = torch.stack([b[0] for b in batch])
    idx = torch.cat([torch.full((len(b[2]),), i, dtype=torch.long) for i, b in enumerate(batch)])
    hw = torch.stack([b[1] for b in batch])[idx]
    K = max(b[2].shape[1] for b in batch)
    boxes = torch.cat([F.pad(b[2], (0, 0, 0, K - b[2].shape[1])) for b in batch])
    tmask = torch.cat([F.pad(b[6], (0, K - b[6].shape[1])) for b in batch]).bool()
    return xs, idx, hw, boxes, torch.cat([b[3] for b in batch]), \
        torch.cat([b[4] for b in batch]), torch.cat([b[5] for b in batch]), tmask


# ---------------------------------------------------------------- dev evaluation

def dev_sets(args):
    """SAM 3 (or coco) dev labels as {image_id: {cat: (box_px|None, is_pos)}} and human dev pairs."""
    lab = Labels(args.labels, "dev")
    sel = {}
    for im, rec in zip(lab.images, lab.recs):
        d = {}
        for c in CATS:
            r = rec["cats"][c]
            s, inst = r["score"], r["inst"]
            s2 = inst[1][4] if len(inst) > 1 else 0.0
            single = (s >= args.pos_thr and s2 < args.second_max and len(inst) > 0) if args.labels == "sam3" \
                else len(inst) == 1
            if single:
                d[c] = (inst[0][:4], True)
            elif s < args.neg_max:
                d[c] = (None, False)
        sel[im["image_id"]] = (im, d)
    human = defaultdict(list)
    for p in load_pairs("dev"):
        human[p["image_id"]].append(p)
    return sel, human


def best_f1(probs, labels):
    best = (0.5, 0.0)
    for t in np.round(np.arange(0.01, 1.0, 0.01), 2):
        pred = probs >= t
        tp = (pred & (labels == 1)).sum(); fp = (pred & (labels == 0)).sum(); fn = (~pred & (labels == 1)).sum()
        f1 = 2 * tp / max(1, 2 * tp + fp + fn)
        if f1 > best[1]:
            best = (float(t), float(f1))
    return best


@torch.no_grad()
def evaluate_dev(system, sel, human, gt_cache, full=True):
    sam = system.sam
    s_iou, s_prob, s_y = [], [], []
    h_rows = []
    for iid, (im, d) in sel.items():
        img = load_image(im)
        H, W = im["height"], im["width"]
        f, s1 = system.encode(img)
        boxes, probs = system.query(f, s1, H, W, CATS)
        for k, c in enumerate(CATS):
            if c in d:
                b, is_pos = d[c]
                s_prob.append(probs[k]); s_y.append(int(is_pos))
                if is_pos:
                    s_iou.append(box_iou(boxes[k], b))
        for p in human.get(iid, []):
            k = CATS.index(p["category"])
            row = {"label": p["label"], "prob": probs[k], "size": p.get("size")}
            if p["label"] == 1 and full:
                gt = gt_cache.setdefault(p["pair_id"], gt_mask(p))
                row["box_iou"] = box_iou(boxes[k], p["bbox_xyxy"])
                row["cond"] = mask_iou(sam.decode_box(boxes[k])[0], gt)
                row["gtbox"] = mask_iou(sam.decode_box(p["bbox_xyxy"])[0], gt)
            h_rows.append(row)
    s_prob, s_y = np.array(s_prob), np.array(s_y)
    thr, f1 = best_f1(s_prob, s_y)
    out = {"dev_box_iou": round(float(np.mean(s_iou)), 4), "dev_f1": round(f1, 4), "dev_thr": thr,
           "dev_n_pos": int(s_y.sum()), "dev_n": int(len(s_y))}
    hp = np.array([r["prob"] for r in h_rows]); hy = np.array([r["label"] for r in h_rows])
    pred = hp >= thr
    tp = (pred & (hy == 1)).sum(); fp = (pred & (hy == 0)).sum(); fn = (~pred & (hy == 1)).sum()
    out["hdev_f1_at_thr"] = round(float(2 * tp / max(1, 2 * tp + fp + fn)), 4)
    if full:
        pos = [r for r in h_rows if r["label"] == 1]
        out["hdev_box_iou"] = round(float(np.mean([r["box_iou"] for r in pos])), 4)
        out["hdev_cond_miou"] = round(float(np.mean([r["cond"] for r in pos])), 4)
        out["hdev_e2e_miou"] = round(float(np.mean([r["cond"] if r["prob"] >= thr else 0.0 for r in pos])), 4)
        small = [r for r in pos if r["size"] == "small"]
        out["hdev_e2e_small"] = round(float(np.mean([r["cond"] if r["prob"] >= thr else 0.0 for r in small])), 4)
        out["hdev_gtbox_seg_miou"] = round(float(np.mean([r["gtbox"] for r in pos])), 4)
    return out


# ---------------------------------------------------------------- training

def lr_lambda_factory(total, warmup, freeze=0):
    def f(step):
        s = step - freeze
        if s < 0:
            return 0.0
        if s < warmup:
            return (s + 1) / warmup
        prog = (s - warmup) / max(1, total - freeze - warmup)
        return 0.5 * (1 + math.cos(math.pi * min(1.0, prog))) * 0.99 + 0.01
    return f


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--labels", default="sam3", choices=["sam3", "coco"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--max-steps", type=int, default=0, help="stop after this many steps (smoke tests)")
    ap.add_argument("--target-steps", type=int, default=0,
                    help="if > 0: --epochs = round(target / steps per epoch) (the epoch size depends on the data)")
    ap.add_argument("--n-evals", type=int, default=0, help="if > 0: --eval-every = max(1, epochs // n)")
    ap.add_argument("--max-hours", type=float, default=0, help="save last.pt and exit 0 after this long")
    ap.add_argument("--bs", type=int, default=16, help="images per batch")
    ap.add_argument("--max-pos", type=int, default=2, help="positive queries per image per epoch")
    ap.add_argument("--neg-img-frac", type=float, default=0.3)
    ap.add_argument("--pos-thr", type=float, default=0.5)
    ap.add_argument("--second-max", type=float, default=0.3)
    ap.add_argument("--neg-max", type=float, default=0.1)
    ap.add_argument("--pool-sets", default="pool", help="comma-separated label sets, e.g. pool,poolx,pooly")
    ap.add_argument("--pos-mode", default="single", choices=["single", "multi"],
                    help="single: single-instance positives (top >= pos-thr, 2nd < second-max), one target; "
                         "multi: every positive (top >= pos-thr) with all instances >= multi-thr as targets, "
                         "each matched to a distinct query")
    ap.add_argument("--multi-thr", type=float, default=0.5)
    ap.add_argument("--dedupe-iou", type=float, default=0.8)
    ap.add_argument("--max-targets", type=int, default=10, help="cap on targets per query-set (<= --queries)")
    ap.add_argument("--hard-neg", type=float, default=0.0,
                    help="negative sampling weight 1 + hard * SAM 3 score (0 = uniform, as run A)")
    ap.add_argument("--no-aug", dest="aug", action="store_false")
    ap.add_argument("--min-scale", type=float, default=0.7)
    ap.add_argument("--freeze-encoder", action="store_true", help="run A: frozen encoder")
    ap.add_argument("--lr", type=float, default=2e-4, help="decoder LR")
    ap.add_argument("--enc-lr", type=float, default=2e-5)
    ap.add_argument("--enc-freeze-epochs", type=float, default=1.0, help="decoder-only warm start")
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300, help="decoder LR warmup steps")
    ap.add_argument("--enc-warmup", type=int, default=-1,
                    help="encoder LR linear warmup steps after unfreezing (default: --warmup)")
    ap.add_argument("--enc-train-stages", type=int, default=-1,
                    help="train only the last N backbone stages (0..5; L0 has stages 0-4) + neck + final norm; "
                         "-1 = whole encoder")
    ap.add_argument("--freeze-norm-bias", action="store_true",
                    help="keep all 1-D encoder params (norm affine, biases) frozen")
    ap.add_argument("--feat-loss", default="mse", choices=["mse", "nmse", "cos"],
                    help="feature preservation: mse; nmse = mse / var(frozen features); cos = 1 - cosine per location")
    ap.add_argument("--clip-mode", default="joint", choices=["joint", "separate"],
                    help="grad clipping over decoder+encoder jointly (original) or each separately")
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--init-from", default="", help="checkpoint to initialise decoder (+ encoder if stored) from")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--queries", type=int, default=10)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--no-hr", action="store_true", help="no stride-4 level")
    ap.add_argument("--w-l1", type=float, default=5.0)
    ap.add_argument("--w-giou", type=float, default=2.0)
    ap.add_argument("--w-cls", type=float, default=2.0)
    ap.add_argument("--w-pres", type=float, default=1.0)
    ap.add_argument("--w-prop", type=float, default=1.0)
    ap.add_argument("--w-feat", type=float, default=1.0, help="feature preservation MSE weight")
    ap.add_argument("--w-mask", type=float, default=0.0, help="mask loss through the frozen decoder")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--eval-every", type=int, default=1, help="epochs between dev evals")
    ap.add_argument("--eval-at-start", action="store_true", help="dev eval before training (logged as epoch 0)")
    ap.add_argument("--dev-images", type=int, default=0, help="limit dev images (smoke tests)")
    args = ap.parse_args()
    args.max_targets = min(args.max_targets, args.queries)

    run_dir = RUNS / args.name
    run_dir.mkdir(parents=True, exist_ok=True)
    if (run_dir / "done.json").exists():
        print(f"{run_dir}/done.json exists: training finished, nothing to do"); return
    t_job = time.time()
    random.seed(args.seed); np.random.seed(args.seed); torch.manual_seed(args.seed)

    train, stats = build_train(args)
    print("== train data:", json.dumps(stats), flush=True)
    sel, human = dev_sets(args)
    if args.dev_images:
        keep = list(sel)[: args.dev_images]
        sel = {k: sel[k] for k in keep}
    gt_cache = {}

    sam = FrozenEfficientViTSam("l0")
    dev = sam.device
    enc = sam.model.image_encoder
    train_enc = not args.freeze_encoder
    teacher = None
    enc_params = []
    if train_enc:
        teacher = copy.deepcopy(enc).eval()
        n_st = len(enc.backbone.stages)
        k = n_st if args.enc_train_stages < 0 else min(args.enc_train_stages, n_st)
        trainable = list(enc.backbone.stages[n_st - k:]) + [enc.neck, enc.norm] if k < n_st else [enc]
        for m in trainable:
            for p in m.parameters():
                p.requires_grad_(not (args.freeze_norm_bias and p.ndim <= 1))
        enc_params = [p for p in enc.parameters() if p.requires_grad]
    dec = GroundingDecoder(d=args.d, n_queries=args.queries, n_layers=args.layers, use_hr=not args.no_hr).to(dev)
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location=dev, weights_only=False)
        dec.load_state_dict(ck0["decoder"])
        if ck0.get("encoder") is not None:
            enc.load_state_dict(ck0["encoder"])
        print(f"== init from {args.init_from} (epoch {ck0.get('epoch')})", flush=True)
        del ck0
    text_idx, text_emb = load_text_embeddings(center=True)
    assert sorted(text_idx) == CATS
    text_emb = text_emb.to(dev)
    system = FTSystem(sam, dec, text_emb, text_idx)
    print(f"== params: decoder {count_params(dec):,}, encoder {count_params(enc):,} "
          f"({f'{sum(p.numel() for p in enc_params):,} trainable' if train_enc else 'frozen'}), total EViT-SAM {sam.num_params()['total']:,}", flush=True)

    rng0 = random.Random(args.seed)
    n_per_epoch = len(epoch_items(train, args, random.Random(0)))
    steps_per_epoch = math.ceil(n_per_epoch / args.bs)
    if args.target_steps:
        args.epochs = max(1, round(args.target_steps / steps_per_epoch))
    if args.n_evals:
        args.eval_every = max(1, args.epochs // args.n_evals)
    total = args.epochs * steps_per_epoch
    groups = [{"params": dec.parameters(), "lr": args.lr}]
    lambdas = [lr_lambda_factory(total, args.warmup)]
    freeze = 0
    if train_enc:
        freeze = int(args.enc_freeze_epochs * steps_per_epoch)
        groups.append({"params": enc_params, "lr": args.enc_lr})
        lambdas.append(lr_lambda_factory(total, args.warmup if args.enc_warmup < 0 else args.enc_warmup, freeze))
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambdas)
    w = {"l1": args.w_l1, "giou": args.w_giou, "cls": args.w_cls, "pres": args.w_pres, "prop": args.w_prop}

    start_epoch, step, best = 0, 0, {"score": -1.0}
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        dec.load_state_dict(ck["decoder"])
        if train_enc:
            enc.load_state_dict(ck["encoder"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, step, best = ck["epoch"], ck["step"], ck["best"]
        rng0.setstate(ck["rng"])
        print(f"== resumed from {last}: epoch {start_epoch}, step {step}, best {best.get('score')}", flush=True)
    print(f"== {n_per_epoch} images/epoch, {steps_per_epoch} steps/epoch, {args.epochs} epochs = {total} steps",
          flush=True)

    def save(path, epoch, extra=None):
        torch.save({"decoder": dec.state_dict(), "encoder": enc.state_dict() if train_enc else None,
                    "args": vars(args), "epoch": epoch, "step": step, **(extra or {})}, path)

    log = open(run_dir / "log.jsonl", "a")
    stopped = False
    if args.eval_at_start and start_epoch == 0:
        dec.eval(); enc.eval()
        d = evaluate_dev(system, sel, human, gt_cache)
        rec = {"epoch": 0, "step": 0, **d, "dev_select_score": round((d["dev_box_iou"] + d["dev_f1"]) / 2, 4)}
        print("== EPOCH " + json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
    for ep in range(start_epoch, args.epochs):
        items = epoch_items(train, args, rng0)
        loader = DataLoader(TrainSet(items, args, seed=args.seed * 1000 + ep), batch_size=args.bs, shuffle=False,
                            num_workers=args.workers, collate_fn=collate, drop_last=True, persistent_workers=False,
                            pin_memory=True, prefetch_factor=4)
        dec.train()
        if train_enc:
            enc.train(); set_bn_eval(enc)
        sums, nb, t_ep, t_data = defaultdict(float), 0, time.time(), 0.0
        t_last = time.time()
        for xs, idx, hw, boxes, pres, pos, cat, tmask in loader:
            t_data += time.time() - t_last
            xs, idx, hw = xs.to(dev, non_blocking=True), idx.to(dev), hw.to(dev)
            boxes, tmask = boxes.to(dev), tmask.to(dev)
            box = boxes[:, 0]
            pres, pos, cat = pres.to(dev), pos.to(dev), cat.to(dev)
            # encoder path once the decoder-only warm start is over (also with --enc-lr 0: control run)
            enc_on = train_enc and step >= freeze
            with torch.autocast("cuda", dtype=torch.bfloat16):
                if enc_on:
                    f, s1 = encode_parts(enc, xs)
                    with torch.no_grad():
                        f0, _ = encode_parts(teacher, xs)
                else:
                    with torch.no_grad():
                        f, s1 = encode_parts(enc, xs)
                    f0 = f
                out = dec(f, s1, text_emb[cat], idx, hw)
                loss, parts, matched = decoder_losses(out, boxes, pos, pres, w, tgt_mask=tmask)
                if enc_on:
                    ff, f0f = f.float(), f0.float()
                    l_mse = F.mse_loss(ff, f0f)
                    var0 = f0f.var().detach()
                    l_nmse = l_mse / var0
                    l_cos = 1 - F.cosine_similarity(ff, f0f, dim=1).mean()
                    l_feat = {"mse": l_mse, "nmse": l_nmse, "cos": l_cos}[args.feat_loss]
                    if args.w_feat > 0:
                        loss = loss + args.w_feat * l_feat
                    parts.update(feat=l_feat.item(), feat_mse=l_mse.item(), feat_nmse=l_nmse.item(),
                                 feat_cos=l_cos.item(), feat_var0=var0.item())
                if args.w_mask > 0 and pos.any():
                    pi = pos.nonzero().squeeze(1)
                    pbox = out["boxes"][-1][pi, matched[pi]]
                    with torch.no_grad():
                        mt = (decode_logits(sam.model, f0[idx[pi]], box[pi]) > 0).float()
                    ml = decode_logits(sam.model, f[idx[pi]], pbox)
                    l_mask = mask_loss(ml.float(), mt)
                    loss = loss + args.w_mask * l_mask
                    parts["mask"] = l_mask.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            dec_p = [p for p in dec.parameters() if p.grad is not None]
            enc_p = [p for p in enc_params if p.grad is not None] if enc_on else []
            if args.clip_mode == "joint":
                gn = torch.nn.utils.clip_grad_norm_(dec_p + enc_p, args.clip)
                gn_dec = torch.linalg.vector_norm(torch.stack([p.grad.norm() for p in dec_p])) * max(1.0, float(gn) / args.clip)
                gn_enc = (float(gn) ** 2 - float(gn_dec) ** 2) ** 0.5 if enc_p else 0.0
            else:
                gn_dec = torch.nn.utils.clip_grad_norm_(dec_p, args.clip)
                gn_enc = torch.nn.utils.clip_grad_norm_(enc_p, args.clip) if enc_p else 0.0
                gn = (float(gn_dec) ** 2 + float(gn_enc) ** 2) ** 0.5
            opt.step(); sched.step(); step += 1; nb += 1
            parts["loss"] = loss.item(); parts["gnorm"] = float(gn)
            parts["gn_dec"] = float(gn_dec); parts["gn_enc"] = float(gn_enc)
            for k, v in parts.items():
                sums[k] += v
            if step % 50 == 0 or step <= 3:
                el = time.time() - t_ep
                print(json.dumps({"step": step, "epoch": ep + 1, **{k: round(v, 4) for k, v in parts.items()},
                                  "lr_dec": opt.param_groups[0]["lr"],
                                  "lr_enc": opt.param_groups[1]["lr"] if train_enc else 0,
                                  "img_per_s": round(nb * args.bs / el, 1), "data_wait_frac": round(t_data / el, 3),
                                  "mem_gb": round(torch.cuda.max_memory_allocated() / 1e9, 1)}), flush=True)
            if args.max_steps and step >= args.max_steps:
                stopped = True
                break
            t_last = time.time()
        rec = {"epoch": ep + 1, "step": step, **{k: round(v / max(1, nb), 4) for k, v in sums.items()},
               "train_s": round(time.time() - t_ep, 1)}
        do_eval = stopped or (ep + 1) % args.eval_every == 0 or ep + 1 == args.epochs
        if do_eval:
            t_ev = time.time()
            dec.eval(); enc.eval()
            d = evaluate_dev(system, sel, human, gt_cache)
            score = (d["dev_box_iou"] + d["dev_f1"]) / 2
            rec.update({**d, "dev_select_score": round(score, 4), "eval_s": round(time.time() - t_ev, 1)})
            if score > best["score"]:
                best = {"score": score, "epoch": ep + 1, "rec": rec}
                save(run_dir / "best.pt", ep + 1, {"presence_threshold": d["dev_thr"], "dev": d})
        rec["elapsed_job_s"] = round(time.time() - t_job, 1)
        print("== EPOCH " + json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n"); log.flush()
        save(last, ep + 1, {"opt": opt.state_dict(), "sched": sched.state_dict(), "best": best,
                            "rng": rng0.getstate()})
        if stopped:
            print("== --max-steps reached", flush=True); return
        if args.max_hours and time.time() - t_job > args.max_hours * 3600 and ep + 1 < args.epochs:
            print(f"== --max-hours {args.max_hours} reached after epoch {ep + 1}; resume to continue", flush=True)
            return

    summary = {"name": args.name, "labels": args.labels, "train_data": stats, "epochs": args.epochs,
               "steps": step, "best_epoch": best["epoch"], "best": best["rec"],
               "dev_presence_threshold": best["rec"]["dev_thr"], "decoder_params": count_params(dec),
               "encoder_trained": train_enc, "args": vars(args)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"train_ft_{args.name}.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "done.json").write_text(json.dumps(summary, indent=2))
    print("== DONE " + json.dumps({k: summary[k] for k in ("name", "best_epoch", "dev_presence_threshold")}), flush=True)


if __name__ == "__main__":
    main()
