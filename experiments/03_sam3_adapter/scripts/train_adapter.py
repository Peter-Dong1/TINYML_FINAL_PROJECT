"""Train the EViT-SAM L0 -> SAM 3 feature adapter (src/tgsam/adapter.py) with an ONLINE SAM 3 teacher.

Per step (B images): frozen EViT-SAM L0 encoder (fp32, no grad) -> F, stage3, stage4; SAM 3 ViT trunk + neck
level 2 (bf16, no grad) -> teacher T (256x72x72); adapter -> S. Losses:
  feature : MSE(S, T) / Var(T)  +  w_cos * (1 - cos(S, T) over channels)
  KD through the frozen SAM 3 detector (for K of the 5 category prompts per image: the teacher's most
  present category + K-1 random): soft BCE on the 200 query logits and on the presence logit (targets =
  teacher sigmoid), teacher-prob-weighted L1 + GIoU between query boxes (queries are aligned by index:
  same learned queries, same frozen decoder), and normalised MSE on the fusion-encoder memory.

Time-based schedule (resumable): LR warmup then cosine over --max-hours of accumulated training time;
checkpoints outputs/runs_adapter/<run>/last.pt every --ckpt-min minutes; dev evals (EViT-SAM decoder,
human boxes, SAM 3 agreement) every --eval-min minutes on a fixed --dev-pairs subset of the human dev split.

    python experiments/03_sam3_adapter/scripts/train_adapter.py --run main --max-hours 3.5
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/01_grounding_head/scripts"))  # evaluate, cache_teacher_boxes
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision.transforms import v2  # noqa: E402

from evaluate_adapter import labelfree_thresholds, quick_metrics, run_pairs, run_sam3_dev, sam3_dev_queries  # noqa: E402
from tgsam.adapter import Adapter, Sam3Head, StageHook, autocast, count_params, evit_feats, valid_hw_tensor  # noqa: E402
from tgsam.data import load_pairs  # noqa: E402
from tgsam.distill import load_images  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.ft import cxcywh_to_xyxy, preprocess  # noqa: E402
from tgsam.paths import OUTPUTS, image_path  # noqa: E402

RESULTS = Path(__file__).resolve().parents[1] / "results"


class PoolImages(Dataset):
    def __init__(self, ims, flip=True):
        self.ims, self.flip = ims, flip

    def __len__(self):
        return len(self.ims)

    def __getitem__(self, i):
        im = self.ims[i]
        img = Image.open(image_path(im["file_name"], im["coco_split"])).convert("RGB")
        if self.flip and random.random() < 0.5:
            img = img.transpose(Image.FLIP_LEFT_RIGHT)
        xe, _, _ = preprocess(img)
        xs = v2.functional.resize(v2.functional.to_image(img), [1008, 1008], antialias=True)  # uint8, = Sam3Processor
        return xe, xs, torch.tensor([img.height, img.width])


def build_images(limit=None, pools=("pool", "poolx")):
    excl = {p["image_id"] for s in ("dev", "val") for p in load_pairs(s)}
    excl |= {im["image_id"] for im in load_images("dev")}          # SAM 3-labelled distill dev (label-free selection)
    ims, seen, missing = [], set(), 0
    for s in pools:
        for im in load_images(s):
            if im["image_id"] in excl or im["image_id"] in seen:
                continue
            if not image_path(im["file_name"], im["coco_split"]).exists():
                missing += 1
                continue
            seen.add(im["image_id"])
            ims.append(im)
    print(f"train images: {len(ims)} ({'+'.join(pools)}, excluding dev/val/distill-dev images; {missing} missing files "
          "skipped)", flush=True)
    return ims[:limit] if limit else ims


def dev_subset(n, seed=0):
    pairs = load_pairs("dev")
    by = {}
    for p in pairs:
        by.setdefault(p["image_id"], []).append(p)
    ids = sorted(by)
    random.Random(seed).shuffle(ids)
    out = []
    for i in ids:
        if len(out) >= n:
            break
        out += by[i]
    return out


def nmse(s, t):
    return ((s - t) ** 2).mean() / t.var().clamp_min(1e-6)


def kd_losses(sd, td, rows, a):
    tl, tp = td["pred_logits"][rows].float(), td["presence_logit"][rows].float()
    sl, sp = sd["pred_logits"].float(), sd["presence_logit"].float()
    l_cls = F.binary_cross_entropy_with_logits(sl, tl.sigmoid())
    l_pres = F.binary_cross_entropy_with_logits(sp, tp.sigmoid())
    w = td["prob"][rows].float()                                    # Q,200
    tb, sb = td["pred_boxes"][rows].float(), sd["pred_boxes"].float()
    l1 = (sb - tb).abs().sum(-1)
    sx, tx = cxcywh_to_xyxy(sb).flatten(0, 1), cxcywh_to_xyxy(tb).flatten(0, 1)
    tx = torch.cat([tx[:, :2], torch.maximum(tx[:, 2:], tx[:, :2] + 1e-4)], -1)
    sx = torch.cat([sx[:, :2], torch.maximum(sx[:, 2:], sx[:, :2] + 1e-4)], -1)
    giou = 1 - _giou_diag(sx, tx)
    giou = giou.view_as(l1)
    l_box = (w * (5 * l1 + 2 * giou)).sum() / w.sum().clamp_min(1.0)
    out = {"cls": l_cls, "pres": l_pres, "box": l_box}
    if a.w_mem > 0:
        tm = td["memory"][:, rows].float()
        out["mem"] = nmse(sd["memory"].float(), tm)
    return out


def _giou_diag(a, b):
    lt, rb = torch.maximum(a[:, :2], b[:, :2]), torch.minimum(a[:, 2:], b[:, 2:])
    inter = (rb - lt).clamp(min=0).prod(-1)
    area = lambda x: (x[:, 2:] - x[:, :2]).prod(-1)  # noqa: E731
    union = area(a) + area(b) - inter
    iou = inter / union.clamp_min(1e-7)
    lt2, rb2 = torch.minimum(a[:, :2], b[:, :2]), torch.maximum(a[:, 2:], b[:, 2:])
    enc = (rb2 - lt2).prod(-1)
    return iou - (enc - union) / enc.clamp_min(1e-7)


def lr_factor(frac, step, warmup):
    w = min(1.0, (step + 1) / warmup)
    return w * (0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * min(1.0, frac))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True)
    ap.add_argument("--max-hours", type=float, default=3.5, help="accumulated training time (schedule length)")
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--kd-cats", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--w-feat", type=float, default=1.0)
    ap.add_argument("--w-cos", type=float, default=1.0)
    ap.add_argument("--w-kd", type=float, default=1.0, help="multiplies cls + pres + box KD")
    ap.add_argument("--w-mem", type=float, default=0.5)
    ap.add_argument("--kd-warm-frac", type=float, default=0.03, help="KD weights ramp from 0 over this train fraction")
    ap.add_argument("--n-conv", type=int, default=4)
    ap.add_argument("--n-attn", type=int, default=2)
    ap.add_argument("--no-stages", action="store_true")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--limit-images", type=int, default=0)
    ap.add_argument("--dev-pairs", type=int, default=300)
    ap.add_argument("--eval-min", type=float, default=30)
    ap.add_argument("--ckpt-min", type=float, default=10)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--pools", default="pool,poolx", help="comma-separated data/distill/<name>.jsonl image lists")
    ap.add_argument("--init", default="", help="checkpoint whose adapter weights initialise a NEW run (step 0)")
    ap.add_argument("--stop-hours", type=float, default=0,
                    help="wall-clock limit of THIS invocation: save last.pt and exit 0 without DONE (job chaining)")
    ap.add_argument("--labelfree-eval", action="store_true",
                    help="also evaluate on the SAM 3-labelled distill dev at each eval; keeps best.pt by its label-free "
                         "selection score and best_human.pt by human-dev e2e")
    args = ap.parse_args()

    run_dir = OUTPUTS / "runs_adapter" / args.run
    run_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed); random.seed(args.seed); np.random.seed(args.seed)
    dev = "cuda"
    head = Sam3Head(dev)
    sam = FrozenEfficientViTSam("l0", device=dev)
    enc = sam.model.image_encoder
    hook = StageHook(enc)
    adapter = Adapter(n_conv=args.n_conv, n_attn=args.n_attn, use_stages=not args.no_stages).to(dev)
    opt = torch.optim.AdamW(adapter.parameters(), lr=args.lr, weight_decay=args.wd, betas=(0.9, 0.99))
    print(f"adapter params {count_params(adapter):,}; sam3 {json.dumps(head.param_counts())}", flush=True)

    state = {"step": 0, "epoch": 0, "pos": 0, "train_seconds": 0.0, "history": [], "evals": [],
             "last_eval_t": 0.0}
    ck_path = run_dir / "last.pt"
    if ck_path.exists():
        ck = torch.load(ck_path, map_location=dev, weights_only=False)
        adapter.load_state_dict(ck["adapter"]); opt.load_state_dict(ck["opt"])
        state = {k: ck[k] for k in state}
        print(f"RESUMED from {ck_path}: step {state['step']}, {state['train_seconds'] / 3600:.2f} h trained", flush=True)
    elif args.init:
        ck = torch.load(args.init, map_location=dev, weights_only=False)
        adapter.load_state_dict(ck["adapter"])
        print(f"INIT adapter weights from {args.init} (its step {ck['step']}, {ck['train_seconds'] / 3600:.2f} h); "
              "fresh optimiser + schedule", flush=True)
        del ck
    t_start = time.time()

    def save(name="last"):
        tmp = run_dir / f"{name}.pt.tmp"
        torch.save({"adapter": adapter.state_dict(), "opt": opt.state_dict() if name == "last" else None,
                    "args": vars(args), **state}, tmp)
        os.replace(tmp, run_dir / f"{name}.pt")
        if name != "last":
            return
        (RESULTS).mkdir(exist_ok=True)
        (RESULTS / f"train_adapter_{args.run}.json").write_text(json.dumps(
            {"args": vars(args), "adapter_params": count_params(adapter), "step": state["step"],
             "train_hours": round(state["train_seconds"] / 3600, 3), "evals": state["evals"],
             "history": state["history"]}, indent=1))

    dev_pairs = dev_subset(args.dev_pairs)
    gt_cache = {}
    lf_queries = sam3_dev_queries() if args.labelfree_eval else None

    def do_eval():
        t0 = time.time()
        rows, ms = run_pairs(adapter, head, sam, hook, dev_pairs, "dev", decode=True, gt_cache=gt_cache)
        m = quick_metrics(rows)
        m.update({"step": state["step"], "train_hours": round(state["train_seconds"] / 3600, 3),
                  "eval_s": round(time.time() - t0, 1)})
        if lf_queries is not None:
            lf = labelfree_thresholds(run_sam3_dev(adapter, head, sam, hook, lf_queries))
            m["lf_thr_f1"] = lf["sam3dev_f1"]["threshold"]
            m["lf_pseudo_f1"] = lf["sam3dev_f1"]["pseudo_f1"]
            m["lf_thr_rate"] = lf["sam3dev_rate"]["threshold"]
            m["lf_box_mIoU_vs_sam3"] = lf["box_mIoU_vs_sam3_pseudo_pos"]
            m["lf_score"] = lf["selection_score"]
            m["eval_s"] = round(time.time() - t0, 1)
        prev = state["evals"]
        state["evals"].append(m)
        print("DEV", json.dumps(m), flush=True)
        if state["step"] > 0 and lf_queries is not None:
            if all(m["lf_score"] > e.get("lf_score", -1) for e in prev if e["step"] > 0):
                save("best"); print(f"  new best (label-free score {m['lf_score']}) -> best.pt", flush=True)
            if all(m["e2e_mIoU"] > e.get("e2e_mIoU", -1) for e in prev if e["step"] > 0):
                save("best_human"); print(f"  new best (human dev e2e {m['e2e_mIoU']}) -> best_human.pt", flush=True)

    ims = build_images(args.limit_images or None, tuple(args.pools.split(",")))
    budget = args.max_hours * 3600
    if state["step"] == 0:
        do_eval()
    t_ck = time.time()
    agg, n_agg, t_log = {}, 0, time.time()
    done = state["train_seconds"] >= budget
    while not done:
        perm = np.random.default_rng(args.seed + state["epoch"]).permutation(len(ims))
        sub = PoolImages([ims[i] for i in perm[state["pos"]:]])
        loader = DataLoader(sub, batch_size=args.batch, shuffle=False, num_workers=args.workers, drop_last=True,
                            pin_memory=True, persistent_workers=False, prefetch_factor=4)
        t_prev = time.time()
        for xe, xs, hw in loader:
            xe, xs = xe.to(dev, non_blocking=True), xs.to(dev, non_blocking=True)
            B = xe.shape[0]
            vhw = valid_hw_tensor(hw.tolist(), dev)
            frac = state["train_seconds"] / budget
            for g in opt.param_groups:
                g["lr"] = args.lr * lr_factor(frac, state["step"], args.warmup)
            kdw = args.w_kd * min(1.0, frac / max(1e-9, args.kd_warm_frac))
            with torch.no_grad():
                f, s3, s4 = evit_feats(enc, xe)
                with autocast():
                    t = head.teacher_feats(head.preprocess(xs))
                    use_kd = kdw > 0 or args.w_mem > 0
                    if use_kd:
                        ii = torch.arange(B, device=dev).repeat_interleave(5)
                        cc = torch.arange(5, device=dev).repeat(B)
                        td = head.detect(t, ii, cc, return_memory=args.w_mem > 0)
            with autocast():
                s = adapter(f, s3, s4, vhw)
            sf, tf = s.float(), t.float()
            losses = {"feat": nmse(sf, tf), "cos": (1 - F.cosine_similarity(sf, tf, dim=1)).mean()}
            loss = args.w_feat * losses["feat"] + args.w_cos * losses["cos"]
            if use_kd:
                pres = td["presence_logit"].view(B, 5)
                rows = []
                for b in range(B):
                    top = int(pres[b].argmax())
                    others = [c for c in range(5) if c != top]
                    random.shuffle(others)
                    rows += [b * 5 + c for c in [top] + others[: args.kd_cats - 1]]
                rows = torch.tensor(rows, device=dev)
                with autocast():
                    sd = head.detect(s, rows // 5, rows % 5, return_memory=args.w_mem > 0)
                kl = kd_losses(sd, td, rows, args)
                losses.update(kl)
                loss = loss + kdw * (kl["cls"] + kl["pres"] + kl["box"]) + args.w_mem * kl.get("mem", 0.0)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            gn = torch.nn.utils.clip_grad_norm_(adapter.parameters(), 1.0)
            opt.step()
            now = time.time()
            state["train_seconds"] += now - t_prev
            t_prev = now
            state["step"] += 1
            state["pos"] += B
            for k, v in losses.items():
                agg[k] = agg.get(k, 0.0) + float(v)
            agg["gn"] = agg.get("gn", 0.0) + float(gn)
            n_agg += 1
            if state["step"] % 50 == 0:
                rec = {k: round(v / n_agg, 5) for k, v in agg.items()}
                rec.update({"step": state["step"], "train_hours": round(state["train_seconds"] / 3600, 4),
                            "img_per_s": round(50 * B / (now - t_log), 2), "lr": opt.param_groups[0]["lr"],
                            "kdw": round(kdw, 3), "mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 1)})
                state["history"].append(rec)
                print(json.dumps(rec), flush=True)
                agg, n_agg, t_log = {}, 0, time.time()
            if state["train_seconds"] - state["last_eval_t"] >= args.eval_min * 60:
                state["last_eval_t"] = state["train_seconds"]
                do_eval()
                save(); t_ck = time.time()
                t_prev = time.time()
            elif now - t_ck >= args.ckpt_min * 60:
                save(); t_ck = time.time()
                t_prev = time.time()
            if state["train_seconds"] >= budget:
                done = True
                break
            if args.stop_hours and time.time() - t_start >= args.stop_hours * 3600:
                break
        if args.stop_hours and not done and time.time() - t_start >= args.stop_hours * 3600:
            save()
            print(f"STOP (--stop-hours {args.stop_hours}): step {state['step']}, "
                  f"{state['train_seconds'] / 3600:.2f} / {args.max_hours} h trained; resubmit to continue", flush=True)
            return
        if not done:
            state["epoch"] += 1
            state["pos"] = 0
    if not state["evals"] or state["evals"][-1]["step"] != state["step"]:
        do_eval()
    save()
    (run_dir / "DONE").write_text(str(state["step"]))
    print(f"done: {state['step']} steps, {state['train_seconds'] / 3600:.2f} h", flush=True)


if __name__ == "__main__":
    main()
