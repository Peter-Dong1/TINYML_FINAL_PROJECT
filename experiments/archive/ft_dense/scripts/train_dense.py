"""Train the split-encoder grounding student with dense SAM 3 map distillation (src/tgsam/dense.py, DENSE.md).

Same data, losses, schedule, model selection and logging as scripts/train_ft.py (run A), plus:
  * --branch-stages k: the grounding decoder reads a trainable copy of the last k backbone stages + neck
    (branch LR --branch-lr, linear warmup --branch-warmup then cosine); the mask decoder keeps the frozen F.
    k = 0: frozen encoder (run A's setting).
  * --w-map: per-category map head (on the branch features, or --map-src dec: on the decoder's projected
    level-0 features) trained with BCE + soft Dice against SAM 3's all-instance soft maps
    (data/distill/sam3_pool_maps.npy[:, 1]) on EVERY training image (positives, negatives, and
    --map-img-frac extra map-only images per epoch). Flip / scale augmentation is applied to the maps.
  * --map-prior: add (learned scale, init 0) x the map logit to the decoder's proposal logits.
Dev eval additionally logs dev_map_iou (map head vs SAM 3 dev maps, IoU of >0.5 regions).

Outputs: outputs/runs_dense/<name>/{best.pt,last.pt,log.jsonl,done.json}, results/train_dense_<name>.json.
Resumable (preemption / requeue): reruns continue from last.pt.
"""

import argparse
import json
import math
import random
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
from PIL import Image  # noqa: E402
from torch.utils.data import DataLoader, Dataset  # noqa: E402
from torchvision.transforms import ColorJitter  # noqa: E402

from train_ft import build_train, dev_sets, epoch_items, evaluate_dev, lr_lambda_factory  # noqa: E402
from tgsam.dense import (DenseSystem, augment_map, build_grounder, frozen_backbone_upto, map_loss,  # noqa: E402
                         map_metrics, valid_cells)
from tgsam.distill import CATS, MAP_ALL, Labels, paths  # noqa: E402
from tgsam.evit import FrozenEfficientViTSam  # noqa: E402
from tgsam.features import load_text_embeddings  # noqa: E402
from tgsam.ft import count_params, decoder_losses, preprocess, resized_hw  # noqa: E402
from tgsam.paths import OUTPUTS, image_path  # noqa: E402

RESULTS = ROOT / "results"
RUNS = OUTPUTS / "runs_dense"


def dense_epoch_items(train, args, rng):
    items = epoch_items(train, args, rng)
    if args.map_img_frac > 0 and args.w_map > 0:
        used = {r["image_id"] for r, _ in items}
        rest = [r for r in train if r["image_id"] not in used]
        n = min(len(rest), int(args.map_img_frac * len(items)))
        items += [(r, []) for r in rng.sample(rest, n)]
        rng.shuffle(items)
    return items


class TrainSet(Dataset):
    """train_ft.TrainSet + the SAM 3 all-instance maps of the image (augmented consistently)."""

    def __init__(self, items, args, seed):
        self.items, self.args, self.seed = items, args, seed
        self.jitter = ColorJitter(0.3, 0.3, 0.3, 0.02)
        self.maps = None

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        if self.maps is None and self.args.w_map > 0:
            self.maps = np.load(paths(self.args.labels, "pool")[1], mmap_mode="r")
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
        s_eff = max(rh, rw) / 512
        wn = rw / 512
        boxes, pres, pos, cats = [], [], [], []
        for q in qs:
            b = q["box"]
            if b is not None:
                b = [v * s_eff for v in b]
                if flip:
                    b = [wn - b[2], b[1], wn - b[0], b[3]]
            boxes.append(b if b is not None else [0.0] * 4)
            pos.append(b is not None); pres.append(q["pres"]); cats.append(CATS.index(q["cat"]))
        if self.maps is not None:
            m = augment_map(self.maps[r["rank"], MAP_ALL], r["height"], r["width"], rh, rw, flip)
        else:
            m = torch.zeros(len(CATS), 64, 64)
        return x, torch.tensor([rh, rw], dtype=torch.float32), torch.tensor(boxes, dtype=torch.float32).view(-1, 4), \
            torch.tensor(pres, dtype=torch.float32), torch.tensor(pos, dtype=torch.bool), \
            torch.tensor(cats, dtype=torch.long), m


def collate(batch):
    xs = torch.stack([b[0] for b in batch])
    hw_img = torch.stack([b[1] for b in batch])
    idx = torch.cat([torch.full((len(b[3]),), i, dtype=torch.long) for i, b in enumerate(batch)])
    return xs, hw_img, idx, torch.cat([b[2] for b in batch]), torch.cat([b[3] for b in batch]), \
        torch.cat([b[4] for b in batch]), torch.cat([b[5] for b in batch]), torch.stack([b[6] for b in batch])


class ProbeSystem(DenseSystem):
    """DenseSystem that also scores the map head against the SAM 3 dev maps during evaluate_dev (whose
    i-th encode() call is the i-th dev image, in label order)."""

    def reset_probe(self, images, maps):
        self.p_images, self.p_maps, self.p_i, self.p_iou = images, maps, 0, []

    @torch.inference_mode()
    def encode(self, img_np, time_branch=False):
        g, s1 = super().encode(img_np, time_branch)
        if getattr(self, "p_images", None) is not None and self.model.map is not None and self.p_i < len(self.p_images):
            im = self.p_images[self.p_i]
            ml = self.model.ground(g.float(), s1.float(), self.text_emb[:0], torch.zeros(0, dtype=torch.long, device=g.device),
                                   None, self.text_emb[[self.text_idx[c] for c in CATS]], None)["map_logits"]
            rh, rw = resized_hw(im["height"], im["width"])
            v = valid_cells(torch.tensor([[rh, rw]], device=g.device, dtype=torch.float32))
            t = torch.from_numpy(np.asarray(self.p_maps[self.p_i, MAP_ALL], dtype=np.float32) / 255)[None].to(g.device)
            iou = map_metrics(ml, t, v)
            if not math.isnan(iou):
                self.p_iou.append(iou)
        self.p_i += 1
        return g, s1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--labels", default="sam3", choices=["sam3", "coco"])
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--max-steps", type=int, default=0)
    ap.add_argument("--max-hours", type=float, default=0)
    ap.add_argument("--bs", type=int, default=16)
    ap.add_argument("--max-pos", type=int, default=2)
    ap.add_argument("--neg-img-frac", type=float, default=0.3)
    ap.add_argument("--pos-thr", type=float, default=0.5)
    ap.add_argument("--second-max", type=float, default=0.3)
    ap.add_argument("--neg-max", type=float, default=0.1)
    ap.add_argument("--no-aug", dest="aug", action="store_false")
    ap.add_argument("--min-scale", type=float, default=0.7)
    ap.add_argument("--branch-stages", type=int, default=1, help="0 = frozen encoder (run A), 1 or 2")
    ap.add_argument("--lr", type=float, default=2e-4, help="decoder + map head LR")
    ap.add_argument("--branch-lr", type=float, default=5e-5)
    ap.add_argument("--branch-warmup", type=int, default=500)
    ap.add_argument("--branch-freeze-epochs", type=float, default=0.0)
    ap.add_argument("--wd", type=float, default=1e-4)
    ap.add_argument("--warmup", type=int, default=300)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--init-from", default="", help="train_ft checkpoint: initialise the decoder from it")
    ap.add_argument("--d", type=int, default=256)
    ap.add_argument("--queries", type=int, default=10)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--no-hr", action="store_true")
    ap.add_argument("--w-l1", type=float, default=5.0)
    ap.add_argument("--w-giou", type=float, default=2.0)
    ap.add_argument("--w-cls", type=float, default=2.0)
    ap.add_argument("--w-pres", type=float, default=1.0)
    ap.add_argument("--w-prop", type=float, default=1.0)
    ap.add_argument("--w-map", type=float, default=2.0, help="0 = no map head")
    ap.add_argument("--w-dice", type=float, default=1.0, help="soft Dice weight inside the map loss")
    ap.add_argument("--map-src", default="branch", choices=["branch", "dec"])
    ap.add_argument("--map-dim", type=int, default=128)
    ap.add_argument("--map-prior", action="store_true")
    ap.add_argument("--map-img-frac", type=float, default=0.0,
                    help="extra map-only images per epoch, as a fraction of the box/presence images")
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--eval-every", type=int, default=2)
    ap.add_argument("--dev-images", type=int, default=0)
    args = ap.parse_args()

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
    dev_lab = Labels(args.labels, "dev")
    probe_images = [im for im in dev_lab.images if im["image_id"] in sel]
    assert [im["image_id"] for im in probe_images] == list(sel), "dev order mismatch"
    gt_cache = {}

    sam = FrozenEfficientViTSam("l0")
    dev = sam.device
    enc = sam.model.image_encoder
    model = build_grounder(sam, vars(args)).to(dev)
    if args.init_from:
        ck0 = torch.load(args.init_from, map_location=dev, weights_only=False)
        assert ck0.get("encoder") is None, "init only from a frozen-encoder (A-style) checkpoint"
        model.dec.load_state_dict(ck0["decoder"])
        print(f"== init decoder from {args.init_from} (epoch {ck0.get('epoch')})", flush=True)
        del ck0
    text_idx, text_emb = load_text_embeddings(center=True)
    assert sorted(text_idx) == CATS
    text_emb = text_emb.to(dev)
    text_all = text_emb[[text_idx[c] for c in CATS]]
    system = ProbeSystem(sam, model, text_emb, text_idx)
    br = model.branch
    print(f"== params: decoder {count_params(model.dec):,}, branch {count_params(br) if br else 0:,}, "
          f"map head {count_params(model.map) if model.map is not None else 0:,}, "
          f"frozen EViT-SAM {sam.num_params()['total']:,}", flush=True)

    rng0 = random.Random(args.seed)
    n_per_epoch = len(dense_epoch_items(train, args, random.Random(0)))
    steps_per_epoch = math.ceil(n_per_epoch / args.bs)
    total = args.epochs * steps_per_epoch
    head_params = list(model.dec.parameters()) + (list(model.map.parameters()) if model.map is not None else []) + \
        ([model.prior_scale] if model.map_prior else [])
    groups = [{"params": head_params, "lr": args.lr}]
    lambdas = [lr_lambda_factory(total, args.warmup)]
    freeze = 0
    if br is not None:
        freeze = int(args.branch_freeze_epochs * steps_per_epoch)
        groups.append({"params": list(br.parameters()), "lr": args.branch_lr})
        lambdas.append(lr_lambda_factory(total, args.branch_warmup, freeze))
    opt = torch.optim.AdamW(groups, weight_decay=args.wd)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambdas)
    w = {"l1": args.w_l1, "giou": args.w_giou, "cls": args.w_cls, "pres": args.w_pres, "prop": args.w_prop}

    start_epoch, step, best = 0, 0, {"score": -1.0}
    last = run_dir / "last.pt"
    if last.exists():
        ck = torch.load(last, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        start_epoch, step, best = ck["epoch"], ck["step"], ck["best"]
        rng0.setstate(ck["rng"])
        print(f"== resumed from {last}: epoch {start_epoch}, step {step}, best {best.get('score')}", flush=True)
    print(f"== {n_per_epoch} images/epoch, {steps_per_epoch} steps/epoch, {args.epochs} epochs = {total} steps",
          flush=True)

    def save(path, epoch, extra=None):
        tmp = path.with_suffix(".tmp")
        torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "step": step, **(extra or {})}, tmp)
        tmp.replace(path)            # atomic: a preemption mid-save never leaves a corrupt last.pt

    log = open(run_dir / "log.jsonl", "a")
    stopped = False
    frozen_upto = br.needs_upto if br is not None else -1
    for ep in range(start_epoch, args.epochs):
        items = dense_epoch_items(train, args, rng0)
        loader = DataLoader(TrainSet(items, args, seed=args.seed * 1000 + ep), batch_size=args.bs, shuffle=False,
                            num_workers=args.workers, collate_fn=collate, drop_last=True, persistent_workers=False,
                            pin_memory=True, prefetch_factor=4)
        model.train()
        sums, nb, t_ep, t_data = defaultdict(float), 0, time.time(), 0.0
        t_last = time.time()
        for xs, hw_img, idx, box, pres, pos, cat, maps in loader:
            t_data += time.time() - t_last
            xs, hw_img, idx = xs.to(dev, non_blocking=True), hw_img.to(dev), idx.to(dev)
            box, pres, pos, cat, maps = box.to(dev), pres.to(dev), pos.to(dev), cat.to(dev), maps.to(dev)
            hw = hw_img[idx]
            br_on = br is not None and step >= freeze
            with torch.autocast("cuda", dtype=torch.bfloat16):
                with torch.no_grad():
                    if br is None:   # frozen F (run A's setting)
                        fd = enc.backbone(xs)
                        s1 = fd["stage1"]
                        G = enc.norm(enc.neck(fd)["sam_encoder"])
                    else:
                        fd = frozen_backbone_upto(enc, xs, max(1, frozen_upto))
                        s1 = fd["stage1"]
                if br is not None:
                    if br_on:
                        G = br(fd)
                    else:
                        with torch.no_grad():
                            G = br(fd)
                out = model.ground(G, s1, text_emb[cat] if len(cat) else text_emb[:0], idx, hw, text_all, cat)
                loss = torch.zeros((), device=dev)
                parts = {}
                if len(cat):
                    loss, parts, _ = decoder_losses(out, box, pos, pres, w)
                if model.map is not None and args.w_map > 0:
                    l_map, mp = map_loss(out["map_logits"], maps, valid_cells(hw_img), w_dice=args.w_dice)
                    loss = loss + args.w_map * l_map
                    parts.update(mp); parts["map"] = l_map.item()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            hp = [p for p in head_params if p.grad is not None]
            bp = [p for p in br.parameters() if p.grad is not None] if br_on else []
            gn_dec = torch.nn.utils.clip_grad_norm_(hp, args.clip)      # separate clipping: the branch's
            gn_br = torch.nn.utils.clip_grad_norm_(bp, args.clip) if bp else 0.0   # grads don't starve the head
            opt.step(); sched.step(); step += 1; nb += 1
            parts["loss"] = loss.item(); parts["gn_dec"] = float(gn_dec); parts["gn_br"] = float(gn_br)
            if model.map_prior:
                parts["prior_scale"] = float(model.prior_scale)
            for k, v in parts.items():
                sums[k] += v
            if step % 50 == 0 or step <= 3:
                el = time.time() - t_ep
                print(json.dumps({"step": step, "epoch": ep + 1, **{k: round(v, 4) for k, v in parts.items()},
                                  "lr_dec": opt.param_groups[0]["lr"],
                                  "lr_br": opt.param_groups[1]["lr"] if br is not None else 0,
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
            model.eval()
            system.reset_probe(probe_images, dev_lab.maps)
            d = evaluate_dev(system, sel, human, gt_cache)
            if system.p_iou:
                d["dev_map_iou"] = round(float(np.mean(system.p_iou)), 4)
            system.reset_probe(None, None)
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
               "dev_presence_threshold": best["rec"]["dev_thr"], "decoder_params": count_params(model.dec),
               "branch_params": count_params(br) if br is not None else 0,
               "map_head_params": count_params(model.map) if model.map is not None else 0, "args": vars(args)}
    RESULTS.mkdir(exist_ok=True)
    (RESULTS / f"train_dense_{args.name}.json").write_text(json.dumps(summary, indent=2))
    (run_dir / "done.json").write_text(json.dumps(summary, indent=2))
    print("== DONE " + json.dumps({k: summary[k] for k in ("name", "best_epoch", "dev_presence_threshold")}), flush=True)


if __name__ == "__main__":
    main()
