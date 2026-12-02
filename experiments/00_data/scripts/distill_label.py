"""Label an image set for full distillation: every image x all 5 categories.

--source sam3   SAM 3 (bf16 autocast, as in cache_teacher_boxes.Sam3Teacher). Per (image, category):
                score = max over SAM 3's queries of sigmoid(logit) * sigmoid(presence) (no threshold),
                instances = up to --max-inst queries with score >= --min-inst-score (box xyxy px),
                map = max over those instances of score * mask probability, in the head's frame.
                SAM 3 masks are taken at its low resolution and resized straight into the 64x64
                head frame (no full-resolution upsampling of ~200 masks per query). GPU.
--source coco   COCO annotations (data/distill/{set}_coco.jsonl; human comparison arm only):
                score 1/0, instances = annotated boxes (score 1), map = union of instance masks. CPU.

Output: data/distill/{source}_{set}.jsonl + {source}_{set}_maps.npy (format in src/tgsam/distill.py).
Resumable: labelled ranks are skipped; maps are flushed before their jsonl lines are written.

Usage:
    python experiments/00_data/scripts/distill_label.py --source coco --set dev
    python experiments/00_data/scripts/distill_label.py --source sam3 --set pool --limit 20000
    python experiments/00_data/scripts/distill_label.py --source sam3 --set poolx   # extension, new files only (experiments/00_data/LABEL_MORE.md)
    python experiments/00_data/scripts/distill_label.py --source sam3 --set pooly   # the rest of train2017 (experiments/00_data/README.md)
"""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "experiments/01_grounding_head/scripts"))  # evaluate, cache_teacher_boxes
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from pycocotools import mask as mask_utils  # noqa: E402
from tqdm import tqdm  # noqa: E402

from tgsam.distill import CATS, DISTILL, load_images, paths, read_done, to_head_frame  # noqa: E402
from tgsam.head import GRID  # noqa: E402
from tgsam.paths import image_path  # noqa: E402


class Sam3Labeler:
    def __init__(self, max_inst=10, min_inst_score=0.05):
        from cache_teacher_boxes import Sam3Teacher
        self.t = Sam3Teacher("cuda", confidence_threshold=0.0)
        self.model, self.proc = self.t.proc.model, self.t.proc
        self.max_inst, self.min_inst_score = max_inst, min_inst_score
        with torch.inference_mode(), self.t._ctx():
            self.text = {c: self.model.backbone.forward_text([c], device="cuda") for c in CATS}

    @torch.inference_mode()
    def __call__(self, img: Image.Image):
        W, H = img.size
        out = {}
        with self.t._ctx():
            state = self.proc.set_image(img)
            maps = torch.zeros(2, len(CATS), GRID, GRID, device="cuda")
            for ci, c in enumerate(CATS):
                state["backbone_out"].update(self.text[c])
                o = self.model.forward_grounding(backbone_out=state["backbone_out"], find_input=self.proc.find_stage,
                                                 geometric_prompt=self.model._get_dummy_prompt(), find_target=None)
                probs = (o["pred_logits"].float().sigmoid() * o["presence_logit_dec"].float().sigmoid().unsqueeze(1))
                probs = probs.squeeze(-1)[0]                                   # (Q,)
                order = probs.argsort(descending=True)
                keep = order[probs[order] >= self.min_inst_score][: self.max_inst]
                cx, cy, bw, bh = o["pred_boxes"][0, keep].float().unbind(-1)
                boxes = torch.stack([(cx - bw / 2) * W, (cy - bh / 2) * H, (cx + bw / 2) * W, (cy + bh / 2) * H], -1)
                s = probs[keep]
                if len(keep):
                    m = to_head_frame(o["pred_masks"][0, keep].float().sigmoid(), H, W)   # (K,64,64)
                    maps[0, ci] = m[0]
                    maps[1, ci] = (m * s[:, None, None]).amax(0)
                out[c] = {"score": round(float(probs.max()), 5),
                          "inst": [[round(v, 2) for v in b] + [round(float(x), 5)] for b, x in zip(boxes.tolist(), s)]}
        return out, maps.cpu().numpy()


def coco_labeler(set_name):
    by_id = {}
    with open(DISTILL / f"{set_name}_coco.jsonl") as f:
        for line in f:
            r = json.loads(line)
            by_id[r["image_id"]] = r["categories"]

    def label(im: dict):
        H, W = im["height"], im["width"]
        cats = by_id[im["image_id"]]
        out, maps = {}, np.zeros((2, len(CATS), GRID, GRID), np.float32)
        for ci, c in enumerate(CATS):
            inst = cats[c]
            if inst:
                ms = []
                inst = sorted(inst, key=lambda a: -a["area"])
                for a in inst:
                    seg = a["segmentation"]
                    rle = (mask_utils.frPyObjects(seg, H, W) if isinstance(seg, list)
                           else mask_utils.frPyObjects(seg, H, W) if isinstance(seg.get("counts"), list) else seg)
                    ms.append(mask_utils.decode(mask_utils.merge(rle) if isinstance(rle, list) else rle))
                m = to_head_frame(torch.from_numpy(np.stack(ms).astype(np.float32)), H, W)
                maps[0, ci] = m[0].numpy()
                maps[1, ci] = m.amax(0).numpy()
            inst = sorted(inst, key=lambda a: -a["area"])
            out[c] = {"score": 1.0 if inst else 0.0, "inst": [[round(v, 2) for v in a["bbox_xyxy"]] + [1.0] for a in inst]}
        return out, maps

    return label


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=["sam3", "coco"])
    ap.add_argument("--set", required=True, choices=["pool", "dev", "poolx", "pooly"])
    ap.add_argument("--limit", type=int, default=None, help="label only the first N images of the set")
    ap.add_argument("--max-inst", type=int, default=10)
    ap.add_argument("--min-inst-score", type=float, default=0.05)
    args = ap.parse_args()

    images = load_images(args.set)
    n = len(images) if args.limit is None else min(args.limit, len(images))
    jp, mp = paths(args.source, args.set)
    if mp.exists():
        maps = np.load(mp, mmap_mode="r+")
        if maps.shape != (len(images), 2, len(CATS), GRID, GRID):
            sys.exit(f"ERROR: {mp} has shape {maps.shape}, expected {(len(images), 2, len(CATS), GRID, GRID)}")
    else:
        maps = np.lib.format.open_memmap(mp, mode="w+", dtype=np.uint8, shape=(len(images), 2, len(CATS), GRID, GRID))
    done = read_done(jp)
    todo = [im for im in images[:n] if im["rank"] not in done]
    missing = [im["file_name"] for im in todo if not image_path(im["file_name"], im["coco_split"]).exists()]
    if args.source == "sam3" and missing:
        sys.exit(f"ERROR: {len(missing)} images missing (e.g. {missing[:3]}); run download_images.py --distill-pool")
    print(f"{args.source}/{args.set}: {len(done)} done, {len(todo)} to label (first {n} of {len(images)}) -> {jp}", flush=True)

    labeler = Sam3Labeler(args.max_inst, args.min_inst_score) if args.source == "sam3" else coco_labeler(args.set)
    buf, t0 = [], time.time()
    with open(jp, "a") as f:
        for k, im in enumerate(tqdm(todo, mininterval=60, desc=f"{args.source} {args.set}")):
            if args.source == "sam3":
                out, m = labeler(Image.open(image_path(im["file_name"], im["coco_split"])).convert("RGB"))
            else:
                out, m = labeler(im)
            maps[im["rank"]] = np.round(np.clip(m, 0, 1) * 255).astype(np.uint8)
            buf.append(json.dumps({"image_id": im["image_id"], "rank": im["rank"], "cats": out}))
            if len(buf) >= 50 or k == len(todo) - 1:
                maps.flush()
                f.write("".join(b + "\n" for b in buf)); f.flush()
                buf = []
    maps.flush()
    final = read_done(jp)
    got = sum(r in final for r in range(n))
    dt = time.time() - t0
    print(f"{args.source}/{args.set}: {got}/{n} labelled ({len(todo)} this run, {dt / max(1, len(todo)):.3f} s/image)")
    if got != n:
        sys.exit(f"ERROR: expected {n} labelled images, have {got}")
    pos = {c: sum(final[r]["cats"][c]["score"] >= 0.5 for r in range(n)) for c in CATS}
    print("images with score >= 0.5:", {c: f"{v} ({v / n:.1%})" for c, v in pos.items()})


if __name__ == "__main__":
    main()
