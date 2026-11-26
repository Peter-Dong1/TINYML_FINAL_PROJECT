"""Run a frozen text-prompted teacher once and cache its best box per pair (proposal §3.2).

Teachers:
  sam3            facebookresearch/sam3 (gated weights: request access to facebook/sam3 on Hugging
                  Face, then `huggingface-cli login`). Intended for a CUDA GPU.
  groundingdino   IDEA-Research/grounding-dino-tiny via transformers (ungated). Also serves as the
                  "Grounding DINO + EfficientViT-SAM" baseline when run on val.

For every pair (positives AND negatives) the prompt is the bare category name. All candidates are
kept down to score 0 so that the confidence threshold can be chosen later on dev
(scripts/teacher_reliability.py). Output, appended and resumable:

    data/teacher_boxes/{teacher}_{split}.jsonl
    {"pair_id", "box_xyxy": [x0,y0,x1,y1] | null, "score": float | null,
     "n_above_0.5": int, "mask_iou_gt": float | null}      # mask_iou_gt: SAM 3 only, positives only

`mask_iou_gt` is the IoU of SAM 3's own top mask with the human mask, used for the "SAM 3"
accuracy row without storing masks.

Setup for SAM 3 (on the GPU machine):
    git clone https://github.com/facebookresearch/sam3 third_party/sam3 && pip install -e third_party/sam3
    huggingface-cli login

Usage:
    python scripts/cache_teacher_boxes.py --teacher sam3 --splits dev train val
    python scripts/cache_teacher_boxes.py --teacher groundingdino --splits dev train val
"""

import argparse
import json
import sys
import time
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import tgsam  # noqa: E402,F401

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402
from tqdm import tqdm  # noqa: E402

from tgsam.data import gt_mask, load_pairs, mask_iou  # noqa: E402
from tgsam.evit import default_device  # noqa: E402
from tgsam.paths import TEACHER_BOXES, THIRD_PARTY, image_path  # noqa: E402


class Sam3Teacher:
    name = "sam3"

    def __init__(self, device):
        repo = THIRD_PARTY / "sam3"
        if repo.exists() and str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        self.device = str(device)
        model = build_sam3_image_model(device=self.device)
        # threshold 0: keep every candidate; we pick the top one and threshold later on dev
        self.proc = Sam3Processor(model, device=self.device, confidence_threshold=0.0)
        self.state = None

    def set_image(self, img: Image.Image):
        self.state = self.proc.set_image(img)  # PIL, so (w, h) are read correctly

    def query(self, category: str):
        out = self.proc.set_text_prompt(prompt=category, state=self.state)
        scores = out["scores"]
        if scores.numel() == 0:
            return None, None, 0, None
        k = int(scores.argmax())
        mask = out["masks"][k].squeeze().cpu().numpy().astype(bool)
        return (out["boxes"][k].tolist(), float(scores[k]), int((scores > 0.5).sum()), mask)


class GroundingDinoTeacher:
    """Grounding DINO (tiny) via transformers.

    Speed on an M3 Pro was ~3 s per (image, category) at the default 800-1333 px input, i.e. ~7 h
    for all pairs. Two changes make it ~1 forward per image:
      * images are kept at COCO's native size (longest edge 640) instead of being upsampled;
      * one prompt lists all five categories ("bottle. bowl. cup. fork. spoon."), the standard way
        Grounding DINO is run on COCO; each category's score for a box is the max token
        probability over that category's tokens. Use --gdino-per-category for the slow
        one-prompt-per-pair variant.
    """

    name = "groundingdino"

    def __init__(self, device, model_id="IDEA-Research/grounding-dino-tiny", longest_edge=640, per_category=False):
        from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor

        self.device = device
        self.proc = AutoProcessor.from_pretrained(model_id)
        if longest_edge:
            self.size = {"shortest_edge": min(800, longest_edge), "longest_edge": longest_edge}
        else:
            self.size = None
        self.model = AutoModelForZeroShotObjectDetection.from_pretrained(model_id, use_safetensors=True)
        self.model = self.model.to(device).eval()
        self.per_category = per_category
        self.img = None
        self.cache = {}

    def set_image(self, img: Image.Image):
        self.img = img
        self.cache = {}

    def _run(self, text: str):
        kw = {"size": self.size} if self.size else {}
        inputs = self.proc(images=self.img, text=text, return_tensors="pt", **kw).to(self.device)
        outputs = self.model(**inputs)
        W, H = self.img.size
        probs = outputs.logits.sigmoid()[0]                      # (queries, text tokens)
        boxes = outputs.pred_boxes[0]                            # cxcywh normalised
        boxes = torch.stack([boxes[:, 0] - boxes[:, 2] / 2, boxes[:, 1] - boxes[:, 3] / 2,
                             boxes[:, 0] + boxes[:, 2] / 2, boxes[:, 1] + boxes[:, 3] / 2], -1)
        boxes = boxes * torch.tensor([W, H, W, H], device=boxes.device)
        return inputs.input_ids[0].tolist(), probs, boxes

    def _token_span(self, ids: list[int], phrase: str) -> list[int]:
        target = self.proc.tokenizer(phrase, add_special_tokens=False).input_ids
        for s in range(len(ids) - len(target) + 1):
            if ids[s:s + len(target)] == target:
                return list(range(s, s + len(target)))
        raise ValueError(f"{phrase!r} not found in prompt tokens")

    @torch.inference_mode()
    def query(self, category: str):
        if self.per_category:
            ids, probs, boxes = self._run(f"{category}.")
        else:
            if "all" not in self.cache:
                from tgsam.paths import CATEGORIES
                self.cache["all"] = self._run(" ".join(f"{c}." for c in sorted(CATEGORIES)))
            ids, probs, boxes = self.cache["all"]
        span = self._token_span(ids, category)
        scores = probs[:, span].max(-1).values                   # per query score for this category
        k = int(scores.argmax())
        return boxes[k].tolist(), float(scores[k]), int((scores > 0.5).sum()), None


TEACHERS = {"sam3": Sam3Teacher, "groundingdino": GroundingDinoTeacher}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, choices=list(TEACHERS))
    ap.add_argument("--splits", nargs="+", default=["dev", "train", "val"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit-images", type=int, default=None, help="debug: first N images per split")
    args = ap.parse_args()

    device = torch.device(args.device) if args.device else default_device()
    teacher = TEACHERS[args.teacher](device)
    TEACHER_BOXES.mkdir(parents=True, exist_ok=True)

    for split in args.splits:
        out_path = TEACHER_BOXES / f"{args.teacher}_{split}.jsonl"
        done = set()
        if out_path.exists():
            done = {json.loads(line)["pair_id"] for line in open(out_path)}
        by_image = defaultdict(list)
        for p in load_pairs(split):
            if p["pair_id"] not in done:
                by_image[(p["coco_split"], p["file_name"])].append(p)
        items = list(by_image.items())[: args.limit_images]
        print(f"{split}: {len(done)} cached, {sum(len(v) for _, v in items)} pairs to run over {len(items)} images")

        times = []
        with open(out_path, "a") as f:
            for (coco_split, file_name), pairs in tqdm(items, desc=f"{args.teacher} {split}"):
                img = Image.open(image_path(file_name, coco_split)).convert("RGB")
                t0 = time.perf_counter()
                teacher.set_image(img)
                for p in pairs:
                    box, score, n_conf, mask = teacher.query(p["category"])
                    rec = {"pair_id": p["pair_id"], "box_xyxy": box, "score": score, "n_above_0.5": n_conf,
                           "mask_iou_gt": None}
                    if mask is not None and p["label"] == 1:
                        rec["mask_iou_gt"] = mask_iou(mask, gt_mask(p))
                    f.write(json.dumps(rec) + "\n")
                times.append((time.perf_counter() - t0) / len(pairs))
                f.flush()
        if times:
            print(f"{split}: median {1e3 * float(np.median(times)):.0f} ms per pair on {device}")


if __name__ == "__main__":
    main()
