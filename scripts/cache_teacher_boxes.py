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

Setup for SAM 3 (on the GPU machine; see environment.md for Engaging):
    git clone https://github.com/facebookresearch/sam3 third_party/sam3 && pip install -e third_party/sam3
    hf auth login

Exit status is non-zero if a split wrote 0 records while pairs were pending, or if a split's file
does not end up with one line per pair (or per selected pair with --limit-images). Re-running
resumes: already-cached pair_ids are skipped and a truncated last line is dropped and redone.

Usage:
    python scripts/cache_teacher_boxes.py --teacher sam3 --splits dev val train [--sam3-precision bf16]
    python scripts/cache_teacher_boxes.py --teacher sam3 --splits dev --limit-images 3 --out-dir outputs/smoke
    python scripts/cache_teacher_boxes.py --teacher groundingdino --splits dev train val
"""

import argparse
import contextlib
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
    """Native facebookresearch/sam3 image model (checkpoint facebook/sam3 / sam3.pt via HF).

    precision: "bf16" runs set_image/set_text_prompt under torch.autocast(cuda, bfloat16) with TF32
    matmuls, as in upstream's examples/sam3_image_predictor_example.ipynb. The only valid SAM 3
    run so far (colab-sam3 dev) has bf16-quantised scores, so it ran that way. "fp32" = no autocast.
    "auto" = bf16 if the GPU supports it natively (Ampere+, e.g. L40S), else fp32 (e.g. T4).
    """

    name = "sam3"

    def __init__(self, device, precision="auto", confidence_threshold=0.0):
        device = torch.device(device)
        if device.type != "cuda" or not torch.cuda.is_available():
            raise RuntimeError(f"SAM 3 needs a CUDA GPU (it hard-codes .cuda() in places); got device={device}, "
                               f"torch.cuda.is_available()={torch.cuda.is_available()}")
        repo = THIRD_PARTY / "sam3"
        if repo.exists() and str(repo) not in sys.path:
            sys.path.insert(0, str(repo))
        from sam3.model.sam3_image_processor import Sam3Processor
        from sam3.model_builder import build_sam3_image_model

        if precision == "auto":
            precision = "bf16" if torch.cuda.is_bf16_supported(including_emulation=False) else "fp32"
        if precision == "bf16" and not torch.cuda.is_bf16_supported(including_emulation=False):
            raise RuntimeError(f"--sam3-precision bf16 requested but {torch.cuda.get_device_name(device)} has no native bf16")
        self.precision = precision
        if precision == "bf16":
            torch.backends.cuda.matmul.allow_tf32 = True
            torch.backends.cudnn.allow_tf32 = True
        # sam3's builder only moves the model when device == "cuda" exactly (not "cuda:0"), and
        # several of its modules allocate on the current CUDA device, so pin that device and move
        # the model ourselves.
        torch.cuda.set_device(device)
        self.device = f"cuda:{torch.cuda.current_device()}"
        model = build_sam3_image_model(device="cuda").to(self.device).eval()
        # threshold 0: keep every candidate; we pick the top one and threshold later on dev
        self.proc = Sam3Processor(model, device=self.device, confidence_threshold=confidence_threshold)
        self.state = None
        print(f"sam3: {torch.cuda.get_device_name(device)}, precision={precision}, "
              f"confidence_threshold={confidence_threshold}, torch {torch.__version__}", flush=True)

    def _ctx(self):
        if self.precision == "bf16":
            return torch.autocast(device_type="cuda", dtype=torch.bfloat16)
        return contextlib.nullcontext()

    def set_image(self, img: Image.Image):
        with self._ctx():
            self.state = self.proc.set_image(img)  # PIL, so (w, h) are read correctly

    def query(self, category: str):
        with self._ctx():
            out = self.proc.set_text_prompt(prompt=category, state=self.state)
        scores = out["scores"].float()
        if scores.numel() == 0:
            return None, None, 0, None
        k = int(scores.argmax())
        mask = out["masks"][k].squeeze().cpu().numpy().astype(bool)
        return (out["boxes"][k].float().tolist(), float(scores[k]), int((scores > 0.5).sum()), mask)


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


def load_done(out_path: Path) -> set[str]:
    """pair_ids already cached. A job killed mid-write can leave a truncated last line: drop it
    (rewriting the file) so the resumed run redoes that pair instead of crashing on it."""
    if not out_path.exists():
        return set()
    lines = out_path.read_text().splitlines(keepends=True)
    good, done = [], set()
    for i, line in enumerate(lines):
        try:
            pid = json.loads(line)["pair_id"]
        except (json.JSONDecodeError, KeyError):
            if i == len(lines) - 1:
                print(f"WARNING: dropping truncated last line of {out_path}: {line[:80]!r}", flush=True)
                break
            sys.exit(f"ERROR: {out_path} line {i + 1} is corrupt (not the last line): {line[:80]!r}")
        if pid not in done:
            done.add(pid)
            good.append(line if line.endswith("\n") else line + "\n")
    if len(good) != len(lines):
        out_path.write_text("".join(good))
    return done


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--teacher", required=True, choices=list(TEACHERS))
    ap.add_argument("--splits", nargs="+", default=["dev", "train", "val"])
    ap.add_argument("--device", default=None)
    ap.add_argument("--limit-images", type=int, default=None, help="debug: first N images per split")
    ap.add_argument("--out-dir", type=Path, default=TEACHER_BOXES,
                    help="where {teacher}_{split}.jsonl go (default data/teacher_boxes; smoke tests use outputs/)")
    ap.add_argument("--sam3-precision", default="auto", choices=["auto", "bf16", "fp32"])
    args = ap.parse_args()

    # Fail before loading a 3.5 GB model if any input is missing.
    for split in args.splits:
        missing = sorted({str(image_path(p["file_name"], p["coco_split"])) for p in load_pairs(split)
                          if not image_path(p["file_name"], p["coco_split"]).exists()})
        if missing:
            sys.exit(f"ERROR: {len(missing)} {split} images missing (e.g. {missing[:2]}); run scripts/download_images.py")

    device = torch.device(args.device) if args.device else default_device()
    kw = {"precision": args.sam3_precision} if args.teacher == "sam3" else {}
    teacher = TEACHERS[args.teacher](device, **kw)
    args.out_dir.mkdir(parents=True, exist_ok=True)

    failures = []
    for split in args.splits:
        out_path = args.out_dir / f"{args.teacher}_{split}.jsonl"
        all_pairs = load_pairs(split)
        done = load_done(out_path)
        by_image = defaultdict(list)
        for p in all_pairs:
            if p["pair_id"] not in done:
                by_image[(p["coco_split"], p["file_name"])].append(p)
        items = list(by_image.items())[: args.limit_images]
        n_todo = sum(len(v) for _, v in items)
        print(f"{split}: {len(done)} cached, {n_todo} pairs to run over {len(items)} images -> {out_path}", flush=True)

        times, n_written = [], 0
        with open(out_path, "a") as f:
            for (coco_split, file_name), pairs in tqdm(items, desc=f"{args.teacher} {split}", mininterval=30):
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
                    n_written += 1
                times.append((time.perf_counter() - t0) / len(pairs))
                f.flush()
        if times:
            print(f"{split}: median {1e3 * float(np.median(times)):.0f} ms per pair on {device}", flush=True)

        # Loud failure checks: never leave a silently empty / short cache behind.
        n_lines = sum(1 for line in open(out_path) if line.strip())
        expected = len(done) + n_todo if args.limit_images else len(all_pairs)
        print(f"{split}: wrote {n_written} records this run; file has {n_lines} lines, expected {expected}", flush=True)
        if n_todo and n_written == 0:
            failures.append(f"{split}: 0 records written although {n_todo} pairs were pending")
        if n_lines != expected:
            failures.append(f"{split}: {out_path} has {n_lines} lines, expected {expected}")
    if failures:
        sys.exit("ERROR: " + "; ".join(failures))


if __name__ == "__main__":
    main()
