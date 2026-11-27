# Full distillation from SAM 3: plan (branch `full-distill`)

## What changes compared with the current pipeline

| | Current ("box-level distillation") | Full distillation (this branch) |
|---|---|---|
| Training images | 2,000 COCO train images chosen **with COCO labels** (single-instance positives, matched negatives) | An **unlabeled pool** of up to 20K COCO train2017 images, chosen without looking at any annotation |
| Which (image, word) pairs exist | Built from COCO annotations | Every image × all 5 words |
| Presence label ("is there a cup?") | COCO (0/1) | **SAM 3's score** (soft target, or thresholded) |
| Box target | SAM 3's top box, only on COCO-positive pairs | SAM 3's top instance box |
| Where-is-it signal | Hard box (attention-in-box loss) | **SAM 3's soft spatial map** (score-weighted masks) as the attention target |
| Negatives | COCO images without the category | SAM 3 says "no" (score ≈ 0) |
| Dev (model selection, thresholds) | Human labels on dev | **SAM 3 labels on dev** (fully label-free variant) or human dev (reference) |
| Evaluation | Human-labeled val | Unchanged: human-labeled val, so the results stay comparable |

The pool is **nested** and starts with the 2,000 images the original heads trained on. The first N images of `pool.jsonl` are the subset of size N. At N = 2,000 the image set matches the original human-supervised head exactly.

## Experiments

1. **Data-scaling curve.** For N ∈ {2K, 5K, 10K, 20K}, train the head on the first N pool images with:
   - (a) full SAM 3 distillation (label-free)
   - (b) COCO human labels for the same N images, using the same multi-category recipe (boxes plus GT-mask maps)

   Report val e2e / cond / box mIoU, presence F1/AUROC, and seeds. The question: do teacher labels let a
   tiny head scale past the 2K human-labeled result, and how close do they track human labels at equal N?
2. **Ablations at the largest N.** Remove one teacher signal at a time:
   - soft map → box-only attention loss
   - soft presence → hard presence

## Pipeline (scripts)

1. `scripts/build_distill_pool.py`: the image list (`data/distill/pool.jsonl`) and, *only for the human
   comparison arm*, the COCO labels of those images (`data/distill/pool_coco.jsonl`). CPU.
2. `scripts/download_images.py --distill-pool N`: fetch the pool images. CPU, needs internet.
3. `scripts/distill_label.py`: SAM 3 on every pool image and dev image, all 5 words. Writes per (image, word)
   the max score, up to 10 instances (box, score) and a 64×64 uint8 soft map in the head's padded long-side
   frame. GPU, resumable.
4. `scripts/train_distill.py`: training on the pool with teacher or COCO targets, resampling negatives each epoch.
   Writes the same `head.pt` format, so `evaluate.py --system head:<run>` works unchanged. GPU.
5. `slurm/distill_*.sbatch`: label, then train the curve, then evaluate.
