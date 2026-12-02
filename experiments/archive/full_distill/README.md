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

1. `experiments/00_data/scripts/build_distill_pool.py`: the image list (`data/distill/pool.jsonl`) and, *only for the human
   comparison arm*, the COCO labels of those images (`data/distill/pool_coco.jsonl`). CPU.
2. `experiments/00_data/scripts/download_images.py --distill-pool N`: fetch the pool images. CPU, needs internet.
3. `experiments/00_data/scripts/distill_label.py`: SAM 3 on every pool image and dev image, all 5 words. Writes per (image, word)
   the max score, up to 10 instances (box, score) and a 64×64 uint8 soft map in the head's padded long-side
   frame. GPU, resumable.
4. `experiments/archive/full_distill/scripts/train_distill.py`: training on the pool with teacher or COCO targets, resampling negatives each epoch.
   Writes the same `head.pt` format, so `evaluate.py --system head:<run>` works unchanged. GPU.
5. `slurm/distill_*.sbatch`: label, then train the curve, then evaluate.

## Results (job 30754611, one L40S, commit `b34d16c`, 2h34m, no errors)

All runs are evaluated on the unchanged human-labelled val set (1,586 pairs, 793 positives). Metric: e2e mask
mIoU on positives, scored 0 on abstention (ignores false positives, so P/R/F1 are listed too).
Files: `results/train_fd_*.json` (one per run), `results/eval_head_fd_*_val.json` (val eval per run),
`results/distill_summary.json` (mean ± std per arm/N, written by `experiments/archive/full_distill/scripts/distill_summary.py`).
`fd_<labels>_<N>[_<variant>][_s<seed>]`; seed 0 has no suffix. 2K and 20K have 3 seeds; 5K and 10K one seed.

**Data-scaling curve, default recipe** (soft presence, top-instance box, 64×64 soft-map attention target):

| N images | SAM 3 labels (no human labels anywhere) | COCO human labels, same recipe | epochs | positives (SAM 3 / COCO) |
|---|---|---|---|---|
| 2K | 0.184 ± 0.006 | 0.183 ± 0.007 | 40 | 4,126 / 4,134 |
| 5K | 0.162 (1 seed) | 0.165 (1 seed) | 16 | 5,004 / 4,830 |
| 10K | 0.159 (1 seed) | 0.165 (1 seed) | 12 | 6,519 / 6,037 |
| 20K | 0.178 ± 0.010 | 0.170 ± 0.009 | 12 | 9,605 / 8,497 |

Other metrics at 20K (SAM 3 vs COCO): box mIoU 0.278 ± 0.003 vs 0.270 ± 0.003, small 0.085 ± 0.009 vs
0.066 ± 0.009, presence F1 0.690 vs 0.696.

**Ablations at 20K, SAM 3 arm, seed 0 only.** Δ is vs the 3-seed default mean 0.178 (std 0.010); vs the seed-0 default run (0.168) the deltas are +0.042 / +0.011 / −0.027. Single-seed ablations: only the attention-in-box and all-instances effects exceed ~2σ.

| variant | e2e (seed 0) | Δ vs default mean |
|---|---|---|
| attention-in-box loss (the original recipe's hard-box attention target) | **0.210** | +0.032 |
| default (soft map, top instance) | 0.178 ± 0.010 | – |
| hard presence target instead of soft | 0.179 | +0.001 |
| soft map over all instances | 0.141 | −0.037 |

### Interpretation

1. **SAM 3 labels = COCO human labels at every N.** 2K: 0.184 ± 0.006 vs 0.183 ± 0.007; 20K: 0.178 ± 0.010
   vs 0.170 ± 0.009; 5K / 10K single seed and within 0.006. The SAM 3 arm uses no human labels at all,
   including model selection (SAM 3-labelled dev). The small-object edge at 20K (0.085 vs 0.066) is ~1.5σ
   of the combined seed std, so not a firm result.
2. **The full-distillation recipe underperforms the original recipe.** At 2K the COCO arm trains on the
   *identical 2,000 images* as the original human-box head (`final` branch) and scores 0.183 vs 0.232 ± 0.018.
   The drop comes from the recipe, not the labels. Likely causes:
   - the soft-map attention target: replacing it with the original attention-in-box loss gives +0.032 at
     20K (0.210, single seed); spreading the map over all instances costs −0.037;
   - multi-instance positives: here every image × word is a pair, and 36 % of COCO positives over the 20K
     pool have more than one instance (23 % in the first 2K; SAM 3: 39–45 % with ≥ 2 instances scoring
     ≥ 0.5), so the "top" box target is ambiguous; the original pairs and val use single-instance positives only;
   - thresholds / checkpoints are chosen on a label-source dev set that is unbalanced and includes
     multi-instance positives.
3. **The scaling curve is confounded; "more data does not help" is not established.**
   - The pool is nested: the first 2K images are the curated tabletop train images (41 % of image × word
     pairs positive); the remaining 18K are random COCO train images (~5–6 % positive). 2K → 20K images
     gives only 2.3× more positives (4,126 → 9,605 for SAM 3).
   - Epochs scale as `40·2000/N` with a floor of 12, so 20K runs see fewer positive examples in total
     (12 × 9,605 ≈ 115K vs 40 × 4,126 ≈ 165K at 2K) and are under-trained: training GIoU loss at the best
     epoch is ~0.88–0.93 at 20K vs ~0.48–0.67 at 2K, and the best epoch is at or next to the last one
     (10–12 of 12).
4. **Soft vs hard presence: no difference** (0.179 vs 0.178).
5. **Sanity checks:** pool vs val/dev image overlap is 0 (checked on image ids; the first 2K pool images are
   exactly the original train images); SAM 3 vs COCO on dev: single-instance top-box mIoU 0.798, presence
   P 0.869 / R 0.871.

**Status:** a v2 experiment (attention-in-box loss, single-instance positives, constant step budget across N)
is in progress on branch `full-distill-v2`; its results are not part of this branch.
The SAM 3 / COCO label maps (`data/distill/*.npy`, ~1.6 GB) and the job log are gitignored.
