# Full distillation v2: a clean data-scaling curve (branch `full-distill-v2`)

STATUS: stub written while jobs were still running. Results table / figure / interpretation still to fill in
from `results/distill_v2_summary.json`, `results/distill_v2_table.md`, `figures/fig11_scaling_curve.png`.

## Jobs
- 31149076 (STAGE=sanity, logs/distill-v2-31149076.out): `train_head.py --supervision human --name ref_human`
  (original recipe re-run here) + v2 recipe at 2K, COCO and SAM 3 labels, seeds 0/1/2, all evaluated on val.
- 31150574 (STAGE=curve, dependency afterany:31149076, logs/distill-v2-31150574.out): filtered ordering N in
  {2K,3K,4K,5K,20K} both arms seed 0; seeds 1,2 at 2K and 20K both arms; 20K with 2x steps both arms;
  nested ordering 5K,10K both arms; SAM 3 ablations at 20K (single-cut 0.3, map attention, soft presence,
  all positives incl. multi-instance); evaluate.py on val for every head (and every `_hdev` reference
  selection); then `scripts/distill_v2_summary.py`. Resumable: `STAGE=curve sbatch --export=ALL,STAGE=curve slurm/distill_v2.sbatch`.

## What to check in the morning
1. `grep SANITY logs/distill-v2-31150574.out`: v2 COCO 2K (v2_filtered_coco_2k_s{0,1,2}) should be ~0.232 +- 0.018 e2e
   like the original human head (ref_human re-run gives the same-environment number). If it is clearly lower,
   the curve is not trustworthy; remaining recipe differences: negatives resampled each epoch (orig. fixed),
   dev evaluated every 199 steps (= orig. epoch), otherwise identical (same 3170 positives, 1:1 per-category negatives).
2. `results/distill_v2_table.md` and `figures/fig11_scaling_curve.png`.
3. If the job timed out, resubmit the same command (finished runs/evals are skipped).

## Design (vs v1 = scripts/train_distill.py, unchanged)
- (a) attention target = box (attention-in-box loss, as train_head.py); v1 soft map via `--attn-target map`.
- (b) single-instance pairs only. SAM 3: positive = top score >= 0.5 and no other non-duplicate instance
  (box IoU < 0.8 with the top) scoring >= 0.5 ("exactly one confident instance", `--single-cut`, 0.3 as ablation);
  negative = top score < 0.1; multi-instance and ambiguous (0.1-0.5) pairs dropped. COCO: exactly 1 non-crowd
  instance (build_pairs.py rule); negatives = no annotation; rest dropped. v1 pairs via `--no-single-only`.
- (c) per category as many negatives as positives, resampled each epoch, hard first (images where another of
  the 5 categories is confidently present by the arm's own labels). At 2K COCO this gives exactly the original
  3170 positives + 3170 negatives per epoch.
- (d) constant compute: 7960 optimiser steps (= 40 x ceil(6340/32), the original 2K run) for every N; dev
  evaluated every 199 steps; OneCycle over the run. 2x-steps variant at 20K.
- (e) `--order filtered`: the 2K curated images, then the remaining pool images where SAM 3's max score over the
  5 categories >= 0.5 (3343 images, shuffled), then the rest. Label-free.
- (f) selection = mean(dev box IoU, dev presence acc@0.5) as train_head.py, threshold = max-F1 on the same dev.
  SAM 3 arm: own = SAM 3-labelled 300 dev images with the same single-instance rules, 1:1 per category
  (770 pairs); reference = human data/pairs/dev.jsonl (`<run>_hdev`). COCO arm: data/pairs/dev.jsonl.

## Known limitation (found before training)
The labelled pool has only ~5.3K single-instance SAM 3 positives in total (2536 in the first 2K, the remaining
18K random COCO images add ~2.8K). With filtered ordering positives grow ~linearly 2K->5K (2536 -> 4988) and
are saturated by ~5.3K images: filtered 10K/20K add only easy negatives, which the hard-first sampler does not
even draw, so filtered 20K == nested 20K == ~5.3K effective images (2.1x positives of 2K). The curve
therefore spans only 1x -> 2.1x positives; going further needs labelling more pool images (not done here).
