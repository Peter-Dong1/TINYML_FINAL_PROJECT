# How good are the SAM 3 distillation labels? (vs COCO human annotations)

Every image in the distillation pools is a COCO train2017 image, so each one also has human annotations.
That lets us score the label-free SAM 3 labels that the students train on against COCO for the five
tabletop categories (bottle, bowl, cup, fork, spoon). The scoring is done by `experiments/00_data/scripts/label_quality.py`
(jobs 31158487 / 31158508 / 31158509, CPU). Raw numbers are in `results/label_quality.md` and
`results/label_quality_{pool,poolx,pooly}.json`. Example images are in `figures/label_quality_examples.png`,
with the SAM 3 box in red and COCO boxes in green.

## Label sets

| set | images | what it is |
|---|---|---|
| pool | 20,000 | original distillation pool; the first 2K are the curated train images |
| poolx | 50,000 | pool ranks 20,000–69,999, in the same seeded order (branch label-more) |
| pooly | 47,987 | the rest of train2017, excluding dev/val images |
| **total** | **117,987** | 38,587 SAM 3 positives (image × category, score ≥ 0.5), of which 20,181 are single-instance |

## Method

For each (image, category) pair:

- **Presence.** COCO counts a category as present when the image has at least one non-crowd instance of
  it. Pairs whose only instances are crowd are ignored. SAM 3 counts it as present when its top score is
  at least 0.5. From these we compute precision, recall and F1 with COCO as the reference, plus the AUROC
  of the raw SAM 3 score.
- **Boxes.** Measured on COCO single-instance positives (exactly one non-crowd instance and no crowd
  instance). The metric is the IoU between SAM 3's top box and the COCO box. If SAM 3 has no instance, the
  IoU counts as 0. Results are split by COCO size: small < 32², medium < 96², large otherwise.
- **Single-instance positives.** These are the pairs the decoder trains on. A pair qualifies when its top
  score is at least 0.5 and no other instance scores at least 0.5, unless that instance duplicates the top
  box (IoU ≥ 0.8). "Agree" means COCO also has exactly one instance and IoU(top, COCO) ≥ 0.5.
- **Disagreements.** When SAM 3 says present but COCO says absent, we look up which of all 80 COCO
  categories best overlaps SAM 3's top box. When COCO says present but SAM 3 misses it, we break the
  misses down by object size.

## Results (all five categories)

| set | COCO pos | SAM 3 pos | P | R | F1 | AUROC | top-box mIoU all / S / M / L | IoU ≥ 0.5 | IoU ≥ 0.75 | SAM 3 single pos | single agrees w/ COCO |
|---|---|---|---|---|---|---|---|---|---|---|---|
| pool | 8,497 | 9,605 | 0.770 | 0.871 | 0.817 | 0.988 | 0.779 / 0.645 / 0.822 / 0.885 | 0.851 | 0.796 | 5,298 | 0.632 |
| poolx | 11,562 | 14,769 | 0.692 | 0.884 | 0.776 | 0.991 | 0.789 / 0.676 / 0.824 / 0.888 | 0.869 | 0.805 | 7,636 | 0.505 |
| pooly | 11,222 | 14,213 | 0.697 | 0.883 | 0.779 | 0.992 | 0.784 / 0.670 / 0.818 / 0.885 | 0.864 | 0.798 | 7,247 | 0.497 |

By category on pool, F1 ranges from 0.78 (spoon, bottle) to 0.88 (fork). Box mIoU ranges from 0.71 (spoon)
to 0.82 (cup). Bottle has the lowest precision in every set (0.62–0.69). Per-category rows are in
`results/label_quality.md`.

SAM 3 says present but COCO has no box of that category: **pool** 1,900 have no COCO box of any kind with
IoU ≥ 0.5. The rest overlap fork 64, cup 55, bowl 45, spoon 29, wine glass 27, knife 21, vase 17, and so on.
poolx and pooly look the same, with 3,919 and 3,698 "no COCO box at all".

COCO positives that SAM 3 misses (score < 0.5), by the size of the largest COCO instance: **pool** small
643, medium 307, large 150. poolx: 776 / 396 / 173. pooly: 769 / 348 / 195.

## Interpretation

- **The boxes are good.** SAM 3's top box reaches IoU ~0.78 with the human box on average. 86% of boxes
  have IoU ≥ 0.5 and ~80% have IoU ≥ 0.75. For medium and large objects the mIoU is 0.82–0.89, close to
  inter-annotator agreement. This fits the finetune result that a decoder trained on SAM 3 boxes matches
  one trained on COCO boxes (A 0.344 vs A_coco 0.335 e2e on val).
- **The score ranks presence almost perfectly** (AUROC 0.99). At the fixed 0.5 threshold, precision is
  0.70 and recall 0.88. SAM 3 over-fires compared with COCO, so the operating point leans toward recall.
- **Many "false positives" are probably missing COCO annotations, not SAM 3 errors.** About 70% of them
  (1,900 of ~2,200 on pool) have no COCO box of *any* category on SAM 3's box. COCO is known to be
  incompletely annotated for small and cluttered tabletop items such as bottles on shelves and cups in
  the background. The examples figure shows many such cases. The real confusions are a smaller tail of
  near-synonyms: wine glass→cup, knife→fork/spoon, vase→bottle, sink→bowl. So the measured precision is a
  lower bound.
- **Small objects are the weak spot.** Small-object box mIoU is 0.65–0.68, against 0.82+ for medium and
  0.88+ for large. Most COCO positives that SAM 3 misses are small (58% on pool). This matches the
  students, which are also weakest on small objects.
- **More data, same quality.** poolx and pooly reproduce pool's box quality and AUROC. Their precision is
  lower (0.69 vs 0.77), partly because the curated first 2K of pool are tabletop-heavy. Together the three
  sets give about 3.8× the single-instance positives of pool alone (20,181 vs 5,298) and 38,587 positives
  in total.
- **Single-instance positives are noisier than their box quality suggests.** Only 50–63% "agree" with
  COCO single-instance. On pool, 3,513 of the 5,298 are also COCO single-instance. Most of the rest, 1,509,
  have *no* COCO instance; that is mostly the missing-annotation effect above. Only 276 are COCO
  multi-instance, where SAM 3 found just one instance above 0.5. Box precision is not the issue: the
  median top-box IoU is 0.91, and 0.84 mean on pairs where SAM 3 says present.

## Caveats

- COCO is the reference here, but it is not ground truth. Missing COCO annotations show up as SAM 3 false
  positives, so precision and single agreement are underestimated. We did not hand-audit a sample to put
  a number on this.
- Box IoU is measured only on COCO single-instance positives. Multi-instance scenes, where SAM 3's top
  box may pick a different instance than the human, are not scored.
- The presence threshold is fixed at 0.5, the threshold training uses. The best-F1 threshold may differ by
  category.
- Crowd-only pairs are ignored. COCO's category definitions (e.g. "cup" vs "wine glass") differ slightly
  from the text prompts given to SAM 3.
