# Project status report (2026-11-30)

The numbers come from one L40S run per pipeline:
- `final` branch, job 30750859: 3 seeds.
- `full-distill` branch, job 30754611.

All of them are evaluated on the same human-labelled val set: 1586 pairs, 793 of them positive. The metric is e2e mask mIoU on positives, scored 0 when the head abstains.

## 1. What changed in the repo

| who | branch | what | status |
|---|---|---|---|
| Priyanka | `main` (merged colab-sam3) | SAM 3 teacher boxes from Colab. **Mask loss through the frozen EViT-SAM decoder** (`--w-mask`, `--mask-target gt\|decoded`). | Results are single-seed, trained on M3 Pro / T4, so they don't share provenance with `final`. |
| Zaee | `zaee-seeds` (new, off engaging-sam3-results) | `slurm/seeds.sbatch` (5 heads × seed) and `scripts/aggregate_seeds.py`: mean±std, presence AUROC, a "gated" score that penalizes false alarms, and a paired bootstrap. | Code only, no results committed. `final` already ran 3 seeds of the same 5 heads, so `aggregate_seeds.py` could run on those outputs. |
| Peter | `final` (pushed) | Everything regenerated on L40S with 3 seeds. | Done, committed with README/FINDINGS updated to these numbers. |
| Peter | `full-distill` (pushed) | Full SAM 3 distillation over a 20K COCO pool. | Done (2h34m, no errors); results in the Results section of `experiments/archive/full_distill/README.md`. A v2 run is in progress on `full-distill-v2`. |

## 2. Final numbers (`final`, L40S, mean ± std over 3 seeds)

| system | e2e mIoU | box mIoU | small | med+large | presence F1 | latency | params |
|---|---|---|---|---|---|---|---|
| SAM 3 boxes → EViT-SAM (teacher) | 0.633 | 0.802 | 0.522 | 0.690 | 0.875 | 75.7 ms (SAM 3 own masks, conf 0.5) | 841M |
| Grounding DINO → EViT-SAM (teacher) | 0.556 | 0.711 | 0.369 | 0.651 | 0.775 | 58.2 ms (per-category prompt) | 207M |
| **head, SAM 3 boxes** | **0.251 ± 0.006** | 0.321 | 0.117 | 0.319 | 0.679 | **9.5 ms** | **35.3M** (+0.53M head) |
| head, human boxes | 0.232 ± 0.018 | 0.295 | 0.113 | 0.293 | 0.704 | 9.5 ms | 35.3M |
| head, human boxes (same pairs as SAM 3) | 0.244 ± 0.015 | 0.318 | 0.123 | 0.305 | 0.684 | | |
| head, G-DINO boxes | 0.239 ± 0.010 | 0.320 | 0.108 | 0.305 | 0.652 | | |
| head, human boxes (same pairs as G-DINO) | 0.243 ± 0.009 | 0.315 | 0.109 | 0.311 | 0.676 | | |

- **Box-level distillation from SAM 3 (no human box annotation) matches human-box supervision**: 0.251 ± 0.006 vs 0.232 ± 0.018 (all pairs) and 0.244 ± 0.015 (same pairs). All head differences are within ~2σ of seed noise (std 0.006–0.018), so they are ties.
- e2e ignores false positives on negatives; read it with presence F1 (the human head has the best F1 but the lowest precision, 0.59).
- Latency: one benchmark on one L40S; absolute ms vary ~±25 % between jobs on shared nodes, ratios are stable. G-DINO accuracy used one prompt for all 5 categories (`per_category=False`), the benchmark used one prompt per query (`per_category=True`), both 640 px. SAM 3 benchmark runs at confidence 0.5; teacher thresholds were dev-chosen (SAM 3 0.44, G-DINO 0.33).
- The head is **8× faster than SAM 3 and has 24× fewer parameters**, but it is far from the teacher: ~0.25 vs 0.633.
- The bottleneck is **localization**. Given a good box, the frozen decoder segments well: SAM 3's boxes through the same decoder reach 0.633. The training logs show overfitting (train GIoU ~0.7 vs dev box IoU ~0.30–0.37; dev loss lowest at epoch 7–12 of 40), so the head looks data-limited, not capacity-limited.

## 2b. Presence AUROC / gated score (Zaee's `aggregate_seeds.py`, run read-only on `final`)

Zaee's script expects `<run>_s0` and `human_matched_gdino`, but `final` names seed 0 without a suffix and uses `human_matched`. So I symlinked the files under the expected names in a scratch dir and ran it there. It ran cleanly. Nothing from it is committed.

| head | e2e | presence AUROC | gated |
|---|---|---|---|
| human, all pairs | 0.232 ± 0.018 | 0.737 ± 0.007 | 0.314 ± 0.007 |
| SAM 3 | 0.251 ± 0.006 | 0.725 ± 0.006 | 0.428 ± 0.044 |
| human, SAM 3 pairs | 0.244 ± 0.015 | 0.735 ± 0.016 | 0.427 ± 0.032 |
| G-DINO | 0.239 ± 0.010 | 0.728 ± 0.005 | 0.463 ± 0.022 |
| human, G-DINO pairs | 0.243 ± 0.009 | 0.727 ± 0.006 | 0.417 ± 0.059 |

- Paired bootstrap of sam3 − human_matched_sam3: e2e +0.008 [−0.004, +0.020] and gated +0.001 [−0.011, +0.014]. Both are ties.
- AUROC is about 0.73 for every head, so the presence classifier is weak whatever the label source.
- Gated scores mostly track each run's dev threshold: the per-seed swings reach 0.14.

## 2c. Colab vs Engaging SAM 3

- **Box agreement:** over all 938 dev pairs, the median box IoU is 0.998.
- **Dev threshold:** `final` picked 0.44 (F1 0.8946) and Colab picked 0.38 (F1 0.8936). The F1 curve is flat in this range.

## 3. Full distillation (`full-distill`)

The setup:
- SAM 3 labels 20K COCO train images × 5 words. Each label is a soft presence score, a top-instance box and a 64×64 soft map.
- Heads are trained at N = 2K, 5K, 10K and 20K.
- Two arms: SAM 3 labels vs COCO human labels.
- Ablations at 20K.
- No human labels anywhere in the SAM 3 arm, including model selection.

| N | SAM 3 labels | COCO labels |
|---|---|---|
| 2K | 0.184 ± 0.006 | 0.183 ± 0.007 |
| 5K | 0.162 | 0.165 |
| 10K | 0.159 | 0.165 |
| 20K | 0.178 ± 0.010 | 0.170 ± 0.009 |

Ablations at 20K, SAM 3 arm, seed 0 only (Δ vs the 3-seed default mean 0.178; the seed-0 default run itself is 0.168):

| variant | e2e |
|---|---|
| attention-in-box (original loss) | **0.210** (+0.032) |
| soft map, top instance (default) | 0.178 |
| soft presence → hard presence | 0.179 (+0.001) |
| soft map, all instances | 0.141 (−0.037) |

What we learned:
1. **SAM 3 labels = human labels at every scale.** The two arms are within 1σ at 2K and 20K (3 seeds) and within 0.006 at 5K/10K (single seed). On small objects at 20K SAM 3 is ahead, 0.085 ± 0.009 vs 0.066 ± 0.009, but that is only ~1.5σ.
2. **The full-distillation recipe is worse than the original recipe.** The coco-2K arm uses the *same 2K images* as the original human head and scores 0.183 vs 0.232. So the drop comes from the recipe, not the labels. The suspected causes are:
   - **soft-map attention target:** worth about 0.03, per the ablation.
   - **multi-instance positives:** 36% of COCO positives over the 20K pool have more than one instance (23% in the first 2K; SAM 3 39–45%), so the "top" box is arbitrary. Val excludes these cases.
   - **dev set:** thresholds are chosen on a label-source dev set, which is unbalanced and includes multi-instance positives.
3. **More images did not help, but the test is confounded.**
   - **Rare positives in the extra data:** the pool is nested. The first 2K images are the curated tabletop images (41% positive), and the remaining 18K are random COCO (6% positive). Going 2K → 20K images only gives 2.3× more positives.
   - **Fewer training steps at large N:** epochs scale as `40·2000/N`, with a minimum of 12. So the 20K runs see *fewer* examples and are still under-fitting: training GIoU loss at the best epoch is ~0.88–0.93 at 20K vs ~0.48–0.67 at 2K, and the best epoch is at or next to the last one (10–12 of 12).
4. Soft vs hard presence targets: no difference.
5. Sanity checks passed:
   - **pool overlap:** zero with val or dev.
   - **SAM 3 vs COCO on dev:** box mIoU 0.798, presence P/R 0.87/0.87.
   - **errors:** no code bugs found.

## 4. Mask loss (Priyanka, `main`; single seed, M3 Pro)

- Adding a BCE+Dice loss on the frozen decoder's mask gives +0.013 to +0.016 e2e. The best head reaches 0.268 using G-DINO boxes with decoded masks, so no human labels are needed.
- The bootstrap 95% CIs include 0.
- Most of the gain comes from presence recall. Box mIoU stays at about 0.30–0.33.
- It is consistent across heads but not significant. It should be rerun on L40S with seeds before it goes on the poster.

## 5. Narrative

**One-line pitch:** a 0.5M-parameter text head on a frozen EfficientViT-SAM does text-prompted segmentation 8× faster than SAM 3. Its box supervision can come entirely from SAM 3 (no human box annotation) with no loss compared to human boxes. (Fully label-free training, `full-distill`, also matches COCO labels but with a weaker recipe, ~0.18.)

**Poster story (4 panels):**
1. *Problem.* SAM 3 does open-vocabulary segmentation but is too big for the edge: 841M parameters, 76 ms, 4.9 GB. EfficientViT-SAM is fast but needs a box prompt.
2. *Method.* Freeze EViT-SAM. Add a 527K-parameter grounding head: a CLIP text embedding, cosine attention over the 64×64 feature grid, then a box plus a presence score. Train it with SAM 3 as the teacher.
3. *Results.*
   - Efficiency figure: 9.5 ms / 35M / 0.24 GB vs 75.7 ms / 841M / 4.9 GB.
   - Distillation figure (fig10): SAM 3 labels match human labels (a tie, not a win), at 2K and at every scale up to 20K, with zero human annotation.
4. *Analysis / lessons.*
   - Given a good box, the frozen decoder segments well (0.63). The gap is in **localization** by a tiny head.
   - The training objective matters more than label source or data volume: the attention target moves e2e ±0.035, while the label source moves it ≤0.008.
   - Naive data scaling doesn't help a small head under a fixed compute budget.

**Paper framing:** this is a study of *what limits label-free distillation into a tiny grounding head*. Contributions:
- **(i) The system and its efficiency numbers.**
- **(ii) Teacher labels are interchangeable with human labels across 2K–20K images.** This is a robust, multi-seed result.
- **(iii) The bottleneck is localization, not segmentation:** the teacher-box oracle reaches 0.63 through the same decoder.
- **(iv) Negative and confounded results on scaling and on dense targets,** with diagnosis.

Be honest that the head reaches only about 0.25 vs the teacher's 0.63.

**Don't claim:**
- "distillation improves over human supervision": parity, not a win.
- "more data helps": confounded and not observed.
- that mask loss is significant.
- that soft targets help.

## 6. Cheap next experiments (each run takes about 2–5 min on one L40S)

1. Full-distill with **attention-in-box + single-instance positives + constant number of steps** across N. This is the clean scaling curve; if it rises, that becomes the headline.
2. A **SAM 3-filtered pool**: keep only images where SAM 3 is confident something is present. This gives more positives per image.
3. Rerun the mask loss on L40S × 3 seeds, then run Zaee's `aggregate_seeds.py` on the `final` outputs to get AUROC, the gated score and bootstrap CIs.

## Files

- **final:** `~/TINYML_FINAL_PROJECT_final/results/{seed_summary,benchmark_cuda,eval_teacher_*}.json`, log `logs/final-30750859.out`
- **full-distill:** `~/TINYML_FINAL_PROJECT_distill/results/{distill_summary,eval_head_fd_*,train_fd_*}.json`, log `logs/distill-30754611.out`
