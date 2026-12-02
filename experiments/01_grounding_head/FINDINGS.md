# Findings: SAM 3 teacher, distillation and efficiency (`final` branch)

All numbers come from **one SLURM job (30750859) on one NVIDIA L40S, from commit `1ec0396`**
(`experiments/01_grounding_head/slurm/final.sbatch`), and are stored in `results/*.json` on this branch; figures are in `figures/`.
Every head was trained with **3 seeds**; head numbers are **mean ± std over seeds** unless marked
"seed 0". This file replaces the earlier single-seed Engaging write-up (2026-11-27), whose numbers
are superseded. The README has the full tables and an index of every results file.

## TL;DR

1. **What the project is.** EfficientViT-SAM is fast but cannot take text: it needs a box or a click.
   We add a **0.53 M-parameter grounding head** that turns a category word ("cup") into a box.
   The frozen EfficientViT-SAM then turns that box into a mask.
2. **Efficiency works.** On one L40S, ours takes **9.5 ms** per (image, word) query, vs 58.2 ms for
   Grounding DINO + EfficientViT-SAM and 75.7 ms for SAM 3 (6.1× / 7.9× faster). Ours uses **20× less
   peak GPU memory** and **24× fewer parameters** than SAM 3. Absolute ms vary ~±25 % between jobs on
   shared nodes; the ratios are stable.
3. **Box-level distillation from SAM 3 matches human-box supervision**, i.e. the head can be trained
   **without human box annotation** at no measurable cost: SAM 3 boxes **0.251 ± 0.006** vs human
   boxes 0.232 ± 0.018 (all pairs) and **0.244 ± 0.015** (same pairs). These are ties within seed noise,
   not a win. (Presence labels still come from COCO; only the boxes come from the teacher.)
4. **The head is far from the teacher.** SAM 3 boxes through the same frozen decoder reach 0.633 e2e;
   our head reaches ~0.25. The decoder is fine given a good box; the head's **localization** (and its
   weak presence classifier, AUROC ~0.73) is where accuracy is lost. Training curves show the head
   **overfits the 2K-image training set** (data-limited) rather than being capacity-limited (Finding 3).

## Background: the models involved

| Model | What it does | Size | Role here |
|---|---|---|---|
| **EfficientViT-SAM L0** | Box/point → mask; fast | 34.8 M | Frozen backbone and decoder; never trained |
| **Our grounding head** | Image features + CLIP word embedding → one box + presence score | 0.53 M | The thing we train |
| **Grounding DINO (tiny)** | Image + words → boxes (open-vocabulary detector) | 172 M | Teacher #1 (freely downloadable) |
| **SAM 3** | Image + word → boxes **and** masks (Meta 2025) | 841 M | Teacher #2 (main teacher; gated weights) |
| CLIP ViT-B/32 text encoder | Word → embedding | 63 M | Run once per category, offline; embeddings are committed |

**"Distillation"** here means box-level distillation: run the teacher once over the training images,
save its top-1 boxes, and train the head to predict those boxes instead of human-drawn ones. Whether
each category is present still comes from COCO's labels.

**"Matched" heads** are the fair control. A teacher drops pairs it isn't confident about (SAM 3 keeps
2,740 and Grounding DINO 2,688 of 3,170 train positives at their dev thresholds 0.44 / 0.33). The
matched head trains on human boxes for **exactly the pairs the teacher kept**.

## Every head (val, 793 positives + 793 negatives; mean ± std, 3 seeds)

| Head (`outputs/runs/<name>`) | Training boxes | e2e mIoU | small | med+large | box mIoU | presence P / R | presence F1 |
|---|---|---|---|---|---|---|---|
| `human` | human, all pairs | 0.232 ± 0.018 | 0.113 ± 0.010 | 0.293 ± 0.025 | 0.295 ± 0.008 | 0.59 / 0.87 | 0.704 ± 0.011 |
| `groundingdino` | Grounding DINO (distilled) | 0.239 ± 0.010 | 0.108 ± 0.007 | 0.305 ± 0.018 | 0.320 ± 0.002 | 0.67 / 0.64 | 0.652 ± 0.024 |
| `human_matched` | human, pairs G-DINO kept | 0.243 ± 0.009 | 0.109 ± 0.006 | 0.311 ± 0.012 | 0.315 ± 0.010 | 0.64 / 0.72 | 0.676 ± 0.014 |
| **`sam3`** | **SAM 3 (distilled)** | **0.251 ± 0.006** | 0.117 ± 0.002 | 0.319 ± 0.010 | 0.321 ± 0.005 | 0.65 / 0.72 | 0.679 ± 0.014 |
| `human_matched_sam3` | human, pairs SAM 3 kept | 0.244 ± 0.015 | 0.123 ± 0.008 | 0.305 ± 0.019 | 0.318 ± 0.012 | 0.65 / 0.72 | 0.684 ± 0.010 |

- **e2e** = mask IoU on positives, 0 when the system says "not present". **It ignores false positives
  on negatives**: a head that always says "present" is not penalized. Read it with presence P / R / F1
  and the gated score below. The `human` head, for example, has the highest recall (0.87) but the
  lowest precision (0.59).
- **Noise:** seed std of e2e is 0.006–0.018. We treat any difference within ~2σ as a tie; **every
  head-vs-head e2e difference in this table is a tie.**
- Dev-chosen presence thresholds vary a lot between seeds of the same head (0.05 to 0.46,
  `train_*.json → dev_presence_threshold`), which drives much of the seed-to-seed spread in P / R.

## Finding 1: box-level distillation without human box annotation matches human-box supervision (fig 10)

![distilled vs human](figures/fig10_distilled_vs_human.png)

| Teacher | Distilled head | Human boxes, same pairs | Difference (± combined std) | Paired bootstrap (seed-averaged), 95 % CI |
|---|---|---|---|---|
| Grounding DINO | 0.239 ± 0.010 | 0.243 ± 0.009 | −0.005 (± 0.014) | −0.005 [−0.017, +0.008] |
| SAM 3 | 0.251 ± 0.006 | 0.244 ± 0.015 | +0.008 (± 0.016) | +0.008 [−0.004, +0.020] |

- **Claim:** "box-level distillation from SAM 3 matches human-box supervision
  (0.251 ± 0.006 vs 0.232 ± 0.018; same pairs, human 0.244 ± 0.015)". Not "distillation improves".
- The SAM 3 head vs the all-pairs human head is +0.019 (per-seed differences +0.013, +0.008, +0.037;
  the bootstrap CI [+0.006, +0.032] covers test-set sampling only, not training noise). Given the human
  head's 0.018 seed std this is ~1σ; treat it as a tie too.
- **Why a tie is still useful:** human boxes cost annotation time; teacher boxes are free and scale
  to new images. Matching human-box accuracy with teacher boxes is what distillation is for.
- The old single-seed readings ("teacher boxes are an easier target", +0.017 for Grounding DINO;
  "the sign flips with SAM 3", −0.010) were both noise.

## Finding 2: SAM 3 is a much better teacher than Grounding DINO (figs 1, 7)

On val, the teacher's box is fed to the same frozen EfficientViT-SAM decoder:

| | e2e mIoU | small | medium+large | box mIoU | presence P / R / F1 |
|---|---|---|---|---|---|
| Grounding DINO box → EViT-SAM | 0.556 | 0.369 | 0.651 | 0.711 | 0.74 / 0.81 / 0.775 |
| **SAM 3 box → EViT-SAM** | **0.633** | **0.522** | **0.690** | **0.802** | 0.90 / 0.86 / 0.875 |
| SAM 3's own masks | 0.641 | 0.539 | 0.693 | – | 0.90 / 0.86 / 0.875 |

- On dev, SAM 3's top-1 box IoU vs the human box is **0.81**, vs 0.71 for Grounding DINO
  (small objects 0.69 vs 0.52).
- SAM 3 box → our cheap decoder (0.633) nearly matches SAM 3's own masks (0.641): mask quality is
  limited by the box, not by EfficientViT-SAM's decoder.
- Yet the better teacher does **not** give a better head (0.251 vs 0.239, a tie; box mIoU 0.321 vs
  0.320). Label quality is not what limits the head.

## Finding 3: the head is limited by localization and by overfitting, not by the decoder (fig 2)

Seed 0, conditional mask mIoU on val positives, same frozen decoder, different boxes:

| Box fed to the decoder | all | small | medium+large |
|---|---|---|---|
| Human box | 0.790 | 0.768 | 0.802 |
| SAM 3 box | 0.708 | 0.623 | 0.751 |
| Grounding DINO box | 0.628 | 0.480 | 0.704 |
| Our head (SAM 3-supervised) | 0.287 | 0.161 | 0.352 |
| Our head (human, matched to SAM 3) | 0.256 | 0.137 | 0.316 |
| Our head (human, all pairs) | 0.238 | 0.128 | 0.295 |

- **What the training logs show** (`logs/final-30750859.out`, all 15 runs): the training GIoU loss
  keeps falling to ~0.25–0.32 by epoch 40 (train box GIoU ~0.68–0.75), while dev box IoU plateaus at
  ~0.30–0.37 from about epoch 20, and the **dev loss is lowest at epoch 7–12 of 40** and rises
  afterwards. That is the signature of **overfitting a small training set** (2,000 images, ~2.7–3.2K
  positives), i.e. data-limited, not a head that lacks capacity. An earlier version of this file said
  the head's capacity was the bottleneck; the logs do not support that and the claim is withdrawn.
- Checkpoints are selected on mean(dev box IoU, dev presence acc), so the chosen epochs (14–32) are
  later than the dev-loss minimum. The training presence BCE falls from 0.69 to ~0.07–0.10 while dev
  presence accuracy stays ~0.65–0.70, consistent with an over-confident presence branch (the log only
  records the total dev loss, so its per-term breakdown is not available).
- The demo shows the typical failure: the head finds *a* tabletop object, often not the requested one
  (a jar or a wine glass for "cup", the jug for "fork"). Presence is weak: AUROC ~0.73 for every head.
- **Next steps** this points to: more (teacher-labelled) data, stronger regularization / early
  stopping on dev loss, and better text conditioning. The `full-distill` branch tests the
  more-data direction (20K SAM 3-labelled images; see the Results section of `experiments/archive/full_distill/README.md` there).

## Presence AUROC and gated score

Computed read-only with Zaee's `scripts/aggregate_seeds.py` (branch `zaee-seeds`, not merged) on this
branch's 15 eval files and per-pair outputs (`human_matched` mapped to its `human_matched_gdino`, seed 0
to `_s0`). **gated** = mean over all 1,586 pairs: positives score their e2e IoU, negatives score 1 if
the head abstains and 0 on a false alarm, so unlike e2e it penalizes saying "present" everywhere.

| head | e2e | cond (never abstain) | presence AUROC | gated |
|---|---|---|---|---|
| human, all pairs | 0.232 ± 0.018 | 0.237 ± 0.017 | 0.737 ± 0.007 | 0.314 ± 0.007 |
| SAM 3 (distilled) | 0.251 ± 0.006 | 0.276 ± 0.010 | 0.725 ± 0.006 | 0.428 ± 0.044 |
| human, pairs SAM 3 kept | 0.244 ± 0.015 | 0.266 ± 0.009 | 0.735 ± 0.016 | 0.427 ± 0.032 |
| Grounding DINO (distilled) | 0.239 ± 0.010 | 0.276 ± 0.004 | 0.728 ± 0.005 | 0.463 ± 0.022 |
| human, pairs G-DINO kept | 0.243 ± 0.009 | 0.265 ± 0.017 | 0.727 ± 0.006 | 0.417 ± 0.059 |

- Presence AUROC is the same (~0.73) for all five heads: label source doesn't change the presence
  classifier, and that classifier is weak.
- The gated score mostly reflects each run's dev-chosen threshold (per-seed gated differences swing
  by up to 0.14), so gated differences between heads are not robust. SAM 3 vs its matched human head:
  +0.001, 95 % CI [−0.011, +0.014], again a tie.

## Finding 4: efficiency (figs 3, 4)

All three systems ran on **one NVIDIA L40S** in the same job: batch 1, 100 val queries, per
(image, word) → mask (`results/benchmark_cuda.json`). Ours and Grounding DINO run in fp32; SAM 3 runs in
bf16 autocast, which it requires.

| | Ours | Grounding DINO + EViT-SAM | SAM 3 |
|---|---|---|---|
| Median latency | **9.5 ms** | 58.2 ms | 75.7 ms |
| p90 latency | 10.2 ms | 64.0 ms | 76.4 ms |
| Peak GPU memory | **0.24 GB** | 1.40 GB | 4.87 GB |
| Parameters | **35.3 M** | 207 M | 841 M |

- Ours is **6.1×** faster than Grounding DINO + EViT-SAM and **7.9×** faster than SAM 3, with 5.8× / 20×
  less memory and 5.9× / 24× fewer parameters.
- **Run-to-run noise:** L40S nodes are shared. Two earlier benchmark jobs with identical settings gave
  ours 9.2 vs 11.7 ms (~±25 %); the ratios were stable. Quote ratios.
- **Benchmark vs accuracy settings (disclosed):**
  - Grounding DINO: the accuracy eval (teacher boxes) used `per_category=False` (all five category
    names in one prompt, one forward per image); the latency benchmark used `per_category=True`
    (one forward per (image, category) query). Both at 640 px longest edge.
  - SAM 3: the benchmark uses confidence threshold **0.5** (its default); accuracy used boxes cached at
    confidence 0.0 and thresholded at the **dev-chosen 0.44**. At 0.0 SAM 3 upsamples ~200 candidate
    masks per query and took 83 ms in an earlier run.
- **Superseded:** the earlier Tesla T4 (Colab) numbers (ours 39 ms, Grounding DINO 222 ms) and the M3 Pro
  development timings come from other hardware and should not be used alongside these.

## How SAM 3 was made to work, and Colab vs Engaging agreement

- **SAM 3 must run under bf16 autocast.** Its fused MLP (`sam3/perflib/fused.py`) always casts to bf16,
  so without autocast the next fp32 layer fails on the first image
  (`mat1 and mat2 must have the same dtype ... BFloat16 and Float`). That is what left the first
  `colab-sam3` files empty. `experiments/01_grounding_head/scripts/cache_teacher_boxes.py` always wraps SAM 3 in
  `torch.autocast(cuda, bfloat16)`, as upstream's own example does.
- **Engaging reproduces Colab:** over all **938 dev pairs**, this branch's SAM 3 boxes vs the
  `colab-sam3` dev file have **median box IoU 0.998** (mean 0.990), median score difference ~4e-5.
- The dev threshold came out at **0.44 here (F1 0.8946) vs 0.38 on Colab (F1 0.8936)**. The F1 curve is
  flat between 0.38 and 0.45 (within ~0.002), so tiny bf16 differences tip the arg-max. That is why our
  val teacher e2e is 0.633 and Colab's is 0.644 (more recall at the lower threshold).
- Run time on one L40S: the whole `final.sbatch` (both teachers on 8,864 pairs, 15 heads, evals,
  benchmark, figures) took 64 min; each head trains in ~2.7 min.

## Figure caveats

- `fig1`, `fig2`, `fig4`, `fig5` use **seed 0** head runs, not seed means; `fig10` uses seed means ± std
  (labels from 4-decimal means, so a few differ from the tables by 0.001).
- `fig5` (per category) shows only Grounding DINO and the G-DINO / human heads; `fig6` (threshold sweep)
  shows **only Grounding DINO**, and draws the sweep only up to threshold 0.9 (the 0.95 point is dropped).
- `fig8` / `fig9` (qualitative) are rule-selected examples from the human head (best per category /
  small-object misses where the decoder is fine given the human box); they illustrate, not represent.

## Reproduce (MIT Engaging)

Env and setup are in [`docs/environment.md`](docs/environment.md). From the repo root of a `final` checkout:

```bash
sbatch experiments/01_grounding_head/slurm/final.sbatch        # ~65 min on one L40S; writes results/, figures/, data/teacher_boxes/
python experiments/01_grounding_head/scripts/make_figures.py   # CPU only, rebuilds the charts from results/*.json
```

To try a trained head yourself (CPU is fine; only the 5 trained words work):

```bash
python experiments/01_grounding_head/scripts/demo.py --run sam3 --image path/to/photo.jpg --categories cup bowl fork
python experiments/01_grounding_head/scripts/demo.py --run sam3 --val 8 --seed 1     # random val pairs, with the human box for comparison
```

The trained heads (`outputs/runs/<name>/head.pt`) live on Engaging and are gitignored.

## Open items

- [ ] Rerun Priyanka's mask-loss heads (`main`) on the L40S with 3 seeds before quoting them.
- [ ] `fig5` / `fig6` still show only Grounding DINO; `fig1` / `fig2` / `fig4` use seed 0.
- [ ] Early stopping on dev loss / regularization (the overfitting in Finding 3) is untested.
