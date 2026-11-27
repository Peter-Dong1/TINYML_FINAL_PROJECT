# Findings: SAM 3 teacher, distillation and efficiency (MIT Engaging, 2026-11-27)

This write-up covers the SAM 3 runs on MIT Engaging (one NVIDIA L40S) and what they mean for
the project. The numbers come from `results/*.json` on this branch; the figures are in `figures/`.

## TL;DR

1. **What the project is.** EfficientViT-SAM is fast but cannot take text: it needs a box or a click.
   We add a **0.53 M-parameter grounding head** that turns a category word ("cup") into a box.
   The frozen EfficientViT-SAM then turns that box into a mask. Text prompting costs almost nothing.
2. **Efficiency works.** On one L40S, ours takes **9 ms** per (image, word) query. Grounding DINO +
   EfficientViT-SAM takes 56 ms and SAM 3 takes 74 ms. Ours also uses **20× less GPU memory** and
   **24× fewer parameters** than SAM 3.
3. **Distillation works, but adds no accuracy.** A head trained on SAM 3's boxes does about as well as
   one trained on human-drawn boxes (0.243 vs 0.253 on the same pairs, single seed, within noise).
   So the box labels can come from the teacher for free. They don't make the head better.
4. **The head's localization is the bottleneck.** The frozen decoder gets 0.79 mask mIoU from a human box
   and 0.71 from a SAM 3 box, but only 0.27 from our head's box. The head often finds *a* kitchen object
   instead of the one asked for, and it says "present" too readily.
   A better teacher (SAM 3 instead of Grounding DINO) did not help.

## Background: the models involved

| Model | What it does | Size | Role here |
|---|---|---|---|
| **EfficientViT-SAM L0** | Box/point → mask; fast | 34.8 M | Frozen backbone and decoder; we never train it |
| **Our grounding head** | Image features + CLIP word embedding → one box + presence score | 0.53 M | The thing we train |
| **Grounding DINO (tiny)** | Image + words → boxes (open-vocabulary detector, IDEA Research 2023) | 172 M | Teacher #1 (fallback; freely downloadable) |
| **SAM 3** | Image + word → boxes **and** masks (Meta 2025) | 841 M | Teacher #2 (main teacher; gated weights) |
| CLIP ViT-B/32 text encoder | Word → embedding | 63 M | Run once per category, offline; embeddings are committed |

Categories: bottle, bowl, cup, fork, spoon (COCO 2017).

**"Distillation"** here means: run a big teacher once over the training images, save its boxes, and
train the tiny head to predict those boxes instead of human-drawn ones. Whether each category is
present still comes from COCO's labels. Only the **boxes** come from the teacher.

**"Matched" heads** are the fair control. A teacher throws away pairs it isn't confident about
(SAM 3 keeps 2,740 of 3,170 train positives at its dev-chosen threshold of 0.44). The matched head
trains on human boxes for **exactly the pairs the teacher kept**, so the only difference is where
the boxes came from.

## Every head we trained (val, 793 positives + 793 negatives)

Same head architecture, same frozen EfficientViT-SAM, same training recipe. Only the box source differs.

| Head (`outputs/runs/<name>`) | Training boxes from | e2e mIoU | small | medium+large | box mIoU | presence P / R |
|---|---|---|---|---|---|---|
| `human` | Human boxes, all pairs | 0.243 | 0.127 | 0.303 | 0.312 | 0.63 / 0.82 |
| `groundingdino` | Grounding DINO boxes (distilled) | 0.252 | 0.119 | 0.319 | 0.318 | 0.63 / 0.75 |
| `human_matched` | Human boxes, pairs Grounding DINO kept | 0.235 | 0.093 | 0.307 | 0.314 | 0.64 / 0.70 |
| **`sam3`** | **SAM 3 boxes (distilled)** | **0.243** | **0.132** | **0.299** | **0.326** | **0.66 / 0.70** |
| **`human_matched_sam3`** | **Human boxes, pairs SAM 3 kept** | **0.253** | **0.132** | **0.314** | **0.330** | **0.66 / 0.69** |

e2e = mask IoU on positives, counting 0 when the system says "not present". All thresholds are chosen on dev.

## Finding 1: distilled ≈ human-supervised (fig 10)

![distilled vs human](figures/fig10_distilled_vs_human.png)

| Teacher | Distilled head | Human boxes, same pairs | Difference |
|---|---|---|---|
| Grounding DINO | 0.252 | 0.235 | +0.017 |
| SAM 3 | 0.243 | 0.253 | −0.010 |

- The sign flips between teachers, and each head was trained **once (one seed)**. Retraining with
  another seed plausibly moves e2e by about 0.01. So the honest reading is "**no measurable
  difference**", not "distillation helps" or "distillation hurts".
- The earlier README reading ("teacher boxes are an easier target for a small head", from the
  Grounding DINO run) does **not** hold up with SAM 3.
- **Why a tie is still useful:** human boxes cost annotation time; teacher boxes are free and scale to
  new images. Matching human-box accuracy with teacher boxes is the result distillation is for.
- **To make this claim firmly:** retrain each of the four comparison heads with 3 seeds and report
  mean ± std. That's about 1 GPU-hour on an L40S (one head trains in ~3 min there).

## Finding 2: SAM 3 is a much better teacher than Grounding DINO (figs 1, 7)

On val, the teacher's box is fed to the same frozen EfficientViT-SAM decoder:

| | e2e mIoU | small | medium+large | box mIoU | presence F1 |
|---|---|---|---|---|---|
| Grounding DINO box → EViT-SAM | 0.555 | 0.366 | 0.650 | 0.710 | 0.775 |
| **SAM 3 box → EViT-SAM** | **0.633** | **0.522** | **0.690** | **0.802** | **0.875** |
| SAM 3's own masks | 0.641 | 0.539 | 0.693 | – | 0.875 |

- On dev, SAM 3's top-1 box IoU vs the human box is **0.81**, vs 0.71 for Grounding DINO.
  On small objects it is 0.69 vs 0.52.
- SAM 3 box → our cheap decoder (0.633) nearly matches SAM 3's own masks (0.641). Mask quality is
  limited by the box, not by EfficientViT-SAM's decoder.

## Finding 3: the head's localization is the bottleneck (fig 2)

The same frozen decoder is fed different boxes (val positives, conditional mask mIoU):

| Box fed to the decoder | all | small | medium+large |
|---|---|---|---|
| Human box | 0.790 | 0.768 | 0.802 |
| SAM 3 box | 0.708 | 0.623 | 0.751 |
| Grounding DINO box | 0.628 | 0.480 | 0.703 |
| Our head (SAM 3-supervised) | 0.272 | 0.163 | 0.327 |
| Our head (human, matched to SAM 3) | 0.281 | 0.153 | 0.345 |

- A better teacher made the labels better (0.81 vs 0.71 box IoU) but not the head (box mIoU ~0.32–0.33 either way).
  So **the head's capacity or design is what limits it, not the labels**.
- The demo shows the typical failure: the head finds *a* tabletop object, often not the requested one.
  It boxed a jar or a wine glass for "cup", and the jug for "fork".
  The low dev-chosen presence threshold (0.08) also gives many false positives (presence precision ~0.66).
- **Next step:** improve the head (capacity, multi-scale features, better text conditioning).
  A better teacher is not the next step.

## Finding 4: efficiency (figs 3, 4)

All three systems ran on **one NVIDIA L40S**: batch 1, 50 val queries, per (image, word) → mask.
Ours and Grounding DINO run in fp32; SAM 3 runs in bf16, which it requires.

| | Ours | Grounding DINO + EViT-SAM | SAM 3 |
|---|---|---|---|
| Median latency (`l40s_conf05` run) | **9.2 ms** | 55.6 ms | 73.6 ms |
| Median latency (`l40s` run) | 11.7 ms | 70.2 ms | 82.7 ms (conf 0.0) |
| Peak GPU memory | **0.24 GB** | 1.40 GB | 4.87 GB |
| Parameters | **35.3 M** | 207 M | 841 M |

- Ours is **6.0× faster** than Grounding DINO + EViT-SAM and **8.0× faster** than SAM 3.
  It uses 5.8× / 20× less memory and has 5.9× / 24× fewer parameters.
- **About the two runs:** the settings for ours and Grounding DINO were identical; the jobs just landed
  on different nodes (L40S nodes are shared). That gives about 20 % run-to-run latency noise; the
  speed ratios are stable, so quote the ratios. The figures use `results/benchmark_cuda_l40s_conf05.json`
  (SAM 3 at its default confidence 0.5). At confidence 0.0, the setting used to make the teacher
  boxes, SAM 3 upsamples ~200 candidate masks per query and takes 83 ms.
- The README's earlier T4 numbers (`results/benchmark_cuda.json`: ours 39 ms, Grounding DINO 222 ms)
  come from a different GPU. Don't mix them with these in one table.

## How SAM 3 was made to work (and why Colab's first run was empty)

- **SAM 3 must run under bf16 autocast.** Its fused MLP (`sam3/perflib/fused.py`) always casts to bf16,
  so without autocast the next fp32 layer fails on the first image:
  `mat1 and mat2 must have the same dtype ... BFloat16 and Float`.
  That is what left the first `colab-sam3` files empty.
  `scripts/cache_teacher_boxes.py` now always wraps SAM 3 in `torch.autocast(cuda, bfloat16)`,
  as upstream's own example does.
- The Engaging boxes reproduce the `colab-sam3` dev file: median box IoU **0.998** over all 938 pairs,
  with scores equal to ~1e-4.
- The dev threshold came out at 0.44 here vs 0.38 on Colab. The two score nearly the same F1
  (0.8934 vs 0.8927), and tiny bf16 differences tipped the choice. That is why our val teacher e2e is
  0.633 and Colab's is 0.644.
- Run time on one L40S: all 8,864 teacher boxes in **8 min** (~46 ms per pair), the full downstream in
  9 min (each head trains in ~3 min, vs ~11.5 min on a T4).

## Reproduce (MIT Engaging)

Env and setup are in [`environment.md`](environment.md). From the repo root:

```bash
J=$(sbatch --parsable slurm/sam3_teacher.sbatch)                 # SAM 3 boxes, dev/val/train (~8 min)
D=$(sbatch --parsable --dependency=afterok:$J slurm/sam3_downstream.sbatch)   # thresholds, heads, evals (~9 min)
sbatch --dependency=afterok:$D --export=ALL,TAG=l40s_conf05,SAM3_CONF=0.5 slurm/benchmark.sbatch
TGSAM_BENCHMARK=benchmark_cuda_l40s_conf05.json python scripts/make_figures.py
```

To try the trained head yourself (CPU is fine; only the 5 trained words work):

```bash
python scripts/demo.py --run sam3 --image path/to/photo.jpg --categories cup bowl fork
python scripts/demo.py --run sam3 --val 8 --seed 1     # random val pairs, with the human box for comparison
```

The images are written to `outputs/demo/`. The trained heads (`outputs/runs/{sam3,human_matched_sam3}/head.pt`)
live on Engaging and are gitignored.

## Open items

- [ ] Multi-seed runs (3 seeds × 4 comparison heads) so fig 10 gets error bars.
- [ ] Decide whether the report quotes the L40S efficiency numbers (this branch) or the T4 numbers (`main`).
- [ ] `fig5_per_category` and `fig6_teacher_threshold` still show only Grounding DINO.
  `fig8`/`fig9` (qualitative) still come from the human head; they need `outputs/runs/human/head.pt`, which isn't on Engaging.
- [ ] The `colab-sam3` train run is redundant now. Confirm with Priyanka that her working Colab run
  used bf16 autocast.
