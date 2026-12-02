# SAM 3 detector head on EfficientViT-SAM features: feasibility check (branch `sam3-adapter`)

**Idea.** Keep the 9 ms EfficientViT-SAM L0 encoder and its frozen prompt encoder + mask decoder. Replace
our own grounding head with SAM 3's **frozen** detector: its fusion encoder, DETR decoder, dot-product
scorer and presence head, using SAM 3 text features cached per category. A small trained **adapter** maps
EViT-SAM features into the one tensor SAM 3's detector reads. The question is whether this clearly beats the
~0.3 val e2e mIoU of our own heads, and how close it gets to SAM 3's 0.633.

## 1. SAM 3 interface (read from `third_party/sam3`)

`Sam3Processor.set_image` → `backbone.forward_image(x)`, x = 3×1008×1008 (plain `Resize((1008,1008))`, so
the image is squashed with no aspect padding; normalised to [-1, 1]):

| key | content |
|---|---|
| `backbone_fpn` | ViT-L/14 trunk (32 blocks, 1024-d, 72×72 tokens) → SimpleFPN neck (`Sam3DualViTDetNeck`, scales 4, 2, 1, 0.5; `scalp=1` drops the 0.5 level): **[256×288×288, 256×144×144, 256×72×72]** |
| `vision_pos_enc` | parameter-free sine PE (`PositionEmbeddingSine`, normalised) of the same shapes |
| `language_features`, `language_mask` | from `forward_text`: (L, N, 256), (N, L) |

The detector (`forward_grounding` → `_encode_prompt`, `_run_encoder`, `_run_decoder`) has
`num_feature_levels = 1`. It reads **only `backbone_fpn[-1]` (256×72×72, stride 14)** plus its sine PE.
The two higher-resolution levels feed only the segmentation (mask) head, which we do not need because masks
come from EViT-SAM. `backbone_fpn[-1]` = neck `convs[2]` (1×1 then 3×3 conv) applied to the ViT's 1024×72×72.
So the adapter has to produce exactly one tensor, 256×72×72, in SAM 3's squashed frame.
`Sam3Head.detect` (src/tgsam/adapter.py) calls those three methods directly on any such tensor. It skips
the seg head and batches (image, category) queries. Score = sigmoid(pred_logit) · sigmoid(presence), and
box = best query, exactly as `Sam3Processor`.

**Parameters** (counted on GPU, results/sam3_head_cost.json):

| component | params |
|---|---|
| SAM 3 ViT trunk (replaced) | 446.2 M |
| SAM 3 neck, all levels / level 2 only | 7.8 M / 0.85 M |
| SAM 3 text encoder (offline: 5 cached category features) | 353.7 M |
| **SAM 3 detector head used** (geometry enc 8.2 M + fusion enc 9.5 M + DETR dec 11.6 M + scorer 1.2 M) | **30.4 M** |
| SAM 3 segmentation head (unused) | 2.3 M |
| EfficientViT-SAM L0 (encoder 30.7 M, prompt enc + mask dec 4.1 M), frozen | 34.8 M |
| **Adapter** (default: 4 ConvNeXt + 2 global-attention blocks, d = 256) | **4.66 M** (3.08 M without attention) |

On-device total: 34.8 + 4.7 + 30.4 = **69.9 M** (old system ≈ 35.3 M; SAM 3 ≈ 840 M).

## 2. Adapter

`Adapter` (src/tgsam/adapter.py):
1. EViT inputs are all in the padded 512 frame: F (neck output, 256×64×64), stage3 (256×32×32) and stage4
   (512×16×16). Each is projected (1×1 conv + LN) to 256, upsampled to 64×64 and summed (FPN-style).
2. The valid (unpadded) region is resampled with `grid_sample` to 72×72. This is the same squash
   SAM 3's own resize applies, so geometry is aligned exactly and the adapter does not have to learn it.
3. 4 ConvNeXt blocks (dw 7×7, MLP ×4), then 2 pre-norm global self-attention blocks (8 heads, sine PE) at
   72×72, then LN, 1×1 conv and 3×3 conv (mirroring SAM 3's neck). LayerScale init is 0.1.

The EViT-SAM encoder stays **frozen**, so the mask decoder's input is unchanged (human box → 0.79 val mIoU still holds).

## 3. Training (experiments/03_sam3_adapter/scripts/train_adapter.py)

* Teacher, online and frozen, bf16: SAM 3 ViT trunk + neck level 2 on the same image (its own 1008 squash
  transform). Student input is the EViT-SAM transform (long side 512, padded). A random horizontal flip is
  applied to the PIL image before both transforms.
* Data: 70,000 unlabeled COCO images, data/distill/pool.jsonl (20K) + poolx.jsonl (50K), with every
  dev/val image excluded.
* Losses:
  * features: MSE(S, T) / Var(T) + (1 − channel cosine)
  * KD through the frozen SAM 3 detector, per image on K = 2 of the 5 category prompts (the teacher's most
    present category + 1 random):
    * soft BCE on the 200 query logits and on the presence logit (target = teacher sigmoid)
    * teacher-prob-weighted L1 (×5) + GIoU (×2) between index-aligned query boxes
    * normalised MSE on the fusion-encoder memory (×0.5)
* Optimiser: AdamW, lr 1e-3, wd 0.05, batch 8, 300-step warmup, then cosine over a **time** budget so a
  resumed run keeps the same schedule. Checkpoints every 10 min.

## 4. Results

All numbers: human val split (1,880 pairs, 793 positives), one seed, NVIDIA L40S. e2e mIoU = mask IoU on
positives, 0 when the presence decision says "absent". The mask always comes from the frozen EViT-SAM decoder
prompted with the predicted box.

### 4.1 Presence threshold without human labels

Training uses no human labels (SAM 3 online teacher only), but the presence threshold of run main was first
chosen by F1 on the **human** dev pairs. `evaluate_adapter.py` now also picks it label-free, on the
SAM 3-labelled distill dev: 300 COCO train2017 images × 5 categories, disjoint from training and from the human
dev/val images.
* **sam3dev_f1** (headline): maximise presence F1 against SAM 3 pseudo-labels. Positive = single instance
  (top score ≥ 0.5, SAM 3's default confidence, and 2nd instance < 0.3); negative = score < 0.1; this is the
  train_ft / train_distill_v2 dev rule. For main: 271 pseudo-positives and 673 pseudo-negatives.
* **sam3dev_rate**: match SAM 3's own "present" rate at 0.5 over all 1,500 queries.

Every val table reports all three thresholds. The label-free F1 rule is the headline for the "no human labels"
claim.

### 4.2 Val results

<!--VAL_TABLE-->
| run / checkpoint | threshold source | thr | e2e mIoU | cond mIoU | box mIoU | small e2e | m+l e2e | presence P / R / F1 |
|---|---|---|---|---|---|---|---|---|
| main (step 14126, 3.9 h) | **label-free** (SAM 3-dev F1) | 0.12 | 0.4253 | 0.4890 | 0.5364 | 0.2301 | 0.5243 | 0.715 / 0.768 / 0.740 |
| main (step 14126, 3.9 h) | label-free (SAM 3 rate) | 0.22 | 0.3758 | 0.4890 | 0.5364 | 0.1787 | 0.4759 | 0.786 / 0.624 / 0.696 |
| main (step 14126, 3.9 h) | human dev F1 | 0.12 | 0.4253 | 0.4890 | 0.5364 | 0.2301 | 0.5243 | 0.715 / 0.768 / 0.740 |
<!--/VAL_TABLE-->

Run main is also checked against SAM 3 on the same val pairs. Box IoU vs SAM 3's box is 0.554, presence
agreement is 0.756, and score correlation is 0.630. Localisation is the bottleneck, not segmentation. The
frozen decoder from a human box gives 0.791 (small 0.768), from SAM 3's box 0.708, and from our box 0.489
(small 0.293, m+l 0.588).

### 4.3 Training curves (dev)

\* dev e2e / F1 use the best-F1 threshold on the same 302 human dev pairs (optimistic; for curves only).
The label-free score = mean(box mIoU vs SAM 3 on pseudo-positives, pseudo-label F1) on the SAM 3 dev.
It selects `best.pt` in run full.

<!--CURVES-->
run main: 14126 steps, 3.9 h
| step | train h | dev e2e* | dev box | dev F1* | agree box IoU | label-free score | lf thr (F1) |
|---|---|---|---|---|---|---|---|
| 0 | 0.0 | 0.0 | 0.022 | 0.0 | 0.0217 |  |  |
| 1810 | 0.5 | 0.256 | 0.2851 | 0.691 | 0.3176 |  |  |
| 3621 | 1.0 | 0.3388 | 0.3711 | 0.7071 | 0.3906 |  |  |
| 5433 | 1.5 | 0.3712 | 0.4201 | 0.6905 | 0.4433 |  |  |
| 7245 | 2.0 | 0.3716 | 0.4243 | 0.7044 | 0.4743 |  |  |
| 9057 | 2.501 | 0.4248 | 0.4662 | 0.7168 | 0.502 |  |  |
| 10868 | 3.001 | 0.4304 | 0.4712 | 0.7352 | 0.5171 |  |  |
| 12680 | 3.501 | 0.418 | 0.483 | 0.7303 | 0.5382 |  |  |
| 14126 | 3.9 | 0.4405 | 0.4822 | 0.7301 | 0.5312 |  |  |
<!--/CURVES-->

### 4.4 End-to-end cost (experiments/03_sam3_adapter/scripts/benchmark_adapter.py → results/benchmark_adapter_cuda_l40s.json)

Protocol of benchmark_ft.py: first 100 val positives, batch 1, 5 warm-up, CUDA-synced wall time per query.
Pipeline = EViT-SAM L0 encoder (predictor, incl. resize/normalise) → adapter → SAM 3 geometry/prompt
encoding + fusion encoder + DETR decoder + scoring + presence (cached text features) → top box → EViT-SAM
prompt encoder + mask decoder. Peak memory counts resident weights; the SAM 3 trunk and text encoder are
freed. **Parameters on device: 69.9 M.** That is EViT-SAM L0 34.8 M + adapter 4.66 M + SAM 3 detector
modules 30.4 M. The SAM 3 text encoder (353.7 M) runs offline, once per category.

<!--BENCH-->
benchmark (NVIDIA L40S, 100 val queries, batch 1); params total 69,897,093
| variant | median ms | p90 ms | peak GB | encoder | adapter | SAM 3 head | mask dec | 5 prompts/img (ms/img, ms/query) |
|---|---|---|---|---|---|---|---|---|
| fp32 | 48.28 | 48.88 | 0.682 | 7.87 | 7.08 | 31.2 | 1.97 | 159.6 / 31.92 |
| tf32 | 41.6 | 41.83 | 0.691 | 5.98 | 5.67 | 27.76 | 2.07 | 147.75 / 29.55 |
| bf16_autocast | 28.0 | 28.69 | 0.637 | 6.0 | 2.19 | 17.24 | 2.08 | 56.12 / 11.22 |
<!--/BENCH-->

`fp32` disables TF32 (same as run A's benchmark). `bf16_autocast` keeps the encoder and mask decoder in fp32
and runs the adapter and SAM 3 head in bf16 (the evaluation setting). The SAM 3 head dominates (17 ms bf16,
31 ms fp32). With 5 prompts per image, the encoder and adapter are shared and the head is batched, so the
cost per query falls to 11.2 ms (bf16).

### 4.5 Comparison (val, L40S, batch 1, single query)

| system | val e2e mIoU | median ms | params on device | human labels |
|---|---|---|---|---|
| SAM 3 | 0.633 | 75.7 | ≈ 840 M | no (presence thr 0.44 from human dev) |
| Grounding DINO + EViT-SAM | 0.556 | 58.2 | — | no |
| **adapter main** (EViT-SAM + adapter + SAM 3 head), thr label-free | **0.4253** | 28.0 (bf16) / 48.3 (fp32) | 69.9 M | none |
| ADAPTER_FULL_ROW
| run A (fine-tuned DETR-style decoder) | 0.339 ± 0.005 | 11.7 | 40.1 M | — |
| old 527 K head | 0.251 | 9.1 | 35.3 M | — |

### 4.6 Caveats

* Single seed for each adapter run, so there is no variance estimate. Run A's ± is over 3 seeds.
* Training hardware differs across systems (A100 vs L40S). All latencies here are measured on L40S. Latency depends on precision: the 28 ms figure needs bf16 autocast for the SAM 3 head.
* Threshold source: main's label-free and human thresholds coincide (0.12), so its headline number does not
  depend on human labels. The rate-matching rule is clearly worse (0.376) because the adapter's scores are
  compressed: it under-calls presence when forced to SAM 3's rate.
* Dev curves are optimistic (threshold re-fit on the same pairs). Checkpoint selection for run full is
  label-free (`best.pt`), and `last.pt` (no selection) is also reported.
* The distill-dev pseudo-labels are SAM 3's outputs, so the label-free threshold calibrates toward SAM 3's
  behaviour, not toward human labels.
