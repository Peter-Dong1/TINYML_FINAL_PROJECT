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

## 3. Training (scripts/train_adapter.py)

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

RESULTS_PLACEHOLDER
