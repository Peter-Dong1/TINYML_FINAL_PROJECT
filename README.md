# Text Prompts for EfficientViT-SAM via a Lightweight Grounding Head

6.5940 (TinyML) final project — Peter Dong, Priyanka Karunakaran, Zaee Shah.

We add category-name prompting to a **frozen** EfficientViT-SAM by training only a small
grounding head that reads EfficientViT-SAM's own image features plus a frozen CLIP text
embedding and predicts one box + a presence score. The box goes into EfficientViT-SAM's
frozen prompt encoder / mask decoder. The head is supervised by cached teacher boxes
(SAM 3; Grounding DINO as a fallback teacher) or by human COCO boxes for comparison.

Categories: cup, bottle, bowl, fork, spoon (COCO 2017).

## Status

| Step | State |
|---|---|
| Environment + EfficientViT-SAM L0 (frozen) | ✅ runs on CUDA, Apple MPS and CPU |
| COCO filtering, pos/neg pairs, train/dev/val splits | ✅ `data/pairs/` (committed) |
| Upper bound: human box → frozen decoder | ✅ val mIoU **0.790** |
| CLIP category embeddings | ✅ `data/text_embeddings/` (committed) |
| Grounding head, training, evaluation, error analysis | ✅ |
| Grounding DINO teacher boxes + reliability + baseline | ✅ `data/teacher_boxes/groundingdino_*.jsonl` (committed) |
| Heads trained on human / Grounding DINO / matched-human labels | ✅ see results |
| **SAM 3 teacher** | 🟡 dev + val done (baselines below); train cache 2,607 / 6,340 pairs; SAM 3 head, matched head and SAM 3 benchmark still to run: rerun `notebooks/colab_sam3.ipynb` (resumes) |
| Latency / memory benchmark on one CUDA GPU | ✅ Tesla T4 (Colab), `results/benchmark_cuda.json` |

## Running the remaining experiments on Colab

[`notebooks/colab_remaining_runs.ipynb`](notebooks/colab_remaining_runs.ipynb) does the following on a Colab GPU:
- sets everything up;
- trains and evaluates the Grounding DINO-supervised head and the matched human head;
- runs the CUDA benchmark;
- optionally runs SAM 3;
- pushes `results/` to the `colab-results` branch.

Open it in Colab (File → Open notebook → GitHub tab, or upload the file), pick a GPU runtime and choose Run all. It needs a GitHub token for this private repo.

## Setup

```bash
conda create -y -n tinyml-ground python=3.11
conda activate tinyml-ground
pip install -r requirements.txt
git clone --depth 1 https://github.com/mit-han-lab/efficientvit.git third_party/efficientvit
python scripts/download_checkpoints.py            # EfficientViT-SAM L0 (139 MB) -> checkpoints/
```

## Data pipeline

```bash
# 1. COCO annotations (241 MB zip; can be deleted after step 2)
mkdir -p data/raw && curl -L -o data/raw/annotations_trainval2017.zip \
  http://images.cocodataset.org/annotations/annotations_trainval2017.zip
# 2. Filter to the 5 categories (reads straight from the zip)
python scripts/prepare_annotations.py
# 3. Build pairs + splits (deterministic, seed 0). Output already committed in data/pairs/
python scripts/build_pairs.py
# 4. Download only the images the pairs use (~490 MB)
python scripts/download_images.py
# 5. Sanity check / upper bound: human box -> frozen EfficientViT-SAM
python scripts/sanity_gt_box_masks.py --split val
```

### Pair definitions

* **Positive**: image has exactly one non-crowd instance of the category and no crowd annotation of it.
* **Negative**: image has no annotation of the category at all.
* Everything else (2+ instances, crowd) is excluded.
* Train/dev: disjoint images from `train2017`, chosen round-robin per category so fork/spoon are
  not under-represented. Val: all eligible pairs from `val2017`. Negatives sampled 1:1 per category
  from the same tabletop images.

| split | images | positives | negatives | small / medium / large positives |
|---|---|---|---|---|
| train | 2,000 | 3,170 | 3,170 | 1,032 / 1,391 / 747 |
| dev | 300 | 469 | 469 | 137 / 227 / 105 |
| val | 866 | 793 | 793 | 267 / 335 / 191 |

Each line of `data/pairs/{split}.jsonl`:

```json
{"pair_id": "val-387098-spoon", "split": "val", "coco_split": "val2017", "image_id": 387098,
 "file_name": "000000387098.jpg", "width": 640, "height": 480, "category": "spoon",
 "category_id": 50, "label": 1, "ann_id": 2172, "bbox_xywh": [...], "bbox_xyxy": [...],
 "area": 512.3, "size": "small"}
```

Negatives have `label: 0` and no box fields.

### Teacher box format (for whoever runs SAM 3 / Grounding DINO)

Write one file per teacher and split to `data/teacher_boxes/{teacher}_{split}.jsonl`, e.g.
`sam3_train.jsonl`, `groundingdino_val.jsonl`. One line per pair in that split:

```json
{"pair_id": "train-123456-cup", "box_xyxy": [x0, y0, x1, y1], "score": 0.91}
```

Boxes in **original-image pixels**, highest-scoring box for the prompt = category name.
Use `"box_xyxy": null, "score": null` if the teacher returns nothing. Run the teacher on
negatives too (needed for its presence precision/recall). Load with
`tgsam.data.load_teacher_boxes(teacher, split)`.

## Model, training, evaluation

```bash
python scripts/cache_text_embeddings.py                       # 5 CLIP vectors (already committed)
python scripts/train_head.py --supervision human --name human  # ~30 min on an M3 Pro
python scripts/evaluate.py --system head:human --analysis

# teacher pipeline (Grounding DINO shown; SAM 3 is identical with --teacher sam3)
python scripts/cache_teacher_boxes.py --teacher groundingdino --splits dev val train --device cpu
python scripts/teacher_reliability.py --teacher groundingdino          # picks the threshold on dev
python scripts/evaluate.py --system teacher:groundingdino              # Grounding DINO + EViT-SAM baseline
python scripts/train_head.py --supervision groundingdino --name groundingdino
python scripts/train_head.py --supervision human --retain-from groundingdino --name human_matched
python scripts/benchmark.py --systems ours groundingdino [sam3]
```

**Grounding head** (`src/tgsam/head.py`, 527 K params = 1.5 % of EfficientViT-SAM L0): the
category's CLIP embedding (mean-centred over the 5 categories) becomes a query; image features
go through a 1×1 + 3×3 conv adapter with 2-D positions and FiLM text modulation; the query
attends (cosine, learned temperature) over the valid 64×64 cells; every cell regresses a box
around itself and the output box is the attention-weighted average; presence = MLP on the
attention-pooled feature, query and attention statistics.

**Loss**: λ_box(5·L1 + 2·GIoU) on retained positives + BCE presence on all pairs (proposal eq. 2)
+ an auxiliary −log(attention mass inside the target box) on retained positives. Without the
auxiliary term and the embedding centring the head barely learned (dev box IoU 0.09 vs 0.19
on a 300-image pilot). AdamW 1e-3, one-cycle, batch 32, 40 epochs; checkpoint chosen by
mean(dev box IoU, dev presence acc) against the run's own supervision; presence threshold =
max dev F1.

### SAM 3 (Colab notebook)

Run [`notebooks/colab_sam3.ipynb`](notebooks/colab_sam3.ipynb) on a Colab GPU (A100/L4 recommended; T4 works). It:
- caches SAM 3 boxes for dev, val and train;
- picks SAM 3's threshold on dev and scores the SAM 3 baselines;
- trains the SAM 3-supervised head and the matched human head, and evaluates both;
- benchmarks all three systems on the same GPU;
- regenerates the figures.

It pushes progress to the `colab-sam3` branch after every stage, so a rerun after a disconnect resumes where it stopped. You need a GitHub token and a Hugging Face token from an account with `facebook/sam3` access.

Notes:
- SAM 3 hard-codes CUDA, so it cannot run on a Mac.
- It is installed with `--no-deps` because its `numpy<2` pin conflicts with Colab. It also needs `setuptools<81` for `pkg_resources`.

The same steps by hand:

```bash
git clone https://github.com/facebookresearch/sam3 third_party/sam3 && pip install --no-deps -e third_party/sam3
pip install "setuptools<81" iopath ftfy regex psutil
huggingface-cli login            # account with access to facebook/sam3
python scripts/cache_teacher_boxes.py --teacher sam3 --splits dev val train
python scripts/teacher_reliability.py --teacher sam3
python scripts/evaluate.py --system teacher:sam3           # also scores SAM 3's own masks
python scripts/train_head.py --supervision sam3 --teacher-thr auto --name sam3
python scripts/train_head.py --supervision human --retain-from sam3 --teacher-thr auto --name human_matched_sam3
python scripts/evaluate.py --system head:sam3 --analysis
python scripts/benchmark.py --systems ours groundingdino sam3 --device cuda --run sam3
```

## Results (val2017, 793 positives + 793 negatives)

| system | mask mIoU (e2e) | small | medium+large | box mIoU | presence P / R | params |
|---|---|---|---|---|---|---|
| Human box → EViT-SAM L0 (upper bound) | 0.790 | 0.769 | 0.800 | 1.000 | – | 34.8 M |
| Grounding DINO-T + EViT-SAM L0 | 0.554 | 0.366 | 0.650 | 0.710 | 0.74 / 0.81 | 34.8 M + 172 M |
| **Ours, human boxes** | 0.243 | 0.127 | 0.303 | 0.312 | 0.63 / 0.82 | 34.8 M + 0.53 M |
| Ours, Grounding DINO boxes | 0.252 | 0.119 | 0.319 | 0.318 | 0.63 / 0.75 | 34.8 M + 0.53 M |
| Ours, human boxes on the same retained pairs | 0.235 | 0.093 | 0.308 | 0.314 | 0.64 / 0.70 | 34.8 M + 0.53 M |
| SAM 3 (its own masks) | 0.652 | 0.554 | 0.702 | – | 0.88 / 0.88 | SAM 3 |
| SAM 3 box + EViT-SAM L0 | 0.644 | 0.535 | 0.699 | 0.800 | 0.88 / 0.88 | 34.8 M + SAM 3 |
| Ours, SAM 3 boxes | ⏳ train cache 41 % done | | | | | 34.8 M + 0.53 M |

e2e = mask IoU with abstentions counted as 0; presence threshold chosen on dev.

**SAM 3 vs Grounding DINO as a teacher** (dev, threshold chosen by max presence F1):

| teacher | threshold | presence P / R / F1 | box IoU vs human, all / small / med+large | positives skipped |
|---|---|---|---|---|
| SAM 3 | 0.38 | 0.88 / 0.90 / 0.89 | 0.81 / 0.69 / 0.86 | 9.6 % |
| Grounding DINO-T | 0.33 | 0.73 / 0.87 / 0.79 | 0.71 / 0.52 / 0.78 | 13.0 % |

SAM 3 is the stronger teacher, most of all on small objects (+0.17 box IoU). On val, its box
through the frozen EfficientViT-SAM decoder (0.644) is almost as good as its own masks (0.652),
so the small decoder costs very little once the box is right.

**Localization vs segmentation** (proposal eq. 3) — same frozen decoder, different boxes,
val positives:

| box fed to the frozen decoder | all | small | medium+large |
|---|---|---|---|
| human (COCO) box | 0.790 | 0.769 | 0.800 |
| Grounding DINO box | 0.627 | 0.480 | 0.702 |
| our head (human-supervised) | 0.260 | 0.135 | 0.324 |
| our head (Grounding DINO-supervised) | 0.275 | 0.139 | 0.344 |
| our head (human, matched pairs) | 0.262 | 0.110 | 0.339 |

**Teacher vs human supervision.** The head trained on Grounding DINO boxes matches or beats
the human-supervised heads:
- 0.252 e2e mIoU, vs 0.243 for human boxes on all pairs and 0.235 for human boxes on the same
  retained pairs.
- Both teacher-filtered runs train on 2,688 positives instead of 3,170. 482 were dropped as
  low-confidence, 61 % of them small.
- With the same pairs, teacher boxes do slightly better than human boxes (+0.017 e2e, and
  0.119 vs 0.093 on small objects). This suggests the teacher's boxes are an easier target for
  a small head, rather than a worse one.

Human boxes already give 0.77 on small objects, so the frozen decoder segments small objects
well; the gap comes from **finding** the object (localization), most of all for small ones.

**Mask loss through the frozen decoder** (`--w-mask 1`). The predicted box is passed through
the frozen EfficientViT-SAM prompt encoder and mask decoder (differentiable; weights frozen), and
the resulting mask gets a BCE + Dice loss on top of the usual box loss. The target is either the
human COCO mask (`gt`) or the decoder's own mask from the label box (`decoded`). `decoded` needs
no mask labels, so it works with teacher boxes alone. Val, 793 positives, same seed and settings
as the box-only heads:

| head | e2e mIoU | small | medium+large | cond. mIoU | box mIoU | presence P / R |
|---|---|---|---|---|---|---|
| human boxes, box loss only | 0.243 | 0.127 | 0.303 | 0.260 | 0.312 | 0.63 / 0.82 |
| human boxes + mask loss (COCO masks) | 0.258 | 0.114 | 0.331 | 0.266 | 0.318 | 0.59 / 0.87 |
| human boxes + mask loss (decoded masks) | 0.256 | 0.144 | 0.313 | 0.264 | 0.303 | 0.60 / 0.85 |
| Grounding DINO boxes, box loss only ¹ | 0.252 | 0.119 | 0.319 | 0.275 | 0.318 | 0.63 / 0.75 |
| Grounding DINO boxes + mask loss (decoded) | 0.268 | 0.111 | 0.348 | 0.291 | 0.330 | 0.63 / 0.75 |

¹ trained on a Colab T4; the mask-loss heads were trained on an M3 Pro (MPS).

- All three mask-loss heads improve e2e mIoU by +0.013 to +0.016. The best is the Grounding DINO
  head with decoded targets (0.268), which uses no human labels at all.
- **Not significant on its own.** Paired bootstrap over the 793 val positives, human head:
  +0.014 e2e with 95 % CI [−0.006, +0.035] (COCO masks), +0.013 [−0.007, +0.033] (decoded).
  Most of the e2e gain comes from higher presence recall; conditional mIoU moves by only
  +0.003 to +0.016. Treat it as a consistent but small effect from single-seed runs.
- **Decoded targets match human masks:** decoded − COCO = −0.002 e2e, CI [−0.022, +0.018]. So the
  mask loss needs only boxes, and teacher supervision stays label-free.
- The mask loss does not fix localization: box mIoU stays about 0.30–0.33, and small objects do
  not improve consistently.

**Teacher reliability** (Grounding DINO on dev, threshold 0.33 chosen by presence F1): top-1 box
IoU vs human 0.71 (small 0.52, medium+large 0.78); positives skipped as not confident 13 %
(small 21 %, medium+large 10 %); presence precision 0.73, recall 0.87.

**Efficiency, Tesla T4 (Colab), batch 1, fp32, 50 val queries** (`results/benchmark_cuda.json`).
End-to-end time is per (image, category) → mask:

| system | median latency | p90 | peak GPU memory | params |
|---|---|---|---|---|
| **Ours** (EViT-SAM L0 encoder + head + decoder) | **39.1 ms** | 43.7 ms | **0.24 GB** | 35.3 M |
| Grounding DINO-T + EViT-SAM L0 | 221.6 ms | 253.0 ms | 1.40 GB | 207.0 M |

- Ours is 5.7× faster, uses 5.8× less memory and has 5.9× fewer parameters.
- The head alone takes 2.7 ms on the T4.
- The CLIP text encoder (63.4 M params, ~15 ms on CPU) runs once per new category name, offline.

**Efficiency** (M3 Pro, MPS, batch 1 — development numbers): EfficientViT-SAM L0 encoder 35 ms,
prompt encoder + mask decoder 9.6 ms, grounding head 3.9 ms. Parameters: EfficientViT-SAM L0
34.8 M, head +0.53 M, CLIP text encoder 63.4 M (run once per category name, offline; ~15 ms on CPU),
Grounding DINO tiny 172 M.


## Figures

`figures/` has a PNG (for slides) and a PDF (for the report) of each figure. To regenerate:
- `python scripts/make_figures.py` rebuilds the charts from `results/*.json`.
- `python scripts/qualitative.py --run human` rebuilds the example images. It needs the images, the EfficientViT-SAM checkpoint and `outputs/eval/head_human_val_per_pair.jsonl`.

| file | shows |
|---|---|
| `fig1_main_results` | mask mIoU of every system: all, small, medium+large |
| `fig2_localization_vs_segmentation` | same frozen decoder fed human / Grounding DINO / our boxes |
| `fig3_efficiency` | T4 latency, peak memory, params: ours vs Grounding DINO + EViT-SAM |
| `fig4_accuracy_vs_latency` | accuracy vs latency trade-off |
| `fig5_per_category` | per-category mask mIoU |
| `fig6_teacher_threshold` | teacher precision/recall/F1 vs score threshold, chosen on dev |
| `fig7_teacher_reliability` | teacher box IoU and skipped positives, by object size |
| `fig8_qualitative_success` | examples where the head finds the object |
| `fig9_qualitative_failure` | small objects the head misses while the decoder is fine given a good box |

![main results](figures/fig1_main_results.png)
![localization vs segmentation](figures/fig2_localization_vs_segmentation.png)
![efficiency](figures/fig3_efficiency.png)

## Layout

```
src/tgsam/   paths.py  data.py (pairs, GT masks, IoU)  evit.py (frozen EfficientViT-SAM)
             head.py (grounding head + attention loss)  features.py (int8 feature bank, text embeddings)
scripts/     data prep & downloads | cache_text_embeddings | train_head | evaluate |
             cache_teacher_boxes | teacher_reliability | benchmark | sanity_gt_box_masks
data/pairs/, data/text_embeddings/, data/teacher_boxes/, results/   committed (small)
data/{raw,annotations,images}, checkpoints/, third_party/, outputs/  gitignored
```

## Notes / gotchas

* **Apple Silicon**: import `tgsam` before `torch` — it sets `PYTORCH_ENABLE_MPS_FALLBACK=1`
  (EfficientViT uses a bicubic resize MPS lacks). `tgsam.evit` also stubs EfficientViT's
  CUDA-only Triton RMSNorm module (unused by SAM). torch 2.15 crashed in MPS on macOS 14;
  2.5.1 works.
* **MPS > 4 GB tensors**: `index_select` on one MPS tensor larger than 4 GB silently returns
  zeros past 4 GB. The feature bank is therefore chunked (`features.CHUNK`).
* **Memory**: the training feature bank is int8 (0.65 % error, 2.4 GB for 2,300 images); batch 32
  and `torch.mps.empty_cache()` keep training at ~7 GB. fp16 + batch 64/128 reached 18 GB and
  swapped heavily on an 18 GB Mac.
* **Grounding DINO** is run with all five categories in one prompt
  (`"bottle. bowl. cup. fork. spoon."`, each category's score = max over its tokens) at native
  COCO resolution: 1.4 s/image on CPU vs ~3 s per (image, category) with default settings; boxes
  agree with per-category prompting (IoU ≥ 0.94 on 7/8 checked pairs) but scores are lower, which
  the dev-chosen threshold absorbs. `--device cpu` was faster than MPS for it.
* Final latency / peak-memory numbers for the report should be measured on one CUDA GPU for all
  systems.
