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
| Environment + EfficientViT-SAM L0 (frozen) | ✅ runs on Apple MPS and CPU |
| COCO filtering, pos/neg pairs, train/dev/val splits | ✅ `data/pairs/` (committed) |
| Sampled images downloaded (3,166) | ✅ via script |
| Sanity check: human box → frozen decoder | ✅ val mIoU **0.790** (`results/sanity_gt_box_val.json`) |
| Cache SAM 3 teacher boxes | ⏳ needs SAM 3 weights + CUDA GPU |
| Grounding head + training | ⏳ |
| Baselines (SAM 3, Grounding DINO + EViT-SAM), error analysis, benchmarks | ⏳ |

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

## Results so far

Human (COCO) box → frozen EfficientViT-SAM L0, val2017 positives (n = 793):

| | mIoU |
|---|---|
| all | 0.790 |
| small | 0.769 |
| medium | 0.835 |
| large | 0.739 |
| bottle / bowl / cup / fork / spoon | 0.859 / 0.723 / 0.875 / 0.681 / 0.732 |

Median latency on an M3 Pro (MPS, batch 1): image encoder 35 ms, prompt encoder + mask decoder 9.6 ms.
EfficientViT-SAM L0 has 34.8 M parameters (encoder 30.7 M, decoder 4.1 M).

## Layout

```
src/tgsam/        paths.py  data.py (pairs, GT masks, IoU)  evit.py (frozen EfficientViT-SAM wrapper)
scripts/          data prep, downloads, experiments
data/pairs/       committed split files (small)
results/          committed summary JSONs
data/{raw,annotations,images}, checkpoints/, third_party/, outputs/   gitignored
```

## Notes

* **Apple Silicon**: import `tgsam` before `torch` — it sets `PYTORCH_ENABLE_MPS_FALLBACK=1`
  (EfficientViT uses a bicubic resize MPS lacks). `tgsam.evit` also stubs out EfficientViT's
  Triton RMSNorm module, which is CUDA-only and unused by SAM.
* Final latency / peak-memory numbers for the report should be measured on one CUDA GPU for
  all systems; the MPS numbers above are only for development.
