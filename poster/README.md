# Poster figures

The final poster is **[`poster_final.pdf`](poster_final.pdf)** (48" x 42"). This folder has everything needed to remake its charts.

```
poster/
  make_figures.py          makes every chart, the Fig. 4 crop and the QR code (no GPU needed)
  make_fig4_examples.py    renders the Fig. 4 photo grid from cached boxes (needs the GPU env)
  figures/                 output: PNG (300 dpi, what the poster uses) + PDF (vector)
  poster_final.pdf         the final poster as presented
  poster_preview.jpg       low-res render of the v9 draft
```

The editable source is a PowerPoint file kept outside the repo (ask Peter); `poster_final.pdf` is its export.

## Remake the figures

From the repo root:

```bash
pip install matplotlib pillow qrcode
python poster/make_figures.py
```

Then replace the matching image on the poster with the new PNG from `poster/figures/`
(in PowerPoint: right-click the image > Change Picture > From a File). Figure sizes match the poster
slots, so the swap keeps the layout and the fonts print at the right size.

Fig. 4 is two steps, because the photos need the model and the cached boxes:

```bash
python poster/make_fig4_examples.py      # on Engaging / Colab: writes figures/fig4_example_masks.png
python poster/make_figures.py            # crops it to figures/fig4_example_masks_grid.png (used on the poster)
```

The crop drops the row labels and footer, because the poster has those as editable text.

## Change a number

All chart numbers are in the `NUMBERS` block at the top of `make_figures.py`, with a comment saying which
result file each one comes from. Edit it and re-run. Percentages ("64% of SAM 3"), speedups and gaps
("+0.022 for 2.4× the time", "5× faster, −0.15 mIoU") are recomputed, so you don't have to touch the
plotting code.

Text on the poster is **not** generated from this script: the headline, Table 1, the Discussion takeaways
and the captions quote the same numbers, so update them by hand if a number changes.

## Names we use on the poster

Each model has a letter badge and a color, used the same way in every figure, the Methods diagram and Table 1:

| Badge | Poster name | Color | What it is | In the repo |
|---|---|---|---|---|
| **A** | Small head | blue | 0.5M head trained on SAM 3's output boxes | `experiments/01_grounding_head` (branch `final`) |
| **B** | Large head | orange | 5.3M DETR-style decoder (also reads hi-res RoI features), trained on SAM 3's output boxes | `experiments/02_detr_decoder`, run `A` (20K images) and `A_big_single` (118K images) |
| **C** | Feature adapter | green | 4.7M adapter that mimics SAM 3's features and reuses SAM 3's frozen 30M detector head | `experiments/03_sam3_adapter` |
| | SAM 3 (teacher) | dark gray | SAM 3 boxes into the frozen EfficientViT-SAM mask decoder | baseline |
| | G-DINO + EViT-SAM | gray | Grounding DINO boxes into the frozen mask decoder | baseline |
| | Perfect box | dashed line | human COCO box into the frozen mask decoder (upper bound, 0.79) | `sanity_gt_box_val.json` |

On the v7 poster these were ① Tiny head, ② Decoder and ③ Feature adapter.

"Mask mIoU" on the poster is the `e2e_mIoU` in the result files: mask IoU on the 793 positive val pairs,
scored 0 when the model says the object isn't there.

## What each figure shows

The poster's story: copying SAM 3's boxes is almost as good as copying its features, those boxes are free
labels, so use more of them, and what's left is finding objects (especially small ones), not drawing masks.

| File | Poster slot | Question it answers |
|---|---|---|
| `fig2_accuracy_vs_speed` | Results, top (13.96" x 9.0") | How much accuracy for how much speed? B vs C: copying features adds +0.022 for 2.4× the time. |
| `fig3_labels_and_data` | Results, middle (13.96" x 4.7") | Are SAM 3's boxes as good as human ones (yes, a tie) and do more of them help (yes, +0.064)? Large head only. |
| `fig4_example_masks_grid` | Results, bottom (11.7" wide) | What do the masks look like? Human box vs G-DINO vs Large head, columns picked by percentile, not cherry-picked. |
| `fig5_right_box_right_mask` | Discussion, "Where is the gap?" (6.83" x 5.6") | Is the mask decoder the problem? No: 0.79 from a human box, 0.44 from ours. Scores only objects each model detects (conditional mIoU), so it is higher than Table 1. |
| `fig6_small_objects` | Discussion, "By object size" (6.83" x 5.6") | Where is the remaining gap? Small objects (area under 32² px). |
| `qr_repo.png` | Bottom right | Links to this repo's `clean-final` branch. |

Fig. 1 (the Methods diagram) and Table 1 are drawn directly in PowerPoint, so edit them there.

Cut in v9: the "resolution, not parameters" chart (old Fig. 5b). The one-line version is in the Fig. 1
card for the Large head ("also reads higher-res encoder features").

## Where every number on the poster comes from

All paths are relative to the repo root. "e2e" = `positives.e2e_mIoU` in eval files (mask mIoU on the 793 val
positives, 0 when missed). Every number below was checked against these files.

| Poster number | Value | Source file | Field / row |
|---|---|---|---|
| A Small head mIoU, F1 | 0.251 ± .006, 0.68 | `experiments/01_grounding_head/results/seed_summary.json` | `sam3` (3 seeds) |
| A latency, params | 9.1 ms, 35.3M | `experiments/02_detr_decoder/results/benchmark_ft_cuda_l40s.json` | `old_head_same_process` |
| B Large head 20K mIoU, F1 | 0.339 ± .005, 0.70 | `experiments/02_detr_decoder/results/ft_summary.md` | `ft:A mean±std (3 seeds)` |
| B Large head 118K mIoU, F1 | 0.403, 0.73 | same | `ft:A_big_single` (1 seed) |
| B latency, params | 11.7 ms, 40.1M | `experiments/02_detr_decoder/results/benchmark_ft_cuda_l40s.json` | `ft_decoder` |
| C Feature adapter mIoU, F1 | 0.425, 0.74 | `experiments/03_sam3_adapter/results/eval_adapter_main_val.json` | `positives.e2e_mIoU`, `presence.f1` |
| C latency (bf16 / fp32), params | 28.0 / 48.3 ms, 69.9M | `experiments/03_sam3_adapter/results/benchmark_adapter_cuda_l40s.json` | also in `03_sam3_adapter/README.md` §4.4 |
| C: SAM 3 head share of latency | 17 of 28 ms | same | bf16 SAM 3 head 17.24 ms |
| G-DINO + EViT-SAM mIoU, F1 | 0.556, 0.78 | `experiments/01_grounding_head/results/eval_teacher_groundingdino_val.json` | |
| SAM 3 + EViT-SAM mIoU, F1 | 0.633, 0.87 | `experiments/01_grounding_head/results/eval_teacher_sam3_val.json` | |
| G-DINO / SAM 3 latency, params | 58.2 / 75.7 ms, 207M / 841M | `experiments/01_grounding_head/results/benchmark_cuda.json` | |
| Ground-truth box (oracle) | 0.790 | `experiments/01_grounding_head/results/sanity_gt_box_val.json` | `mIoU` |
| Fig. 3: human vs SAM 3 boxes, 20K | 0.335 vs 0.339 | `experiments/02_detr_decoder/results/ft_summary.md` | `ft:A_coco` vs `ft:A` 3-seed mean |
| Fig. 5: mask mIoU from each box | 0.79 / 0.71 / 0.49 / 0.44 | `ft_summary.md` (`gt_box_seg_mIoU`, `sam3_box_seg_mIoU`, `ft:A_big_single` cond), `eval_adapter_main_val.json` (`cond_mIoU`) | |
| Fig. 6: small / medium+large | SAM 3 0.52 / 0.69, C 0.23 / 0.52, B 0.23 / 0.49 | `eval_teacher_sam3_val.json`, `eval_adapter_main_val.json` (`by_size`), `ft_summary.md` (`ft:A_big_single`) | |
| Fig. 4 examples | per-image IoU | `poster/make_fig4_examples.py` on `outputs/eval/ft_A_big_single_val_per_pair.jsonl` (gitignored, written by `experiments/02_detr_decoder/scripts/evaluate_ft.py`) | |
| EfficientViT-SAM alone; "+ms" column | 8.6 ms | **not in a committed file** | see note below |

Derived numbers (64%, 6.5×, 2.4×, +0.064, +0.022, 5× / −0.15, 45% / 71%) are ratios or differences of the
rows above.

The 8.6 ms box-prompted EfficientViT-SAM latency (and the "+ms" column derived from it) has no committed
measurement. The closest committed number is the Large head's latency breakdown (encoder 6.02 ms + prompt
encoder and mask decoder 1.95 ms) in `benchmark_ft_cuda_l40s.json`.

Fonts: the committed PNGs were rendered with Arial. On a machine without Arial or Liberation Sans,
`make_figures.py` falls back to DejaVu Sans, so regenerated PNGs differ in pixels but not in content.
