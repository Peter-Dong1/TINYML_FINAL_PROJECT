# Poster figures

Everything needed to remake the charts on our 48" x 42" poster (draft v9).

```
poster/
  make_figures.py          makes every chart, the Fig. 4 crop and the QR code (no GPU needed)
  make_fig4_examples.py    renders the Fig. 4 photo grid from cached boxes (needs the GPU env)
  figures/                 output: PNG (300 dpi, what the poster uses) + PDF (vector)
  poster_preview.jpg       low-res render of the current poster draft (v9)
```

The poster itself is a PowerPoint file (`TINYML_POSTER_draft_v9.pptx`). Ask Peter for it if you don't have it.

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
