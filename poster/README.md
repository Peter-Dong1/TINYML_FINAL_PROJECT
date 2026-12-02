# Poster figures

Everything needed to remake the charts on our 48" x 42" poster.

```
poster/
  make_figures.py        one script, makes every figure
  figures/               output: PNG (300 dpi, what the poster uses) + PDF (vector)
  poster_preview.jpg     low-res render of the current poster draft (v7)
```

The poster itself is a PowerPoint file in Peter's Google Drive (`TINYML POSTER – draft v7.pptx`).
Ask Peter for access if you can't open it.

## Remake the figures

From the repo root:

```bash
pip install matplotlib pillow      # already in requirements.txt
python poster/make_figures.py
```

Then replace the matching image on the poster with the new PNG from `poster/figures/`
(in PowerPoint: right-click the image > Change Picture > From a File). Figure sizes match the poster
slots, so the swap keeps the layout and the fonts print at the right size.

## Change a number

All chart numbers are in the `NUMBERS` block at the top of `make_figures.py`, with a comment saying which
result file each one comes from. Edit it and re-run. Percentages ("64% of SAM 3"), speedups and labels are
recomputed, so you don't have to touch the plotting code.

**Pending:** the feature adapter's final 118K-image result. When it lands, update `NUMBERS["adapter"]`, re-run,
and swap Fig. 2 on the poster. Also update the adapter row of Table 1 and the "67%" in the Methods diagram
and Discussion (those are text on the poster, not in this script).

## Names we use on the poster

The poster uses plain names instead of branch or run names:

| Poster name | Color | What it is | In the repo |
|---|---|---|---|
| ① Tiny head | blue | 0.5M head trained on SAM 3's output boxes | `experiments/01_grounding_head` (branch `final`) |
| ② Decoder | orange | 5.3M DETR-style decoder with the hi-res RoI branch, trained on SAM 3's output boxes | `experiments/02_detr_decoder`, run `A` (20K images) and `A_big_single` (118K images) |
| ③ Feature adapter | teal | 4.7M adapter that mimics SAM 3's features and reuses SAM 3's frozen detector head | `experiments/03_sam3_adapter` |
| SAM 3 (teacher) | dark gray | SAM 3 boxes into the frozen EfficientViT-SAM mask decoder | baseline |
| G-DINO + EViT-SAM | gray | Grounding DINO boxes into the frozen mask decoder | baseline |
| Perfect box | dashed line | human COCO box into the frozen mask decoder (upper bound, 0.79) | `sanity_gt_box_val.json` |

"Mask mIoU" on the poster is the `e2e_mIoU` in the result files: mask IoU on the 793 positive val pairs,
scored 0 when the model says the object isn't there. Keep the colors the same in any new figure so people
can match a chart to the Methods diagram.

## What each figure shows

| File | Poster slot | Question it answers |
|---|---|---|
| `fig2_accuracy_vs_speed` | Results, top (13.96" x 9.4") | How much accuracy do we keep for how much speed? Marker area = parameters. |
| `fig3_labels_and_data` | Results, middle (13.96" x 4.9") | Do we need human labels (no) or more images (yes)? Decoder only. |
| `fig4_example_masks` | Results, bottom | Human box vs Grounding DINO vs ② decoder, same frozen mask decoder. Columns at the 85th/65th/50th percentile of the decoder's per-object IoU on all 793 val positives, plus a random typical miss (not cherry-picked). `python poster/make_fig4_examples.py --per-pair <ft_A_big_single_val_per_pair.jsonl>`. Replaces the interim crop. |
| `fig5a_right_box_right_mask` | Discussion, left (6.83" x 5.3") | Is the mask decoder the problem? No: with the right box, masks reach 0.79. |
| `fig5b_resolution_not_params` | Discussion, right (6.83" x 5.3") | Did the decoder win by size? No: without hi-res features it is no better than the tiny head. |
| `fig6_small_objects` | Discussion, "What this means" (6.83" x 5.3") | Where is the remaining gap? Small objects. |

Fig. 1 (the Methods diagram) and Table 1 are drawn directly in PowerPoint, so edit them there.

## Still to do before printing

- [ ] Real example masks for Fig. 4
- [ ] Adapter's final 118K number (see "Pending" above)
- [ ] QR code to this repo (bottom-right box) and the MIT logo
