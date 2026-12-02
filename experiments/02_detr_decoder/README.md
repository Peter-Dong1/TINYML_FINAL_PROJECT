# finetune: stronger grounding decoder + EfficientViT-SAM encoder fine-tuning (SAM 3 distillation)

Branch `finetune` off `full-distill` (da79ad8). Goal: fix the localisation bottleneck of the 527K head
(e2e 0.251 on val vs 0.790 with the human box) while keeping inference = ONE EViT-SAM L0 encoder pass +
small decoder + frozen prompt encoder / mask decoder.

## What is new vs the frozen head
- `src/tgsam/ft.py` — `GroundingDecoder` (~5.3M params, two-stage DINO-like):
  F (256x64x64) -> d=256 tokens, FiLM'd by the CLIP text vector; per-cell text-conditioned proposal
  score + ltrb box; top-10 cells give reference boxes for 10 queries (learned embedding + text);
  3 decoder layers (self-attn, cross-attn over the 4,096 level-0 tokens with padding masked, RoIAlign 7x7
  from a stride-4 FPN level built from backbone stage1 (64x128x128) + upsampled F, FFN); each layer refines
  the box and scores queries by dot product with the text. Presence = max query logit; box = top query.
  (Full cross-attention over the 16K stride-4 tokens per (image, category) was tried first: 620 ms/step
  vs 95 ms with RoIAlign, so it was replaced.)
- Losses (`decoder_losses`): per layer, the best query (min L1+GIoU-score cost; single target) gets
  L1(5)+GIoU(2), focal loss on all query scores (2); presence BCE on the max logit (soft SAM 3 score);
  proposal focal (cells inside the box) + dense box loss.
- Encoder fine-tuning (`experiments/02_detr_decoder/scripts/train_ft.py`): whole L0 image encoder trainable at 2e-5 (decoder 2e-4),
  AdamW, warmup + cosine, bf16 autocast, grad-clip 1.0, decoder-only for the first epoch, BatchNorm kept in
  eval mode (pretrained stats), feature-preservation MSE to a frozen copy of the original encoder
  (`--w-feat`, default 1.0), optional mask loss through the frozen decoder against the frozen-encoder
  decoded mask of the label box (`--w-mask`, Priyanka's `decoded` target).
- Data (label-free boxes): curated 2K train pairs with SAM 3 teacher boxes (score >= 0.44, as `final`; the
  pair positive/negative labels are the curated ones, as in `final`) + SAM 3 pool labels: single-instance
  positives (top >= 0.5, 2nd < 0.3) and confident negatives (< 0.1). 3,409 positive images / 4,732 positives
  / 84,813 negatives; per epoch: positive images (<= 2 pos + as many same-image negatives) + 0.3x as many
  negative-only images (3:1 toward images with another tabletop object) = 4,431 images.
  Aug: hflip, scale jitter (long side 512*U[0.7,1], padded), colour jitter. Online loading.
- Selection: SAM 3-labelled dev (300 images, single-instance positives + confident negatives),
  mean(box mIoU, best F1). Human dev (box mIoU, e2e/cond, GT-box->ft-features seg mIoU) is logged as
  reference (`hdev_*` in log.jsonl). best.pt + last.pt (resumable) in `outputs/runs_ft/<run>/`.
- `experiments/02_detr_decoder/scripts/evaluate_ft.py` — same metrics/JSON as `experiments/01_grounding_head/scripts/evaluate.py` (reuses `summarize`), plus
  human-box / SAM 3-box / G-DINO-box -> fine-tuned features -> frozen decoder ("segmentation preserved";
  original encoder: 0.7905). `experiments/02_detr_decoder/scripts/ft_summary.py` -> `results/ft_summary.{json,md}`.
- `experiments/02_detr_decoder/slurm/ft.sbatch` — train (resumable, stops at 5.3 h) then eval + summary once `done.json` exists.
- `data/teacher_boxes/*` copied from `final`; `results/final_ref/` = reference results from `final`.

## Runs (seed 0)
| run | config | job | chained resume |
|---|---|---|---|
| A | frozen encoder + new decoder, 80 epochs | 31150610 | – |
| B | fine-tuned encoder (lr 1e-5) + decoder + feature preservation (w_feat 20), 80 epochs | 31150611 | 31150612 (afterany; no-op if done) |
| C | B + mask loss | not submitted (GPU limit); command below | |
| D | B with COCO human boxes | not submitted; command below | |

Submitted 2026-11-30 ~23:55 EST:
```
sbatch --job-name=ft-A --export=ALL,RUN=A,TRAIN_ARGS="--epochs 80 --eval-every 2 --freeze-encoder" experiments/02_detr_decoder/slurm/ft.sbatch          # 31150610
sbatch --job-name=ft-B --export=ALL,RUN=B,TRAIN_ARGS="--epochs 80 --eval-every 2 --w-feat 20 --enc-lr 1e-5" experiments/02_detr_decoder/slurm/ft.sbatch # 31150611
sbatch --job-name=ft-B2 --export=ALL,RUN=B2,TRAIN_ARGS="--epochs 80 --eval-every 2 --w-feat 100 --enc-lr 1e-5 --w-mask 1.0" experiments/02_detr_decoder/slurm/ft.sbatch # hedge: stronger feature preservation + mask loss, in case B degrades segmentation
(same B command with --dependency=afterany:31150611)                                                                       # 31150612
```
Expected: ~60 img/s for B on L40S (smoke), 277 steps/epoch -> ~75 s train + ~25 s dev eval per 2 epochs,
so A ~1-1.5 h and B ~2-2.5 h once they start (they may queue behind distill-v2 / the 2-GPU limit).

Smoke test (interactive L40S, B, 50 steps, encoder unfrozen from step 0, w_feat 1, enc-lr 2e-5): no OOM/NaN,
10 GB peak, 57 img/s, loss terms moving (cls 1.17->0.39, pres 1.59->0.71, prop_cls 0.98->0.66; box losses
still noisy at 50 steps). BUT GT-box -> fine-tuned features -> frozen decoder on 20 dev images was 0.527
(original encoder ~0.79): the encoder drifted fast with feat MSE 0.017 x w_feat 1 vs a box loss of ~25.
Hence the submitted B uses w_feat 20, enc-lr 1e-5 and the default 1-epoch decoder-only warm start.
Check `hdev_gtbox_seg_miou` in the B log; if it is far below ~0.78, rerun B with a larger --w-feat
(e.g. 100) or add --w-mask.

## Morning checklist
```bash
cd ~/TINYML_FINAL_PROJECT_finetune
squeue -u pdong; sacct -j <ids> --format=JobID,JobName,State,Elapsed
grep "== EPOCH" logs/ft-A-*.out | tail -3; grep "== EPOCH" logs/ft-B-*.out | tail -3   # dev_select_score, hdev_e2e_miou, hdev_gtbox_seg_miou
cat results/ft_summary.md
# if a job ran out of time without done.json, resubmit the same command (it resumes from last.pt)
# C / D:
sbatch --job-name=ft-C --export=ALL,RUN=C,TRAIN_ARGS="--epochs 80 --eval-every 2 --w-feat 1.0 --w-mask 1.0" experiments/02_detr_decoder/slurm/ft.sbatch
sbatch --job-name=ft-D --export=ALL,RUN=D,TRAIN_ARGS="--epochs 80 --eval-every 2 --w-feat 1.0 --labels coco" experiments/02_detr_decoder/slurm/ft.sbatch
# latency (not run yet): adapt experiments/01_grounding_head/scripts/benchmark.py 'ours' with tgsam.ft.load_ft_system (encode + query + decode_box)
```

## Untested / risks
- Only short smoke tests ran (interactive L40S): A 50 steps, B 50 steps. The full dev eval inside training,
  evaluate_ft.py on full val, ft_summary.py and the resume path were not exercised end-to-end before
  submission. If eval crashes, the checkpoints are still there: run `python experiments/02_detr_decoder/scripts/evaluate_ft.py --run B`.
- w_feat=20 is a guess from one 50-step smoke test; watch `hdev_gtbox_seg_miou` (should stay ~0.79 on dev) and `feat` in the log.
- No latency benchmark of the ft system yet (expected ~10-12 ms: same encoder, decoder ~1-2 ms).
