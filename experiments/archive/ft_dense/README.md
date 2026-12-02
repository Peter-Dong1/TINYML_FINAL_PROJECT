# ft-dense: split encoder ("grounding branch") + dense SAM 3 map distillation

Branch `ft-dense` off `finetune` (b0a0c48), worktree `~/TINYML_FINAL_PROJECT_dense`.

## Status (2026-12-01): implemented, NOT trained
Priority moved to the SAM 3-adapter work before any GPU run. The smoke job 31156415 was cancelled while
still pending and never ran, so there are **no results**. The code passed only a CPU unit check (below).

## Why
Run B (full encoder fine-tuning) collapsed. Human-box segmentation fell from 0.80 to 0.48 because the
frozen mask decoder stopped understanding the drifting features, and box IoU stayed near 0.1. Frozen SAM
features carry little category meaning, and the box/presence loss is a sparse signal (about 5K
single-instance positives) that pulls against keeping the features decoder-compatible. The remedy has two
parts:
1. **Split encoder.** The mask decoder always reads the ORIGINAL frozen F. Only the grounding decoder
   reads G, a trainable copy of the last k backbone stages + neck + norm, which branches off the frozen
   earlier-stage features. One shared early backbone pass, then the extra branch pass. GT-box segmentation
   cannot change, by construction.
2. **Dense map distillation.** A light per-category map head on G is trained with BCE + soft Dice to SAM 3's
   all-instance soft maps (`data/distill/sam3_pool_maps.npy[:, 1]`, uint8 (20000,2,5,64,64), in the head's
   padded 64x64 frame) on every training image, negatives included.

## What is implemented
- `src/tgsam/dense.py`
  - `GroundingBranch(image_encoder, k)`: k=1 copies stage4 (+neck+norm), 26.0M params. k=2 copies
    stage3+4, 29.0M params. The parameter cost is large because stage4 alone is 23M, but stage4 runs at
    16x16, so the compute is mostly the 64x64 neck. BN is kept in eval mode.
  - `MapHead`: 1x1 conv, GN, GELU, 3x3 conv (128 ch), dot product with an MLP projection of the CLIP text
    vector. Gives (B,5,64,64) logits, 263K params.
  - `map_loss`: BCE over valid cells + soft Dice on maps with mass >= 1 cell. `augment_map`: applies the
    same hflip and scale jitter to the maps as to the image.
  - `DenseGrounder`: branch + `GroundingDecoder` + map head. `--map-src dec` puts the map head on the
    decoder's `in0(F)` features (control iii). `--map-prior` adds a learned scale (init 0) times the map
    logit to the proposal logits.
  - `DenseSystem` / `load_dense_system`: same interface as `FTSystem`. `decode_box` uses the frozen F.
- `src/tgsam/ft.py`: `GroundingDecoder.forward(..., prior=None)`. This is backward-compatible, and run A
  checkpoints still load.
- `scripts/train_dense.py`: run A's data, losses, schedule and dev selection, plus the branch (LR
  `--branch-lr` 5e-5, `--branch-warmup` 500 steps then cosine, its own grad clip), `--w-map` (default 2),
  `--map-img-frac` (extra map-only images per epoch), `--init-from` (decoder from an A-style checkpoint),
  and `dev_map_iou` logging. Resumable with an atomic `last.pt`. Outputs go to `outputs/runs_dense/<name>/`.
- `scripts/evaluate_dense.py`: `evaluate_ft.py` adapted to the split model. The metrics and JSON layout are
  unchanged. It adds a `latency` block (median GPU ms at batch 1 in fp32 for the encoder, the extra branch
  and the decoder) and writes `results/eval_dense_<run>_val.json`.
- `slurm/dense.sbatch`: runs `RUNS="name|args;..."` sequentially on one preemptable GPU, skips finished
  runs, and resumes after a requeue. `slurm/dense_smoke.sh`: the smoke test.

## Verified (CPU only, login node)
- At init, G == F exactly (max |G-F| = 0.0 for k=1 and k=2). A decoder trained on F (run A) is therefore
  valid from step 0.
- `ground()` returns boxes of shape (E,4) and map logits of shape (B,5,64,64).
- `augment_map`: flipping preserves the map's mass and mirrors it inside the valid width. Scaling by 0.7
  scales the mass by 0.49, as expected.

## Untested
The whole GPU path is untested: the training loop under bf16, the DataLoader and map memmap in workers,
resume, `ProbeSystem` dev-map probing, `evaluate_dense.py` with its benchmark, and the sbatch chaining. No
throughput numbers exist yet. Expect run A's ~33 s/epoch on L40S plus the branch backward.

## Resume (from ~/TINYML_FINAL_PROJECT_dense; inputs are symlinked; outputs/ and logs/ are local)
```bash
# 1. smoke (<= 20 min): 4 short configs + resume + eval --limit
sbatch -p mit_preemptable -G 1 --requeue -c 16 --mem 64G -t 0:40:00 --job-name=dense-smoke \
  --output=logs/%x-%j.out slurm/dense_smoke.sh
# 2. main runs, sequential on 1 GPU (80 epochs each = run A's schedule; compare with
#    ~/TINYML_FINAL_PROJECT_finetune/outputs/runs_ft/A/log.jsonl at matched epochs)
sbatch -p mit_preemptable -G 1 --requeue -c 16 --mem 64G --job-name=dense \
  --export=ALL,RUNS="D1|--epochs 80 --branch-stages 1 --w-map 2 --map-img-frac 0.3;D2|--epochs 80 --branch-stages 1 --w-map 0;D3|--epochs 80 --branch-stages 0 --w-map 2 --map-src dec --map-img-frac 0.3" \
  slurm/dense.sbatch
#    D1 = split + map (main), D2 = split without map loss (isolates the map loss),
#    D3 = frozen encoder (A) + map loss on the decoder's input features (isolates the branch from the map loss)
# optional: --init-from <copy of finetune/outputs/runs_ft/A/best.pt>, --branch-stages 2, --map-prior
```
Check `hdev_gtbox_seg_miou`, which must stay at 0.799 (A's value), along with `hdev_box_iou` (A: about
0.38 at the end), `hdev_e2e_miou` and `dev_map_iou` in `outputs/runs_dense/<run>/log.jsonl`. Final
latency numbers belong on the L40S (mit_normal_gpu), per JOB_LOG. Disclose A100 for preemptable runs.
