# Job log: what was cancelled or held, and what still needs to be started

## 2026-12-01 morning: freed a GPU for the encoder learning-rate sweep

| job | what | action | why | to restore |
|---|---|---|---|---|
| 31150611 | ft-B (fine-tuned encoder, w-feat 20, enc-lr 1e-5) | **cancelled** at about epoch 19 of 80 | Human-box segmentation fell 0.80 → 0.48 and box IoU stayed near 0.1. The checkpoints are kept in `outputs/runs_ft/B/` (last.pt, best.pt, log.jsonl). | Only if the sweep says so: `sbatch --job-name=ft-B --export=ALL,RUN=B,TRAIN_ARGS="--epochs 80 --eval-every 2 --w-feat 20 --enc-lr 1e-5" experiments/02_detr_decoder/slurm/ft.sbatch` (resumes from last.pt) |
| 31150612 | ft-B resume (afterany 31150611) | **cancelled** | Not needed once B was cancelled | Same command as above |
| 31150724 | ft-B2 (w-feat 100, enc-lr 1e-5, w-mask 1) | **held** | Keeps the GPU free for the sweep | `scontrol release 31150724`. It may be better to cancel it and resubmit with the best sweep settings. |
| 31150574 | distill-v2 curve (full-distill-v2 worktree) | **held** | Keeps the GPU free for the sweep | `scontrol release 31150574` once the sweep finishes |
| 31151126 | label-more (SAM 3 labels for 50K images) | unchanged; it depends on the download plus the ft jobs (afterany) | Cancelling B satisfies its afterany on B | Starts on its own after A and B2 finish |
| 31150610 | ft-A (frozen encoder + new decoder) | still running | Healthy: human-dev box IoU 0.38, GT-box segmentation 0.80 | none |

**Remember:** release 31150724 and 31150574 when the sweep is done, or cancel and resubmit them.

## Update (same morning)
- **31150724 ft-B2: cancelled** (it had been held). It used enc-lr 1e-5 with no warmup, the setting that broke B. Resubmit with the sweep's best settings, per SWEEP.md. The original command, if still wanted: `sbatch --job-name=ft-B2 --export=ALL,RUN=B2,TRAIN_ARGS="--epochs 80 --eval-every 2 --w-feat 100 --enc-lr 1e-5 --w-mask 1.0" experiments/02_detr_decoder/slurm/ft.sbatch`
- **31151126 label-more: held.** The download (31151121) finished: 50,000/50,000 images, 0 failed. Labelling is needed only if we train on more data, so release it with `scontrol release 31151126` once the sweep says encoder training is worth it, or whenever a GPU is idle.
- **31150574 distill-v2 curve: still held.** The sweep agent releases it once its own sweep job is running. If not, run `scontrol release 31150574` (from ~/TINYML_FINAL_PROJECT_distill_v2).

## Extra capacity: mit_preemptable (4 GPUs per user, A100s, up to 48 h, jobs can be preempted and requeued)
- **31151126 label-more: cancelled and resubmitted on mit_preemptable as 31155983** (`sbatch -p mit_preemptable -G 1 --requeue experiments/00_data/slurm/label_more.sbatch`, from ~/TINYML_FINAL_PROJECT_label). The labeler is resumable, so a requeue picks up where it stopped.
- Use preemptable GPUs only for resumable training and labelling. Final latency benchmarks stay on the L40S (mit_normal_gpu). Disclose A100 vs L40S for any accuracy numbers that come from preemptable runs.

## Decoder-track follow-ups (submitted 2026-12-01 by the decoder-track agent; frozen encoder, A's args)
| job | partition | what | command |
|---|---|---|---|
| 31156056 | mit_preemptable (A100, --requeue) | ft-Aseeds: A_s1 (--seed 1) then A_s2 (--seed 2), eval on val each | `sbatch --job-name=ft-Aseeds --export=ALL,RUNS="A_s1\|--seed 1;A_s2\|--seed 2" experiments/02_detr_decoder/slurm/ft_multi.sbatch` |
| 31156058 | mit_preemptable (A100, --requeue) | ft-Aabl: A_coco (--labels coco) then A_nohr (--no-hr), eval on val each | `sbatch --job-name=ft-Aabl --export=ALL,RUNS="A_coco\|--labels coco;A_nohr\|--no-hr" experiments/02_detr_decoder/slurm/ft_multi.sbatch` |
| 31156194 | mit_normal_gpu (L40S, 30 min, -c 8) | bench-ft: latency of A system + old head re-timed (experiments/02_detr_decoder/scripts/benchmark_ft.py) | `sbatch experiments/02_detr_decoder/slurm/benchmark_ft.sbatch` |
ft_multi.sbatch is idempotent: if preempted and requeued it skips finished runs and resumes from last.pt.
If a job dies, resubmit the same command.

## ft-dense agent (branch ft-dense, worktree ~/TINYML_FINAL_PROJECT_dense; split encoder + dense SAM 3 map distillation; 1 GPU on mit_preemptable)
- 31156415 dense-smoke (smoke test, <= 40 min)

## Encoder LR sweep (sweep agent)
- **31155892 ft-sweep submitted** (`sbatch experiments/archive/encoder_sweep/slurm/ft_sweep.sbatch`, 1 L40S, 16 CPUs, 2 h limit). It runs `experiments/archive/encoder_sweep/scripts/ft_diag.py`, then 10 short runs one after another (`outputs/runs_ft/sweep_sw_*`). See SWEEP.md.
- **31150574 distill-v2 curve: NOT released.** As instructed, I tried `scontrol release 31150574` once the sweep was RUNNING, but the agent's permission system blocked it. It is still held. Release it by hand: `scontrol release 31150574`.
- 31151126 label-more: left held, as instructed.
- Correction to the note above: B and B2 did *not* run without encoder warmup. `lr_lambda_factory(total, warmup, freeze)` already ramped the encoder LR linearly over 300 steps after the 1-epoch freeze; B's gradient norm was 1,225 at step 300 with enc-lr only 8e-7. See experiments/archive/encoder_sweep/README.md for the real causes.
- 31156415 dense-smoke: **cancelled by me** while still PENDING (never ran) when priority moved to the SAM 3-adapter work. Nothing else submitted. Resume commands are in ~/TINYML_FINAL_PROJECT_dense/DENSE.md.

## Re-prioritised: SAM 3 adapter goes on the regular L40S (not preemptable)
- **31156194 bench-ft: held**, so the L40S slot ft-A frees goes to the SAM 3 adapter job (branch sam3-adapter). Release it with `scontrol release 31156194` once the adapter job is running or done (it is a 30-minute job).
- 31150574 distill-v2 curve is still held. Release it after the sweep (31155892) finishes, unless the adapter needs that slot.

## sam3-adapter agent (branch sam3-adapter, worktree ~/TINYML_FINAL_PROJECT_adapter; EViT-SAM L0 + adapter -> frozen SAM 3 detector head)
Moved to mit_normal_gpu as the coordinator asked. Nothing was submitted to preemptable.
| job | partition | what | command |
|---|---|---|---|
| 31157293 | mit_normal_gpu (L40S, 16 CPU, 96G, 6 h) | latency/params (results/sam3_head_cost.json), smoke, main training (3.9 h, resumable), dev-threshold + val eval | `sbatch experiments/03_sam3_adapter/slurm/adapter.sbatch` (from ~/TINYML_FINAL_PROJECT_adapter) |
Resumable: resubmit the same command, or chain it with `--dependency=afterany:<id>`.

## 00:56: user dropped encoder fine-tuning and focused on run A + the SAM 3 adapter
- **31155892 ft-sweep and 31157542 ft-sweep2: cancelled** (user decision). The sweep agent will commit partial code and results and write SWEEP.md.
- **31156194 bench-ft: released.** It runs on the second L40S slot.
- **31150574 distill-v2 curve: still held, probably for good.** It studies the old head. Release with `scontrol release 31150574` if wanted.
- Preemptable churn: ft-Aseeds (31156056) was preempted at 00:43 and ft-Aabl (31156058) at 00:55. Both requeue and resume from last.pt.
- A labelling-expansion agent is adding "pooly" (the remaining train2017 images, ≤10 GB download) plus a label-quality report against COCO (branch label-more).
- **31155892 ft-sweep and 31157542 ft-sweep2 (chained follow-up, afterany 31155892): cancelled by the coordinator at 00:55** (the user dropped encoder fine-tuning). Six of the 10 sweep runs finished (ctrl, 1e-6, 3e-6, 1e-5, 1e-5 joint, 1e-6 last stage); run 7 (1e-5 nmse) was killed in its first epoch. Partial results and resume commands are in SWEEP.md. Nothing resubmitted; 31150574 stays held.

### label-more agent (pooly + label quality), 2026-12-01
| job | partition | what | command (from ~/TINYML_FINAL_PROJECT_label) |
|---|---|---|---|
| 31158365 | mit_normal (CPU, -c 4, 8G) | dl-pooly: build data/distill/pooly.jsonl (all train2017 after pool+poolx, ≤10 GB) + download + verify | `sbatch experiments/00_data/slurm/download_pooly.sbatch` |
| 31158366 | mit_preemptable (-G 1, --requeue, 12h) | label-pooly: SAM 3 labels for pooly (resumable), afterok:31158365 | `sbatch --dependency=afterok:31158365 --export=ALL,SET=pooly experiments/00_data/slurm/label_set.sbatch` |
| 31158487 | mit_normal (CPU, -c 4, 16G) | label-quality: SAM 3 vs COCO on pool (full) + poolx (labelled part so far) | `sbatch --export=ALL,SETS="pool poolx",FIG=pool experiments/00_data/slurm/label_quality.sbatch` |
| 31158508 | mit_normal (CPU) | label-quality on full poolx, afterok:31155983 | `sbatch --dependency=afterok:31155983 --export=ALL,SETS="poolx" experiments/00_data/slurm/label_quality.sbatch` |
| 31158509 | mit_normal (CPU) | label-quality on full pooly, afterok:31158366 | `sbatch --dependency=afterok:31158366 --export=ALL,SETS="pooly" experiments/00_data/slurm/label_quality.sbatch` |
| 31192821 | mit_normal_gpu (L40S, -c 8, 48G, 0:45) | adapter-bench (branch sam3-adapter, ~/TINYML_FINAL_PROJECT_adapter): label-free thresholds for run main (--reuse-rows) + end-to-end latency -> results/benchmark_adapter_cuda_l40s.json | `sbatch experiments/03_sam3_adapter/slurm/adapter_bench.sbatch` |
| 31192822 | mit_normal_gpu (L40S, -c 16, 96G, 6h) | adapter-full job 1/2: init from main/last.pt, pool+poolx+pooly, lr 3e-4 cosine over 10.8 h, stop 5.6 h, intermediate val eval (eval_adapter_full_job1_val.json) | `sbatch --export=ALL,PHASE=1 experiments/03_sam3_adapter/slurm/adapter_full.sbatch` |
| 31192823 | mit_normal_gpu (L40S, -c 16, 96G, 6h) | adapter-full job 2/2 (resume), final val evals last/best/best_human, afterany:31192822 | `sbatch --export=ALL,PHASE=final --dependency=afterany:31192822 experiments/03_sam3_adapter/slurm/adapter_full.sbatch` |

## Scale-up of run A (scale-up agent, 2026-12-01; branch finetune; pool+poolx+pooly = 117,987 SAM 3-labelled images)
Common args: `--pool-sets pool,poolx,pooly --hard-neg 10 --target-steps 55000 --n-evals 20` (A used 22,080 steps). Partition: mit_preemptable (`-G 1 --requeue -c 16 --mem 64G`). Resumable from last.pt: resubmit the same command.
| job | what | command (from ~/TINYML_FINAL_PROJECT_finetune) |
|---|---|---|
| 31193724 | ft-ut: loss unit test + 60-step multi-mode smoke (40 min) | `sbatch -p mit_preemptable -G 1 --requeue -c 16 --mem 64G -t 00:40:00 --job-name=ft-ut outputs/tmp/ut.sbatch` |
| 31193731 | A_big_single (mode a, seed 0) train + val eval | `sbatch -p mit_preemptable -G 1 --requeue -c 16 --mem 64G -t 24:00:00 --job-name=ft-Abig-single --export=ALL,MAX_HOURS=23,RUNS="A_big_single\|<common> --pos-mode single" experiments/02_detr_decoder/slurm/ft_multi.sbatch` |
| 31193742 | A_big_multi (mode b, seed 0) train + val eval | same with `RUNS="A_big_multi\|<common> --pos-mode multi"`, `--job-name=ft-Abig-multi` |
- **31193742 ft-Abig-multi: cancelled while queued on preemptable and resubmitted on mit_normal_gpu (L40S)** by the coordinator, at the user's request, to use the free L40S slot. Same RUNS/args, MAX_HOURS=5.5, -t 6:00:00. New job ID on the next line.
  - new job: 31194432 (mit_normal_gpu)
