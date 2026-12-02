#!/bin/bash
# SAM 3-head adapter feasibility (see experiments/03_sam3_adapter/README.md), one L40S job:
#   1. per-component latency + params  -> results/sam3_head_cost.json  (skipped if present)
#   2. smoke train + smoke eval         (skipped once outputs/runs_adapter/smoke/DONE exists)
#   3. main training, resumable          (outputs/runs_adapter/$RUN/last.pt)
#   4. dev-threshold + full val eval     -> results/eval_adapter_$RUN_val.json
# Resubmitting the same command continues where it stopped.
#   sbatch experiments/03_sam3_adapter/slurm/adapter.sbatch      (RUN=main TRAIN_ARGS="--max-hours 3.9" by default)
#SBATCH --job-name=sam3-adapter
#SBATCH --partition=mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/common.sh
: "${RUN:=main}"; : "${TRAIN_ARGS:=--max-hours 3.9}"
[ -f experiments/03_sam3_adapter/results/sam3_head_cost.json ] || step python experiments/03_sam3_adapter/scripts/sam3_head_cost.py
if [ ! -f outputs/runs_adapter/smoke/DONE ]; then
  step python experiments/03_sam3_adapter/scripts/train_adapter.py --run smoke --max-hours 0.08 --limit-images 3000 --dev-pairs 40 \
       --eval-min 2.5 --ckpt-min 2 --workers 14
  step python experiments/03_sam3_adapter/scripts/evaluate_adapter.py --run smoke --limit 60
fi
step python experiments/03_sam3_adapter/scripts/train_adapter.py --run "$RUN" --workers 14 $TRAIN_ARGS
if [ -f "outputs/runs_adapter/$RUN/DONE" ]; then
  [ -f "experiments/03_sam3_adapter/results/eval_adapter_${RUN}_val.json" ] || step python experiments/03_sam3_adapter/scripts/evaluate_adapter.py --run "$RUN"
fi
