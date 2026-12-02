#!/bin/bash
# Overnight fine-tuning run (see experiments/02_detr_decoder/README.md). Resumable: resubmitting the same RUN continues from
# outputs/runs_ft/$RUN/last.pt; eval runs only once training wrote done.json.
#   sbatch --export=ALL,RUN=B,TRAIN_ARGS="--epochs 60 --w-feat 1.0" experiments/02_detr_decoder/slurm/ft.sbatch
#SBATCH --job-name=ft
#SBATCH --partition=mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 06:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/common.sh
: "${RUN:?set RUN}"; : "${TRAIN_ARGS:=}"
# stop training at 5.3 h so the eval fits in the 6 h limit; a chained job resumes
step python experiments/02_detr_decoder/scripts/train_ft.py --name "$RUN" --workers 14 --max-hours 5.3 $TRAIN_ARGS
if [ -f "outputs/runs_ft/$RUN/done.json" ]; then
  [ -f "experiments/02_detr_decoder/results/eval_ft_${RUN}_val.json" ] || step python experiments/02_detr_decoder/scripts/evaluate_ft.py --run "$RUN"
  step python experiments/02_detr_decoder/scripts/ft_summary.py || true
else
  echo "== training not finished yet (no done.json); resubmit / chained job resumes"
fi
