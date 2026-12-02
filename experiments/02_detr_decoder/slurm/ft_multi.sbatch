#!/bin/bash
# Several frozen-encoder ("A-family") runs back to back on one GPU, then eval on val for each.
# Built for mit_preemptable (A100, requeue): every step is resumable/idempotent, so a requeued job
# skips finished runs (done.json + eval json) and resumes the current one from last.pt.
#   RUNS="A_s1|--seed 1;A_s2|--seed 2"   (name|extra args, ';'-separated; base args = A's)
#   sbatch -p mit_preemptable -G 1 --requeue --job-name=ft-Aseeds --export=ALL,RUNS="..." experiments/02_detr_decoder/slurm/ft_multi.sbatch
# MAX_HOURS (default 7.5) must stay below the -t limit; later args override BASE (e.g. --target-steps).
#SBATCH --job-name=ft-multi
#SBATCH --partition=mit_preemptable
#SBATCH -G 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 08:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
source slurm/common.sh
: "${RUNS:?set RUNS}"
BASE="--epochs 80 --eval-every 2 --freeze-encoder"
IFS=';' read -ra SPECS <<< "$RUNS"
for spec in "${SPECS[@]}"; do
  name="${spec%%|*}"; extra="${spec#*|}"; [ "$extra" = "$spec" ] && extra=""
  step python experiments/02_detr_decoder/scripts/train_ft.py --name "$name" --workers 14 --max-hours "${MAX_HOURS:-7.5}" $BASE $extra
  if [ -f "outputs/runs_ft/$name/done.json" ]; then
    [ -f "experiments/02_detr_decoder/results/eval_ft_${name}_val.json" ] || step python experiments/02_detr_decoder/scripts/evaluate_ft.py --run "$name"
  else
    echo "== $name not finished (no done.json); resubmit to resume"; exit 0
  fi
done
step python experiments/02_detr_decoder/scripts/ft_summary.py || true
