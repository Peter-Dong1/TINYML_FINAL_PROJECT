#!/bin/bash
# Split-encoder + dense map distillation runs (DENSE.md), run SEQUENTIALLY on one preemptable GPU.
# Resumable: on preemption Slurm requeues the job, which restarts this script; finished runs are skipped
# (done.json / results/eval_dense_<run>_val.json) and an unfinished run continues from its last.pt.
#   sbatch -p mit_preemptable -G 1 --requeue -c 16 --mem 64G \
#     --export=ALL,RUNS="D1|--branch-stages 1 --w-map 2;D2|--branch-stages 1 --w-map 0" slurm/dense.sbatch
#SBATCH --job-name=dense
#SBATCH --partition=mit_preemptable
#SBATCH -G 1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 24:00:00
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --output=logs/%x-%j.out
source slurm/common.sh
: "${RUNS:?set RUNS='name|train args;name|train args'}"
echo "== restart count ${SLURM_RESTART_COUNT:-0}"
IFS=';' read -ra SPECS <<< "$RUNS"
for spec in "${SPECS[@]}"; do
  name="${spec%%|*}"; targs="${spec#*|}"
  # shellcheck disable=SC2086
  step python scripts/train_dense.py --name "$name" --workers 14 $targs
  if [ -f "outputs/runs_dense/$name/done.json" ]; then
    [ -f "results/eval_dense_${name}_val.json" ] || step python scripts/evaluate_dense.py --run "$name"
  else
    echo "== $name: training not finished (no done.json)"; exit 1
  fi
done
echo "== all runs done"
