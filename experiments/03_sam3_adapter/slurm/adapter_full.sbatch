#!/bin/bash
# Adapter run "full" (see experiments/03_sam3_adapter/README.md): initialised from run main's last.pt, all 118K downloaded unlabeled COCO
# images (pool + poolx + pooly), fresh cosine from a lower peak (3e-4) over 10.8 h of training time, chained
# over two 6 h jobs (each invocation stops after --stop-hours wall time and saves last.pt; resubmitting
# continues). Dev evals every 30 min: human dev subset (curves) + SAM 3-labelled distill dev (label-free
# best.pt); best_human.pt by human-dev e2e is kept for reference only.
#   PHASE=1     : train, then intermediate val eval of last.pt  -> results/eval_adapter_full_job1_val.json
#   PHASE=final : train (resume), then val eval of last / best / best_human -> results/eval_adapter_full{,_best,_best_human}_val.json
#   sbatch --export=ALL,PHASE=1 experiments/03_sam3_adapter/slurm/adapter_full.sbatch
#   sbatch --export=ALL,PHASE=final --dependency=afterany:<job1> experiments/03_sam3_adapter/slurm/adapter_full.sbatch
#SBATCH --job-name=sam3-adapter-full
#SBATCH --partition=mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=96G
#SBATCH -t 06:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/common.sh
: "${PHASE:=final}"; : "${STOP_HOURS:=5.6}"
RUN=full
step python experiments/03_sam3_adapter/scripts/train_adapter.py --run $RUN --workers 14 --pools pool,poolx,pooly \
     --init outputs/runs_adapter/main/last.pt --lr 3e-4 --warmup 300 --kd-warm-frac 0.001 \
     --max-hours 10.8 --stop-hours "$STOP_HOURS" --labelfree-eval
if [ "$PHASE" = "1" ] && [ ! -f "outputs/runs_adapter/$RUN/DONE" ]; then
  step python experiments/03_sam3_adapter/scripts/evaluate_adapter.py --run $RUN --which last --tag job1
else
  step python experiments/03_sam3_adapter/scripts/evaluate_adapter.py --run $RUN --which last
  for w in best best_human; do
    [ -f "outputs/runs_adapter/$RUN/$w.pt" ] && step python experiments/03_sam3_adapter/scripts/evaluate_adapter.py --run $RUN --which $w
  done
fi
echo "== $(date +%T) job finished"
