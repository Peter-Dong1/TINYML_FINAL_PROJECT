#!/bin/bash
# Encoder learning-rate sweep for the fine-tuning collapse (experiments/archive/encoder_sweep/README.md). Short runs, sequential on 1 GPU.
#   sbatch experiments/archive/encoder_sweep/slurm/ft_sweep.sbatch                 # all runs
#   sbatch --export=ALL,ONLY="sw_a_ctrl sw_a_lr1e-6" experiments/archive/encoder_sweep/slurm/ft_sweep.sbatch
# Runs that already have done.json are skipped (train_ft.py exits), so a resubmit continues the sweep.
#SBATCH --job-name=ft-sweep
#SBATCH --partition=mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH --cpus-per-task=16
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH --output=logs/%x-%j.out
source slurm/common.sh
: "${ONLY:=}"
INIT=outputs/runs_ft/sweep_init/A_best.pt
# from A's trained decoder (epoch 46): encoder trains from step 0 (300-step linear LR warmup), 4 epochs
A="--init-from $INIT --enc-freeze-epochs 0 --epochs 4 --lr 1e-4 --eval-every 1 --eval-at-start --clip-mode separate --enc-warmup 300"
# from scratch: 1 decoder-only epoch + 3 encoder epochs (compare with A's log at epochs 2 and 4)
S="--epochs 4 --eval-every 1 --clip-mode separate --enc-warmup 300"
declare -A R=(
  [sw_a_ctrl]="$A --enc-lr 0 --w-feat 20"
  [sw_a_lr1e-6]="$A --enc-lr 1e-6 --w-feat 20"
  [sw_a_lr3e-6]="$A --enc-lr 3e-6 --w-feat 20"
  [sw_a_lr1e-5]="$A --enc-lr 1e-5 --w-feat 20"
  [sw_a_lr1e-5_joint]="${A/--clip-mode separate/--clip-mode joint} --enc-lr 1e-5 --w-feat 20"
  [sw_a_lr1e-6_last]="$A --enc-lr 1e-6 --w-feat 20 --enc-train-stages 1"
  [sw_a_lr1e-5_nmse]="$A --enc-lr 1e-5 --feat-loss nmse --w-feat 100"
  [sw_a_lr1e-5_cos]="$A --enc-lr 1e-5 --feat-loss cos --w-feat 100"
  [sw_s_lr1e-6]="$S --enc-lr 1e-6 --w-feat 20"
  [sw_s_lr3e-6]="$S --enc-lr 3e-6 --w-feat 20"
  # follow-up (ONLY=...): lower LR, and 8-epoch versions of the best LR + its control
  [sw_a_lr3e-7]="$A --enc-lr 3e-7 --w-feat 20"
  [sw_a_ctrl_e8]="${A/--epochs 4/--epochs 8} --enc-lr 0 --w-feat 20"
  [sw_a_lr1e-6_e8]="${A/--epochs 4/--epochs 8} --enc-lr 1e-6 --w-feat 20"
)
ORDER="sw_a_ctrl sw_a_lr1e-6 sw_a_lr3e-6 sw_a_lr1e-5 sw_a_lr1e-5_joint sw_a_lr1e-6_last sw_a_lr1e-5_nmse sw_a_lr1e-5_cos sw_s_lr1e-6 sw_s_lr3e-6"
[ -f experiments/archive/encoder_sweep/results/ft_diag.json ] || step python experiments/archive/encoder_sweep/scripts/ft_diag.py --a-ckpt "$INIT" --b-ckpt outputs/runs_ft/B/last.pt || echo "== diag failed"
for n in ${ONLY:-$ORDER}; do
  step python experiments/02_detr_decoder/scripts/train_ft.py --name "sweep_$n" --workers 14 --max-hours 0.3 ${R[$n]} || echo "== $n FAILED"
done
echo "== sweep finished $(date -Is)"
