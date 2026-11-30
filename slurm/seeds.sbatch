#!/bin/bash
#SBATCH -J seeds
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 02:00:00
#SBATCH -o logs/%x-%j.out
# Multi-seed comparison heads: the 5 supervision settings behind fig 10, one seed per job, all on an
# L40S so every head comes from the same machine (the committed seed-0 heads came from a T4, an M3 Pro
# and an L40S). Run names end in _s<seed> so the committed results/train_<name>.json are never
# overwritten. Submit from the repo root, one job per seed:
#     for s in 0 1 2; do sbatch --export=ALL,SEED=$s slurm/seeds.sbatch; done
# Writes results/{train,eval_head}_<run>_s<seed>*.json, outputs/runs/<run>_s<seed>/head.pt and
# outputs/eval/head_<run>_s<seed>_val_per_pair.jsonl. Summarise with scripts/aggregate_seeds.py.
source slurm/common.sh
s="${SEED:?pass SEED, e.g. sbatch --export=ALL,SEED=1 slurm/seeds.sbatch}"

step python scripts/check_teacher_boxes.py --teacher sam3 --splits dev val train
step python scripts/check_teacher_boxes.py --teacher groundingdino --splits dev val train

step python scripts/train_head.py --supervision human --seed "$s" --name "human_s$s"
step python scripts/train_head.py --supervision sam3 --teacher-thr auto --seed "$s" --name "sam3_s$s"
step python scripts/train_head.py --supervision human --retain-from sam3 --teacher-thr auto --seed "$s" --name "human_matched_sam3_s$s"
step python scripts/train_head.py --supervision groundingdino --teacher-thr auto --seed "$s" --name "groundingdino_s$s"
step python scripts/train_head.py --supervision human --retain-from groundingdino --teacher-thr auto --seed "$s" --name "human_matched_gdino_s$s"

for r in human sam3 human_matched_sam3 groundingdino human_matched_gdino; do
  step python scripts/evaluate.py --system "head:${r}_s$s"
done
echo; echo "== SEED $s DONE $(date -Is)"
