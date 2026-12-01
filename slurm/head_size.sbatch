#!/bin/bash
#SBATCH -J headsize
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 05:00:00
#SBATCH -o logs/%x-%j.out
source slurm/common.sh
for d in 64 256; do
  for s in 0 1 2; do
    step python scripts/train_head.py --supervision sam3 --teacher-thr auto --d $d --seed $s --name sam3_d${d}_s$s
    step python scripts/train_head.py --supervision human --retain-from sam3 --teacher-thr auto --d $d --seed $s --name human_matched_sam3_d${d}_s$s
    step python scripts/evaluate.py --system head:sam3_d${d}_s$s
    step python scripts/evaluate.py --system head:human_matched_sam3_d${d}_s$s
  done
  step python scripts/evaluate.py --system head:sam3_d${d}_s0 --split train
done
echo "== HEAD SIZE DONE $(date -Is)"
