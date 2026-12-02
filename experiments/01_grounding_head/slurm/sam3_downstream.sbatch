#!/bin/bash
#SBATCH -J sam3_downstream
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 04:00:00
#SBATCH -o logs/%x-%j.out
# Everything that consumes the SAM 3 boxes (README "SAM 3" section). Needs complete
# data/teacher_boxes/sam3_{dev,val,train}.jsonl (checked first). Writes only new files:
# results/{teacher_sam3_dev,eval_teacher_sam3_val,train_sam3,train_human_matched_sam3,
#          eval_head_sam3_val,eval_head_human_matched_sam3_val}.json, outputs/runs/{sam3,human_matched_sam3}/.
source slurm/common.sh

step python experiments/01_grounding_head/scripts/check_teacher_boxes.py --teacher sam3 --splits dev val train
step python experiments/01_grounding_head/scripts/teacher_reliability.py --teacher sam3                  # threshold chosen on dev
step python experiments/01_grounding_head/scripts/evaluate.py --system teacher:sam3                      # SAM 3 box -> EViT-SAM, + SAM 3 native masks
step python experiments/01_grounding_head/scripts/train_head.py --supervision sam3 --teacher-thr auto --name sam3
step python experiments/01_grounding_head/scripts/train_head.py --supervision human --retain-from sam3 --teacher-thr auto --name human_matched_sam3
step python experiments/01_grounding_head/scripts/evaluate.py --system head:sam3 --analysis
step python experiments/01_grounding_head/scripts/evaluate.py --system head:human_matched_sam3 --analysis
echo; echo "== SAM 3 DOWNSTREAM DONE $(date -Is)"
