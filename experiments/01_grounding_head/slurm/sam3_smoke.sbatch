#!/bin/bash
#SBATCH -J sam3_smoke
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
# SAM 3 (bf16 autocast, required) on the first 3 dev images, written to
# outputs/smoke/ (NOT data/teacher_boxes, so the real run starts clean). Each output is validated
# and compared with the colab-sam3 dev file (outputs/reference/colab_sam3_dev.jsonl, same 3 images).
source slurm/common.sh

rm -rf outputs/smoke
REF=()
[ -f outputs/reference/colab_sam3_dev.jsonl ] && REF=(--reference outputs/reference/colab_sam3_dev.jsonl)
step python experiments/01_grounding_head/scripts/cache_teacher_boxes.py --teacher sam3 --splits dev --limit-images 3 --out-dir outputs/smoke
step python experiments/01_grounding_head/scripts/check_teacher_boxes.py --teacher sam3 --splits dev --dir outputs/smoke \
     --allow-partial --min-records 8 "${REF[@]}"
cat outputs/smoke/sam3_dev.jsonl
echo; echo "== SMOKE TEST PASSED $(date -Is)"
