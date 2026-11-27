#!/bin/bash
#SBATCH -J sam3_smoke
#SBATCH -p mit_normal_gpu
#SBATCH -G l40s:1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:45:00
#SBATCH -o logs/%x-%j.out
# SAM 3 on the first 3 dev images, in bf16 (default for the real run) and in fp32, written to
# outputs/smoke/ (NOT data/teacher_boxes, so the real run starts clean). Each output is validated
# and compared with the colab-sam3 dev file (outputs/reference/colab_sam3_dev.jsonl, same 3 images).
source slurm/common.sh

rm -rf outputs/smoke
REF=()
[ -f outputs/reference/colab_sam3_dev.jsonl ] && REF=(--reference outputs/reference/colab_sam3_dev.jsonl)
for prec in bf16 fp32; do
  step python scripts/cache_teacher_boxes.py --teacher sam3 --splits dev --limit-images 3 \
       --sam3-precision "$prec" --out-dir "outputs/smoke/$prec"
  step python scripts/check_teacher_boxes.py --teacher sam3 --splits dev --dir "outputs/smoke/$prec" \
       --allow-partial --min-records 3 "${REF[@]}"
  cat "outputs/smoke/$prec/sam3_dev.jsonl"
done
echo; echo "== SMOKE TEST PASSED $(date -Is)"
